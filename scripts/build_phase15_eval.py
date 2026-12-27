#!/usr/bin/env python3
"""Build Phase 1.5 independent evaluation artifacts (0 external paid API calls, pure stdlib):
  1. Polarity-reversed bilingual contradiction items (50 items, counterbalancing Phase 1).
  2. Suite A: 600 human-authored Korean comprehension items from Hugging Face
     (HAERAE-Bench 1.1 reading_comprehension / correct_definition_matching / rare_words + KLUE-NLI).
  3. Sealed untouched_v2 (30 strictly disjoint open-domain native Korean scenes, never inspected).
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from webnovel_tl.aux_tasks import (  # noqa: E402
    ALL_MCQ_LABELS,
    AuxTaskType,
    VerifiableAuxItem,
    assert_valid_aux_item,
    dump_aux_items_jsonl,
    load_aux_items_jsonl,
    make_polarity_reversed_items,
    verify_aux_item,
)

ALLOWED_PUBLIC_BUCKETS = ("ko_1930_novel", "multisession_dialogue", "ted_narrative", "idiom_prose")
_ANSWER_LETTER_RE = re.compile(r"\(?([A-E])\)?", re.IGNORECASE)
_OPTIONS_SPLIT_RE = re.compile(r"\n?\s*###\s*선택지\s*:.*$", re.DOTALL)
_TRAILING_ANS_RE = re.compile(r"\n?\s*###\s*정답\s*:.*$", re.DOTALL)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm_p(p: str) -> str:
    return re.sub(r"\s+", " ", p.strip())


def parse_haerae_row(
    row: Mapping[str, Any],
    *,
    item_id: str,
    task_type: AuxTaskType,
    domain: str,
) -> VerifiableAuxItem | None:
    """Convert one HAERAE-Bench 1.1 MCQ row into a verified VerifiableAuxItem."""
    raw_q = str(row.get("query", "")).strip()
    raw_opts = row.get("options")
    raw_ans = str(row.get("answer", "")).strip()

    if isinstance(raw_opts, str):
        try:
            opts_list = ast.literal_eval(raw_opts)
        except Exception:
            return None
    elif isinstance(raw_opts, list):
        opts_list = raw_opts
    else:
        return None

    if not isinstance(opts_list, list) or not (3 <= len(opts_list) <= 5):
        return None
    cleaned_opts = [str(x).strip() for x in opts_list]
    if any(not x for x in cleaned_opts):
        return None
    if len({x.lower() for x in cleaned_opts}) != len(cleaned_opts):
        return None

    m = _ANSWER_LETTER_RE.search(raw_ans)
    if not m:
        return None
    ans_letter = m.group(1).upper()
    keys = ALL_MCQ_LABELS[: len(cleaned_opts)]
    if ans_letter not in keys:
        return None

    # Strip embedded options & trailing answer prompt from raw query to avoid duplicating options
    stem = _OPTIONS_SPLIT_RE.sub("", raw_q)
    stem = _TRAILING_ANS_RE.sub("", stem).strip()
    if not stem:
        return None

    # Split context vs question cleanly when '### 질문:' is present
    if "### 질문:" in stem:
        ctx_part, q_part = stem.split("### 질문:", 1)
        ctx_clean = ctx_part.strip()
        q_clean = q_part.strip()
        passage = (ctx_clean,) if ctx_clean else (q_clean,)
        question = q_clean if q_clean else "가장 적절한 선택지를 고르시오."
    else:
        passage = (stem,)
        question = "위 내용을 바탕으로 가장 적절한 선택지를 고르시오."

    choices = {k: v for k, v in zip(keys, cleaned_opts)}
    item = VerifiableAuxItem(
        item_id=item_id,
        task_type=task_type,
        domain=domain,
        korean_passage=passage,
        target_paragraph_index=1,
        question=question,
        choices=choices,
        answer=ans_letter,
        notes=f"Human-authored HAERAE-Bench 1.1 ({domain})",
    )
    if verify_aux_item(item):
        return None
    return item


def parse_klue_nli_row(
    row: Mapping[str, Any],
    *,
    item_id: str,
) -> VerifiableAuxItem | None:
    """Convert one KLUE-NLI validation row (0=entailment, 1=neutral, 2=contradiction) into VerifiableAuxItem."""
    premise = str(row.get("premise", "")).strip()
    hypothesis = str(row.get("hypothesis", "")).strip()
    raw_label = row.get("label")
    if not premise or not hypothesis or raw_label not in (0, 1, 2):
        return None
    ans_map = {0: "A", 1: "B", 2: "C"}
    item = VerifiableAuxItem(
        item_id=item_id,
        task_type=AuxTaskType.KLUE_NLI,
        domain=f"klue_nli_{row.get('source', 'unknown')}",
        korean_passage=(f"전제: {premise}", f"가설: {hypothesis}"),
        target_paragraph_index=2,
        question="전제(Premise)에 비추어 볼 때 가설(Hypothesis)의 논리적 관계로 가장 알맞은 것은?",
        choices={
            "A": "함의 (Entailment — 전제가 참이면 가설도 반드시 참이다)",
            "B": "중립 (Neutral — 전제만으로 가설의 참/거짓을 판단할 수 없다)",
            "C": "모순 (Contradiction — 전제가 참이면 가설은 거짓이다)",
        },
        answer=ans_map[int(raw_label)],
        notes=f"Human-authored KLUE-NLI validation ({row.get('guid', '')})",
    )
    if verify_aux_item(item):
        return None
    return item


def _hf_fetch_rows(dataset: str, config: str, split: str, max_rows: int) -> list[dict[str, Any]]:
    """Fetch rows cleanly from Hugging Face Datasets Server REST API (pure stdlib, paginated by 100)."""
    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < max_rows:
        length = min(100, max_rows - len(rows))
        q = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
        )
        url = f"https://datasets-server.huggingface.co/rows?{q}"
        last_exc: Exception | None = None
        payload: dict[str, Any] | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "webnovel-tl/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(2.0 * (attempt + 1))
        if payload is None:
            raise RuntimeError(f"Failed fetching {dataset}/{config}/{split} at offset={offset}: {last_exc}")
        batch = payload.get("rows") or []
        if not batch:
            break
        for entry in batch:
            rows.append(dict(entry["row"]))
        if len(batch) < length:
            break
        offset += len(batch)
    return rows


def build_suite_a(out_dir: Path, *, seed: int = 20261227) -> list[VerifiableAuxItem]:
    """Download & freeze 600 human-authored Korean comprehension items (Suite A)."""
    out_path = out_dir / "suite_a_human_v1.jsonl"
    if out_path.is_file():
        existing = load_aux_items_jsonl(out_path.read_text(encoding="utf-8-sig"))
        if len(existing) == 600:
            print(f"[suite_a] Loaded cached 600 human-authored items from {out_path}.", flush=True)
            return existing
    rng = random.Random(seed)
    items: list[VerifiableAuxItem] = []

    haerae_specs = [
        ("reading_comprehension", AuxTaskType.HAERAE_READING, 150, 936),
        ("correct_definition_matching", AuxTaskType.HAERAE_WSD, 150, 439),
        ("rare_words", AuxTaskType.HAERAE_RARE_WORDS, 150, 405),
    ]
    for cfg, ttype, target_n, fetch_n in haerae_specs:
        print(f"[suite_a] Fetching HAERAE-HUB/HAE_RAE_BENCH_1.1/{cfg} ({fetch_n} rows)...", flush=True)
        raw_rows = _hf_fetch_rows("HAERAE-HUB/HAE_RAE_BENCH_1.1", cfg, "test", fetch_n)
        parsed: list[VerifiableAuxItem] = []
        for idx, r in enumerate(raw_rows):
            it = parse_haerae_row(r, item_id=f"suiteA_{ttype.value}_{idx:04d}", task_type=ttype, domain=f"haerae_{cfg}")
            if it is not None:
                parsed.append(it)
        rng.shuffle(parsed)
        chosen = parsed[:target_n]
        if len(chosen) < target_n:
            raise RuntimeError(f"Only got {len(chosen)}/{target_n} valid rows for HAERAE/{cfg}")
        items.extend(chosen)
        print(f"  -> selected {len(chosen)} valid items (answer dist: {dict(Counter(x.answer for x in chosen))})", flush=True)

    # KLUE-NLI validation: fetch 900 rows and balance strictly 50 Entailment / 50 Neutral / 50 Contradiction
    print("[suite_a] Fetching klue/klue nli/validation (900 rows)...", flush=True)
    nli_raw = _hf_fetch_rows("klue/klue", "nli", "validation", 900)
    by_label: dict[str, list[VerifiableAuxItem]] = defaultdict(list)
    for idx, r in enumerate(nli_raw):
        it = parse_klue_nli_row(r, item_id=f"suiteA_klue_nli_{idx:04d}")
        if it is not None:
            by_label[it.answer].append(it)
    nli_chosen: list[VerifiableAuxItem] = []
    for lbl in ("A", "B", "C"):
        pool = by_label[lbl]
        rng.shuffle(pool)
        if len(pool) < 50:
            raise RuntimeError(f"Only got {len(pool)}/50 KLUE-NLI rows for label {lbl}")
        nli_chosen.extend(pool[:50])
    rng.shuffle(nli_chosen)
    items.extend(nli_chosen)
    print(f"  -> selected {len(nli_chosen)} balanced KLUE-NLI items ({dict(Counter(x.answer for x in nli_chosen))})", flush=True)

    out_path = out_dir / "suite_a_human_v1.jsonl"
    text = dump_aux_items_jsonl(items)
    out_path.write_text(text, encoding="utf-8")
    print(f"[suite_a] Saved {len(items)} human-authored items -> {out_path} (sha256={_sha(text)[:16]}...)", flush=True)
    return items


def _collect_all_existing_hashes(repo_root: Path, skip_dir_names: set[str]) -> tuple[set[str], int]:
    forbidden: set[str] = set()
    files_scanned = 0
    data_root = repo_root / "data"
    raw_scenes_path = (data_root / "v9_general" / "raw_scenes.jsonl").resolve()

    def _add(obj: Any) -> None:
        if isinstance(obj, str):
            if len(obj) >= 12:
                forbidden.add(_sha(_norm_p(obj)))
        elif isinstance(obj, list):
            for x in obj:
                _add(x)
        elif isinstance(obj, dict):
            for k in ("source_paragraphs", "paragraphs", "korean_passage", "raw", "korean", "ko", "source"):
                if k in obj:
                    _add(obj[k])

    for p in data_root.rglob("*"):
        if not p.is_file():
            continue
        if any(sd in p.parts for sd in skip_dir_names):
            continue
        if p.resolve() == raw_scenes_path:
            continue
        if p.name.endswith(".jsonl"):
            files_scanned += 1
            for ln in p.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    _add(json.loads(ln))
                except Exception:
                    pass
        elif p.name.endswith(".jsonl.gz"):
            files_scanned += 1
            try:
                with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as fh:
                    for ln in fh:
                        if not ln.strip():
                            continue
                        try:
                            _add(json.loads(ln))
                        except Exception:
                            pass
            except Exception:
                pass
    return forbidden, files_scanned


def seal_untouched_v2(repo_root: Path, *, seed: int = 20261228) -> dict[str, Any]:
    """Seal 30 strictly zero-overlap open-domain native Korean scenes into untouched_v2 (NEVER printed)."""
    out_dir = repo_root / "data" / "eval_packs" / "untouched_v2"
    manifest_path = out_dir / "untouched_v2_manifest.json"
    scenes_path = out_dir / "untouched_v2_scenes.jsonl"
    if manifest_path.is_file() and scenes_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[untouched_v2] Already sealed ({manifest['total_scenes']} scenes, sha256={manifest['scenes_sha256'][:16]}...).", flush=True)
        return manifest

    out_dir.mkdir(parents=True, exist_ok=True)
    forbidden, n_files = _collect_all_existing_hashes(repo_root, skip_dir_names={"untouched_v2"})

    raw_path = repo_root / "data" / "v9_general" / "raw_scenes.jsonl"
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ln in raw_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        b = str(row.get("bucket", ""))
        if b not in ALLOWED_PUBLIC_BUCKETS:
            continue
        paras = [str(x).strip() for x in (row.get("paragraphs") or []) if str(x).strip()]
        min_p = 6 if b == "idiom_prose" else 8
        if len(paras) < min_p:
            continue
        chunk = paras[: min(12, len(paras))]
        if any(len(p) < 10 for p in chunk) or sum(len(p) for p in chunk) < 350:
            continue
        if any(_sha(_norm_p(p)) in forbidden for p in chunk):
            continue
        by_bucket[b].append(
            {
                "orig_scene_id": str(row.get("scene_id", "")),
                "domain": b,
                "genre": str(row.get("genre", b)),
                "source_paragraphs": chunk,
            }
        )

    quotas = {"ko_1930_novel": 12, "multisession_dialogue": 10, "ted_narrative": 8}
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    used_hashes: set[str] = set()
    seq_idx = 0
    for bucket, need in quotas.items():
        pool = list(by_bucket[bucket])
        rng.shuffle(pool)
        got = 0
        for item in pool:
            hs = [_sha(_norm_p(p)) for p in item["source_paragraphs"]]
            if any(h in used_hashes for h in hs):
                continue
            used_hashes.update(hs)
            selected.append(
                {
                    "case_id": f"untouched_v2_{bucket}_{seq_idx:02d}",
                    "orig_scene_id": item["orig_scene_id"],
                    "chunk_index": 0,
                    "domain": bucket,
                    "genre": item["genre"],
                    "source_lang": "ko",
                    "source_paragraphs": item["source_paragraphs"],
                    "prev_tail": [],
                    "prev_summary": "",
                    "glossary": [],
                }
            )
            seq_idx += 1
            got += 1
            if got >= need:
                break
        if got < need:
            raise RuntimeError(f"Only found {got}/{need} zero-overlap scenes for untouched_v2 bucket={bucket}")

    jsonl_text = "\n".join(json.dumps(s, ensure_ascii=False) for s in selected) + "\n"
    scenes_path.write_text(jsonl_text, encoding="utf-8")

    manifest = {
        "name": "untouched_v2",
        "created_seed": seed,
        "sealed": True,
        "purpose": "Strictly sealed post-Phase-2 final evaluation set (NEVER inspect, tune, or prompt-mine until final eval)",
        "total_scenes": len(selected),
        "total_paragraphs": sum(len(s["source_paragraphs"]) for s in selected),
        "by_bucket": dict(Counter(s["domain"] for s in selected)),
        "paragraphs_by_bucket": {
            b: sum(len(s["source_paragraphs"]) for s in selected if s["domain"] == b)
            for b in quotas
        },
        "verified_zero_overlap_files_scanned": n_files,
        "verified_zero_overlap_paragraphs": len(forbidden),
        "scenes_sha256": _sha(jsonl_text),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[untouched_v2] SEALED {manifest['total_scenes']} scenes / {manifest['total_paragraphs']} paras "
        f"(0 overlap across {n_files} files / {len(forbidden):,} paras, sha256={manifest['scenes_sha256'][:16]}...).",
        flush=True,
    )
    return manifest


def main() -> int:
    out_dir = _REPO_ROOT / "data" / "v12_phase15_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build 50 polarity-reversed bilingual contradiction items from Phase 1
    p1_aux_path = _REPO_ROOT / "data" / "v12_phase1_eval" / "verifiable_aux_v1.jsonl"
    p1_items = load_aux_items_jsonl(p1_aux_path.read_text(encoding="utf-8-sig"))
    err_pol_items = make_polarity_reversed_items(p1_items)
    for it in err_pol_items:
        assert_valid_aux_item(it)
    err_pol_text = dump_aux_items_jsonl(err_pol_items)
    (out_dir / "bilingual_err_polarity_v1.jsonl").write_text(err_pol_text, encoding="utf-8")
    print(
        f"[polarity] Built {len(err_pol_items)} error-polarity items "
        f"(answers: {dict(Counter(x.answer for x in err_pol_items))})",
        flush=True,
    )

    # 2. Build Suite A (600 human-authored Korean items)
    suite_a_items = build_suite_a(out_dir)

    # 3. Combine into one single 650-item Colab eval file (fast 1-pass per checkpoint!)
    combined = err_pol_items + suite_a_items
    comb_text = dump_aux_items_jsonl(combined)
    (out_dir / "phase15a_combined_v1.jsonl").write_text(comb_text, encoding="utf-8")

    # 4. Seal untouched_v2 (never read/printed!)
    v2_manifest = seal_untouched_v2(_REPO_ROOT)

    meta = {
        "polarity_reversed_items": len(err_pol_items),
        "suite_a_items": len(suite_a_items),
        "suite_a_by_task": dict(Counter(it.task_type.value for it in suite_a_items)),
        "combined_items": len(combined),
        "combined_sha256": _sha(comb_text),
        "untouched_v2_manifest": v2_manifest,
    }
    (out_dir / "phase15a_manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[phase15a] Manifest written cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
