#!/usr/bin/env python3
"""Benchmark Gemini 4 frontier models via google-genai Interactions API."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from webnovel_tl import (  # noqa: E402
    TranslateConfig,
    corpus_chrf,
    dump_jsonl,
    evaluate_document,
    load_jsonl,
    translate_document,
    translate_paragraphs,
)

DEFAULT_MODELS = ("gemini-4-hydrogen", "gemini-4-neon")
SPOTLIGHT_INDICES = (0, 2, 3, 4, 5, 9, 11)
_TRANSIENT_CODES = frozenset({429, 500, 502, 503, 504})


def load_api_key(env_path: Path | None = None) -> str:
    """Resolve GEMINI_API_KEY from environment first, then from .env file."""
    env_val = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_val:
        return env_val

    target_env = env_path if env_path is not None else (_REPO_ROOT / ".env")
    if target_env.is_file():
        for raw_line in target_env.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "GEMINI_API_KEY":
                cleaned = value.strip().strip('"').strip("'").strip()
                if cleaned:
                    return cleaned

    raise RuntimeError(
        f"GEMINI_API_KEY not found in environment or {target_env}"
    )


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc)
    msg_lower = msg.lower()
    if (
        "free tier" in msg_lower
        or "payment_required" in msg_lower
        or "prepayment" in msg_lower
    ):
        return False
    if isinstance(exc, TimeoutError) or "timed out" in msg_lower or "timeout" in msg_lower:
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int) and status in _TRANSIENT_CODES:
        return True
    return any(f" {code} " in f" {msg} " or f"status={code}" in msg for code in _TRANSIENT_CODES)


class _GeminiInteractionsBackend:
    """ChatBackend backed by google.genai client.interactions.create (store=False)."""

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        max_output_tokens: int = 2048,
        thinking_level: str | None = None,
        service_tier: str | None = None,
        temperature: float | None = None,
        timeout_s: float | None = None,
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be non-empty")
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        cleaned_tier = service_tier.strip().lower() if service_tier and service_tier.strip() else None
        if timeout_s is None:
            resolved_timeout = 600.0 if cleaned_tier == "flex" else 120.0
        else:
            resolved_timeout = timeout_s
        self.client = client
        self.model = model.strip()
        self.max_output_tokens = max_output_tokens
        self.thinking_level = thinking_level
        self.service_tier = cleaned_tier
        self.temperature = temperature
        self.timeout_s = resolved_timeout
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self.request_count = 0
        self.total_seconds = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.thought_tokens = 0
        self.total_tokens = 0

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send one Interactions API call and return plain output text."""
        gen_cfg: dict[str, Any] = {"max_output_tokens": self.max_output_tokens}
        if self.thinking_level:
            gen_cfg["thinking_level"] = self.thinking_level
        if self.temperature is not None:
            gen_cfg["temperature"] = self.temperature

        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "system_instruction": system_prompt,
            "input": user_prompt,
            "store": False,
            "generation_config": gen_cfg,
            "timeout": self.timeout_s,
        }
        if self.service_tier is not None:
            create_kwargs["service_tier"] = self.service_tier

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                interaction = self.client.interactions.create(**create_kwargs)
                elapsed = time.perf_counter() - t0
                usage = getattr(interaction, "usage", None)
                with self._lock:
                    self.total_seconds += elapsed
                    self.request_count += 1
                    if usage is not None:
                        self.input_tokens += int(
                            getattr(usage, "total_input_tokens", None)
                            or getattr(usage, "input_tokens", 0)
                            or 0
                        )
                        self.output_tokens += int(
                            getattr(usage, "total_output_tokens", None)
                            or getattr(usage, "output_tokens", 0)
                            or 0
                        )
                        self.thought_tokens += int(
                            getattr(usage, "total_thought_tokens", None)
                            or getattr(usage, "thought_tokens", 0)
                            or 0
                        )
                        self.total_tokens += int(getattr(usage, "total_tokens", 0) or 0)
                return (getattr(interaction, "output_text", None) or "").strip()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if not _is_transient_error(exc) or attempt >= self.max_retries:
                    raise
                self._sleep(self.backoff_base_s * (2**attempt))

        assert last_exc is not None
        raise last_exc


def fetch_opus100_en_ko(limit: int = 50) -> tuple[list[str], list[str]]:
    """Fetch OPUS-100 en-ko test pairs via Hugging Face Datasets Server."""
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    ko_list: list[str] = []
    en_list: list[str] = []
    offset = 0
    while len(ko_list) < limit:
        batch = min(100, limit - len(ko_list))
        url = (
            "https://datasets-server.huggingface.co/rows?"
            + urllib.parse.urlencode(
                {
                    "dataset": "Helsinki-NLP/opus-100",
                    "config": "en-ko",
                    "split": "test",
                    "offset": offset,
                    "length": batch,
                }
            )
        )
        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            break
        for item in rows:
            tr = item["row"]["translation"]
            ko_list.append(tr["ko"])
            en_list.append(tr["en"])
        offset += len(rows)
    return ko_list, en_list


def _sanitize_slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower() or "model"


def _render_gemini_markdown(
    *,
    mtl_report: dict[str, Any],
    results: list[dict[str, Any]],
    spotlight_rows: list[dict[str, Any]],
    opus_samples: int,
) -> str:
    lines: list[str] = [
        "# Gemini Frontier Baseline (Google GenAI Interactions API)",
        "",
        "- **API:** `google-genai` Interactions API (`store=False`, active glossary, 3-paragraph rolling tail)",
        f"- **Benchmarks:** `ko_webnovel_stress_v1` (24 segments) + `Helsinki-NLP/opus-100` `en-ko` (`test[:{opus_samples}]`)",
        "",
        "## Frontier Summary",
        "",
        "| Model | Stress chrF++ | Glossary | Hanja Leaks | Literal SFX | Dangling Conj | Untranslated CJK | Rep Loops | OPUS-100 chrF++ | Wall (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    mtl_g = mtl_report["glossary"]
    mtl_d = mtl_report["detectors"]
    mtl_rate = (
        f"{mtl_g['matched_hits']}/{mtl_g['total_hits']} ({mtl_g['adherence_rate'] * 100:.1f}%)"
        if mtl_g["adherence_rate"] is not None
        else "n/a"
    )
    lines.append(
        f"| `mtl` (reference baseline) | {mtl_report['chrf_pp']:.2f} | {mtl_rate} | "
        f"{mtl_d['hanja_paren_leak_count']}/{mtl_d['hanja_source_count']} | "
        f"{mtl_d['literal_sfx_count']} | {mtl_d['dangling_conjunction_count']} | "
        f"{mtl_d['untranslated_cjk_count']} | {mtl_d['repetition_loop_count']} | n/a | n/a |"
    )

    for r in results:
        sr = r["stress_report"]
        g = sr["glossary"]
        d = sr["detectors"]
        g_str = (
            f"{g['matched_hits']}/{g['total_hits']} ({g['adherence_rate'] * 100:.1f}%)"
            if g["adherence_rate"] is not None
            else "n/a"
        )
        chrf_str = f"{sr['chrf_pp']:.2f}" if sr["chrf_pp"] is not None else "n/a"
        opus_str = f"{r['opus_chrf_pp']:.2f}" if r["opus_chrf_pp"] is not None else "n/a"
        lines.append(
            f"| `{r['model_id']}` | {chrf_str} | {g_str} | "
            f"{d['hanja_paren_leak_count']}/{d['hanja_source_count']} | "
            f"{d['literal_sfx_count']} | {d['dangling_conjunction_count']} | "
            f"{d['untranslated_cjk_count']} | {d['repetition_loop_count']} | {opus_str} | {r['wall_seconds']:.1f} |"
        )

    all_tags = sorted({t["tag"] for t in mtl_report["by_tag"]})
    if all_tags:
        model_headers = " | ".join(f"`{r['model_id']}`" for r in results)
        seps = " | ".join("---" for _ in results)
        lines.extend(
            [
                "",
                "## Stress chrF++ by Error Tag",
                "",
                f"| Error Tag | Segments | `mtl` | {model_headers} |",
                f"| --- | --- | --- | {seps} |",
            ]
        )
        mtl_tags = {t["tag"]: t for t in mtl_report["by_tag"]}
        model_tag_maps = [{t["tag"]: t for t in r["stress_report"]["by_tag"]} for r in results]
        for tag in all_tags:
            cnt = mtl_tags[tag]["count"]
            mtl_val = f"{mtl_tags[tag]['chrf_pp']:.2f}" if mtl_tags[tag]["chrf_pp"] is not None else "n/a"
            vals = []
            for m in model_tag_maps:
                entry = m.get(tag)
                vals.append(f"{entry['chrf_pp']:.2f}" if entry and entry["chrf_pp"] is not None else "n/a")
            lines.append(f"| `{tag}` | {cnt} | {mtl_val} | {' | '.join(vals)} |")

    lines.extend(["", "## Qualitative Spotlight", ""])
    for row in spotlight_rows:
        lines.append(f"### Segment {row['index']}")
        lines.append("")
        lines.append(f"- **Raw:** {row['raw']}")
        lines.append(f"- **MTL:** {row['mtl']}")
        lines.append(f"- **Human:** {row['human']}")
        for model_id, text in row["candidates"].items():
            lines.append(f"- **`{model_id}`:** {text}")
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Gemini frontier translation benchmarks.")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--opus-samples", type=int, default=50)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--private-eval", default=None, help="Optional private chapter JSONL path.")
    parser.add_argument("--output-dir", default=str(_REPO_ROOT / "benchmarks" / "results"))
    parser.add_argument("--private-output-dir", default=str(_REPO_ROOT / "data" / "results"))
    parser.add_argument("--output-prefix", default="gemini_frontier_baseline")
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    args = parser.parse_args(argv)

    from google import genai

    api_key = load_api_key(Path(args.env_file))
    client = genai.Client(api_key=api_key)

    stress_doc = load_jsonl(
        (_REPO_ROOT / "benchmarks" / "ko_webnovel_stress.jsonl").read_text(encoding="utf-8")
    )
    mtl_report = evaluate_document(stress_doc, track="mtl").to_dict()
    private_doc = (
        load_jsonl(Path(args.private_eval).read_text(encoding="utf-8-sig"))
        if args.private_eval
        else None
    )

    print(f"[data] Fetching Helsinki-NLP/opus-100 en-ko test[:{args.opus_samples}]...", flush=True)
    opus_ko, opus_en = fetch_opus100_en_ko(args.opus_samples)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    priv_out_dir = Path(args.private_output_dir)

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    results: list[dict[str, Any]] = []
    spotlight_by_model: dict[str, dict[int, str]] = {}
    private_summaries: list[dict[str, Any]] = []

    for model_id in model_ids:
        t0 = time.perf_counter()
        print(f"\n[gemini] Evaluating {model_id}...", flush=True)
        backend = _GeminiInteractionsBackend(
            client,
            model_id,
            max_output_tokens=args.max_output_tokens,
        )

        stress_cfg = TranslateConfig(
            max_chunk_chars=1200,
            max_chunk_paragraphs=6,
            rolling_tail_paragraphs=3,
            source_lang=stress_doc.source_lang,
            genre=stress_doc.genre,
        )
        scored_doc, stress_tl = translate_document(stress_doc, backend, config=stress_cfg)
        stress_report = evaluate_document(scored_doc, track="candidate").to_dict()
        spotlight_by_model[model_id] = {
            idx: scored_doc.segments[idx].candidate or "" for idx in SPOTLIGHT_INDICES
        }

        opus_cfg = TranslateConfig(
            max_chunk_chars=900,
            max_chunk_paragraphs=8,
            rolling_tail_paragraphs=0,
            source_lang=stress_doc.source_lang,
        )
        opus_tl = translate_paragraphs(opus_ko, backend, config=opus_cfg)
        opus_chrf = corpus_chrf(opus_tl.translations, opus_en)
        public_wall = time.perf_counter() - t0

        results.append(
            {
                "model_id": model_id,
                "wall_seconds": round(public_wall, 2),
                "requests": backend.request_count,
                "input_tokens": backend.input_tokens,
                "output_tokens": backend.output_tokens,
                "total_tokens": backend.total_tokens,
                "stress_report": stress_report,
                "stress_warnings": list(stress_tl.warnings),
                "opus_chrf_pp": round(opus_chrf, 2),
                "opus_warnings": list(opus_tl.warnings),
            }
        )
        print(
            f"[done:public] {model_id}: stress_chrF++={stress_report['chrf_pp']}, "
            f"glossary={stress_report['glossary']['matched_hits']}/{stress_report['glossary']['total_hits']}, "
            f"opus_chrF++={results[-1]['opus_chrf_pp']}, wall={public_wall:.1f}s",
            flush=True,
        )

        if private_doc is not None:
            priv_out_dir.mkdir(parents=True, exist_ok=True)
            print(f"[gemini] Running private eval {private_doc.case_id} on {model_id}...", flush=True)
            priv_cfg = TranslateConfig(
                max_chunk_chars=1200,
                max_chunk_paragraphs=8,
                rolling_tail_paragraphs=3,
                source_lang=private_doc.source_lang,
                genre=private_doc.genre,
            )
            scored_priv, priv_tl = translate_document(private_doc, backend, config=priv_cfg)
            priv_report = evaluate_document(scored_priv, track="candidate").to_dict()
            slug = _sanitize_slug(model_id)
            priv_jsonl_name = f"{private_doc.case_id}_{slug}.jsonl"
            (priv_out_dir / priv_jsonl_name).write_text(dump_jsonl(scored_priv), encoding="utf-8")
            private_summaries.append(
                {
                    "model_id": model_id,
                    "private_candidate_file": priv_jsonl_name,
                    "private_report": priv_report,
                    "private_warnings": list(priv_tl.warnings),
                }
            )
            print(
                f"[done:private] {model_id}: chrF++={priv_report['chrf_pp']}, "
                f"glossary={priv_report['glossary']['matched_hits']}/{priv_report['glossary']['total_hits']}",
                flush=True,
            )

    spotlight_rows = [
        {
            "index": idx,
            "raw": stress_doc.segments[idx].raw,
            "mtl": stress_doc.segments[idx].mtl,
            "human": stress_doc.segments[idx].human,
            "candidates": {m: spotlight_by_model[m][idx] for m in model_ids},
        }
        for idx in SPOTLIGHT_INDICES
    ]

    md = _render_gemini_markdown(
        mtl_report=mtl_report,
        results=results,
        spotlight_rows=spotlight_rows,
        opus_samples=len(opus_ko),
    )
    payload = {
        "opus_samples": len(opus_ko),
        "mtl_report": mtl_report,
        "models": results,
        "spotlight": spotlight_rows,
    }
    md_path = out_dir / f"{args.output_prefix}.md"
    json_path = out_dir / f"{args.output_prefix}.json"
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if private_summaries:
        (priv_out_dir / f"{args.output_prefix}_private_summary.json").write_text(
            json.dumps({"models": private_summaries}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(f"[saved] Wrote {md_path} and {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
