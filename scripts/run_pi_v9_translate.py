#!/usr/bin/env python3
"""Resumable local runner translating v9 raw scenes via headless `pi --print` (Pi Ultra session).

Strict invariants:
- Never reads .env, GEMINI_API_KEY, GOOGLE_API_KEY, or google-genai.
- Strips GEMINI_API_KEY / GOOGLE_API_KEY from subprocess env before invoking `pi`.
- Uses --no-session --no-tools --no-extensions --no-mcp --no-skills --no-context-files --no-themes.
- Passes multiline --system-prompt via a temporary file to avoid Windows .cmd newline truncation.
- Never prints book passages or translations to stdout/stderr; logs metadata and counts only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from webnovel_tl.bench import detect_untranslated_cjk  # noqa: E402
from webnovel_tl.ir import SourceLang  # noqa: E402
from webnovel_tl.translate import (  # noqa: E402
    build_translation_messages,
    chunk_paragraphs,
    parse_numbered_translation,
)

_EXTRA_SYSTEM_RULES = (
    "\n- Match the scene's stated genre and publication-grade literary tone.\n"
    "- Preserve the source POV strictly (keep 3rd-person narration in 3rd person; "
    "never invent 1st-person 'I'/'my' when the Korean omits a subject).\n"
    "- Never add translator notes, markdown fences, headers, or invented details."
)


def _load_skip_scene_ids(paths: list[Path]) -> set[str]:
    skip_ids: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            if not raw_line.strip():
                continue
            try:
                obj = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            sid = str(obj.get("scene_id") or "").strip()
            if sid:
                skip_ids.add(sid)
    return skip_ids


def _clean_subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GENAI_API_KEY"):
        env.pop(key, None)
    return env


def parse_bucket_model_overrides(
    specs: Sequence[str] | None,
) -> dict[str, tuple[str, str | None]]:
    """Parse repeatable BUCKET=MODEL or BUCKET=MODEL:THINKING overrides."""
    overrides: dict[str, tuple[str, str | None]] = {}
    for raw in specs or ():
        if "=" not in raw:
            raise ValueError(
                f"Invalid --bucket-model {raw!r}: expected BUCKET=MODEL or BUCKET=MODEL:THINKING"
            )
        bucket, target = raw.split("=", 1)
        bucket = bucket.strip()
        target = target.strip()
        if not bucket:
            raise ValueError(f"Invalid --bucket-model {raw!r}: bucket must be non-empty")
        if not target:
            raise ValueError(f"Invalid --bucket-model {raw!r}: model must be non-empty")
        if ":" in target:
            model_part, thinking_part = target.rsplit(":", 1)
            model_part = model_part.strip()
            thinking_part = thinking_part.strip()
            if not model_part or not thinking_part:
                raise ValueError(
                    f"Invalid --bucket-model {raw!r}: expected non-empty MODEL and THINKING"
                )
            overrides[bucket] = (model_part, thinking_part)
        else:
            overrides[bucket] = (target, None)
    return overrides


def resolve_scene_model(
    bucket: str,
    default_model: str,
    default_thinking: str,
    overrides: Mapping[str, tuple[str, str | None]] | None = None,
) -> tuple[str, str]:
    """Resolve (model, thinking) for a scene bucket with fallback to CLI defaults."""
    if overrides and bucket in overrides:
        ov_model, ov_thinking = overrides[bucket]
        return ov_model, (ov_thinking if ov_thinking is not None else default_thinking)
    return default_model, default_thinking


def filter_scenes_by_buckets(
    scenes: Sequence[dict[str, Any]],
    buckets_arg: str | None,
) -> list[dict[str, Any]]:
    """Filter scene dicts by comma-separated bucket names when buckets_arg is provided."""
    if not buckets_arg or not buckets_arg.strip():
        return list(scenes)
    wanted = {b.strip() for b in buckets_arg.split(",") if b.strip()}
    if not wanted:
        return list(scenes)
    return [s for s in scenes if str(s.get("bucket") or "") in wanted]


def _call_pi_print(
    *,
    pi_bin: str,
    model: str,
    thinking: str,
    system_prompt: str,
    user_prompt: str,
    timeout_s: int,
    env: dict[str, str],
) -> tuple[str, float, str]:
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(system_prompt)
            tmp_path = tf.name

        cmd = [
            pi_bin,
            "--print",
            "--no-session",
            "--no-tools",
            "--no-extensions",
            "--no-mcp",
            "--no-skills",
            "--no-context-files",
            "--no-themes",
            "--model",
            model,
            "--thinking",
            thinking,
            "--system-prompt",
            tmp_path,
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            input=user_prompt,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout_s,
            env=env,
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            err_kind = f"rc={proc.returncode}"
            if "rate" in (proc.stderr or "").lower() or "429" in (proc.stderr or ""):
                err_kind += ":rate_limit"
            elif "timeout" in (proc.stderr or "").lower():
                err_kind += ":timeout"
            return "", elapsed, err_kind
        return proc.stdout, elapsed, ""
    except subprocess.TimeoutExpired:
        return "", float(timeout_s), "subprocess_timeout"
    except Exception as exc:  # noqa: BLE001
        return "", 0.0, f"exc:{type(exc).__name__}"
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def _translate_chunk_with_retries(
    *,
    pi_bin: str,
    model: str,
    thinking: str,
    source_paragraphs: list[str],
    prev_tail: list[str],
    genre: str,
    max_retries: int,
    timeout_s: int,
    env: dict[str, str],
) -> tuple[list[str], dict[str, Any]]:
    sys_prompt, usr_prompt = build_translation_messages(
        source_paragraphs,
        rolling_tail=prev_tail,
        source_lang=SourceLang.KO,
        genre=genre,
    )
    sys_prompt = sys_prompt + _EXTRA_SYSTEM_RULES
    expected = len(source_paragraphs)

    best_translations: list[str] = []
    best_meta: dict[str, Any] = {
        "attempts": 0,
        "elapsed_s": 0.0,
        "warnings": 0,
        "cjk_leaks": 0,
        "empty_count": expected,
        "error": "no_attempt",
    }
    total_elapsed = 0.0

    for attempt in range(1, max_retries + 1):
        prompt_for_attempt = usr_prompt
        if attempt > 1:
            prompt_for_attempt = (
                usr_prompt
                + f"\n\nIMPORTANT RETRY NOTE: Return EXACTLY {expected} non-empty numbered lines "
                f"[1] through [{expected}] in pure English with zero Hangul/CJK characters."
            )
        raw_out, dt, err = _call_pi_print(
            pi_bin=pi_bin,
            model=model,
            thinking=thinking,
            system_prompt=sys_prompt,
            user_prompt=prompt_for_attempt,
            timeout_s=timeout_s,
            env=env,
        )
        total_elapsed += dt
        if err or not raw_out.strip():
            best_meta = {
                "attempts": attempt,
                "elapsed_s": round(total_elapsed, 2),
                "warnings": 1,
                "cjk_leaks": 0,
                "empty_count": expected,
                "error": err or "empty_output",
            }
            time.sleep(min(8.0, 1.5 * attempt))
            continue

        parsed, warnings = parse_numbered_translation(raw_out, expected)
        lines = [line.strip() for line in parsed]
        empty_n = sum(1 for x in lines if not x)
        cjk_n = sum(1 for x in lines if x and detect_untranslated_cjk(x))
        ok = (
            len(lines) == expected
            and empty_n == 0
            and cjk_n == 0
            and len(warnings) == 0
        )
        cur_meta = {
            "attempts": attempt,
            "elapsed_s": round(total_elapsed, 2),
            "warnings": len(warnings),
            "cjk_leaks": cjk_n,
            "empty_count": empty_n,
            "error": "" if ok else "validation_retry",
        }
        # Prefer fewer empties/cjk/warnings if we have to keep a fallback
        score_cur = (empty_n, cjk_n, len(warnings))
        score_best = (
            best_meta["empty_count"],
            best_meta["cjk_leaks"],
            best_meta["warnings"],
        )
        if not best_translations or score_cur < score_best:
            best_translations = lines
            best_meta = cur_meta
        if ok:
            return lines, cur_meta
        time.sleep(min(4.0, 0.8 * attempt))

    return best_translations, best_meta


def _translate_scene(
    scene: dict[str, Any],
    *,
    pi_bin: str,
    model: str,
    thinking: str,
    max_retries: int,
    timeout_s: int,
    env: dict[str, str],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    t0 = time.perf_counter()
    bucket = str(scene.get("bucket") or "")
    scene_id = str(scene.get("scene_id") or "")
    genre = str(scene.get("genre") or "")
    rolling_tail = int(scene.get("rolling_tail", 3))
    max_chars = int(scene.get("max_chunk_chars", 1200))
    max_paras = int(scene.get("max_chunk_paragraphs", 6))
    paragraphs = [str(p) for p in scene.get("paragraphs") or ()]

    chunks_src = chunk_paragraphs(
        paragraphs,
        max_chars=max_chars,
        max_paragraphs=max_paras,
    )
    out_chunks: list[dict[str, Any]] = []
    prev_tail: list[str] = []
    total_attempts = 0
    total_warnings = 0
    total_cjk = 0
    total_empty = 0

    for c_idx, (_start_idx, src_chunk) in enumerate(chunks_src):
        src_list = [str(p) for p in src_chunk]
        if not src_list or any(not isinstance(p, str) or not p.strip() for p in src_list):
            raise ValueError(f"Invalid chunk paragraphs for {scene_id}#c{c_idx}")
        tail_for_chunk = list(prev_tail) if rolling_tail > 0 else []
        tl_lines, meta = _translate_chunk_with_retries(
            pi_bin=pi_bin,
            model=model,
            thinking=thinking,
            source_paragraphs=src_list,
            prev_tail=tail_for_chunk,
            genre=genre,
            max_retries=max_retries,
            timeout_s=timeout_s,
            env=env,
        )
        total_attempts += meta["attempts"]
        total_warnings += meta["warnings"]
        total_cjk += meta["cjk_leaks"]
        total_empty += meta["empty_count"]

        if len(tl_lines) != len(src_list) or any(not x.strip() for x in tl_lines):
            elapsed = round(time.perf_counter() - t0, 2)
            return None, {
                "bucket": bucket,
                "scene_id": scene_id,
                "model": model,
                "thinking": thinking,
                "ok": False,
                "chunks": len(chunks_src),
                "completed_chunks": c_idx,
                "paras": len(paragraphs),
                "attempts": total_attempts,
                "warnings": total_warnings,
                "cjk_leaks": total_cjk,
                "empty_count": total_empty,
                "elapsed_s": elapsed,
                "error": meta.get("error") or "alignment_failed",
            }

        out_chunks.append(
            {
                "chunk_index": c_idx,
                "source_paragraphs": src_list,
                "prev_tail": tail_for_chunk,
                "translations": tl_lines,
            }
        )
        prev_tail = tl_lines[-rolling_tail:] if rolling_tail > 0 else []

    total_out_paras = sum(len(ch["source_paragraphs"]) for ch in out_chunks)
    if total_out_paras != len(paragraphs):
        raise ValueError(
            f"Paragraph conservation mismatch for {scene_id}: {total_out_paras} != {len(paragraphs)}"
        )
    elapsed = round(time.perf_counter() - t0, 2)
    record = {
        "bucket": bucket,
        "scene_id": scene_id,
        "genre": genre,
        "rolling_tail": rolling_tail,
        "teacher_model": model,
        "teacher_thinking": thinking,
        "chunks": out_chunks,
    }
    stats = {
        "bucket": bucket,
        "scene_id": scene_id,
        "model": model,
        "thinking": thinking,
        "ok": True,
        "chunks": len(out_chunks),
        "completed_chunks": len(out_chunks),
        "paras": len(paragraphs),
        "attempts": total_attempts,
        "warnings": total_warnings,
        "cjk_leaks": total_cjk,
        "empty_count": total_empty,
        "elapsed_s": elapsed,
        "error": "",
    }
    return record, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Translate v9 raw scenes via headless `pi --print` (Pi Ultra)."
    )
    parser.add_argument("--input-jsonl", default="data/v9_gemma4/raw_scenes.jsonl")
    parser.add_argument("--output-jsonl", default="data/v9_gemma4/pi_translations.jsonl")
    parser.add_argument(
        "--skip-jsonl",
        action="append",
        default=[],
        help="Additional JSONL files whose scene_ids should be skipped.",
    )
    parser.add_argument(
        "--buckets",
        default=None,
        help="Optional comma-separated bucket filter (applied before skip_ids).",
    )
    parser.add_argument(
        "--bucket-model",
        action="append",
        default=[],
        help="Repeatable BUCKET=MODEL or BUCKET=MODEL:THINKING override.",
    )
    parser.add_argument("--start-index", type=int, default=20)
    parser.add_argument("--end-index", type=int, default=220, help="Exclusive upper bound.")
    parser.add_argument("--model", default="google-ai-ultra/gemini-helium")
    parser.add_argument("--thinking", default="medium")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--timeout-s", type=int, default=180)
    args = parser.parse_args(argv)

    bucket_model_overrides = parse_bucket_model_overrides(args.bucket_model)

    pi_bin = shutil.which("pi")
    if not pi_bin:
        raise RuntimeError("`pi` executable not found on PATH")

    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    raw_scenes = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    selected = filter_scenes_by_buckets(
        raw_scenes[args.start_index : args.end_index],
        args.buckets,
    )

    skip_paths = [output_path] + [Path(p) for p in args.skip_jsonl]
    skip_ids = _load_skip_scene_ids(skip_paths)

    todo = [s for s in selected if str(s.get("scene_id") or "") not in skip_ids]
    ov_str = (
        " bucket_models={"
        + ", ".join(
            f"{b}:{m}:{t or args.thinking}"
            for b, (m, t) in sorted(bucket_model_overrides.items())
        )
        + "}"
        if bucket_model_overrides
        else ""
    )
    buckets_str = f" buckets={args.buckets}" if args.buckets else ""
    print(
        f"[init] model={args.model} thinking={args.thinking}{ov_str}{buckets_str} "
        f"workers={args.workers} range=[{args.start_index}:{args.end_index}] "
        f"selected={len(selected)} skipped={len(selected) - len(todo)} "
        f"todo={len(todo)} output={output_path}",
        flush=True,
    )
    if not todo:
        print("[done] Nothing to do.", flush=True)
        return 0

    env = _clean_subprocess_env()
    write_lock = threading.Lock()
    t_start = time.perf_counter()
    ok_count = 0
    fail_count = 0
    chunk_count = 0
    para_count = 0
    warn_count = 0
    cjk_count = 0
    retry_extra = 0
    by_bucket = Counter()

    def _run_one(item: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any] | None, dict[str, Any]]:
        idx, scene = item
        scene_bucket = str(scene.get("bucket") or "")
        scene_model, scene_thinking = resolve_scene_model(
            scene_bucket,
            args.model,
            args.thinking,
            bucket_model_overrides,
        )
        rec, st = _translate_scene(
            scene,
            pi_bin=pi_bin,
            model=scene_model,
            thinking=scene_thinking,
            max_retries=args.max_retries,
            timeout_s=args.timeout_s,
            env=env,
        )
        return idx, rec, st

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(_run_one, (i, scene)) for i, scene in enumerate(todo, start=1)]
        for fut in concurrent.futures.as_completed(futures):
            idx, rec, st = fut.result()
            if rec is not None and st["ok"]:
                with write_lock:
                    with output_path.open("a", encoding="utf-8") as fout:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                ok_count += 1
                chunk_count += st["chunks"]
                para_count += st["paras"]
                warn_count += st["warnings"]
                cjk_count += st["cjk_leaks"]
                retry_extra += max(0, st["attempts"] - st["chunks"])
                by_bucket[st["bucket"]] += 1
                print(
                    f"[ok {ok_count + fail_count}/{len(todo)}] bucket={st['bucket']} "
                    f"scene_id={st['scene_id']} model={st['model']}:{st['thinking']} "
                    f"chunks={st['chunks']}/{st['chunks']} paras={st['paras']} "
                    f"attempts={st['attempts']} cjk={st['cjk_leaks']} "
                    f"warn={st['warnings']} elapsed={st['elapsed_s']:.1f}s "
                    f"wall={time.perf_counter() - t_start:.1f}s",
                    flush=True,
                )
            else:
                fail_count += 1
                print(
                    f"[fail {ok_count + fail_count}/{len(todo)}] bucket={st['bucket']} "
                    f"scene_id={st['scene_id']} model={st['model']}:{st['thinking']} "
                    f"chunks={st['completed_chunks']}/{st['chunks']} "
                    f"attempts={st['attempts']} err={st['error']} elapsed={st['elapsed_s']:.1f}s",
                    flush=True,
                )

    total_wall = round(time.perf_counter() - t_start, 2)
    print(
        f"[summary] model={args.model} thinking={args.thinking} ok={ok_count} fail={fail_count} "
        f"chunks={chunk_count} paras={para_count} extra_retries={retry_extra} "
        f"warnings={warn_count} cjk_leaks={cjk_count} wall_s={total_wall} "
        f"by_bucket={dict(sorted(by_bucket.items()))}",
        flush=True,
    )
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
