"""Context-conditioned SFT dataset construction, filtering, verification, and leakage checks."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from webnovel_tl.bench import (
    detect_dangling_conjunction,
    detect_hanja_paren_leaks,
    detect_literal_sfx,
    detect_repetition_loop,
    detect_untranslated_cjk,
)
from webnovel_tl.ir import (
    ComparisonDocument,
    GlossaryEntry,
    SourceLang,
    assert_valid_document,
)
from webnovel_tl.translate import (
    build_translation_messages,
    chunk_paragraphs,
    filter_active_glossary,
    parse_numbered_translation,
)

_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[a-zA-Z][^>]*>")
_TL_NOTE_RE = re.compile(
    r"(?:TL/?N|T/?N|TL\s*Note|Translator(?:'s)?\s*Note)\s*[:\-]",
    re.IGNORECASE,
)
_PAREN_GLOSS_RE = re.compile(
    r"(?:\b[A-Za-z][A-Za-z'-]*\s*\([A-Za-z][A-Za-z\s'-]{1,24}\)"
    r"|\((?:lit\.?|note|tl/?n|korean|hanja|meaning|i\.e\.|e\.g\.)\b[^)]*\))",
    re.IGNORECASE,
)
_STAGE_CUE_EN_RE = re.compile(
    r"(?:[\(\[](?:Applause|Laughter|Music|Cheering|Clapping|Sighs|Chuckles)[\)\]]"
    r"|^[A-Z][A-Za-z.' -]{1,24}:\s"
    r"|\b(?:Sub2smi|Synced?\s+by|Translated\s+by)\b)",
    re.IGNORECASE | re.MULTILINE,
)
_STAGE_CUE_KO_RE = re.compile(
    r"[\(\[](?:박수|웃음|음악|환호|박수\s*소리|노래|한숨)[\)\]]"
)
_WS_RE = re.compile(r"\s+")
_THINK_TAG_RE = re.compile(r"</?think>|<\|?channel\|?>|<\|think\|>", re.IGNORECASE)
MAX_REASONING_CHARS = 2500


@dataclass(frozen=True)
class ParallelPair:
    """Single source-target translation pair prior to chunking."""

    ko: str
    en: str
    source: str = ""
    genre: str = ""


@dataclass(frozen=True)
class FilterConfig:
    """Quality and length-ratio thresholds for filtering raw parallel pairs."""

    min_ko_chars: int = 8
    max_ko_chars: int = 450
    min_en_chars: int = 8
    max_en_chars: int = 600
    min_hangul_chars: int = 3
    min_len_ratio: float = 0.7
    max_len_ratio: float = 6.0
    reject_paren_gloss: bool = True
    reject_stage_cues: bool = True


VALID_SFT_TASK_KINDS: frozenset[str] = frozenset({"translation", "auxiliary"})


@dataclass(frozen=True)
class SFTExample:
    """Verified supervised fine-tuning chat example (numbered translation or auxiliary task)."""

    example_id: str
    source: str
    system_prompt: str
    user_prompt: str
    assistant_response: str
    paragraph_count: int
    active_glossary_count: int
    reasoning: str = ""
    task_kind: str = "translation"


def format_thinking_assistant_target(
    reasoning: str,
    assistant_response: str,
    *,
    style: str = "xml_think",
) -> str:
    """Wrap optional reasoning in model-native thinking delimiters before numbered output."""
    cleaned = reasoning.strip()
    if not cleaned:
        return assistant_response
    if style == "xml_think":
        return f"<think>\n{cleaned}\n</think>\n\n{assistant_response}"
    if style == "gemma_channel":
        return f"<|channel>thought\n{cleaned}\n<channel|>{assistant_response}"
    raise ValueError(f"Unsupported thinking style {style!r}; expected 'xml_think' or 'gemma_channel'")


class SFTVerificationError(ValueError):
    """Raised when an SFTExample violates structural or output quality invariants."""

    def __init__(self, violations: list[str] | tuple[str, ...]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(f"SFT verification failed ({len(self.violations)} violation(s)): {summary}")


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def is_clean_pair(
    pair: ParallelPair, config: FilterConfig = FilterConfig()
) -> tuple[bool, str]:
    """Return (True, '') if pair meets quality filters, else (False, reason_key)."""
    ko = pair.ko.strip()
    en = pair.en.strip()

    if len(ko) < config.min_ko_chars or len(ko) > config.max_ko_chars:
        return False, "ko_length"
    if len(en) < config.min_en_chars or len(en) > config.max_en_chars:
        return False, "en_length"
    if len(_HANGUL_RE.findall(ko)) < config.min_hangul_chars:
        return False, "insufficient_hangul"
    if detect_untranslated_cjk(en):
        return False, "cjk_in_en"
    if detect_literal_sfx(en):
        return False, "literal_sfx"
    if detect_dangling_conjunction(en):
        return False, "dangling_conjunction"
    if detect_repetition_loop(en):
        return False, "repetition_loop"
    if _URL_RE.search(ko) or _URL_RE.search(en):
        return False, "contains_url"
    if _HTML_TAG_RE.search(ko) or _HTML_TAG_RE.search(en):
        return False, "contains_html"
    if _TL_NOTE_RE.search(en):
        return False, "contains_tl_note"
    if config.reject_stage_cues and (
        _STAGE_CUE_EN_RE.search(en) or _STAGE_CUE_KO_RE.search(ko)
    ):
        return False, "stage_cue"
    if config.reject_paren_gloss and (
        detect_hanja_paren_leaks(ko, en) or _PAREN_GLOSS_RE.search(en)
    ):
        return False, "paren_gloss"

    ratio = len(en) / len(ko)
    if ratio < config.min_len_ratio or ratio > config.max_len_ratio:
        return False, "length_ratio"

    return True, ""


def verify_sft_example(ex: SFTExample) -> list[str]:
    """Check structural and target quality invariants on an SFTExample."""
    violations: list[str] = []
    if not ex.example_id.strip():
        violations.append("example_id must be non-empty")
    if not ex.source.strip():
        violations.append("source must be non-empty")
    if not ex.system_prompt.strip():
        violations.append("system_prompt must be non-empty")
    if not ex.user_prompt.strip():
        violations.append("user_prompt must be non-empty")
    if not ex.assistant_response.strip():
        violations.append("assistant_response must be non-empty")
    if ex.task_kind not in VALID_SFT_TASK_KINDS:
        violations.append(f"task_kind must be one of {sorted(VALID_SFT_TASK_KINDS)}, got {ex.task_kind!r}")
    if ex.active_glossary_count < 0:
        violations.append(
            f"active_glossary_count must be >= 0, got {ex.active_glossary_count}"
        )

    if ex.task_kind == "auxiliary":
        if ex.paragraph_count < 0:
            violations.append(f"auxiliary paragraph_count must be >= 0, got {ex.paragraph_count}")
    else:
        if ex.paragraph_count < 1:
            violations.append(f"paragraph_count must be >= 1, got {ex.paragraph_count}")
        texts_to_check = [ex.assistant_response]
        if ex.paragraph_count >= 1 and ex.assistant_response.strip():
            parsed, warnings = parse_numbered_translation(
                ex.assistant_response, ex.paragraph_count
            )
            if warnings:
                violations.append(f"assistant_response numbering drift: {warnings[0]}")
            if any(not item.strip() for item in parsed):
                violations.append("assistant_response contains empty numbered segment(s)")
            texts_to_check = list(parsed)

        if any(detect_untranslated_cjk(t) for t in texts_to_check):
            violations.append("assistant_response contains untranslated CJK/Hangul characters")
        if any(detect_literal_sfx(t) for t in texts_to_check):
            violations.append("assistant_response contains literal standalone SFX")
        if any(detect_dangling_conjunction(t) for t in texts_to_check):
            violations.append("assistant_response contains dangling conjunction")

    if ex.reasoning:
        cleaned_reasoning = ex.reasoning.strip()
        if _THINK_TAG_RE.search(ex.reasoning):
            violations.append("reasoning must not contain <think> or </think> tags")
        if len(cleaned_reasoning) > MAX_REASONING_CHARS:
            violations.append(
                f"reasoning exceeds max length ({len(cleaned_reasoning)} > {MAX_REASONING_CHARS} chars)"
            )

    return violations


def assert_valid_sft_example(ex: SFTExample) -> None:
    """Assert that an SFTExample satisfies all invariants."""
    violations = verify_sft_example(ex)
    if violations:
        raise SFTVerificationError(violations)


def dump_sft_jsonl(examples: Sequence[SFTExample]) -> str:
    """Verify and serialize SFTExamples to canonical UTF-8 JSONL."""
    lines: list[str] = []
    for ex in examples:
        assert_valid_sft_example(ex)
        record: dict[str, Any] = {
            "example_id": ex.example_id,
            "source": ex.source,
            "system_prompt": ex.system_prompt,
            "user_prompt": ex.user_prompt,
            "assistant_response": ex.assistant_response,
            "paragraph_count": ex.paragraph_count,
            "active_glossary_count": ex.active_glossary_count,
        }
        if ex.reasoning:
            record["reasoning"] = ex.reasoning
        if ex.task_kind != "translation":
            record["task_kind"] = ex.task_kind
        lines.append(json.dumps(record, ensure_ascii=False, sort_keys=True))
    return ("\n".join(lines) + "\n") if lines else ""


def _require_str(record: dict[str, Any], field: str, line_no: int) -> str:
    val = record.get(field)
    if not isinstance(val, str):
        raise ValueError(f"Line {line_no}: field {field!r} must be a string")
    return val


def _require_int(record: dict[str, Any], field: str, line_no: int) -> int:
    val = record.get(field)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Line {line_no}: field {field!r} must be an integer")
    return val


def load_sft_jsonl(text: str) -> tuple[SFTExample, ...]:
    """Parse and verify SFTExamples from JSONL text."""
    examples: list[SFTExample] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_no}: malformed JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Line {line_no}: SFT JSONL record must be an object")

        raw_reasoning = obj.get("reasoning", "")
        if not isinstance(raw_reasoning, str):
            raise ValueError(f"Line {line_no}: field 'reasoning' must be a string")
        raw_task_kind = obj.get("task_kind", "translation")
        if not isinstance(raw_task_kind, str):
            raise ValueError(f"Line {line_no}: field 'task_kind' must be a string")

        ex = SFTExample(
            example_id=_require_str(obj, "example_id", line_no),
            source=_require_str(obj, "source", line_no),
            system_prompt=_require_str(obj, "system_prompt", line_no),
            user_prompt=_require_str(obj, "user_prompt", line_no),
            assistant_response=_require_str(obj, "assistant_response", line_no),
            paragraph_count=_require_int(obj, "paragraph_count", line_no),
            active_glossary_count=_require_int(obj, "active_glossary_count", line_no),
            reasoning=raw_reasoning,
            task_kind=raw_task_kind,
        )
        assert_valid_sft_example(ex)
        examples.append(ex)

    if not examples:
        raise ValueError("SFT JSONL input is empty")
    return tuple(examples)


def build_sft_examples_from_document(
    doc: ComparisonDocument,
    *,
    source: str = "document",
    max_chunk_chars: int = 1200,
    max_chunk_paragraphs: int = 6,
    rolling_tail_paragraphs: int = 3,
) -> list[SFTExample]:
    """Convert aligned human segments of a ComparisonDocument into SFTExamples."""
    assert_valid_document(doc)
    if rolling_tail_paragraphs < 0:
        raise ValueError(f"rolling_tail_paragraphs must be >= 0, got {rolling_tail_paragraphs}")

    paired = [
        (seg.raw.strip(), seg.human.strip())
        for seg in doc.segments
        if seg.human and seg.human.strip()
    ]
    if not paired:
        raise ValueError(f"Document {doc.case_id!r} has no segments with human translations")

    raw_list = [r for r, _ in paired]
    human_list = [h for _, h in paired]
    chunks = chunk_paragraphs(
        raw_list,
        max_chars=max_chunk_chars,
        max_paragraphs=max_chunk_paragraphs,
    )

    examples: list[SFTExample] = []
    rolling_tail: list[str] = []

    for chunk_idx, (start_idx, chunk_raw) in enumerate(chunks):
        chunk_human = human_list[start_idx : start_idx + len(chunk_raw)]
        active_glossary = filter_active_glossary(doc.glossary, chunk_raw)
        system_prompt, user_prompt = build_translation_messages(
            chunk_raw,
            active_glossary=active_glossary,
            prev_summary=doc.prev_summary,
            rolling_tail=rolling_tail,
            source_lang=doc.source_lang,
            genre=doc.genre,
        )
        assistant_response = "\n".join(
            f"[{i}] {text}" for i, text in enumerate(chunk_human, start=1)
        )
        ex = SFTExample(
            example_id=f"{doc.case_id}_chunk_{chunk_idx:03d}",
            source=source,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            assistant_response=assistant_response,
            paragraph_count=len(chunk_raw),
            active_glossary_count=len(active_glossary),
        )
        assert_valid_sft_example(ex)
        examples.append(ex)

        if rolling_tail_paragraphs > 0:
            rolling_tail = (rolling_tail + chunk_human)[-rolling_tail_paragraphs:]
        else:
            rolling_tail = []

    return examples


def build_sft_examples_from_pairs(
    pairs: Sequence[ParallelPair],
    *,
    chunk_size: int = 4,
    seed: int = 42,
    glossary_bank: Sequence[GlossaryEntry] = (),
    filter_config: FilterConfig = FilterConfig(),
    source_lang: SourceLang = SourceLang.KO,
    genre: str = "",
) -> tuple[list[SFTExample], dict[str, int]]:
    """Filter, deduplicate, shuffle, and chunk ParallelPairs into verified SFTExamples."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    rejection_counts: Counter[str] = Counter()
    seen_ko: set[str] = set()
    clean_pairs: list[ParallelPair] = []

    for pair in pairs:
        ok, reason = is_clean_pair(pair, config=filter_config)
        if not ok:
            rejection_counts[reason] += 1
            continue
        norm_ko = _normalize_text(pair.ko)
        if norm_ko in seen_ko:
            rejection_counts["duplicate_ko"] += 1
            continue
        seen_ko.add(norm_ko)
        clean_pairs.append(
            ParallelPair(
                ko=pair.ko.strip(),
                en=pair.en.strip(),
                source=pair.source,
                genre=pair.genre,
            )
        )

    rng = random.Random(seed)
    rng.shuffle(clean_pairs)

    examples: list[SFTExample] = []
    for chunk_idx, start in enumerate(range(0, len(clean_pairs), chunk_size)):
        group = clean_pairs[start : start + chunk_size]
        raw_lines = [p.ko for p in group]
        en_lines = [p.en for p in group]
        active_glossary = filter_active_glossary(glossary_bank, raw_lines)
        resolved_genre = genre or next((p.genre for p in group if p.genre), "")
        resolved_source = next((p.source for p in group if p.source), "parallel_pairs")

        system_prompt, user_prompt = build_translation_messages(
            raw_lines,
            active_glossary=active_glossary,
            source_lang=source_lang,
            genre=resolved_genre,
        )
        assistant_response = "\n".join(
            f"[{i}] {text}" for i, text in enumerate(en_lines, start=1)
        )
        ex = SFTExample(
            example_id=f"{resolved_source}_chunk_{chunk_idx:05d}",
            source=resolved_source,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            assistant_response=assistant_response,
            paragraph_count=len(group),
            active_glossary_count=len(active_glossary),
        )
        assert_valid_sft_example(ex)
        examples.append(ex)

    return examples, dict(sorted(rejection_counts.items()))


def build_sft_examples_from_aligned_scenes(
    scenes: Sequence[tuple[str, Sequence[str], Sequence[str]]],
    *,
    source: str = "aligned_scenes",
    genre: str = "fiction",
    glossary_bank: Sequence[GlossaryEntry] = (),
    max_chunk_chars: int = 1200,
    max_chunk_paragraphs: int = 6,
    rolling_tail_paragraphs: int = 3,
    filter_config: FilterConfig = FilterConfig(),
    source_lang: SourceLang = SourceLang.KO,
    split_on_rejected: bool = False,
) -> tuple[list[SFTExample], dict[str, int]]:
    """Chunk aligned multi-paragraph scenes with rolling-tail continuity into verified SFTExamples."""
    if rolling_tail_paragraphs < 0:
        raise ValueError(f"rolling_tail_paragraphs must be >= 0, got {rolling_tail_paragraphs}")

    rejection_counts: Counter[str] = Counter()
    examples: list[SFTExample] = []

    for scene_idx, (scene_id, raw_ko_paras, raw_en_paras) in enumerate(scenes):
        ko_paras = [p.strip() for p in raw_ko_paras if p.strip()]
        en_paras = [p.strip() for p in raw_en_paras if p.strip()]
        if len(ko_paras) != len(en_paras) or len(ko_paras) < 2:
            rejection_counts["scene_mismatch_or_short"] += 1
            continue

        safe_scene_id = _WS_RE.sub("_", scene_id.strip()) or f"scene_{scene_idx:04d}"

        if not split_on_rejected:
            clean_failed_reason = ""
            for ko, en in zip(ko_paras, en_paras):
                ok, reason = is_clean_pair(
                    ParallelPair(ko=ko, en=en, source=source, genre=genre),
                    config=filter_config,
                )
                if not ok:
                    clean_failed_reason = reason
                    break
            if clean_failed_reason:
                rejection_counts[clean_failed_reason] += 1
                continue
            clean_runs: list[tuple[list[str], list[str]]] = [(ko_paras, en_paras)]
        else:
            clean_runs = []
            current_ko: list[str] = []
            current_en: list[str] = []

            def _flush_run() -> None:
                if len(current_ko) >= 2:
                    clean_runs.append((list(current_ko), list(current_en)))
                elif len(current_ko) == 1:
                    rejection_counts["short_subrun"] += 1
                current_ko.clear()
                current_en.clear()

            for ko, en in zip(ko_paras, en_paras):
                ok, reason = is_clean_pair(
                    ParallelPair(ko=ko, en=en, source=source, genre=genre),
                    config=filter_config,
                )
                if ok:
                    current_ko.append(ko)
                    current_en.append(en)
                else:
                    rejection_counts[reason] += 1
                    _flush_run()
            _flush_run()

        for run_idx, (run_ko, run_en) in enumerate(clean_runs):
            chunks = chunk_paragraphs(
                run_ko,
                max_chars=max_chunk_chars,
                max_paragraphs=max_chunk_paragraphs,
            )
            rolling_tail: list[str] = []
            for chunk_idx, (start_idx, chunk_raw) in enumerate(chunks):
                chunk_en = run_en[start_idx : start_idx + len(chunk_raw)]
                active_glossary = filter_active_glossary(glossary_bank, chunk_raw)
                system_prompt, user_prompt = build_translation_messages(
                    chunk_raw,
                    active_glossary=active_glossary,
                    rolling_tail=rolling_tail,
                    source_lang=source_lang,
                    genre=genre,
                )
                assistant_response = "\n".join(
                    f"[{i}] {text}" for i, text in enumerate(chunk_en, start=1)
                )
                ex_id = (
                    f"{source}_{safe_scene_id}_r{run_idx:02d}_chunk_{chunk_idx:03d}"
                    if split_on_rejected
                    else f"{source}_{safe_scene_id}_chunk_{chunk_idx:03d}"
                )
                ex = SFTExample(
                    example_id=ex_id,
                    source=source,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    assistant_response=assistant_response,
                    paragraph_count=len(chunk_raw),
                    active_glossary_count=len(active_glossary),
                )
                assert_valid_sft_example(ex)
                examples.append(ex)

                if rolling_tail_paragraphs > 0:
                    rolling_tail = (rolling_tail + chunk_en)[-rolling_tail_paragraphs:]
                else:
                    rolling_tail = []

    return examples, dict(sorted(rejection_counts.items()))


def check_no_eval_leakage(
    train_examples: Sequence[SFTExample], eval_raw_texts: Sequence[str]
) -> list[str]:
    """Return any normalized eval raw texts (>=8 chars) appearing in training prompts."""
    normalized_prompts = [_normalize_text(ex.user_prompt) for ex in train_examples]
    leaks: list[str] = []
    seen_eval: set[str] = set()

    for raw in eval_raw_texts:
        norm_raw = _normalize_text(raw)
        if len(norm_raw) < 8 or norm_raw in seen_eval:
            continue
        seen_eval.add(norm_raw)
        if any(norm_raw in prompt for prompt in normalized_prompts):
            leaks.append(norm_raw)

    return leaks


def assert_no_eval_leakage(
    train_examples: Sequence[SFTExample], eval_raw_texts: Sequence[str]
) -> None:
    """Raise ValueError if any held-out evaluation text appears inside training prompts."""
    leaks = check_no_eval_leakage(train_examples, eval_raw_texts)
    if leaks:
        preview = "; ".join(leaks[:3])
        raise ValueError(
            f"Evaluation leakage detected ({len(leaks)} overlap(s)): {preview}"
        )
