"""Context-aware chunked webnovel translator and OpenAI-compatible backend."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Protocol, Sequence

from webnovel_tl.bench import (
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
from webnovel_tl.readability import (
    detect_elder_honorific_downgrade,
    detect_length_ratio_outlier,
    detect_pronoun_gender_mismatch,
    detect_unbalanced_quotes,
    detect_unexpected_first_person_shift,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_PREOPENED_THINK_RE = re.compile(r"^[\s\S]*?</think>", re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n([\s\S]*?)\n```\s*$")
_NUMBERED_LINE_RE = re.compile(r"^\s*\[(\d+)\]\s*(.*)$")
_TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


class TranslationBackendError(RuntimeError):
    """Raised when a chat completion backend request fails or returns invalid data."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class ChatBackend(Protocol):
    """Minimal single-method interface for chat-completion translation backends."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Execute one chat completion and return assistant text."""
        ...


@dataclass(frozen=True)
class TranslateConfig:
    """Chunking and context-window settings for paragraph/document translation."""

    max_chunk_chars: int = 1200
    max_chunk_paragraphs: int = 12
    rolling_tail_paragraphs: int = 3
    source_lang: SourceLang = SourceLang.KO
    genre: str = ""
    concise_thinking_hint: bool = False
    enable_refine: bool = False
    refine_concise_thinking_hint: bool = False


@dataclass(frozen=True)
class TranslationResult:
    """Result of translating an ordered sequence of paragraphs."""

    translations: tuple[str, ...]
    chunk_count: int
    warnings: tuple[str, ...]


def chunk_paragraphs(
    paragraphs: Sequence[str],
    *,
    max_chars: int = 1200,
    max_paragraphs: int = 12,
) -> list[tuple[int, tuple[str, ...]]]:
    """Group contiguous paragraphs into bounded chunks, preserving oversized single items."""
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")
    if max_paragraphs < 1:
        raise ValueError(f"max_paragraphs must be >= 1, got {max_paragraphs}")
    if not paragraphs:
        return []

    chunks: list[tuple[int, tuple[str, ...]]] = []
    start_idx = 0
    current: list[str] = []
    current_chars = 0

    for idx, para in enumerate(paragraphs):
        para_len = len(para)
        if not current:
            start_idx = idx
            current.append(para)
            current_chars = para_len
            continue

        projected_chars = current_chars + 1 + para_len
        if len(current) < max_paragraphs and projected_chars <= max_chars:
            current.append(para)
            current_chars = projected_chars
        else:
            chunks.append((start_idx, tuple(current)))
            start_idx = idx
            current = [para]
            current_chars = para_len

    if current:
        chunks.append((start_idx, tuple(current)))

    return chunks


def filter_active_glossary(
    glossary: Sequence[GlossaryEntry], paragraphs: Sequence[str]
) -> tuple[GlossaryEntry, ...]:
    """Return glossary entries whose source term appears in the given paragraphs."""
    if not glossary or not paragraphs:
        return ()
    joined = "\n".join(paragraphs)
    return tuple(entry for entry in glossary if entry.source in joined)


def build_translation_messages(
    paragraphs: Sequence[str],
    *,
    active_glossary: Sequence[GlossaryEntry] = (),
    prev_summary: str = "",
    rolling_tail: Sequence[str] = (),
    source_lang: SourceLang = SourceLang.KO,
    genre: str = "",
    concise_thinking_hint: bool = False,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) with glossary, rolling context, and numbered source lines."""
    lang_label = "Korean" if source_lang == SourceLang.KO else "Chinese"
    concise_rule = (
        "\n- Keep internal reasoning concise (under ~150 words): briefly resolve only ambiguous "
        "pronouns/speakers, tricky idioms, or honorific register, then immediately emit the numbered lines."
        if concise_thinking_hint
        else ""
    )
    system_prompt = (
        f"You are an expert literary {lang_label}-to-English webnovel translator.\n"
        "Translate each numbered source paragraph into natural, vivid English webnovel prose.\n"
        "Rules:\n"
        "- Maintain consistent narrative past tense unless the context clearly uses present tense "
        "(do NOT copy mechanical Korean historical-present endings into English).\n"
        "- Preserve character age, honorifics, and social register accurately "
        "(e.g., '할아버지' -> Grandfather/Old Man, not 'Mr.'; polite vs. blunt dialogue).\n"
        "- Translate idioms, martial/xianxia/fantasy jargon, and system terms naturally by meaning "
        "(e.g., 선협 = xianxia/immortal cultivation, 표국 = escort agency, 괴인 = eccentric, 도객 = saber master).\n"
        "- Resolve dropped subjects/pronouns using the Story Context Summary and Recent Translated Context.\n"
        "- When a Korean term includes inline Hanja in parentheses such as 회귀(回歸), render only the single "
        "clean English term (never emit duplicate glosses like 'return (regression)' or leave Hanja characters).\n"
        "- Avoid robotic one-word SFX lines ('Startled!', 'Shiver!') and dangling clause endings (', but.').\n"
        "- Follow every Active Glossary mapping verbatim whenever that term appears.\n"
        f"- Output ONLY numbered lines [1] through [{len(paragraphs)}] matching the input paragraphs "
        "1-to-1, with no extra commentary."
        f"{concise_rule}"
    )

    sections: list[str] = []
    if genre.strip():
        sections.append(f"Genre: {genre.strip()}")
    if prev_summary.strip():
        sections.append(f"Story Context Summary:\n{prev_summary.strip()}")
    if active_glossary:
        glossary_lines = []
        for entry in active_glossary:
            line = f"- {entry.source} -> {entry.target}"
            if entry.notes.strip():
                line += f" ({entry.notes.strip()})"
            glossary_lines.append(line)
        sections.append("Active Glossary (use exact targets):\n" + "\n".join(glossary_lines))
    if rolling_tail:
        tail_lines = [line for line in rolling_tail if line.strip()]
        if tail_lines:
            sections.append(
                "Recent Translated Context (for continuity only; do NOT re-translate):\n"
                + "\n".join(tail_lines)
            )

    numbered_source = "\n".join(f"[{idx}] {para}" for idx, para in enumerate(paragraphs, start=1))
    sections.append(f"Source Paragraphs:\n{numbered_source}")
    return system_prompt, "\n\n".join(sections)


def collect_draft_issues(
    paragraphs: Sequence[str],
    draft_translations: Sequence[str],
    active_glossary: Sequence[GlossaryEntry] = (),
    *,
    prev_tail: Sequence[str] = (),
) -> tuple[str, ...]:
    """Run deterministic Layer 1 checks on a draft chunk and return actionable repair hints."""
    if len(paragraphs) != len(draft_translations):
        raise ValueError(
            f"paragraphs ({len(paragraphs)}) and draft_translations ({len(draft_translations)}) length mismatch"
        )
    issues: list[str] = []
    for idx, (raw, draft) in enumerate(zip(paragraphs, draft_translations), start=1):
        clean_draft = draft.strip()
        if not clean_draft:
            issues.append(f"[{idx}] Empty translation; translate the full source paragraph.")
            continue

        lower_draft = clean_draft.lower()
        for entry in active_glossary:
            if entry.source in raw and entry.target.lower() not in lower_draft:
                issues.append(
                    f"[{idx}] Missing glossary target: render '{entry.source}' verbatim as '{entry.target}'."
                )

        if detect_untranslated_cjk(clean_draft):
            issues.append(f"[{idx}] Untranslated Korean or CJK characters remain; translate completely.")
        if detect_hanja_paren_leaks(raw, clean_draft):
            issues.append(
                f"[{idx}] Remove leaked Hanja or duplicate parenthetical English glosses."
            )
        if detect_literal_sfx(clean_draft):
            issues.append(
                f"[{idx}] Replace robotic standalone SFX cue with natural English prose."
            )
        if detect_repetition_loop(clean_draft):
            issues.append(f"[{idx}] Remove repeated syllable or phrase decoding loop.")
        if detect_elder_honorific_downgrade(raw, clean_draft):
            issues.append(
                f"[{idx}] Restore respectful elder address (e.g., Grandfather/Old Man, not Mr./Mrs.)."
            )
        if detect_unbalanced_quotes(clean_draft):
            issues.append(f"[{idx}] Balance quotation marks cleanly.")
        if detect_pronoun_gender_mismatch(raw, clean_draft, active_glossary):
            issues.append(
                f"[{idx}] Fix third-person pronoun gender to match the Active Glossary character."
            )
        outlier = detect_length_ratio_outlier(raw, clean_draft)
        if outlier == "too_short":
            issues.append(
                f"[{idx}] Translation looks truncated vs. source; restore any omitted clauses or details."
            )
        elif outlier == "too_long":
            issues.append(
                f"[{idx}] Translation looks overly padded vs. source; remove invented details or commentary."
            )

    if detect_unexpected_first_person_shift(paragraphs, draft_translations, prev_tail=prev_tail):
        issues.append(
            "Keep narration in 3rd-person; do not invent 'I'/'my' for dropped-subject Korean."
        )
    return tuple(issues)


def build_refinement_messages(
    paragraphs: Sequence[str],
    draft_translations: Sequence[str],
    *,
    active_glossary: Sequence[GlossaryEntry] = (),
    prev_summary: str = "",
    rolling_tail: Sequence[str] = (),
    source_lang: SourceLang = SourceLang.KO,
    genre: str = "",
    concise_thinking_hint: bool = False,
    draft_issues: Sequence[str] = (),
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for Pass 2 completeness + prose refinement over a draft."""
    if len(paragraphs) != len(draft_translations):
        raise ValueError(
            f"paragraphs ({len(paragraphs)}) and draft_translations ({len(draft_translations)}) length mismatch"
        )
    lang_label = "Korean" if source_lang == SourceLang.KO else "Chinese"
    concise_rule = (
        "\n- Keep internal reasoning concise (under ~150 words): verify omissions, pronouns, "
        "honorifics, and stiff phrasing, then immediately emit the refined numbered lines."
        if concise_thinking_hint
        else ""
    )
    system_prompt = (
        f"You are an expert literary {lang_label}-to-English webnovel editor.\n"
        "Revise the numbered Draft Translation against the Source Paragraphs to deliver polished, "
        "publication-grade English webnovel prose.\n"
        "Verification checklist:\n"
        "1. Zero Omissions: Compare each [k] draft against [k] source and restore every dropped "
        "clause, modifier, object, action, or nuance.\n"
        "2. Honorifics, Pronouns & POV: Verify exact character gender, respectful honorific register "
        "(e.g., '할아버지' -> Grandfather/Old Man, '사저' -> Senior Sister; polite vs. blunt speech), "
        "consistent past-tense narration, and 3rd-person vs. 1st-person POV.\n"
        "3. Natural Literary English & No Embellishment: Fix stiff literalisms and awkward idioms "
        "into vivid, natural English while removing any invented metaphors, similes, or speaker tags "
        "not grounded in the Korean source.\n"
        "4. Active Glossary & Format: Keep every Active Glossary mapping verbatim; output ONLY "
        f"numbered lines [1] through [{len(paragraphs)}] matching the source 1-to-1, with no commentary."
        f"{concise_rule}"
    )

    sections: list[str] = []
    if genre.strip():
        sections.append(f"Genre: {genre.strip()}")
    if prev_summary.strip():
        sections.append(f"Story Context Summary:\n{prev_summary.strip()}")
    if active_glossary:
        glossary_lines = []
        for entry in active_glossary:
            line = f"- {entry.source} -> {entry.target}"
            if entry.notes.strip():
                line += f" ({entry.notes.strip()})"
            glossary_lines.append(line)
        sections.append("Active Glossary (use exact targets):\n" + "\n".join(glossary_lines))
    if rolling_tail:
        tail_lines = [line for line in rolling_tail if line.strip()]
        if tail_lines:
            sections.append(
                "Recent Translated Context (for continuity only; do NOT re-translate):\n"
                + "\n".join(tail_lines)
            )

    numbered_source = "\n".join(f"[{idx}] {para}" for idx, para in enumerate(paragraphs, start=1))
    numbered_draft = "\n".join(
        f"[{idx}] {draft}" for idx, draft in enumerate(draft_translations, start=1)
    )
    sections.append(f"Source Paragraphs:\n{numbered_source}")
    sections.append(f"Draft Translation:\n{numbered_draft}")
    clean_issues = [item.strip() for item in draft_issues if item and item.strip()]
    if clean_issues:
        sections.append(
            "Automated Checks Flagged in Draft:\n" + "\n".join(f"- {item}" for item in clean_issues)
        )
    return system_prompt, "\n\n".join(sections)


def parse_numbered_translation(
    output: str, expected_count: int
) -> tuple[tuple[str, ...], list[str]]:
    """Parse numbered [1]..[N] translation output, recovering cleanly on format drift."""
    if expected_count < 0:
        raise ValueError(f"expected_count must be >= 0, got {expected_count}")
    if expected_count == 0:
        return (), []

    cleaned = _THINK_BLOCK_RE.sub("", output)
    cleaned = _PREOPENED_THINK_RE.sub("", cleaned)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed: dict[int, str] = {}
    current_num: int | None = None
    duplicate_key = False

    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _NUMBERED_LINE_RE.match(line)
        if match:
            num = int(match.group(1))
            body = match.group(2).strip()
            if num in parsed:
                duplicate_key = True
            parsed[num] = body
            current_num = num
        elif current_num is not None:
            existing = parsed[current_num]
            parsed[current_num] = f"{existing} {line}".strip() if existing else line
        # Ignore unnumbered preamble lines appearing before the first [k] item.

    expected_keys = set(range(1, expected_count + 1))
    if not duplicate_key and set(parsed.keys()) == expected_keys:
        return tuple(parsed[i] for i in range(1, expected_count + 1)), []

    # Fallback: align non-empty lines after stripping any [k] tags.
    lines: list[str] = []
    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        match = _NUMBERED_LINE_RE.match(stripped)
        if match:
            body = match.group(2).strip()
            if body:
                lines.append(body)
        else:
            lines.append(stripped)

    actual_count = len(lines)
    warning = (
        f"Numbered translation mismatch: expected {expected_count} item(s), "
        f"parsed {actual_count} line(s) via fallback"
    )
    if actual_count < expected_count:
        padded = lines + [""] * (expected_count - actual_count)
        return tuple(padded), [warning]
    if actual_count > expected_count:
        head = lines[: expected_count - 1]
        tail_merged = " ".join(lines[expected_count - 1 :]).strip()
        return tuple([*head, tail_merged]), [warning]
    return tuple(lines), [warning]


def translate_paragraphs(
    paragraphs: Sequence[str],
    backend: ChatBackend,
    *,
    glossary: Sequence[GlossaryEntry] = (),
    prev_summary: str = "",
    config: TranslateConfig = TranslateConfig(),
    initial_rolling_tail: Sequence[str] = (),
    refine_backend: ChatBackend | None = None,
) -> TranslationResult:
    """Translate paragraphs in bounded chunks while passing active glossary and rolling tail."""
    if not paragraphs:
        return TranslationResult(translations=(), chunk_count=0, warnings=())

    chunks = chunk_paragraphs(
        paragraphs,
        max_chars=config.max_chunk_chars,
        max_paragraphs=config.max_chunk_paragraphs,
    )
    all_translations: list[str] = []
    warnings: list[str] = []
    rolling_tail: list[str] = (
        [t.strip() for t in initial_rolling_tail if t and t.strip()][
            -config.rolling_tail_paragraphs :
        ]
        if config.rolling_tail_paragraphs > 0
        else []
    )

    batch_draft_fn = getattr(backend, "complete_batch", None)
    if config.rolling_tail_paragraphs == 0 and len(chunks) > 1 and callable(batch_draft_fn):
        chunk_glossaries = [filter_active_glossary(glossary, chunk) for _, chunk in chunks]
        draft_prompts = [
            build_translation_messages(
                chunk,
                active_glossary=active_glossary,
                prev_summary=prev_summary,
                rolling_tail=(),
                source_lang=config.source_lang,
                genre=config.genre,
                concise_thinking_hint=config.concise_thinking_hint,
            )
            for (_, chunk), active_glossary in zip(chunks, chunk_glossaries)
        ]
        raw_responses = list(batch_draft_fn(draft_prompts))
        if len(raw_responses) != len(chunks):
            raise RuntimeError(
                f"complete_batch returned {len(raw_responses)} response(s) for {len(chunks)} chunk(s)"
            )

        parsed_chunks: list[tuple[str, ...]] = []
        for chunk_idx, ((_, chunk), raw_response) in enumerate(zip(chunks, raw_responses)):
            chunk_translations, chunk_warnings = parse_numbered_translation(
                raw_response, len(chunk)
            )
            for warning in chunk_warnings:
                warnings.append(f"Chunk {chunk_idx}: {warning}")
            parsed_chunks.append(chunk_translations)

        if config.enable_refine:
            effective_refine_backend = refine_backend or backend
            refine_prompts = []
            for (_, chunk), active_glossary, chunk_translations in zip(
                chunks, chunk_glossaries, parsed_chunks
            ):
                issues = collect_draft_issues(
                    chunk,
                    chunk_translations,
                    active_glossary,
                    prev_tail=(),
                )
                refine_prompts.append(
                    build_refinement_messages(
                        chunk,
                        chunk_translations,
                        active_glossary=active_glossary,
                        prev_summary=prev_summary,
                        rolling_tail=(),
                        source_lang=config.source_lang,
                        genre=config.genre,
                        concise_thinking_hint=config.refine_concise_thinking_hint,
                        draft_issues=issues,
                    )
                )
            batch_refine_fn = getattr(effective_refine_backend, "complete_batch", None)
            if callable(batch_refine_fn):
                ref_raw_list = list(batch_refine_fn(refine_prompts))
                if len(ref_raw_list) != len(chunks):
                    raise RuntimeError(
                        f"refine complete_batch returned {len(ref_raw_list)} response(s) for {len(chunks)} chunk(s)"
                    )
            else:
                ref_raw_list = [
                    effective_refine_backend.complete(ref_sys, ref_user)
                    for ref_sys, ref_user in refine_prompts
                ]
            for chunk_idx, ((_, chunk), chunk_translations, ref_raw) in enumerate(
                zip(chunks, parsed_chunks, ref_raw_list)
            ):
                ref_translations, ref_warnings = parse_numbered_translation(ref_raw, len(chunk))
                dropped_line = any(
                    orig.strip() and not ref.strip()
                    for orig, ref in zip(chunk_translations, ref_translations)
                )
                if not ref_warnings and not dropped_line:
                    parsed_chunks[chunk_idx] = ref_translations
                else:
                    reason = "; ".join(ref_warnings) if ref_warnings else "empty refined line(s)"
                    warnings.append(f"Chunk {chunk_idx} (refine fallback): {reason}")

        for chunk_translations in parsed_chunks:
            all_translations.extend(chunk_translations)

        assert len(all_translations) == len(paragraphs)
        return TranslationResult(
            translations=tuple(all_translations),
            chunk_count=len(chunks),
            warnings=tuple(warnings),
        )

    for chunk_idx, (_, chunk) in enumerate(chunks):
        active_glossary = filter_active_glossary(glossary, chunk)
        system_prompt, user_prompt = build_translation_messages(
            chunk,
            active_glossary=active_glossary,
            prev_summary=prev_summary,
            rolling_tail=rolling_tail,
            source_lang=config.source_lang,
            genre=config.genre,
            concise_thinking_hint=config.concise_thinking_hint,
        )
        raw_response = backend.complete(system_prompt, user_prompt)
        chunk_translations, chunk_warnings = parse_numbered_translation(
            raw_response, len(chunk)
        )
        for warning in chunk_warnings:
            warnings.append(f"Chunk {chunk_idx}: {warning}")

        if config.enable_refine:
            issues = collect_draft_issues(
                chunk,
                chunk_translations,
                active_glossary,
                prev_tail=rolling_tail,
            )
            ref_sys, ref_user = build_refinement_messages(
                chunk,
                chunk_translations,
                active_glossary=active_glossary,
                prev_summary=prev_summary,
                rolling_tail=rolling_tail,
                source_lang=config.source_lang,
                genre=config.genre,
                concise_thinking_hint=config.refine_concise_thinking_hint,
                draft_issues=issues,
            )
            ref_raw = (refine_backend or backend).complete(ref_sys, ref_user)
            ref_translations, ref_warnings = parse_numbered_translation(ref_raw, len(chunk))
            dropped_line = any(
                orig.strip() and not ref.strip()
                for orig, ref in zip(chunk_translations, ref_translations)
            )
            if not ref_warnings and not dropped_line:
                chunk_translations = ref_translations
            else:
                reason = "; ".join(ref_warnings) if ref_warnings else "empty refined line(s)"
                warnings.append(f"Chunk {chunk_idx} (refine fallback): {reason}")

        all_translations.extend(chunk_translations)

        if config.rolling_tail_paragraphs > 0:
            non_empty = [t for t in chunk_translations if t.strip()]
            rolling_tail = (rolling_tail + non_empty)[-config.rolling_tail_paragraphs :]
        else:
            rolling_tail = []

    assert len(all_translations) == len(paragraphs)
    return TranslationResult(
        translations=tuple(all_translations),
        chunk_count=len(chunks),
        warnings=tuple(warnings),
    )


def translate_chapters(
    chapters: Sequence[tuple[str, Sequence[str]]],
    backend: ChatBackend,
    *,
    glossary: Sequence[GlossaryEntry] = (),
    prev_summary: str = "",
    config: TranslateConfig = TranslateConfig(),
    initial_rolling_tail: Sequence[str] = (),
    refine_backend: ChatBackend | None = None,
) -> list[tuple[str, TranslationResult]]:
    """Translate ordered chapters sequentially while carrying rolling tail across chapters."""
    results: list[tuple[str, TranslationResult]] = []
    tail: tuple[str, ...] = tuple(initial_rolling_tail)
    for chapter_id, paras in chapters:
        res = translate_paragraphs(
            paras,
            backend,
            glossary=glossary,
            prev_summary=prev_summary,
            config=config,
            initial_rolling_tail=tail,
            refine_backend=refine_backend,
        )
        results.append((chapter_id, res))
        if config.rolling_tail_paragraphs > 0:
            non_empty = [t for t in res.translations if t.strip()]
            combined = list(tail) + non_empty
            tail = tuple(combined[-config.rolling_tail_paragraphs :])
        else:
            tail = ()
    return results


def translate_document(
    doc: ComparisonDocument,
    backend: ChatBackend,
    *,
    config: TranslateConfig | None = None,
    refine_backend: ChatBackend | None = None,
) -> tuple[ComparisonDocument, TranslationResult]:
    """Translate all segments of a verified ComparisonDocument into the candidate track."""
    assert_valid_document(doc)
    effective_config = (
        config
        if config is not None
        else TranslateConfig(source_lang=doc.source_lang, genre=doc.genre)
    )
    result = translate_paragraphs(
        [seg.raw for seg in doc.segments],
        backend,
        glossary=doc.glossary,
        prev_summary=doc.prev_summary,
        config=effective_config,
        refine_backend=refine_backend,
    )
    updated_segments = tuple(
        replace(seg, candidate=translated)
        for seg, translated in zip(doc.segments, result.translations)
    )
    updated_doc = replace(doc, segments=updated_segments)
    assert_valid_document(updated_doc)
    return updated_doc, result


class OpenAICompatibleBackend:
    """Stdlib HTTP client for OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "",
        temperature: float = 0.2,
        top_p: float | None = None,
        max_tokens: int = 2048,
        extra_body: Mapping[str, Any] | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must be non-empty")
        if not model.strip():
            raise ValueError("model must be non-empty")
        if top_p is not None and not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")

        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model.strip()
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body) if extra_body is not None else None
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self._sleep = sleep_fn

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send a chat completion request with bounded retry on transient failures."""
        body_dict: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.top_p is not None:
            body_dict["top_p"] = self.top_p
        if self.extra_body:
            for key, value in self.extra_body.items():
                if key not in {"model", "messages"}:
                    body_dict[key] = value
        payload = json.dumps(body_dict).encode("utf-8")

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error: TranslationBackendError | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                self.endpoint, data=payload, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = resp.read().decode("utf-8")
                return self._extract_content(body)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                last_error = TranslationBackendError(
                    f"HTTP {exc.code} from {self.endpoint}: {detail}",
                    status_code=exc.code,
                )
                if exc.code not in _TRANSIENT_HTTP_CODES or attempt >= self.max_retries:
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = TranslationBackendError(
                    f"Request to {self.endpoint} failed: {exc}"
                )
                if attempt >= self.max_retries:
                    raise last_error from exc

            self._sleep(self.backoff_base_s * (2**attempt))

        assert last_error is not None
        raise last_error

    @staticmethod
    def _extract_content(raw_body: str) -> str:
        try:
            data: dict[str, Any] = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise TranslationBackendError(
                f"Backend returned invalid JSON: {exc.msg}"
            ) from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise TranslationBackendError("Backend JSON missing non-empty 'choices' list")
        first = choices[0]
        if not isinstance(first, dict):
            raise TranslationBackendError("Backend choice[0] must be an object")
        message = first.get("message")
        if not isinstance(message, dict):
            raise TranslationBackendError("Backend choice[0].message must be an object")
        content = message.get("content")
        if isinstance(content, str):
            return content
        if content is None and isinstance(message.get("reasoning_content"), str):
            return ""
        raise TranslationBackendError("Backend choice[0].message.content must be a string")
