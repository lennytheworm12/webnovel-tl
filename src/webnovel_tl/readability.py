"""Layer 1 pure-stdlib static readability, consistency, and anti-slop metrics."""

from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from webnovel_tl.bench import TrackName, evaluate_document
from webnovel_tl.ir import ComparisonDocument, GlossaryEntry, assert_valid_document

_ROMANIZED_SFX_RE = re.compile(
    r"(?:\b(?:eung-?aeng|kkulkkeok|kkeol-?kkeol|dugeun|aigo|du-ya)\b"
    r"|(?:^|[.!?\"“]\s*|\s)(?:chuckle|laughs|snicker|sniff|sigh|groan)!)",
    re.IGNORECASE | re.MULTILINE,
)
_QUOTED_DIALOGUE_RE = re.compile(r'"[^"]*"|“[^”]*”')
_MALE_TAG_RE = re.compile(r"\bmale\b", re.IGNORECASE)
_FEMALE_TAG_RE = re.compile(r"\bfemale\b", re.IGNORECASE)
_MALE_PRONOUN_RE = re.compile(r"\b(?:he|him|his|himself)\b", re.IGNORECASE)
_FEMALE_PRONOUN_RE = re.compile(r"\b(?:she|her|hers|herself)\b", re.IGNORECASE)
_FEMALE_KO_CUE_RE = re.compile(
    r"(?:아내|부인|엄마|어머니|딸|누나|언니|여동생|소녀|여자|그녀|아줌마|할머니|왕비|공주|사저|사매|여인)"
)
_MALE_KO_CUE_RE = re.compile(
    r"(?:남편|아빠|아버지|아들|형님|오빠|남동생|소년|남자|아저씨|할아버지|사형|사제|왕자|사내)"
    r"|(?:^|[\s\"“'(\[,])(?:형|그가|그는|그의|그도|그를|그에게)(?=$|[\s\"”'.,!?):\]])"
)
_EXPLICIT_MALE_KO_PRONOUN_RE = re.compile(
    r"(?:^|[\s(\[,])(?:그는|그가|그도|그를|그에게|그의)(?=$|[\s.,!?):\]])"
)
_EXPLICIT_FEMALE_KO_PRONOUN_RE = re.compile(
    r"(?:^|[\s(\[,])(?:그녀는|그녀가|그녀도|그녀를|그녀에게|그녀의|그녀)(?=$|[\s.,!?):\]])"
)
_TERMINAL_SENT_RE = re.compile(r"(?<!\.)[.!?](?!\.)(?:\s|[\"”'’)\]]|$)")
_FEMALE_EN_CUE_RE = re.compile(
    r"\b(?:wife|mother|mom|mama|daughter|sister|woman|girl|lady|queen|princess|"
    r"grandmother|mistress|maiden|aunt|niece)\b",
    re.IGNORECASE,
)
_MALE_EN_CUE_RE = re.compile(
    r"\b(?:husband|father|dad|papa|son|brother|man|boy|gentleman|king|prince|"
    r"grandfather|lord|uncle|nephew)\b",
    re.IGNORECASE,
)
_SLOP_RE = re.compile(
    r"\b(?:testament to|couldn't help but|could not help but|sent shivers down"
    r"|unbeknownst to|washed over|breath (?:he|she) didn't know|eyes widened in)\b",
    re.IGNORECASE,
)
_PAST_CUE_RE = re.compile(
    r"\b(?:was|were|had|did|said|walked|looked|felt|stood|ran|thought|took|gave|"
    r"came|went|knew|saw|heard|frowned|smiled|nodded|opened|closed|sat|awoke|"
    r"heard|moved|stopped|turned|began|[a-z]{3,}ed)\b",
    re.IGNORECASE,
)
_PRESENT_CUE_RE = re.compile(
    r"(?<!\bto\s)(?<!\bwill\s)(?<!\bcan\s)(?<!\bcould\s)(?<!\bwould\s)(?<!\bshould\s)"
    r"\b(?:is|are|has|does|walks|looks|says|feels|runs|stands|thinks|takes|gives|"
    r"comes|goes|knows|sees|hears|frowns|smiles|nods|opens|closes|sits|moves)\b",
    re.IGNORECASE,
)
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_ELDER_KO_RE = re.compile(r"(?:할아버지|할머니)")
_MR_MRS_TITLE_RE = re.compile(r"\b(?:Mr\.|Mrs\.|Ms\.)\s+[A-Z]")
_ELDER_EN_RESPECT_RE = re.compile(
    r"\b(?:grandfather|grandpa|grandmother|grandma|old\s+man|old\s+woman|elder)\b",
    re.IGNORECASE,
)
_QUOTED_THOUGHT_RE = re.compile(
    r"“[^”]*”|\"[^\"]*\"|‘[^’]*’|(?:^|(?<=[\s(\[—]))'[^'\n]{1,300}'(?=$|[\s.,!?;:\])—])"
)
_FIRST_PERSON_KO_RE = re.compile(
    r"(?:^|[\s\"'“‘(\[,])(?:나는|내가|나의|나를|난|내|저는|제가|저의|저를|우리|우리가|우리는|우리를|우리의)(?=$|[\s\"'”’.,!?):\]])"
)
_FIRST_PERSON_EN_RE = re.compile(r"\b(?:I|my|me|myself|we|our|ourselves)\b")
_THIRD_PERSON_EN_RE = re.compile(r"\b(?:he|him|his|himself|she|her|hers|they|their|them)\b", re.IGNORECASE)


def detect_elder_honorific_downgrade(raw: str, translation: str) -> bool:
    """Detect grandfather/grandmother Korean honorifics downgraded to Mr./Mrs./Ms."""
    if not raw or not translation:
        return False
    if _ELDER_KO_RE.search(raw) is None:
        return False
    if _MR_MRS_TITLE_RE.search(translation) is None:
        return False
    return _ELDER_EN_RESPECT_RE.search(translation) is None


def _strip_quotes_and_thoughts(text: str) -> str:
    return _QUOTED_THOUGHT_RE.sub(" ", text)


def detect_unexpected_first_person_shift(
    source_paragraphs: Sequence[str],
    candidate_paragraphs: Sequence[str],
    *,
    prev_tail: Sequence[str] = (),
) -> bool:
    """Detect narration flipping from 3rd-person to 1st-person when source has no 1st-person cues."""
    if not candidate_paragraphs:
        return False
    if any(_FIRST_PERSON_KO_RE.search(src) is not None for src in source_paragraphs if src):
        return False

    tail_narration = [_strip_quotes_and_thoughts(t) for t in prev_tail if t and t.strip()]
    if any(_FIRST_PERSON_EN_RE.search(t) is not None for t in tail_narration):
        return False
    tail_has_third = any(_THIRD_PERSON_EN_RE.search(t) is not None for t in tail_narration)

    cand_narration = [_strip_quotes_and_thoughts(p) for p in candidate_paragraphs if p and p.strip()]
    first_p_hits = sum(1 for p in cand_narration if _FIRST_PERSON_EN_RE.search(p) is not None)
    if tail_has_third:
        return first_p_hits >= 1

    third_p_hits = sum(1 for p in cand_narration if _THIRD_PERSON_EN_RE.search(p) is not None)
    return first_p_hits >= 2 and third_p_hits >= 1


def detect_romanized_sfx(translation: str) -> bool:
    """Detect leaked Korean Romanized SFX/interjections or standalone stage cues."""
    return _ROMANIZED_SFX_RE.search(translation) is not None


def detect_unbalanced_quotes(translation: str) -> bool:
    """Detect unbalanced straight double quotes or mismatched curly double quotes."""
    if translation.count('"') % 2 != 0:
        return True
    if translation.count("“") != translation.count("”"):
        return True
    return False


def detect_length_ratio_outlier(raw: str, translation: str) -> str | None:
    """Flag severe omission or hallucination via character-length ratio on substantive lines."""
    raw_len = len(raw.strip())
    en_len = len(translation.strip())
    if raw_len < 20:
        return None
    if en_len == 0:
        return "too_short"
    ratio = en_len / raw_len
    if ratio < 0.70:
        return "too_short"
    if ratio > 5.5:
        return "too_long"
    return None


def detect_pronoun_gender_mismatch(
    raw: str,
    translation: str,
    glossary: Sequence[GlossaryEntry],
) -> bool:
    """Flag wrong narration third-person pronouns when only one character's gender is present."""
    if not raw or not translation or not glossary:
        return False

    male_hits = 0
    female_hits = 0
    for entry in glossary:
        if entry.source not in raw:
            continue
        notes = entry.notes or ""
        is_female = _FEMALE_TAG_RE.search(notes) is not None
        is_male = _MALE_TAG_RE.search(notes) is not None
        if is_female and not is_male:
            female_hits += 1
        elif is_male and not is_female:
            male_hits += 1

    if male_hits == 1 and female_hits == 0:
        narration = _QUOTED_DIALOGUE_RE.sub(" ", translation)
        if _FEMALE_KO_CUE_RE.search(raw) is not None or _FEMALE_EN_CUE_RE.search(narration) is not None:
            return False
        return _FEMALE_PRONOUN_RE.search(narration) is not None
    if female_hits == 1 and male_hits == 0:
        narration = _QUOTED_DIALOGUE_RE.sub(" ", translation)
        if _MALE_KO_CUE_RE.search(raw) is not None or _MALE_EN_CUE_RE.search(narration) is not None:
            return False
        return _MALE_PRONOUN_RE.search(narration) is not None
    return False


def detect_explicit_ko_pronoun_polarity_mismatch(raw: str, translation: str) -> bool:
    """Flag inverted narration gender pronouns against explicit Korean 그는/그가/그도 vs 그녀."""
    if not raw or not translation:
        return False
    ko_narration = _strip_quotes_and_thoughts(raw)
    en_narration = _QUOTED_DIALOGUE_RE.sub(" ", translation)
    has_ko_male = _EXPLICIT_MALE_KO_PRONOUN_RE.search(ko_narration) is not None
    has_ko_female = _EXPLICIT_FEMALE_KO_PRONOUN_RE.search(ko_narration) is not None

    if has_ko_male and not has_ko_female:
        if (
            _FEMALE_KO_CUE_RE.search(ko_narration) is not None
            or _FEMALE_EN_CUE_RE.search(en_narration) is not None
        ):
            return False
        return (
            _FEMALE_PRONOUN_RE.search(en_narration) is not None
            and _MALE_PRONOUN_RE.search(en_narration) is None
        )
    if has_ko_female and not has_ko_male:
        if (
            _MALE_KO_CUE_RE.search(ko_narration) is not None
            or _MALE_EN_CUE_RE.search(en_narration) is not None
        ):
            return False
        return (
            _MALE_PRONOUN_RE.search(en_narration) is not None
            and _FEMALE_PRONOUN_RE.search(en_narration) is None
        )
    return False


def _count_terminal_sentences(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, len(_TERMINAL_SENT_RE.findall(stripped)))


def detect_adjacent_boundary_swaps(
    source_paragraphs: Sequence[str],
    candidate_paragraphs: Sequence[str],
) -> tuple[tuple[int, int], ...]:
    """Detect adjacent paragraph pairs where sentences likely bled across a chunk boundary."""
    if len(source_paragraphs) != len(candidate_paragraphs):
        raise ValueError(
            f"source_paragraphs ({len(source_paragraphs)}) and candidate_paragraphs "
            f"({len(candidate_paragraphs)}) length mismatch"
        )
    flagged: list[tuple[int, int]] = []
    for i in range(len(source_paragraphs) - 1):
        ko0 = (source_paragraphs[i] or "").strip()
        ko1 = (source_paragraphs[i + 1] or "").strip()
        en0 = (candidate_paragraphs[i] or "").strip()
        en1 = (candidate_paragraphs[i + 1] or "").strip()
        if len(ko0) < 25 or len(ko1) < 25 or not en0 or not en1:
            continue
        r0 = len(en0) / len(ko0)
        r1 = len(en1) / len(ko1)
        ks0, ks1 = _count_terminal_sentences(ko0), _count_terminal_sentences(ko1)
        es0, es1 = _count_terminal_sentences(en0), _count_terminal_sentences(en1)
        for (r_hi, ks_hi, es_hi), (r_lo, ks_lo, es_lo) in (
            ((r0, ks0, es0), (r1, ks1, es1)),
            ((r1, ks1, es1), (r0, ks0, es0)),
        ):
            if (
                r_hi >= 3.2
                and r_lo <= 1.35
                and (r_hi / max(r_lo, 0.1)) >= 2.6
                and (
                    (es_hi >= ks_hi + 1 and es_lo < ks_lo)
                    or (r_lo < 0.85 and r_hi >= 3.3)
                )
            ):
                flagged.append((i, i + 1))
                break
    return tuple(flagged)


def count_slop_phrases(translation: str) -> int:
    """Count occurrences of common overused AI-prose cliché phrases."""
    return len(_SLOP_RE.findall(translation))


def compute_narration_tense_drift(translations: Sequence[str]) -> float:
    """Return minority-tense intrusion fraction [0.0, 0.5] across narration segments."""
    past_segs = 0
    present_segs = 0

    for text in translations:
        narration = _QUOTED_DIALOGUE_RE.sub(" ", text).strip()
        if len(narration.split()) < 4:
            continue
        past_cues = len(_PAST_CUE_RE.findall(narration))
        present_cues = len(_PRESENT_CUE_RE.findall(narration))
        if past_cues > present_cues:
            past_segs += 1
        elif present_cues > past_cues:
            present_segs += 1

    total = past_segs + present_segs
    if total < 2:
        return 0.0
    return round(min(past_segs, present_segs) / total, 4)


def compute_mattr(translations: Sequence[str], window: int = 50) -> float:
    """Compute Moving-Average Type-Token Ratio (MATTR) over alphabetic tokens."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    tokens: list[str] = []
    for text in translations:
        tokens.extend(tok.lower() for tok in _ALPHA_WORD_RE.findall(text))
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return round(len(set(tokens)) / n, 4)

    counts: Counter[str] = Counter(tokens[:window])
    total_ttr = len(counts) / window
    num_windows = n - window + 1
    for i in range(window, n):
        out_tok = tokens[i - window]
        counts[out_tok] -= 1
        if counts[out_tok] == 0:
            del counts[out_tok]
        counts[tokens[i]] += 1
        total_ttr += len(counts) / window

    return round(total_ttr / num_windows, 4)


def count_repetitive_openings(translations: Sequence[str], *, min_run: int = 3) -> int:
    """Count runs of consecutive narration segments starting with the same word."""
    if min_run < 2:
        raise ValueError(f"min_run must be >= 2, got {min_run}")

    runs = 0
    prev_word: str | None = None
    run_len = 0

    def _flush() -> None:
        nonlocal runs, run_len
        if run_len >= min_run:
            runs += 1
        run_len = 0

    for text in translations:
        if not text or not text.strip():
            continue
        narration = _QUOTED_DIALOGUE_RE.sub(" ", text).strip()
        match = _ALPHA_WORD_RE.search(narration)
        if match is None:
            _flush()
            prev_word = None
            continue
        word = match.group(0).lower()
        if word == prev_word:
            run_len += 1
        else:
            _flush()
            prev_word = word
            run_len = 1
    _flush()
    return runs


def compute_sentence_length_cv(translations: Sequence[str]) -> float:
    """Compute coefficient of variation (pstdev / mean) of English sentence word counts."""
    lengths: list[int] = []
    for text in translations:
        if not text or not text.strip():
            continue
        for sentence in _SENTENCE_SPLIT_RE.split(text):
            words = _ALPHA_WORD_RE.findall(sentence)
            if words:
                lengths.append(len(words))
    if len(lengths) < 3:
        return 0.0
    mean = statistics.mean(lengths)
    if mean <= 0:
        return 0.0
    return round(statistics.pstdev(lengths) / mean, 4)


@dataclass(frozen=True)
class StaticReadabilityReport:
    """Deterministic readability, consistency, and anti-slop evaluation report."""

    case_id: str
    track: TrackName
    segment_count: int
    evaluated_count: int
    glossary_matched: int
    glossary_total: int
    hanja_paren_leak_count: int
    literal_sfx_count: int
    romanized_sfx_count: int
    dangling_conjunction_count: int
    untranslated_cjk_count: int
    repetition_loop_count: int
    unbalanced_quote_count: int
    length_outlier_count: int
    pronoun_gender_mismatch_count: int
    slop_phrase_count: int
    narration_tense_drift: float
    mattr: float
    static_score: float
    repetitive_opening_count: int = 0
    sentence_length_cv: float = 0.0
    elder_honorific_downgrade_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize static readability metrics into a JSON-friendly dictionary."""
        adherence = (
            round(self.glossary_matched / self.glossary_total, 4)
            if self.glossary_total > 0
            else None
        )
        return {
            "case_id": self.case_id,
            "track": self.track,
            "segment_count": self.segment_count,
            "evaluated_count": self.evaluated_count,
            "glossary_matched": self.glossary_matched,
            "glossary_total": self.glossary_total,
            "glossary_adherence_rate": adherence,
            "hanja_paren_leak_count": self.hanja_paren_leak_count,
            "literal_sfx_count": self.literal_sfx_count,
            "romanized_sfx_count": self.romanized_sfx_count,
            "dangling_conjunction_count": self.dangling_conjunction_count,
            "untranslated_cjk_count": self.untranslated_cjk_count,
            "repetition_loop_count": self.repetition_loop_count,
            "unbalanced_quote_count": self.unbalanced_quote_count,
            "length_outlier_count": self.length_outlier_count,
            "pronoun_gender_mismatch_count": self.pronoun_gender_mismatch_count,
            "slop_phrase_count": self.slop_phrase_count,
            "narration_tense_drift": self.narration_tense_drift,
            "mattr": self.mattr,
            "static_score": self.static_score,
            "repetitive_opening_count": self.repetitive_opening_count,
            "sentence_length_cv": self.sentence_length_cv,
            "elder_honorific_downgrade_count": self.elder_honorific_downgrade_count,
        }


def evaluate_static_readability(
    doc: ComparisonDocument,
    track: TrackName = "candidate",
) -> StaticReadabilityReport:
    """Compute Layer 1 static readability and structural consistency metrics."""
    assert_valid_document(doc)
    base_rep = evaluate_document(doc, track=track)

    texts: list[str] = []
    romanized_sfx = 0
    unbalanced_quotes = 0
    length_outliers = 0
    pronoun_mismatches = 0
    slop_phrases = 0
    elder_downgrades = 0

    for seg in doc.segments:
        text = getattr(seg, track)
        if not text:
            continue
        texts.append(text)
        if detect_romanized_sfx(text):
            romanized_sfx += 1
        if detect_unbalanced_quotes(text):
            unbalanced_quotes += 1
        if detect_length_ratio_outlier(seg.raw, text) is not None:
            length_outliers += 1
        if detect_pronoun_gender_mismatch(seg.raw, text, doc.glossary):
            pronoun_mismatches += 1
        if detect_elder_honorific_downgrade(seg.raw, text):
            elder_downgrades += 1
        slop_phrases += count_slop_phrases(text)

    tense_drift = compute_narration_tense_drift(texts)
    mattr = compute_mattr(texts)
    repetitive_openings = count_repetitive_openings(texts)
    sentence_cv = compute_sentence_length_cv(texts)

    if base_rep.glossary.adherence_rate is not None:
        glossary_penalty = 35.0 * (1.0 - base_rep.glossary.adherence_rate)
    else:
        glossary_penalty = 0.0

    leak_penalty = min(
        25.0,
        5.0
        * (
            base_rep.hanja_paren_leak_count
            + base_rep.untranslated_cjk_count
            + base_rep.repetition_loop_count
        )
        + 3.0 * (base_rep.literal_sfx_count + romanized_sfx),
    )
    structure_penalty = min(
        25.0,
        3.0 * pronoun_mismatches
        + 2.0 * elder_downgrades
        + 2.0 * unbalanced_quotes
        + 1.5 * length_outliers,
    )
    tense_penalty = min(10.0, 25.0 * tense_drift)
    allowed_slop = max(2, len(texts) // 20)
    excess_slop = max(0, slop_phrases - allowed_slop)
    slop_penalty = min(5.0, 1.0 * excess_slop)
    static_score = round(
        max(
            0.0,
            min(
                100.0,
                100.0
                - glossary_penalty
                - leak_penalty
                - structure_penalty
                - tense_penalty
                - slop_penalty,
            ),
        ),
        2,
    )

    return StaticReadabilityReport(
        case_id=doc.case_id,
        track=track,
        segment_count=base_rep.segment_count,
        evaluated_count=base_rep.evaluated_count,
        glossary_matched=base_rep.glossary.matched_hits,
        glossary_total=base_rep.glossary.total_hits,
        hanja_paren_leak_count=base_rep.hanja_paren_leak_count,
        literal_sfx_count=base_rep.literal_sfx_count,
        romanized_sfx_count=romanized_sfx,
        dangling_conjunction_count=base_rep.dangling_conjunction_count,
        untranslated_cjk_count=base_rep.untranslated_cjk_count,
        repetition_loop_count=base_rep.repetition_loop_count,
        unbalanced_quote_count=unbalanced_quotes,
        length_outlier_count=length_outliers,
        pronoun_gender_mismatch_count=pronoun_mismatches,
        slop_phrase_count=slop_phrases,
        narration_tense_drift=tense_drift,
        mattr=mattr,
        static_score=static_score,
        repetitive_opening_count=repetitive_openings,
        sentence_length_cv=sentence_cv,
        elder_honorific_downgrade_count=elder_downgrades,
    )
