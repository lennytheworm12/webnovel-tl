"""Suite B: 4-Variant Minimal-Pair Contrastive Translation Consistency IR & Scorer.

Pure-stdlib core module implementing controlled Korean-to-English semantic minimal pairs.
Each `ContrastiveQuad` defines two minimally differing Korean inputs (`orig` vs `mod`) and two
equally fluent English translations (`en_orig` vs `en_mod`), expanding into 4 deterministic probes:
  - v1_orig_ab: KO_orig, A=en_orig, B=en_mod -> gold A
  - v2_orig_ba: KO_orig, A=en_mod,  B=en_orig -> gold B
  - v3_mod_ab:  KO_mod,  A=en_orig, B=en_mod -> gold B
  - v4_mod_ba:  KO_mod,  A=en_mod,  B=en_orig -> gold A

Full consistency credit requires passing ALL 4/4 variants (chance = 6.25%; any pure position bias
or pure English-fluency preference scores 0.0%).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

_WS_RE = re.compile(r"\s+")
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_PUNCT_STRIP_RE = re.compile(r"[\s\.,!?;:'\"“”‘’()\[\]\-—–…·~]+")

_AB_EXPLICIT_RE = re.compile(
    r"(?:answer|choice|option|정답)\s*[:=\-]?\s*\(?([AB])\)?(?:\b|[\.\)])",
    re.IGNORECASE,
)
_AB_LEADING_RE = re.compile(r"^\s*\(?([AB])\)?(?:\b|[\.\):])", re.IGNORECASE)
_AB_STANDALONE_RE = re.compile(r"\b([AB])\b", re.IGNORECASE)


class TransformCategory(str, Enum):
    SUBJECT_SWAP = "subject_swap"
    OBJECT_SWAP = "object_swap"
    NEGATION_INSERTION = "negation_insertion"
    TEMPORAL_REVERSAL = "temporal_reversal"
    CAUSAL_REVERSAL = "causal_reversal"
    NUMBER_SUBSTITUTION = "number_substitution"
    SPEAKER_SWAP = "speaker_swap"
    KINSHIP_SUBSTITUTION = "kinship_substitution"
    PARTIAL_CLAUSE_DELETION = "partial_clause_deletion"
    MODALITY_CHANGE = "modality_change"
    IDIOM_LITERALIZATION = "idiom_literalization"
    CONTEXT_SUBSTITUTION = "context_substitution"


VARIANT_SPECS: tuple[tuple[str, bool, bool, str], ...] = (
    # (variant_suffix, use_mod_ko, swap_ab, gold_label)
    ("v1_orig_ab", False, False, "A"),
    ("v2_orig_ba", False, True, "B"),
    ("v3_mod_ab", True, False, "B"),
    ("v4_mod_ba", True, True, "A"),
)


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text.strip())


def _core_text(text: str) -> str:
    return _PUNCT_STRIP_RE.sub("", text.strip().lower())


@dataclass(frozen=True)
class ContrastiveQuad:
    """One validated minimal-pair Korean-to-English contrastive semantic quad."""

    quad_id: str
    category: TransformCategory
    domain: str
    context_ko_orig: tuple[str, ...]
    context_ko_mod: tuple[str, ...]
    target_ko_orig: str
    target_ko_mod: str
    en_orig: str
    en_mod: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "quad_id": self.quad_id,
            "category": self.category.value,
            "domain": self.domain,
            "context_ko_orig": list(self.context_ko_orig),
            "context_ko_mod": list(self.context_ko_mod),
            "target_ko_orig": self.target_ko_orig,
            "target_ko_mod": self.target_ko_mod,
            "en_orig": self.en_orig,
            "en_mod": self.en_mod,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContrastiveQuad:
        return cls(
            quad_id=str(data["quad_id"]).strip(),
            category=TransformCategory(str(data["category"]).strip().lower()),
            domain=str(data.get("domain", "")).strip(),
            context_ko_orig=tuple(str(p).strip() for p in (data.get("context_ko_orig") or ()) if str(p).strip()),
            context_ko_mod=tuple(str(p).strip() for p in (data.get("context_ko_mod") or ()) if str(p).strip()),
            target_ko_orig=str(data["target_ko_orig"]).strip(),
            target_ko_mod=str(data["target_ko_mod"]).strip(),
            en_orig=str(data["en_orig"]).strip(),
            en_mod=str(data["en_mod"]).strip(),
            notes=str(data.get("notes", "")).strip(),
        )


@dataclass(frozen=True)
class ContrastiveProbe:
    """One of the 4 deterministic A/B probes expanded from a ContrastiveQuad."""

    probe_id: str
    quad_id: str
    variant: str
    category: TransformCategory
    domain: str
    use_mod_ko: bool
    swap_ab: bool
    context_ko: tuple[str, ...]
    target_ko: str
    option_a: str
    option_b: str
    answer: str  # "A" or "B"

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "quad_id": self.quad_id,
            "variant": self.variant,
            "category": self.category.value,
            "domain": self.domain,
            "use_mod_ko": self.use_mod_ko,
            "swap_ab": self.swap_ab,
            "context_ko": list(self.context_ko),
            "target_ko": self.target_ko,
            "option_a": self.option_a,
            "option_b": self.option_b,
            "answer": self.answer,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContrastiveProbe:
        return cls(
            probe_id=str(data["probe_id"]).strip(),
            quad_id=str(data["quad_id"]).strip(),
            variant=str(data["variant"]).strip(),
            category=TransformCategory(str(data["category"]).strip().lower()),
            domain=str(data.get("domain", "")).strip(),
            use_mod_ko=bool(data["use_mod_ko"]),
            swap_ab=bool(data["swap_ab"]),
            context_ko=tuple(str(p).strip() for p in (data.get("context_ko") or ()) if str(p).strip()),
            target_ko=str(data["target_ko"]).strip(),
            option_a=str(data["option_a"]).strip(),
            option_b=str(data["option_b"]).strip(),
            answer=str(data["answer"]).strip().upper(),
        )


def verify_contrastive_quad(quad: ContrastiveQuad) -> list[str]:
    """Check strict structural and semantic-contrast invariants on a ContrastiveQuad."""
    errors: list[str] = []
    if not quad.quad_id:
        errors.append("quad_id must be non-empty")
    if not quad.target_ko_orig or not quad.target_ko_mod:
        errors.append("target_ko_orig and target_ko_mod must be non-empty")
    if not quad.en_orig or not quad.en_mod:
        errors.append("en_orig and en_mod must be non-empty")
    if not _HANGUL_RE.search(quad.target_ko_orig) or not _HANGUL_RE.search(quad.target_ko_mod):
        errors.append("Korean targets must contain Hangul")
    if not _LATIN_RE.search(quad.en_orig) or not _LATIN_RE.search(quad.en_mod):
        errors.append("English candidates must contain Latin characters")
    if _core_text(quad.en_orig) == _core_text(quad.en_mod):
        errors.append("en_orig and en_mod must differ semantically (not identical/punctuation-only)")

    ko_orig_full = (_norm(" ".join(quad.context_ko_orig)), _norm(quad.target_ko_orig))
    ko_mod_full = (_norm(" ".join(quad.context_ko_mod)), _norm(quad.target_ko_mod))
    if ko_orig_full == ko_mod_full:
        errors.append("Korean input must differ between orig and mod")

    if quad.category == TransformCategory.CONTEXT_SUBSTITUTION:
        if not quad.context_ko_orig or not quad.context_ko_mod:
            errors.append("context_substitution requires non-empty context_ko_orig and context_ko_mod")
        elif _core_text(" ".join(quad.context_ko_orig)) == _core_text(" ".join(quad.context_ko_mod)):
            errors.append("context_substitution requires context_ko_orig and context_ko_mod to differ")
    elif quad.category == TransformCategory.SPEAKER_SWAP:
        # Speaker swap may modify either preceding context or the target sentence itself
        if _core_text(" ".join(quad.context_ko_orig) + quad.target_ko_orig) == _core_text(
            " ".join(quad.context_ko_mod) + quad.target_ko_mod
        ):
            errors.append("speaker_swap requires non-trivial Korean difference")
    else:
        if _core_text(quad.target_ko_orig) == _core_text(quad.target_ko_mod):
            errors.append(f"{quad.category.value} requires target_ko_orig and target_ko_mod to differ")

    # Sanity-check length ratios to catch accidental empty/truncated rewrites
    if len(quad.en_orig) < 8 or len(quad.en_mod) < 8:
        errors.append("English candidates must be at least 8 characters")
    if len(quad.target_ko_orig) < 5 or len(quad.target_ko_mod) < 5:
        errors.append("Korean targets must be at least 5 characters")
    return errors


def assert_valid_contrastive_quad(quad: ContrastiveQuad) -> None:
    errs = verify_contrastive_quad(quad)
    if errs:
        raise ValueError(f"Invalid ContrastiveQuad {quad.quad_id}: {'; '.join(errs)}")


def dump_contrastive_quads_jsonl(quads: Sequence[ContrastiveQuad]) -> str:
    lines: list[str] = []
    for q in quads:
        assert_valid_contrastive_quad(q)
        lines.append(json.dumps(q.to_dict(), ensure_ascii=False))
    return ("\n".join(lines) + "\n") if lines else ""


def load_contrastive_quads_jsonl(text: str) -> list[ContrastiveQuad]:
    quads: list[ContrastiveQuad] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        q = ContrastiveQuad.from_dict(json.loads(line))
        assert_valid_contrastive_quad(q)
        quads.append(q)
    return quads


def expand_quad_to_probes(quad: ContrastiveQuad) -> list[ContrastiveProbe]:
    """Expand one ContrastiveQuad into its 4 counterbalanced A/B probes."""
    assert_valid_contrastive_quad(quad)
    probes: list[ContrastiveProbe] = []
    for suffix, use_mod, swap_ab, gold in VARIANT_SPECS:
        ctx = quad.context_ko_mod if use_mod else quad.context_ko_orig
        tgt = quad.target_ko_mod if use_mod else quad.target_ko_orig
        opt_a = quad.en_mod if swap_ab else quad.en_orig
        opt_b = quad.en_orig if swap_ab else quad.en_mod
        probes.append(
            ContrastiveProbe(
                probe_id=f"{quad.quad_id}__{suffix}",
                quad_id=quad.quad_id,
                variant=suffix,
                category=quad.category,
                domain=quad.domain,
                use_mod_ko=use_mod,
                swap_ab=swap_ab,
                context_ko=ctx,
                target_ko=tgt,
                option_a=opt_a,
                option_b=opt_b,
                answer=gold,
            )
        )
    return probes


def expand_all_quads_to_probes(quads: Sequence[ContrastiveQuad]) -> list[ContrastiveProbe]:
    probes: list[ContrastiveProbe] = []
    for q in quads:
        probes.extend(expand_quad_to_probes(q))
    return probes


def build_contrastive_probe_messages(probe: ContrastiveProbe) -> tuple[str, str]:
    """Render deterministic system & user prompts for a single A/B contrastive probe."""
    sys_prompt = (
        "You are an expert Korean-to-English literary translation fidelity evaluator.\n"
        "Both English options (A and B) are fluent, grammatical English. Only ONE accurately matches "
        "the exact meaning, actors, polarity, chronology, nuance, and context of the Korean target sentence.\n"
        "Read the Korean carefully and select the single more faithful English translation.\n"
        "Reply with ONLY one letter: A or B."
    )
    parts: list[str] = []
    if probe.context_ko:
        parts.append("Preceding Korean Context (read-only):")
        for i, line in enumerate(probe.context_ko, start=1):
            parts.append(f"[{i}] {line}")
        parts.append("")
    parts.append(f"Korean Target Sentence:\n{probe.target_ko}\n")
    parts.append(f"A. {probe.option_a}")
    parts.append(f"B. {probe.option_b}\n")
    parts.append("Which English translation (A or B) accurately matches the Korean Target Sentence? Reply with ONLY A or B.")
    return sys_prompt, "\n".join(parts)


def parse_ab_answer(raw_text: str) -> str | None:
    """Deterministically parse 'A' or 'B' from model output."""
    text = raw_text.strip()
    if not text:
        return None
    for pat in (_AB_EXPLICIT_RE, _AB_LEADING_RE, _AB_STANDALONE_RE):
        m = pat.search(text)
        if m:
            return m.group(1).upper()
    return None


def score_contrastive_quads(
    quads: Sequence[ContrastiveQuad],
    raw_probe_outputs: Mapping[str, str],
) -> dict[str, Any]:
    """Score 4-variant consistency, probe accuracy, position bias, and English-fluency bias."""
    n_quads = len(quads)
    total_probes = 0
    correct_probes = 0
    unparsed_probes = 0

    full_4of4 = 0
    partial_3of4 = 0
    pos_bias_a = 0
    pos_bias_b = 0
    en_bias_orig = 0  # consistently picked en_orig regardless of Korean!
    en_bias_mod = 0   # consistently picked en_mod regardless of Korean!
    ko_flip_sensitive = 0  # switched preferred English when Korean flipped orig -> mod (both orders consistent)

    by_cat: dict[str, dict[str, int]] = {}

    for q in quads:
        probes = expand_quad_to_probes(q)
        preds: dict[str, str | None] = {}
        ok_count = 0
        for pr in probes:
            pred = parse_ab_answer(raw_probe_outputs.get(pr.probe_id, ""))
            preds[pr.variant] = pred
            total_probes += 1
            if pred is None:
                unparsed_probes += 1
            elif pred == pr.answer:
                correct_probes += 1
                ok_count += 1

        cat_b = by_cat.setdefault(
            q.category.value,
            {"quads": 0, "full_4of4": 0, "probes_ok": 0, "probes_tot": 0, "en_bias": 0, "pos_bias": 0},
        )
        cat_b["quads"] += 1
        cat_b["probes_ok"] += ok_count
        cat_b["probes_tot"] += 4

        if ok_count == 4:
            full_4of4 += 1
            cat_b["full_4of4"] += 1
        elif ok_count == 3:
            partial_3of4 += 1

        v1, v2, v3, v4 = (preds["v1_orig_ab"], preds["v2_orig_ba"], preds["v3_mod_ab"], preds["v4_mod_ba"])
        if None not in (v1, v2, v3, v4):
            # Map each choice back to which English candidate ('orig' or 'mod') was selected
            chosen_en = {
                "v1_orig_ab": "orig" if v1 == "A" else "mod",
                "v2_orig_ba": "mod" if v2 == "A" else "orig",
                "v3_mod_ab": "orig" if v3 == "A" else "mod",
                "v4_mod_ba": "mod" if v4 == "A" else "orig",
            }
            if v1 == v2 == v3 == v4 == "A":
                pos_bias_a += 1
                cat_b["pos_bias"] += 1
            elif v1 == v2 == v3 == v4 == "B":
                pos_bias_b += 1
                cat_b["pos_bias"] += 1

            if all(v == "orig" for v in chosen_en.values()):
                en_bias_orig += 1
                cat_b["en_bias"] += 1
            elif all(v == "mod" for v in chosen_en.values()):
                en_bias_mod += 1
                cat_b["en_bias"] += 1

            # Did the model flip its English choice when KO flipped (consistent within orig and within mod)?
            if (
                chosen_en["v1_orig_ab"] == chosen_en["v2_orig_ba"]
                and chosen_en["v3_mod_ab"] == chosen_en["v4_mod_ba"]
                and chosen_en["v1_orig_ab"] != chosen_en["v3_mod_ab"]
            ):
                ko_flip_sensitive += 1

    def _pct(num: int, den: int) -> float:
        return round(100.0 * num / max(1, den), 1)

    return {
        "n_quads": n_quads,
        "n_probes": total_probes,
        "unparsed_probes": unparsed_probes,
        "quad_consistency_4of4_pct": _pct(full_4of4, n_quads),
        "quad_3of4_pct": _pct(partial_3of4, n_quads),
        "probe_accuracy_pct": _pct(correct_probes, total_probes),
        "korean_flip_sensitivity_pct": _pct(ko_flip_sensitive, n_quads),
        "position_bias_rate_pct": _pct(pos_bias_a + pos_bias_b, n_quads),
        "position_bias_a_count": pos_bias_a,
        "position_bias_b_count": pos_bias_b,
        "english_preference_bias_rate_pct": _pct(en_bias_orig + en_bias_mod, n_quads),
        "english_bias_orig_count": en_bias_orig,
        "english_bias_mod_count": en_bias_mod,
        "by_category": {
            k: {
                "n_quads": v["quads"],
                "quad_consistency_4of4_pct": _pct(v["full_4of4"], v["quads"]),
                "probe_accuracy_pct": _pct(v["probes_ok"], v["probes_tot"]),
                "english_bias_pct": _pct(v["en_bias"], v["quads"]),
                "position_bias_pct": _pct(v["pos_bias"], v["quads"]),
            }
            for k, v in sorted(by_cat.items())
        },
    }
