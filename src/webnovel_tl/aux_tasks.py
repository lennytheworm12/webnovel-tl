"""Verifiable Korean comprehension & bilingual-verification auxiliary tasks (Option 3 / Phase 1).

Provides an explicit typed IR, deterministic 0/1 scoring (no LLM judge required),
prompt rendering, and paired Knowledge-vs-Execution 2x2 contingency diagnostics.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence


class AuxTaskType(str, Enum):
    COREFERENCE_QA = "coreference_qa"
    WORD_SENSE_IDIOM = "word_sense_idiom"
    CLAUSE_NEGATION = "clause_negation"
    BILINGUAL_CONTRADICTION = "bilingual_contradiction"
    # Suite A: 100% human-authored Korean comprehension benchmarks (zero LLM authorship)
    HAERAE_READING = "haerae_reading"
    HAERAE_WSD = "haerae_wsd"
    HAERAE_RARE_WORDS = "haerae_rare_words"
    KLUE_NLI = "klue_nli"


VALID_MCQ_LABELS = ("A", "B", "C", "D")
ALL_MCQ_LABELS = ("A", "B", "C", "D", "E")
VALID_YN_LABELS = ("YES", "NO")
VALID_POLARITIES = ("faithful", "error")

_MCQ_EXPLICIT_RE = re.compile(
    r"(?:answer|choice|option|정답)\s*[:=\-]?\s*\(?([A-E])\)?(?:\b|[\.\)])",
    re.IGNORECASE,
)
_MCQ_LEADING_RE = re.compile(r"^\s*\(?([A-E])\)?(?:\b|[\.\):])", re.IGNORECASE)
_MCQ_STANDALONE_RE = re.compile(r"\b([A-E])\b", re.IGNORECASE)

_YN_EXPLICIT_RE = re.compile(
    r"(?:answer|verdict|faithful|정답)\s*[:=\-]?\s*(YES|NO)\b",
    re.IGNORECASE,
)
_YN_LEADING_RE = re.compile(r"^\s*(YES|NO)\b", re.IGNORECASE)
_YN_STANDALONE_RE = re.compile(r"\b(YES|NO)\b", re.IGNORECASE)


@dataclass(frozen=True)
class VerifiableAuxItem:
    """One deterministic 0/1 verifiable Korean comprehension or verification item."""

    item_id: str
    task_type: AuxTaskType
    domain: str
    korean_passage: tuple[str, ...]
    target_paragraph_index: int  # 1-indexed
    question: str
    choices: Mapping[str, str]  # {"A": "...", "B": "..."} for MCQ, or {"YES": "...", "NO": "..."} for binary
    answer: str  # "A".."D" or "YES"/"NO"
    candidate_english: str = ""  # populated for BILINGUAL_CONTRADICTION
    question_polarity: str = "faithful"  # "faithful" (YES=clean) or "error" (YES=defect) for BILINGUAL_CONTRADICTION
    linked_case_id: str = ""
    linked_chunk_index: int | None = None
    linked_mpk4_error: bool | None = None  # True if MP k=4 actually mistranslated this target!
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "task_type": self.task_type.value,
            "domain": self.domain,
            "korean_passage": list(self.korean_passage),
            "target_paragraph_index": self.target_paragraph_index,
            "question": self.question,
            "choices": dict(self.choices),
            "answer": self.answer,
            "candidate_english": self.candidate_english,
            "question_polarity": self.question_polarity,
            "linked_case_id": self.linked_case_id,
            "linked_chunk_index": self.linked_chunk_index,
            "linked_mpk4_error": self.linked_mpk4_error,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VerifiableAuxItem:
        raw_cidx = data.get("linked_chunk_index")
        raw_err = data.get("linked_mpk4_error")
        return cls(
            item_id=str(data["item_id"]),
            task_type=AuxTaskType(str(data["task_type"]).strip().lower()),
            domain=str(data.get("domain", "")),
            korean_passage=tuple(str(p) for p in data["korean_passage"]),
            target_paragraph_index=int(data["target_paragraph_index"]),
            question=str(data["question"]).strip(),
            choices={str(k).strip().upper(): str(v).strip() for k, v in dict(data["choices"]).items()},
            answer=str(data["answer"]).strip().upper(),
            candidate_english=str(data.get("candidate_english", "")).strip(),
            question_polarity=str(data.get("question_polarity", "faithful")).strip().lower(),
            linked_case_id=str(data.get("linked_case_id", "")),
            linked_chunk_index=None if raw_cidx is None else int(raw_cidx),
            linked_mpk4_error=None if raw_err is None else bool(raw_err),
            notes=str(data.get("notes", "")).strip(),
        )


def verify_aux_item(item: VerifiableAuxItem) -> list[str]:
    """Validate structural and label invariants of a VerifiableAuxItem."""
    errors: list[str] = []
    if not item.item_id.strip():
        errors.append("item_id must be non-empty")
    if not item.korean_passage:
        errors.append("korean_passage must be non-empty")
    elif not (1 <= item.target_paragraph_index <= len(item.korean_passage)):
        errors.append(
            f"target_paragraph_index {item.target_paragraph_index} out of 1..{len(item.korean_passage)}"
        )
    if not item.question.strip():
        errors.append("question must be non-empty")

    if item.task_type == AuxTaskType.BILINGUAL_CONTRADICTION:
        if set(item.choices.keys()) != set(VALID_YN_LABELS):
            errors.append(f"BILINGUAL_CONTRADICTION must have YES/NO choices, got {sorted(item.choices)}")
        if item.answer not in VALID_YN_LABELS:
            errors.append(f"answer must be YES or NO, got {item.answer!r}")
        if item.question_polarity not in VALID_POLARITIES:
            errors.append(f"question_polarity must be one of {VALID_POLARITIES}, got {item.question_polarity!r}")
        if not item.candidate_english.strip():
            errors.append("BILINGUAL_CONTRADICTION requires non-empty candidate_english")
    else:
        n_choices = len(item.choices)
        expected_keys = ALL_MCQ_LABELS[:n_choices]
        if n_choices < 3 or n_choices > 5 or set(item.choices.keys()) != set(expected_keys):
            errors.append(f"MCQ task must have contiguous A..C/D/E choices, got {sorted(item.choices)}")
        if item.answer not in item.choices:
            errors.append(f"MCQ answer must be one of {sorted(item.choices)}, got {item.answer!r}")
        vals = [v.strip().lower() for v in item.choices.values()]
        if any(not v for v in vals):
            errors.append("MCQ choices must all be non-empty")
        if len(set(vals)) != len(vals):
            errors.append("MCQ choices contain duplicate option text")
    return errors


def assert_valid_aux_item(item: VerifiableAuxItem) -> None:
    errs = verify_aux_item(item)
    if errs:
        raise ValueError(f"Invalid VerifiableAuxItem {item.item_id}: {'; '.join(errs)}")


def dump_aux_items_jsonl(items: Sequence[VerifiableAuxItem]) -> str:
    lines: list[str] = []
    for it in items:
        assert_valid_aux_item(it)
        lines.append(json.dumps(it.to_dict(), ensure_ascii=False))
    return ("\n".join(lines) + "\n") if lines else ""


def load_aux_items_jsonl(text: str) -> list[VerifiableAuxItem]:
    items: list[VerifiableAuxItem] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        it = VerifiableAuxItem.from_dict(json.loads(line))
        assert_valid_aux_item(it)
        items.append(it)
    return items


def build_aux_task_messages(item: VerifiableAuxItem) -> tuple[str, str]:
    """Render deterministic system and user prompts for a VerifiableAuxItem."""
    assert_valid_aux_item(item)
    passage_lines = [f"[{i}] {p}" for i, p in enumerate(item.korean_passage, start=1)]
    passage_block = "\n".join(passage_lines)

    if item.task_type == AuxTaskType.BILINGUAL_CONTRADICTION:
        if item.question_polarity == "error":
            sys_prompt = (
                "You are a precise Korean-to-English translation error detector.\n"
                "Read the Korean passage and the candidate English translation for the target paragraph.\n"
                "Answer YES if the candidate translation contains ANY semantic error (mistranslation, "
                "swapped subject/pronoun/speaker, polarity flip, hallucinated detail, or significant omission).\n"
                "Answer NO if the candidate translation is semantically faithful with no meaningful semantic defects.\n"
                "Reply with ONLY one word: YES or NO."
            )
        else:
            sys_prompt = (
                "You are a precise Korean-to-English translation faithfulness verifier.\n"
                "Read the Korean passage and the candidate English translation for the target paragraph.\n"
                "Answer YES if the candidate translation is semantically faithful (correct subject/speaker, "
                "polarity, idiom/word sense, and no major omissions or invented facts).\n"
                "Answer NO if it contains a mistranslation, swapped subject/pronoun, polarity flip, "
                "hallucinated detail, or significant omission.\n"
                "Reply with ONLY one word: YES or NO."
            )
        usr_prompt = (
            f"Korean Passage:\n{passage_block}\n\n"
            f"Target Paragraph: [{item.target_paragraph_index}]\n"
            f"Candidate English Translation of [{item.target_paragraph_index}]:\n"
            f"{item.candidate_english}\n\n"
            f"Question: {item.question}\n"
            "Reply with ONLY YES or NO."
        )
        return sys_prompt, usr_prompt

    ordered_keys = [k for k in ALL_MCQ_LABELS if k in item.choices]
    letters_csv = ", ".join(ordered_keys[:-1]) + f", or {ordered_keys[-1]}"

    if item.task_type in (
        AuxTaskType.HAERAE_READING,
        AuxTaskType.HAERAE_WSD,
        AuxTaskType.HAERAE_RARE_WORDS,
        AuxTaskType.KLUE_NLI,
    ):
        sys_prompt = (
            "You are an expert Korean language comprehension analyst.\n"
            f"Read the Korean prompt and options carefully and select the single best option ({letters_csv}).\n"
            f"Reply with ONLY the single option letter: {letters_csv}."
        )
        opt_lines = [f"({k}) {item.choices[k]}" for k in ordered_keys]
        context_block = "\n".join(item.korean_passage)
        usr_prompt = (
            f"{context_block}\n\n"
            f"질문: {item.question}\n\n"
            + "\n".join(opt_lines)
            + f"\n\nReply with ONLY one letter ({letters_csv})."
        )
        return sys_prompt, usr_prompt

    sys_prompt = (
        "You are an expert Korean reading-comprehension and literary analyst.\n"
        f"Read the Korean passage carefully and select the single best option ({letters_csv}).\n"
        f"Reply with ONLY the single option letter: {letters_csv}."
    )
    opt_lines = [f"{k}. {item.choices[k]}" for k in ordered_keys]
    usr_prompt = (
        f"Korean Passage:\n{passage_block}\n\n"
        f"Focus Paragraph: [{item.target_paragraph_index}]\n"
        f"Question: {item.question}\n\n"
        + "\n".join(opt_lines)
        + f"\n\nReply with ONLY one letter ({letters_csv})."
    )
    return sys_prompt, usr_prompt


def make_polarity_reversed_items(items: Sequence[VerifiableAuxItem]) -> list[VerifiableAuxItem]:
    """Create error-polarity ('Does this contain a semantic error?') mirrors of BILINGUAL_CONTRADICTION items."""
    out: list[VerifiableAuxItem] = []
    for it in items:
        if it.task_type != AuxTaskType.BILINGUAL_CONTRADICTION:
            continue
        assert_valid_aux_item(it)
        if it.question_polarity == "faithful":
            new_pol = "error"
            new_ans = "NO" if it.answer == "YES" else "YES"
            new_q = (
                f"Does the candidate English translation of Korean paragraph [{it.target_paragraph_index}] "
                "contain a semantic error (mistranslation, swapped subject/speaker, polarity flip, "
                "hallucinated detail, or significant omission)?"
            )
            new_choices = {"YES": "Contains semantic defect", "NO": "Semantically faithful"}
        else:
            new_pol = "faithful"
            new_ans = "NO" if it.answer == "YES" else "YES"
            new_q = (
                f"Is the candidate English translation semantically faithful to Korean paragraph "
                f"[{it.target_paragraph_index}]?"
            )
            new_choices = {"YES": "Semantically faithful", "NO": "Contains semantic defect"}
        out.append(
            VerifiableAuxItem(
                item_id=f"{it.item_id}__pol_{new_pol}",
                task_type=it.task_type,
                domain=it.domain,
                korean_passage=it.korean_passage,
                target_paragraph_index=it.target_paragraph_index,
                question=new_q,
                choices=new_choices,
                answer=new_ans,
                candidate_english=it.candidate_english,
                question_polarity=new_pol,
                linked_case_id=it.linked_case_id,
                linked_chunk_index=it.linked_chunk_index,
                linked_mpk4_error=it.linked_mpk4_error,
                notes=it.notes,
            )
        )
    return out


def score_counterbalanced_contradictions(
    faithful_items: Sequence[VerifiableAuxItem],
    raw_faithful: Mapping[str, str],
    error_items: Sequence[VerifiableAuxItem],
    raw_error: Mapping[str, str],
) -> dict[str, Any]:
    """Pair faithful-worded and error-worded judgments to separate real verification from YES/NO bias."""
    err_by_base: dict[str, VerifiableAuxItem] = {}
    for eit in error_items:
        base_id = eit.item_id.split("__pol_", 1)[0]
        err_by_base[base_id] = eit

    total = 0
    both_correct = 0
    yes_bias = 0  # answered YES to BOTH "is faithful?" AND "has error?"
    no_bias = 0   # answered NO to BOTH
    both_wrong = 0
    unparsed_any = 0

    err_total = err_both_ok = err_f_ok = err_e_ok = 0
    cln_total = cln_both_ok = cln_f_ok = cln_e_ok = 0
    self_err_total = self_err_both_ok = self_err_f_ok = self_err_e_ok = 0

    for fit in faithful_items:
        if fit.task_type != AuxTaskType.BILINGUAL_CONTRADICTION:
            continue
        eit = err_by_base.get(fit.item_id)
        if eit is None:
            continue
        pf = parse_aux_answer(raw_faithful.get(fit.item_id, ""), fit.task_type)
        pe = parse_aux_answer(raw_error.get(eit.item_id, ""), eit.task_type)
        total += 1
        if pf is None or pe is None:
            unparsed_any += 1
            continue

        f_ok = pf == fit.answer
        e_ok = pe == eit.answer
        if f_ok and e_ok:
            both_correct += 1
        elif pf == "YES" and pe == "YES":
            yes_bias += 1
        elif pf == "NO" and pe == "NO":
            no_bias += 1
        else:
            both_wrong += 1

        is_defect = fit.answer == "NO"  # faithful-worded gold NO == actual semantic defect
        if is_defect:
            err_total += 1
            err_f_ok += int(f_ok)
            err_e_ok += int(e_ok)
            err_both_ok += int(f_ok and e_ok)
            if fit.linked_mpk4_error is True:
                self_err_total += 1
                self_err_f_ok += int(f_ok)
                self_err_e_ok += int(e_ok)
                self_err_both_ok += int(f_ok and e_ok)
        else:
            cln_total += 1
            cln_f_ok += int(f_ok)
            cln_e_ok += int(e_ok)
            cln_both_ok += int(f_ok and e_ok)

    def _pct(num: int, den: int) -> float:
        return round(100.0 * num / max(1, den), 1)

    return {
        "n_pairs": total,
        "unparsed_pairs": unparsed_any,
        "consistent_2of2_acc_pct": _pct(both_correct, total),
        "yes_bias_rate_pct": _pct(yes_bias, total),
        "no_bias_rate_pct": _pct(no_bias, total),
        "inverted_both_wrong_pct": _pct(both_wrong, total),
        "defect_items": {
            "n": err_total,
            "faithful_wording_recall_pct": _pct(err_f_ok, err_total),
            "error_wording_recall_pct": _pct(err_e_ok, err_total),
            "consistent_2of2_recall_pct": _pct(err_both_ok, err_total),
        },
        "clean_items": {
            "n": cln_total,
            "faithful_wording_spec_pct": _pct(cln_f_ok, cln_total),
            "error_wording_spec_pct": _pct(cln_e_ok, cln_total),
            "consistent_2of2_spec_pct": _pct(cln_both_ok, cln_total),
        },
        "mpk4_self_error_items": {
            "n": self_err_total,
            "faithful_wording_recall_pct": _pct(self_err_f_ok, self_err_total),
            "error_wording_recall_pct": _pct(self_err_e_ok, self_err_total),
            "consistent_2of2_recall_pct": _pct(self_err_both_ok, self_err_total),
        },
    }


def parse_aux_answer(raw_text: str, task_type: AuxTaskType) -> str | None:
    """Deterministically extract canonical answer ('A'..'D' or 'YES'/'NO') from model output."""
    text = raw_text.strip()
    if not text:
        return None
    if task_type == AuxTaskType.BILINGUAL_CONTRADICTION:
        for pat in (_YN_EXPLICIT_RE, _YN_LEADING_RE, _YN_STANDALONE_RE):
            m = pat.search(text)
            if m:
                return m.group(1).upper()
        # Handle Korean 네/아니오 fallback just in case
        if text.startswith("아니"):
            return "NO"
        if text.startswith(("네", "예")):
            return "YES"
        return None

    for pat in (_MCQ_EXPLICIT_RE, _MCQ_LEADING_RE, _MCQ_STANDALONE_RE):
        m = pat.search(text)
        if m:
            return m.group(1).upper()
    return None


def score_aux_predictions(
    items: Sequence[VerifiableAuxItem],
    raw_outputs: Mapping[str, str],
) -> dict[str, Any]:
    """Compute exact 0/1 accuracy overall, by task type, and Knowledge-vs-Execution coupling."""
    total = 0
    correct = 0
    unparsed = 0
    by_task: dict[str, dict[str, int]] = {}

    # Track binary confusion matrix for BILINGUAL_CONTRADICTION
    yn_tp = yn_tn = yn_fp = yn_fn = 0

    # Track Knowledge-vs-Execution coupling on items linked to real MP k=4 translation errors vs passes
    on_mpk4_err = {"total": 0, "correct": 0}
    on_mpk4_ok = {"total": 0, "correct": 0}

    for it in items:
        raw = raw_outputs.get(it.item_id, "")
        pred = parse_aux_answer(raw, it.task_type)
        is_ok = pred == it.answer
        total += 1
        if is_ok:
            correct += 1
        if pred is None:
            unparsed += 1

        bucket = by_task.setdefault(it.task_type.value, {"total": 0, "correct": 0, "unparsed": 0})
        bucket["total"] += 1
        if is_ok:
            bucket["correct"] += 1
        if pred is None:
            bucket["unparsed"] += 1

        if it.task_type == AuxTaskType.BILINGUAL_CONTRADICTION and pred is not None:
            # Positive class = actual semantic defect (NO under faithful polarity, YES under error polarity)
            err_label = "YES" if it.question_polarity == "error" else "NO"
            clean_label = "NO" if it.question_polarity == "error" else "YES"
            if it.answer == err_label and pred == err_label:
                yn_tp += 1
            elif it.answer == clean_label and pred == clean_label:
                yn_tn += 1
            elif it.answer == clean_label and pred == err_label:
                yn_fp += 1
            elif it.answer == err_label and pred == clean_label:
                yn_fn += 1

        if it.linked_mpk4_error is True:
            on_mpk4_err["total"] += 1
            if is_ok:
                on_mpk4_err["correct"] += 1
        elif it.linked_mpk4_error is False:
            on_mpk4_ok["total"] += 1
            if is_ok:
                on_mpk4_ok["correct"] += 1

    task_summary = {
        k: {
            "n": v["total"],
            "correct": v["correct"],
            "accuracy_pct": round(100.0 * v["correct"] / max(1, v["total"]), 1),
            "unparsed": v["unparsed"],
        }
        for k, v in sorted(by_task.items())
    }

    yn_stats: dict[str, Any] | None = None
    if (yn_tp + yn_tn + yn_fp + yn_fn) > 0:
        err_recall = yn_tp / max(1, yn_tp + yn_fn)
        clean_spec = yn_tn / max(1, yn_tn + yn_fp)
        bal_acc = 0.5 * (err_recall + clean_spec)
        yn_stats = {
            "error_catch_recall_pct": round(100.0 * err_recall, 1),
            "clean_accept_specificity_pct": round(100.0 * clean_spec, 1),
            "balanced_accuracy_pct": round(100.0 * bal_acc, 1),
            "tp_caught_err": yn_tp,
            "fn_missed_err": yn_fn,
            "tn_accepted_clean": yn_tn,
            "fp_rejected_clean": yn_fp,
        }

    return {
        "total": total,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / max(1, total), 1),
        "unparsed": unparsed,
        "by_task": task_summary,
        "contradiction_metrics": yn_stats,
        "knowledge_vs_execution": {
            "on_mpk4_translation_error_items": {
                "n": on_mpk4_err["total"],
                "comprehension_acc_pct": (
                    round(100.0 * on_mpk4_err["correct"] / on_mpk4_err["total"], 1)
                    if on_mpk4_err["total"]
                    else None
                ),
            },
            "on_mpk4_translation_clean_items": {
                "n": on_mpk4_ok["total"],
                "comprehension_acc_pct": (
                    round(100.0 * on_mpk4_ok["correct"] / on_mpk4_ok["total"], 1)
                    if on_mpk4_ok["total"]
                    else None
                ),
            },
        },
    }
