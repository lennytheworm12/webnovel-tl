"""Unit tests for Phase 1 MQM error-span grounding, corruption calibration, and verifiable aux tasks."""

from __future__ import annotations

import pytest

from webnovel_tl.aux_tasks import (
    AuxTaskType,
    VerifiableAuxItem,
    build_aux_task_messages,
    dump_aux_items_jsonl,
    load_aux_items_jsonl,
    parse_aux_answer,
    score_aux_predictions,
    verify_aux_item,
)
from webnovel_tl.mqm import (
    CorruptionChallengeItem,
    CorruptionType,
    MQMCategory,
    MQMErrorSpan,
    MQMSeverity,
    build_mqm_audit_prompt,
    evaluate_judge_calibration,
    parse_mqm_audit_response,
    verify_and_score_mqm_spans,
    verify_corruption_item,
)


def test_mqm_grounding_drops_hallucinated_source_spans() -> None:
    src = ["남편이 쉴 때 같이 산책해요.", "날씨가 참 좋네요."]
    tr = ["When I have time off, we walk together.", "The weather is really nice."]
    spans = [
        MQMErrorSpan(1, MQMCategory.SUBJECT_PRONOUN, MQMSeverity.CRITICAL, "남편이 쉴 때", "When I have time off"),
        # Ungrounded Korean substring not present in paragraph 2 -> MUST be dropped
        MQMErrorSpan(2, MQMCategory.MISTRANSLATION, MQMSeverity.CRITICAL, "없는 구절", "hallucinated"),
        # Out-of-range paragraph -> MUST be dropped
        MQMErrorSpan(3, MQMCategory.OMISSION, MQMSeverity.MAJOR, "날씨", ""),
    ]
    rep = verify_and_score_mqm_spans(
        case_id="demo",
        chunk_index=0,
        source_paragraphs=src,
        translation_paragraphs=tr,
        candidate_errors=spans,
    )
    assert len(rep.errors) == 1
    assert rep.ungrounded_dropped == 2
    assert rep.critical_count == 1
    assert rep.raw_penalty == 10.0
    # Normalized to 10-para scale: 10.0 * (10/2) = 50.0 -> mqm_score = 50.0
    assert rep.mqm_score == 50.0


def test_mqm_prompt_parse_and_corruption_calibration() -> None:
    sys_p, usr_p = build_mqm_audit_prompt(["그는 웃었다."], ["He cried."])
    assert "GROUNDING RULE" in sys_p
    assert "[1] 그는 웃었다." in usr_p

    parsed = parse_mqm_audit_response(
        '```json\n{"errors": [{"paragraph_index": 1, "category": "mistranslation", "severity": "critical", '
        '"source_ko": "웃었다", "translation_en": "cried", "explanation": "Opposite verb"}]}\n```'
    )
    assert len(parsed) == 1
    assert parsed[0].category == MQMCategory.MISTRANSLATION

    it1 = CorruptionChallengeItem(
        item_id="c1",
        domain="dialogue",
        corruption_type=CorruptionType.SUBJECT_FLIP,
        corrupted_paragraph_index=1,
        source_paragraphs=("남편이 쉴 때 산책해요.", "좋네요."),
        clean_paragraphs=("When my husband has time off, we take walks.", "Sounds nice."),
        corrupted_paragraphs=("When I have time off, we take walks.", "Sounds nice."),
    )
    it2 = CorruptionChallengeItem(
        item_id="c2",
        domain="literary",
        corruption_type=CorruptionType.POLARITY_INVERSION,
        corrupted_paragraph_index=2,
        source_paragraphs=("문을 열었다.", "낳을 생각이 없어요."),
        clean_paragraphs=("He opened the door.", "I don't plan on having kids."),
        corrupted_paragraphs=("He opened the door.", "I definitely plan on having kids."),
    )
    assert verify_corruption_item(it1) == []
    assert verify_corruption_item(it2) == []

    cal = evaluate_judge_calibration(
        [it1, it2],
        clean_scores=[100.0, 95.0],
        corrupted_scores=[50.0, 95.0],
        corrupted_flagged_paragraphs=[[1], [1]],
    )
    assert cal["corrupted_items"] == 2
    assert cal["detection_rate_pct"] == 50.0
    assert cal["tie_rate_pct"] == 50.0
    assert cal["localization_recall_pct"] == 50.0


def test_verifiable_aux_ir_parsing_and_knowledge_vs_execution_scoring() -> None:
    mcq = VerifiableAuxItem(
        item_id="aux_1",
        task_type=AuxTaskType.COREFERENCE_QA,
        domain="dialogue",
        korean_passage=("남편이 쉴 때 같이 산책해요.",),
        target_paragraph_index=1,
        question="Who has time off in [1]?",
        choices={"A": "The narrator", "B": "The narrator's husband", "C": "A friend", "D": "A coworker"},
        answer="B",
        linked_case_id="u1",
        linked_chunk_index=0,
        linked_mpk4_error=True,
    )
    yn_no = VerifiableAuxItem(
        item_id="aux_2",
        task_type=AuxTaskType.BILINGUAL_CONTRADICTION,
        domain="dialogue",
        korean_passage=("남편이 쉴 때 같이 산책해요.",),
        target_paragraph_index=1,
        question="Is the English translation semantically faithful to [1]?",
        choices={"YES": "Faithful", "NO": "Contains semantic error"},
        answer="NO",
        candidate_english="When I have time off, we walk together.",
        linked_case_id="u1",
        linked_chunk_index=0,
        linked_mpk4_error=True,
    )
    yn_yes = VerifiableAuxItem(
        item_id="aux_3",
        task_type=AuxTaskType.BILINGUAL_CONTRADICTION,
        domain="dialogue",
        korean_passage=("남편이 쉴 때 같이 산책해요.",),
        target_paragraph_index=1,
        question="Is the English translation semantically faithful to [1]?",
        choices={"YES": "Faithful", "NO": "Contains semantic error"},
        answer="YES",
        candidate_english="When my husband has time off, we walk together.",
        linked_case_id="u1",
        linked_chunk_index=0,
        linked_mpk4_error=False,
    )
    for it in (mcq, yn_no, yn_yes):
        assert verify_aux_item(it) == []
        sys_p, usr_p = build_aux_task_messages(it)
        assert "[1] 남편이 쉴 때" in usr_p and sys_p

    # Round-trip JSONL
    loaded = load_aux_items_jsonl(dump_aux_items_jsonl([mcq, yn_no, yn_yes]))
    assert len(loaded) == 3

    # Deterministic answer parser edge cases
    assert parse_aux_answer("B", AuxTaskType.COREFERENCE_QA) == "B"
    assert parse_aux_answer("Answer: (C).", AuxTaskType.WORD_SENSE_IDIOM) == "C"
    assert parse_aux_answer("NO — subject flipped", AuxTaskType.BILINGUAL_CONTRADICTION) == "NO"
    assert parse_aux_answer("Verdict: YES", AuxTaskType.BILINGUAL_CONTRADICTION) == "YES"
    assert parse_aux_answer("", AuxTaskType.COREFERENCE_QA) is None

    # Score predictions: model gets MCQ right (knows Korean!) & catches contradiction NO, accepts YES
    summary = score_aux_predictions(
        loaded,
        {"aux_1": "B.", "aux_2": "NO", "aux_3": "YES"},
    )
    assert summary["accuracy_pct"] == 100.0
    assert summary["contradiction_metrics"]["balanced_accuracy_pct"] == 100.0
    assert summary["knowledge_vs_execution"]["on_mpk4_translation_error_items"]["comprehension_acc_pct"] == 100.0


def test_eval_aux_tasks_colab_prompt_rendering():
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import eval_aux_tasks_colab as mod

    class _FakeTok:
        bos_token = "<bos>"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return f"<bos>think={enable_thinking}|{messages[0]['role']}|{messages[1]['content'][:20]}"

    it = VerifiableAuxItem(
        item_id="render_1",
        task_type=AuxTaskType.COREFERENCE_QA,
        domain="ko_1930_novel",
        korean_passage=("그가 문을 열었다.",),
        target_paragraph_index=1,
        question="Who opened the door?",
        choices={"A": "He", "B": "She", "C": "The child", "D": "Nobody"},
        answer="A",
    )
    rendered = mod.render_aux_prompt_text(_FakeTok(), it, enable_thinking=False)
    assert "think=False" in rendered
    assert mod._should_add_special_tokens(rendered, "<bos>") is False
    groups = mod._group_indices_by_length([10, 50, 20, 40], batch_size=2)
    assert len(groups) == 2 and sum(len(g) for g in groups) == 4


def test_polarity_counterbalance_and_suite_a_mcq():
    from webnovel_tl.aux_tasks import (
        make_polarity_reversed_items,
        score_counterbalanced_contradictions,
    )

    # 1. Polarity-reversed bilingual contradiction catches YES-bias cleanly
    f_err = VerifiableAuxItem(
        item_id="c_err",
        task_type=AuxTaskType.BILINGUAL_CONTRADICTION,
        domain="dialogue",
        korean_passage=("남편이 쉴 때 같이 산책해요.",),
        target_paragraph_index=1,
        question="Is the translation faithful?",
        choices={"YES": "Faithful", "NO": "Defect"},
        answer="NO",
        candidate_english="When I rest, we walk.",
        linked_mpk4_error=True,
    )
    f_cln = VerifiableAuxItem(
        item_id="c_cln",
        task_type=AuxTaskType.BILINGUAL_CONTRADICTION,
        domain="dialogue",
        korean_passage=("남편이 쉴 때 같이 산책해요.",),
        target_paragraph_index=1,
        question="Is the translation faithful?",
        choices={"YES": "Faithful", "NO": "Defect"},
        answer="YES",
        candidate_english="When my husband rests, we walk.",
        linked_mpk4_error=False,
    )
    rev = make_polarity_reversed_items([f_err, f_cln])
    assert len(rev) == 2
    assert rev[0].question_polarity == "error" and rev[0].answer == "YES"
    assert rev[1].question_polarity == "error" and rev[1].answer == "NO"

    # Pure YES-bias model says YES to every question -> 0% consistent 2/2, 100% yes_bias!
    cb_yes = score_counterbalanced_contradictions(
        [f_err, f_cln],
        {"c_err": "YES", "c_cln": "YES"},
        rev,
        {rev[0].item_id: "YES", rev[1].item_id: "YES"},
    )
    assert cb_yes["consistent_2of2_acc_pct"] == 0.0
    assert cb_yes["yes_bias_rate_pct"] == 100.0
    assert cb_yes["defect_items"]["consistent_2of2_recall_pct"] == 0.0

    # True discriminator gets 100% consistent 2/2!
    cb_ok = score_counterbalanced_contradictions(
        [f_err, f_cln],
        {"c_err": "NO", "c_cln": "YES"},
        rev,
        {rev[0].item_id: "YES", rev[1].item_id: "NO"},
    )
    assert cb_ok["consistent_2of2_acc_pct"] == 100.0
    assert cb_ok["yes_bias_rate_pct"] == 0.0
    assert cb_ok["mpk4_self_error_items"]["consistent_2of2_recall_pct"] == 100.0

    # 2. 5-way HAERAE and 3-way KLUE-NLI items validate & parse A..E cleanly
    haerae = VerifiableAuxItem(
        item_id="hr_1",
        task_type=AuxTaskType.HAERAE_READING,
        domain="haerae",
        korean_passage=("짧은 한국어 지문입니다.",),
        target_paragraph_index=1,
        question="가장 적절한 것은?",
        choices={"A": "가", "B": "나", "C": "다", "D": "라", "E": "마"},
        answer="E",
    )
    nli = VerifiableAuxItem(
        item_id="nli_1",
        task_type=AuxTaskType.KLUE_NLI,
        domain="klue_nli",
        korean_passage=("전제: 비가 온다.\n가설: 날씨가 맑다.",),
        target_paragraph_index=1,
        question="전제와 가설의 관계는?",
        choices={"A": "함의 (Entailment)", "B": "중립 (Neutral)", "C": "모순 (Contradiction)"},
        answer="C",
    )
    for it in (haerae, nli):
        assert verify_aux_item(it) == []
        sys_p, usr_p = build_aux_task_messages(it)
        assert "(A)" in usr_p and sys_p
    assert parse_aux_answer("(E)", AuxTaskType.HAERAE_READING) == "E"
    assert parse_aux_answer("정답: C", AuxTaskType.KLUE_NLI) == "C"


def test_build_phase15_parsers():
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import build_phase15_eval as b15

    hr_row = {
        "query": "다음 지문을 읽고 답하시오.\n### 질문:\n주제는?\n### 선택지:\n(A) 가\n(B) 나\n(C) 다\n(D) 라\n(E) 마\n### 정답:",
        "options": "['가', '나', '다', '라', '마']",
        "answer": "(D)",
    }
    it_hr = b15.parse_haerae_row(hr_row, item_id="hr_t1", task_type=AuxTaskType.HAERAE_READING, domain="haerae")
    assert it_hr is not None
    assert it_hr.answer == "D"
    assert "### 선택지" not in it_hr.korean_passage[0]
    assert set(it_hr.choices.keys()) == {"A", "B", "C", "D", "E"}

    nli_row = {"guid": "g1", "source": "news", "premise": "비가 온다.", "hypothesis": "맑다.", "label": 2}
    it_nli = b15.parse_klue_nli_row(nli_row, item_id="nli_t1")
    assert it_nli is not None
    assert it_nli.answer == "C"
    assert it_nli.task_type == AuxTaskType.KLUE_NLI


def test_auxiliary_sft_example_roundtrip():
    from webnovel_tl.dataset import SFTExample, dump_sft_jsonl, load_sft_jsonl, verify_sft_example

    aux_ex = SFTExample(
        example_id="p2_aux_001",
        source="phase2_pillar2_verif",
        system_prompt="You are a Korean-to-English error detector.",
        user_prompt="Korean: 남편이 쉴 때\nEnglish: When I rest",
        assistant_response="Verdict: YES\nDefect: subject_swap | Source: 남편이 -> Swapped husband with narrator.",
        paragraph_count=0,
        active_glossary_count=0,
        task_kind="auxiliary",
    )
    assert verify_sft_example(aux_ex) == []
    loaded = load_sft_jsonl(dump_sft_jsonl([aux_ex]))
    assert loaded == (aux_ex,)

    # Translation examples still reject unnumbered Hangul responses as before
    bad_tr = SFTExample(
        example_id="bad_tr_001",
        source="test",
        system_prompt="Translate.",
        user_prompt="[1] 안녕",
        assistant_response="안녕",
        paragraph_count=1,
        active_glossary_count=0,
        task_kind="translation",
    )
    assert verify_sft_example(bad_tr)
