"""Tests for 4-domain OOD eval pack builder and helper scripts."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> Any:
    path = _ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_wmt24pp_literary_doc_filters_domains_and_bad_sources() -> None:
    mod = _load_script("build_ood_eval_pack.py")
    rows = [
        {"domain": "canary", "is_bad_source": True, "source": "CANARY", "target": "CANARY"},
        {"domain": "news", "is_bad_source": False, "source": "News line", "target": "뉴스 문장"},
        {"domain": "literary", "is_bad_source": True, "source": "Bad line", "target": "나쁜 문장"},
        {"domain": "literary", "is_bad_source": False, "source": "Good story line one.", "target": "좋은 소설 첫 문장입니다."},
        {"domain": "literary", "is_bad_source": "False", "source": "Good story line two.", "target": "좋은 소설 두 번째 문장입니다."},
    ]
    doc = mod.build_wmt24pp_literary_doc(rows)
    assert doc.case_id == "ood_wmt24pp_literary"
    assert [s.raw for s in doc.segments] == ["좋은 소설 첫 문장입니다.", "좋은 소설 두 번째 문장입니다."]
    assert [s.human for s in doc.segments] == ["Good story line one.", "Good story line two."]


def test_build_aihub_drama_test_doc_strict_71382_and_dedup() -> None:
    mod = _load_script("build_ood_eval_pack.py")
    rows = [
        {"source": "71265", "ko": "일상생활 구어체 데이터는 제외되어야 합니다.", "en": "Colloquial 71265 row should be skipped."},
        {"source": "71382", "ko": "짧음", "en": "Too short."},
        {"source": "71382", "ko": "오늘 밤 성문 앞에서 기다리고 있을 거야.", "en": "Tonight I will be waiting before the castle gate."},
        {"source": "71382", "ko": "오늘 밤 성문 앞에서  기다리고 있을 거야.", "en": "Duplicate whitespace ko ignored."},
        {"source": "71382", "ko": "아직도 그날의 약속을 잊지 않고 계셨군요.", "en": "You still remembered the promise from that day."},
    ]
    doc = mod.build_aihub_drama_test_doc(rows, limit=10, seed=7)
    assert doc.case_id == "ood_aihub_drama_test"
    assert len(doc.segments) == 2
    assert all("71265" not in s.human for s in doc.segments)


def test_build_idiom_holdout_doc_skips_head_and_dedups_idioms() -> None:
    mod = _load_script("build_ood_eval_pack.py")
    rows = [
        {"source_language": "Chinese", "target_language": "English", "idiom": "zh", "sentence": "中文句子", "translate_creatively": "Chinese sentence."},
        {"source_language": "Korean", "target_language": "English", "idiom": "head_idiom", "sentence": "앞부분에 있어서 반드시 건너뛰어야 하는 문장입니다.", "translate_creatively": "Must skip head slice sentence."},
        {"source_language": "Korean", "target_language": "English", "idiom": "dup_idiom", "sentence": "제 발등을 찍고 말았다는 이야기 첫 번째입니다.", "translate_creatively": "Shot oneself in the foot story one."},
        {"source_language": "Korean", "target_language": "English", "idiom": "dup_idiom", "sentence": "제 발등을 찍고 말았다는 이야기 두 번째입니다.", "translate_creatively": "Shot oneself in the foot story two."},
        {"source_language": "Korean", "target_language": "English", "idiom": "tail_idiom", "sentence": "식은 죽 먹기처럼 쉽게 문제를 해결했습니다.", "translate_creatively": "Solved the problem like a piece of cake."},
    ]
    doc = mod.build_idiom_holdout_doc(rows, skip_head=1, limit=5)
    assert doc.case_id == "ood_idiom_holdout"
    assert len(doc.segments) == 2
    assert "반드시 건너뛰어야" not in "".join(s.raw for s in doc.segments)

    with pytest.raises(ValueError, match="did not exceed skip_head"):
        mod.build_idiom_holdout_doc(rows, skip_head=100, limit=5)


@pytest.mark.parametrize(
    "script_name",
    [
        "build_ood_eval_pack.py",
        "run_ood_gemini_eval.py",
        "run_ood_colab_eval.py",
        "run_ood_nmt_eval.py",
        "score_ood_suite.py",
    ],
)
def test_ood_scripts_syntax(script_name: str) -> None:
    src = (_ROOT / "scripts" / script_name).read_text(encoding="utf-8")
    ast.parse(src)


def test_translate_segments_in_batches_and_apply_candidates() -> None:
    mod = _load_script("run_ood_nmt_eval.py")
    build_mod = _load_script("build_ood_eval_pack.py")

    batches_seen: list[list[str]] = []

    def fake_translate(batch: list[str]) -> list[str]:
        batches_seen.append(list(batch))
        return [f" EN({item}) " for item in batch]

    out = mod.translate_segments_in_batches(["하나", "둘", "셋", "넷", "다섯"], fake_translate, batch_size=2)
    assert batches_seen == [["하나", "둘"], ["셋", "넷"], ["다섯"]]
    assert out == ["EN(하나)", "EN(둘)", "EN(셋)", "EN(넷)", "EN(다섯)"]

    with pytest.raises(ValueError, match="batch_size"):
        mod.translate_segments_in_batches(["하나"], fake_translate, batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        mod.translate_segments_in_batches(["하나"], fake_translate, batch_size=65)
    with pytest.raises(ValueError, match="returned 1 outputs"):
        mod.translate_segments_in_batches(["하나", "둘"], lambda b: ["only one"], batch_size=2)

    doc = build_mod.build_wmt24pp_literary_doc(
        [
            {"domain": "literary", "is_bad_source": False, "source": "Line 1.", "target": "첫째."},
            {"domain": "literary", "is_bad_source": False, "source": "Line 2.", "target": "둘째."},
        ]
    )
    applied = mod.apply_candidate_translations(doc, ["First.", "Second."])
    assert [s.candidate for s in applied.segments] == ["First.", "Second."]

    with pytest.raises(ValueError, match="Expected 2 translations"):
        mod.apply_candidate_translations(doc, ["Only one."])


def test_score_ood_suite_default_models_includes_nllb_floor() -> None:
    mod = _load_script("score_ood_suite.py")
    specs = dict(mod._parse_model_specs(mod.DEFAULT_MODELS))
    assert specs.get("NLLB-200-600M (MTL)") == "nllb_200_distilled_600m"
    assert specs.get("Qwen3-4B Base") == "qwen_qwen3_4b"


def test_resolve_pending_jobs_single_file_and_cache_reuse(tmp_path: Path) -> None:
    import argparse
    import sys

    sys.path.insert(0, str(_ROOT / "src"))
    from webnovel_tl import dump_jsonl

    mod = _load_script("run_ood_nmt_eval.py")
    build_mod = _load_script("build_ood_eval_pack.py")

    doc = build_mod.build_wmt24pp_literary_doc(
        [
            {"domain": "literary", "is_bad_source": False, "source": "Line 1.", "target": "첫째."},
            {"domain": "literary", "is_bad_source": False, "source": "Line 2.", "target": "둘째."},
        ]
    )
    in_path = tmp_path / "input.jsonl"
    out_path = tmp_path / "output.jsonl"
    in_path.write_text(dump_jsonl(doc), encoding="utf-8")

    with pytest.raises(ValueError, match="provided together"):
        mod.resolve_pending_jobs(
            argparse.Namespace(
                input_jsonl=str(in_path),
                output_jsonl=None,
                pack_dir=str(tmp_path),
                results_dir=str(tmp_path),
                slug="nllb",
                model_id="nllb",
                force=False,
            )
        )

    jobs = mod.resolve_pending_jobs(
        argparse.Namespace(
            input_jsonl=str(in_path),
            output_jsonl=str(out_path),
            pack_dir=str(tmp_path),
            results_dir=str(tmp_path),
            slug="nllb",
            model_id="nllb",
            force=False,
        )
    )
    assert len(jobs) == 1
    assert jobs[0][0] == doc.case_id
    assert jobs[0][2] == out_path

    # Existing output with matching segment count is reused unless --force is set.
    out_path.write_text(dump_jsonl(mod.apply_candidate_translations(doc, ["A", "B"])), encoding="utf-8")
    assert (
        mod.resolve_pending_jobs(
            argparse.Namespace(
                input_jsonl=str(in_path),
                output_jsonl=str(out_path),
                pack_dir=str(tmp_path),
                results_dir=str(tmp_path),
                slug="nllb",
                model_id="nllb",
                force=False,
            )
        )
        == []
    )
    forced = mod.resolve_pending_jobs(
        argparse.Namespace(
            input_jsonl=str(in_path),
            output_jsonl=str(out_path),
            pack_dir=str(tmp_path),
            results_dir=str(tmp_path),
            slug="nllb",
            model_id="nllb",
            force=True,
        )
    )
    assert len(forced) == 1
