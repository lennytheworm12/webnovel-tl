"""Tests for webnovel_tl.translate chunking, context prompts, parsing, and HTTP backend."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from webnovel_tl.ir import ComparisonDocument, GlossaryEntry, SegmentPair, SourceLang
from webnovel_tl.translate import (
    OpenAICompatibleBackend,
    TranslateConfig,
    TranslationBackendError,
    build_refinement_messages,
    build_translation_messages,
    chunk_paragraphs,
    collect_draft_issues,
    filter_active_glossary,
    parse_numbered_translation,
    translate_chapters,
    translate_document,
    translate_paragraphs,
)


def test_chunk_paragraphs_boundaries_and_oversized() -> None:
    assert chunk_paragraphs([]) == []
    chunks = chunk_paragraphs(["aaaa", "bbbb", "cccccccccc", "dd"], max_chars=9, max_paragraphs=3)
    assert chunks == [
        (0, ("aaaa", "bbbb")),
        (2, ("cccccccccc",)),
        (3, ("dd",)),
    ]
    with pytest.raises(ValueError):
        chunk_paragraphs(["a"], max_chars=0)
    with pytest.raises(ValueError):
        chunk_paragraphs(["a"], max_paragraphs=0)


def test_filter_active_glossary() -> None:
    glossary = (
        GlossaryEntry(source="마탑", target="Magic Tower"),
        GlossaryEntry(source="상태창", target="Status Window"),
        GlossaryEntry(source="표국", target="escort agency"),
    )
    active = filter_active_glossary(glossary, ["마탑으로 갔다.", "상태창을 열었다."])
    assert [e.source for e in active] == ["마탑", "상태창"]


def test_build_translation_messages_includes_context_sections() -> None:
    system_prompt, user_prompt = build_translation_messages(
        ["첫 문장.", "둘째 문장."],
        active_glossary=(GlossaryEntry(source="마탑", target="Magic Tower", notes="HQ"),),
        prev_summary="Do-jin arrived in town.",
        rolling_tail=["He knocked on the door."],
        source_lang=SourceLang.KO,
        genre="fantasy",
    )
    assert "Korean-to-English" in system_prompt
    assert "[1] through [2]" in system_prompt
    assert "Genre: fantasy" in user_prompt
    assert "Do-jin arrived in town." in user_prompt
    assert "마탑 -> Magic Tower (HQ)" in user_prompt
    assert "He knocked on the door." in user_prompt
    assert "[1] 첫 문장.\n[2] 둘째 문장." in user_prompt
    assert "Keep internal reasoning concise" not in system_prompt

    concise_prompt, _ = build_translation_messages(
        ["첫 문장."],
        concise_thinking_hint=True,
    )
    assert "Keep internal reasoning concise (under ~150 words)" in concise_prompt


@pytest.mark.parametrize(
    ("name", "raw_output", "expected_count", "expected_lines", "expect_warning"),
    [
        (
            "clean_numbered",
            "[1] First line.\n[2] Second line.",
            2,
            ("First line.", "Second line."),
            False,
        ),
        (
            "think_block_and_fences",
            "<think>internal reasoning</think>\n```text\n[1] Alpha.\n[2] Beta.\n```",
            2,
            ("Alpha.", "Beta."),
            False,
        ),
        (
            "preopened_think_closing_tag",
            "reasoning step\n</think>\n[1] Alpha.\n[2] Beta.",
            2,
            ("Alpha.", "Beta."),
            False,
        ),
        (
            "unclosed_think_stripped",
            "<think>cut off mid-thought",
            2,
            ("", ""),
            True,
        ),
        (
            "gemma4_channel_thought_block",
            "<|channel>thought\nSpeakers: calm.\n<channel|>[1] Alpha.\n[2] Beta.",
            2,
            ("Alpha.", "Beta."),
            False,
        ),
        (
            "gemma4_preopened_channel_close",
            "reasoning step\n<channel|>[1] Alpha.\n[2] Beta.",
            2,
            ("Alpha.", "Beta."),
            False,
        ),
        (
            "gemma4_unclosed_channel_thought",
            "<|channel>thought\ncut off mid-thought",
            2,
            ("", ""),
            True,
        ),
        (
            "multiline_continuation",
            "[1] First part\ncontinued here.\n[2] Second line.",
            2,
            ("First part continued here.", "Second line."),
            False,
        ),
        (
            "short_fallback_pads_empty",
            "Only one unnumbered line.",
            2,
            ("Only one unnumbered line.", ""),
            True,
        ),
        (
            "extra_lines_merged",
            "Line one.\nLine two.\nLine three.",
            2,
            ("Line one.", "Line two. Line three."),
            True,
        ),
        (
            "preamble_before_complete_numbered",
            "Here is the revised translation:\n[1] Alpha.\n[2] Beta.",
            2,
            ("Alpha.", "Beta."),
            False,
        ),
        (
            "duplicate_key_triggers_warning",
            "[1] First.\n[1] Dup.\n[2] Second.",
            2,
            ("First.", "Dup. Second."),
            True,
        ),
    ],
)
def test_parse_numbered_translation(
    name: str,
    raw_output: str,
    expected_count: int,
    expected_lines: tuple[str, ...],
    expect_warning: bool,
) -> None:
    lines, warnings = parse_numbered_translation(raw_output, expected_count)
    assert lines == expected_lines, name
    assert bool(warnings) is expect_warning, name


class _RecordingBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        count = sum(1 for line in user_prompt.splitlines() if line.startswith("["))
        return "\n".join(f"[{i}] Translated {len(self.calls)}-{i}" for i in range(1, count + 1))


def test_translate_paragraphs_passes_rolling_tail_and_filtered_glossary() -> None:
    backend = _RecordingBackend()
    glossary = (
        GlossaryEntry(source="마탑", target="Magic Tower"),
        GlossaryEntry(source="표국", target="escort agency"),
    )
    res = translate_paragraphs(
        ["마탑 앞이다.", "표국에 갔다.", "끝났다."],
        backend,
        glossary=glossary,
        prev_summary="Summary text",
        config=TranslateConfig(
            max_chunk_chars=50, max_chunk_paragraphs=2, rolling_tail_paragraphs=2
        ),
    )
    assert res.chunk_count == 2
    assert res.warnings == ()
    assert res.translations == ("Translated 1-1", "Translated 1-2", "Translated 2-1")
    _, user1 = backend.calls[0]
    _, user2 = backend.calls[1]
    assert "마탑 -> Magic Tower" in user1
    assert "표국 -> escort agency" in user1
    assert "Active Glossary" not in user2
    assert "Translated 1-1\nTranslated 1-2" in user2


def test_translate_document_populates_candidate() -> None:
    doc = ComparisonDocument(
        case_id="doc_tl",
        source_lang=SourceLang.KO,
        genre="murim",
        glossary=(GlossaryEntry(source="무림맹", target="Murim Alliance"),),
        segments=(SegmentPair(index=0, raw="무림맹이다.", human="It is the Murim Alliance."),),
    )
    updated, res = translate_document(doc, _RecordingBackend())
    assert res.chunk_count == 1
    assert updated.segments[0].candidate == "Translated 1-1"
    assert updated.segments[0].human == "It is the Murim Alliance."


def test_openai_compatible_backend_happy_retry_and_error() -> None:
    recorded_requests: list[dict[str, Any]] = []
    responses: list[tuple[int, dict[str, Any]]] = [
        (503, {"error": "overloaded"}),
        (200, {"choices": [{"message": {"content": "[1] Clean translation."}}]}),
        (400, {"error": "bad request"}),
    ]

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            recorded_requests.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": json.loads(raw_body),
                }
            )
            status, payload = responses.pop(0)
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}/v1"
        sleeps: list[float] = []
        backend = OpenAICompatibleBackend(
            base_url,
            "qwen-test",
            api_key="secret-token",
            max_retries=2,
            backoff_base_s=0.25,
            sleep_fn=sleeps.append,
        )

        # First call hits 503 then retries to 200
        out = backend.complete("sys", "usr")
        assert out == "[1] Clean translation."
        assert sleeps == [0.25]
        assert recorded_requests[0]["path"] == "/v1/chat/completions"
        assert recorded_requests[0]["auth"] == "Bearer secret-token"
        assert recorded_requests[0]["body"]["model"] == "qwen-test"

        # Next call hits 400 -> non-transient, fails fast without retry
        with pytest.raises(TranslationBackendError) as exc_info:
            backend.complete("sys", "usr")
        assert exc_info.value.status_code == 400
        assert len(recorded_requests) == 3
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_translate_chapters_carries_cross_chapter_rolling_tail() -> None:
    backend = _RecordingBackend()
    cfg = TranslateConfig(max_chunk_chars=200, max_chunk_paragraphs=2, rolling_tail_paragraphs=2)
    results = translate_chapters(
        [
            ("ch1", ["첫 문단.", "둘째 문단.", "셋째 문단."]),
            ("ch2", ["넷째 문단."]),
        ],
        backend,
        config=cfg,
        initial_rolling_tail=("Prior prologue line.",),
    )
    assert [cid for cid, _ in results] == ["ch1", "ch2"]
    assert results[0][1].translations == ("Translated 1-1", "Translated 1-2", "Translated 2-1")
    assert results[1][1].translations == ("Translated 3-1",)
    # Chapter 1 chunk 0 received initial_rolling_tail
    assert "Prior prologue line." in backend.calls[0][1]
    # Chapter 2 chunk 0 received last 2 lines carried from Chapter 1
    assert "Translated 1-2\nTranslated 2-1" in backend.calls[2][1]


def test_collect_draft_issues_and_build_refinement_messages() -> None:
    glossary = (GlossaryEntry(source="강철호", target="Kang Cheolho", notes="male"),)
    assert (
        collect_draft_issues(
            ["강철호가 검을 들었다."],
            ["Kang Cheolho raised his sword."],
            glossary,
        )
        == ()
    )

    raws = [
        "강철호가 말했다.",
        "서 할아버지가 고개를 끄덕였다.",
    ]
    bad_drafts = [
        '"Yes, I opened it in 마탑.',
        "Mr. Seo nodded and I smiled.",
    ]
    issues = collect_draft_issues(raws, bad_drafts, glossary, prev_tail=("He waited outside.",))
    joined = "\n".join(issues)
    assert "Missing glossary target" in joined
    assert "Untranslated Korean or CJK" in joined
    assert "Restore respectful elder address" in joined
    assert "Balance quotation marks" in joined
    assert "Keep narration in 3rd-person" in joined

    sys_msg, user_msg = build_refinement_messages(
        raws,
        bad_drafts,
        active_glossary=glossary,
        prev_summary="Forge at night.",
        rolling_tail=("He waited outside.",),
        genre="murim",
        concise_thinking_hint=True,
        draft_issues=issues,
    )
    assert "Zero Omissions" in sys_msg
    assert "Keep internal reasoning concise" in sys_msg
    assert "Source Paragraphs:" in user_msg
    assert "Draft Translation:" in user_msg
    assert "Automated Checks Flagged in Draft:" in user_msg
    assert "강철호 -> Kang Cheolho (male)" in user_msg


def test_translate_paragraphs_enable_refine_dual_backend_and_fallback() -> None:
    class _FixedBackend:
        def __init__(self, responses: list[str]) -> None:
            self.responses = list(responses)
            self.calls: list[tuple[str, str]] = []

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            self.calls.append((system_prompt, user_prompt))
            return self.responses.pop(0)

    draft_be = _FixedBackend(
        [
            "[1] Mr. Seo waited.\n[2] He sighed.",
            "[1] Unrefined chunk two.",
        ]
    )
    refine_be = _FixedBackend(
        [
            "[1] Elder Seo waited calmly by the gate.\n[2] He exhaled slowly.",
            "Malformed unnumbered line only.",
        ]
    )
    cfg = TranslateConfig(
        max_chunk_chars=200,
        max_chunk_paragraphs=2,
        rolling_tail_paragraphs=2,
        enable_refine=True,
    )
    res = translate_paragraphs(
        ["서 할아버지가 기다렸다.", "그는 한숨을 쉬었다.", "둘째 청크다."],
        draft_be,
        config=cfg,
        refine_backend=refine_be,
    )
    assert res.chunk_count == 2
    assert res.translations == (
        "Elder Seo waited calmly by the gate.",
        "He exhaled slowly.",
        "Unrefined chunk two.",
    )
    assert len(res.warnings) == 1
    assert "refine fallback" in res.warnings[0]
    assert "Restore respectful elder address" in refine_be.calls[0][1]
    assert "Draft Translation:\n[1] Mr. Seo waited.\n[2] He sighed." in refine_be.calls[0][1]
    # Next chunk draft prompt receives refined rolling tail, not stale unrefined draft
    assert "Elder Seo waited calmly by the gate.\nHe exhaled slowly." in draft_be.calls[1][1]


def test_translate_paragraphs_separates_draft_and_refine_concise_hints() -> None:
    class _EchoOnce:
        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.calls: list[tuple[str, str]] = []

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            self.calls.append((system_prompt, user_prompt))
            return self.reply

    draft_be = _EchoOnce("[1] Draft line.")
    refine_be = _EchoOnce("[1] Refined line.")
    cfg = TranslateConfig(
        concise_thinking_hint=True,
        enable_refine=True,
        refine_concise_thinking_hint=False,
    )
    res = translate_paragraphs(["첫 문장."], draft_be, config=cfg, refine_backend=refine_be)
    assert res.translations == ("Refined line.",)
    assert res.warnings == ()
    assert "Keep internal reasoning concise" in draft_be.calls[0][0]
    assert "Keep internal reasoning concise" not in refine_be.calls[0][0]


def test_openai_compatible_backend_thinking_payload_and_reasoning_content() -> None:
    recorded_bodies: list[dict[str, Any]] = []
    responses: list[dict[str, Any]] = [
        {
            "choices": [
                {
                    "message": {
                        "content": "[1] Clean translation.",
                        "reasoning_content": "Internal reasoning trace.",
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "reasoning_content": "Ran out of tokens while thinking.",
                    }
                }
            ]
        },
    ]

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            recorded_bodies.append(json.loads(self.rfile.read(length).decode("utf-8")))
            encoded = json.dumps(responses.pop(0)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        backend = OpenAICompatibleBackend(
            f"http://127.0.0.1:{server.server_port}/v1",
            "qwen3-8b-v6",
            temperature=0.6,
            top_p=0.95,
            max_tokens=3072,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": True},
                "model": "should-not-override",
            },
        )
        assert backend.complete("sys", "usr") == "[1] Clean translation."
        assert recorded_bodies[0]["model"] == "qwen3-8b-v6"
        assert recorded_bodies[0]["top_p"] == 0.95
        assert recorded_bodies[0]["max_tokens"] == 3072
        assert recorded_bodies[0]["chat_template_kwargs"] == {"enable_thinking": True}

        assert backend.complete("sys", "usr") == ""
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_translate_paragraphs_isolate_boundary_swaps_retranslates_only_flagged_lines() -> None:
    ko_lines = [
        "갑자기 총소리가 대기를 가득 채웠고 괴물은 쓰러졌다. 어둠이 모두 사라졌다. 케일이 소총을 들고 서서 숨을 쉬고 있었다.",
        '"가장 이상한 점프였어." 케일은 거칠게 숨을 내쉬었다. 그의 눈은 검게 빛났고 기운이 감돌았다. 갑옷의 색이 돌아왔고 눈도 노란색으로 돌아왔다.',
        "그들은 조용히 복도를 따라 걸어갔다.",
    ]

    class _SwapThenIsolateBackend:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []
            self._replies = [
                (
                    "[1] Suddenly gunfire filled the air and the monster collapsed. The darkness vanished completely. "
                    "Standing over the creature was Kael, his chest heaving. For some reason his eyes gleamed dark "
                    "and a shadowy aura clung to him. Yet as he spoke, color returned to his armor and his eyes turned yellow.\n"
                    '[2] "That was the strangest jump." Kael exhaled.\n'
                    "[3] They walked quietly down the corridor."
                ),
                "[1] Suddenly gunfire filled the air and the monster collapsed. The darkness vanished. Kael stood holding his rifle, breathing heavily.",
                '[1] "That was the strangest jump," Kael exhaled harshly. His eyes gleamed dark as an aura clung to him. Color returned to his armor and his eyes turned yellow.',
            ]

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            self.calls.append((system_prompt, user_prompt))
            return self._replies.pop(0)

    be = _SwapThenIsolateBackend()
    cfg = TranslateConfig(
        max_chunk_chars=2000,
        max_chunk_paragraphs=6,
        rolling_tail_paragraphs=2,
        isolate_boundary_swaps=True,
    )
    res = translate_paragraphs(ko_lines, be, config=cfg)
    assert res.isolated_swap_lines == 2
    assert res.repaired_chunks == 0
    assert len(be.calls) == 3  # 1 chunk draft + 2 single-line isolated calls (line 3 untouched)
    assert res.translations[2] == "They walked quietly down the corridor."
    assert "shadowy aura" not in res.translations[0]
    assert "eyes turned yellow" in res.translations[1]
    # Second isolated call receives the freshly fixed first line in rolling tail
    assert "Kael stood holding his rifle" in be.calls[2][1]


def test_translate_paragraphs_repair_on_issues_targeted_and_monotonic() -> None:
    glossary = (GlossaryEntry(source="서연", target="Seoyeon", notes="female protagonist"),)

    class _ScriptedBackend:
        def __init__(self, replies: list[str]) -> None:
            self.replies = list(replies)
            self.calls: list[tuple[str, str]] = []

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            self.calls.append((system_prompt, user_prompt))
            return self.replies.pop(0)

    # Chunk 1: clean -> 0 repair calls. Chunk 2: missing glossary 'Seoyeon' -> repaired & accepted.
    # Chunk 3: explicit male pronoun flipped -> bad repair doesn't fix it -> rejected cleanly!
    be = _ScriptedBackend(
        [
            "[1] Minho opened the wooden door calmly.",
            "[1] Seizing the opening, she struck the enemy's wrist.",
            "[1] Seizing the opening, Seoyeon struck the enemy's wrist.",
            "[1] What she saw inside was unusual.",
            "[1] What she witnessed inside was unusual.",
        ]
    )
    cfg = TranslateConfig(
        max_chunk_chars=200,
        max_chunk_paragraphs=1,
        rolling_tail_paragraphs=1,
        repair_on_issues=True,
    )
    res = translate_paragraphs(
        [
            "민호가 차분히 나무 문을 열었다.",
            "빈틈을 파고든 서연이 적의 손목을 쳐냈다.",
            "그가 방에서 본 광경은 특이했다.",
        ],
        be,
        glossary=glossary,
        config=cfg,
    )
    assert len(be.calls) == 5  # 3 drafts + 2 targeted repairs (chunk 1 skipped!)
    assert res.repaired_chunks == 1
    assert res.translations[0] == "Minho opened the wooden door calmly."
    assert res.translations[1] == "Seizing the opening, Seoyeon struck the enemy's wrist."
    assert res.translations[2] == "What she saw inside was unusual."  # non-improving repair rejected
    assert "Missing glossary target: render '서연' verbatim as 'Seoyeon'" in be.calls[2][1]
    assert "explicit Korean pronoun" in be.calls[4][1]


def test_translate_paragraphs_batch_mode_supports_isolation_and_repair() -> None:
    glossary = (GlossaryEntry(source="서연", target="Seoyeon", notes="female"),)

    class _BatchBackend:
        def __init__(self) -> None:
            self.batch_calls = 0
            self.single_calls: list[str] = []

        def complete_batch(self, prompts: Sequence[tuple[str, str]]) -> list[str]:
            self.batch_calls += 1
            return [
                "[1] Clean first chunk.",
                "[1] She stepped forward quietly.",  # missing glossary Seoyeon
            ]

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            self.single_calls.append(user_prompt)
            return "[1] Seoyeon stepped forward quietly."

    be = _BatchBackend()
    cfg = TranslateConfig(
        max_chunk_chars=200,
        max_chunk_paragraphs=1,
        rolling_tail_paragraphs=0,
        repair_on_issues=True,
        isolate_boundary_swaps=True,
    )
    res = translate_paragraphs(
        ["첫 문장이다.", "서연이 조용히 앞으로 나섰다."],
        be,
        glossary=glossary,
        config=cfg,
    )
    assert be.batch_calls == 1
    assert len(be.single_calls) == 1  # only chunk 2 repaired
    assert res.repaired_chunks == 1
    assert res.translations == ("Clean first chunk.", "Seoyeon stepped forward quietly.")


def test_translate_paragraphs_bidirectional_lookahead_context() -> None:
    class _RecordingBackend:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            self.prompts.append(user_prompt)
            # Extract count of [k] lines in Source Paragraphs
            src_block = user_prompt.split("Source Paragraphs:\n", 1)[1]
            src_block = src_block.split("\n\nUpcoming Source Context", 1)[0]
            n = len([ln for ln in src_block.splitlines() if ln.strip()])
            return "\n".join(f"[{i}] Line {i}." for i in range(1, n + 1))

    paras = [
        "문을 열었다.",
        "아무 말 없이 안으로 들어왔다.",
        "누나는 피곤해 보였다.",
        "식탁 위에 차가운 국이 놓여 있었다.",
        "나는 조용히 의자를 당겼다.",
    ]
    be = _RecordingBackend()
    cfg = TranslateConfig(
        max_chunk_chars=200,
        max_chunk_paragraphs=2,
        rolling_tail_paragraphs=2,
        lookahead_paragraphs=2,
    )
    res = translate_paragraphs(paras, be, config=cfg)
    assert res.chunk_count == 3
    assert len(res.translations) == 5
    # Chunk 1 translates paras[0:2] and sees paras[2:4] as read-only lookahead
    assert "Upcoming Source Context" in be.prompts[0]
    assert "- 누나는 피곤해 보였다." in be.prompts[0]
    assert "- 식탁 위에 차가운 국이 놓여 있었다." in be.prompts[0]
    # Chunk 2 translates paras[2:4] and sees paras[4:5] as read-only lookahead
    assert "- 나는 조용히 의자를 당겼다." in be.prompts[1]
    # Final chunk has no upcoming paragraphs -> no lookahead section
    assert "Upcoming Source Context" not in be.prompts[2]


def test_svd_merge_lora_pair_exact_effective_update() -> None:
    import sys
    from pathlib import Path
    import torch

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from merge_lora_adapters import svd_merge_lora_pair

    torch.manual_seed(7)
    d_out, d_in, r = 64, 48, 8
    a1 = torch.randn(r, d_in)
    b1 = torch.randn(d_out, r)
    # R2 initialized near R1 + low-rank perturbation so sum has rank <= 2r
    a2 = a1 + 0.1 * torch.randn(r, d_in)
    b2 = b1 + 0.1 * torch.randn(d_out, r)
    scale = 2.0

    # At alpha=0 and alpha=1, reconstruction must be exact (rel_err ~ 0)
    am0, bm0, err0 = svd_merge_lora_pair(
        a1, b1, a2, b2, alpha=0.0, scale1=scale, scale2=scale, out_rank=r, out_scale=scale
    )
    assert err0 < 1e-5
    assert torch.allclose(scale * (bm0 @ am0), scale * (b1 @ a1), atol=1e-4)

    am1, bm1, err1 = svd_merge_lora_pair(
        a1, b1, a2, b2, alpha=1.0, scale1=scale, scale2=scale, out_rank=r, out_scale=scale
    )
    assert err1 < 1e-5
    assert torch.allclose(scale * (bm1 @ am1), scale * (b2 @ a2), atol=1e-4)

    # At alpha=0.5, rank-r SVD achieves optimal Eckart-Young error vs true linear blend
    target = 0.5 * scale * (b1 @ a1) + 0.5 * scale * (b2 @ a2)
    am_mid, bm_mid, err_mid = svd_merge_lora_pair(
        a1, b1, a2, b2, alpha=0.5, scale1=scale, scale2=scale, out_rank=r, out_scale=scale
    )
    approx = scale * (bm_mid @ am_mid)
    actual_rel = float(torch.linalg.norm(target - approx) / torch.linalg.norm(target))
    assert abs(actual_rel - err_mid) < 1e-4
    # Must beat naive parameter averaging of (A, B) when R1 & R2 differ
    naive = scale * ((0.5 * b1 + 0.5 * b2) @ (0.5 * a1 + 0.5 * a2))
    naive_rel = float(torch.linalg.norm(target - naive) / torch.linalg.norm(target))
    assert actual_rel <= naive_rel + 1e-5
