"""End-to-end tests for webnovel_tl.cli commands."""

from __future__ import annotations

import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from webnovel_tl import cli
from webnovel_tl.ir import load_jsonl


def test_cli_pack_verify_and_report(tmp_path: Path) -> None:
    case_dir = tmp_path / "chap_01"
    case_dir.mkdir()
    (case_dir / "raw.txt").write_text("흑철 길드에 도착했다.\n", encoding="utf-8")
    (case_dir / "mtl.txt").write_text("Arrived at Black Iron Guild.\n", encoding="utf-8")
    (case_dir / "human.txt").write_text("He arrived at the Black Iron Guild.\n", encoding="utf-8")
    (case_dir / "glossary.json").write_text(
        '[{"source": "흑철 길드", "target": "Black Iron Guild"}]', encoding="utf-8"
    )

    packed = tmp_path / "out" / "chap_01.jsonl"
    rc = cli.main(["pack", str(case_dir), "-o", str(packed), "--lang", "ko", "--genre", "hunter"])
    assert rc == 0
    assert packed.is_file()

    assert cli.main(["verify", str(packed)]) == 0

    report_path = tmp_path / "out" / "chap_01.md"
    rc = cli.main(["report", str(packed), "-o", str(report_path), "--max-segments", "1"])
    assert rc == 0
    report_text = report_path.read_text(encoding="utf-8")
    assert "chap_01" in report_text
    assert "흑철 길드에 도착했다." in report_text


def test_cli_verify_invalid_and_missing_returns_nonzero(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.jsonl"
    assert cli.main(["verify", str(missing)]) == 1

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"type": "meta", "case_id": "bad/id", "source_lang": "ko"}\n', encoding="utf-8")
    assert cli.main(["verify", str(bad)]) == 1


def _make_cli_test_epub(path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
            "</container>",
        )
        zf.writestr(
            "content.opf",
            '<?xml version="1.0"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            "<manifest>"
            '<item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c2" href="c2.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c3" href="c3.xhtml" media-type="application/xhtml+xml"/>'
            "</manifest>"
            '<spine><itemref idref="c1"/><itemref idref="c2"/><itemref idref="c3"/></spine>'
            "</package>",
        )
        zf.writestr("c1.xhtml", "<html><body><h1>Ch 1</h1><p>First line.</p></body></html>")
        zf.writestr("c2.xhtml", "<html><body><h1>Ch 2</h1><p>Second line.</p></body></html>")
        zf.writestr("c3.xhtml", "<html><body><h1>Ch 3</h1><p>Third line.</p></body></html>")
    path.write_bytes(buf.getvalue())


def test_cli_extract_html_and_epub_then_pack_verify(tmp_path: Path) -> None:
    raw_html = tmp_path / "raw_page.html"
    raw_html.write_text(
        "<html><body><article>"
        "<p>흑철 길드에 도착했다.</p>"
        "<p>상태창을 열었다.</p>"
        "</article></body></html>",
        encoding="utf-8",
    )
    human_md = tmp_path / "human_page.md"
    human_md.write_text(
        "# Chapter 1\n\nHe arrived at the Black Iron Guild.\n\nHe opened the Status Window. [TL/N: HUD]\n",
        encoding="utf-8",
    )

    case_dir = tmp_path / "sample_case"
    case_dir.mkdir()
    assert cli.main(["extract", str(raw_html), "-o", str(case_dir / "raw.txt")]) == 0
    assert cli.main(["extract", str(human_md), "-o", str(case_dir / "human.txt")]) == 0

    packed = tmp_path / "sample.jsonl"
    assert cli.main(["pack", str(case_dir), "-o", str(packed), "--lang", "ko"]) == 0
    assert cli.main(["verify", str(packed)]) == 0

    epub_path = tmp_path / "novel.epub"
    _make_cli_test_epub(epub_path)
    epub_out = tmp_path / "epub_out"
    assert cli.main(["extract", str(epub_path), "--chapters", "1-2", "-o", str(epub_out)]) == 0
    files = sorted(epub_out.glob("*.txt"))
    assert len(files) == 2
    assert files[0].read_text(encoding="utf-8") == "Ch 1\nFirst line.\n"
    assert files[1].read_text(encoding="utf-8") == "Ch 2\nSecond line.\n"


def test_cli_extract_error_cases_return_nonzero(tmp_path: Path) -> None:
    assert cli.main(["extract", str(tmp_path / "missing.txt"), "-o", str(tmp_path / "o.txt")]) == 1

    txt = tmp_path / "one.txt"
    txt.write_text("Only one chapter.\n", encoding="utf-8")
    assert cli.main(["extract", str(txt), "--chapters", "2-3", "-o", str(tmp_path / "o")]) == 1


def test_cli_bench_json_and_markdown(tmp_path: Path) -> None:
    stress = Path(__file__).resolve().parents[1] / "benchmarks" / "ko_webnovel_stress.jsonl"
    json_out = tmp_path / "bench.json"
    assert cli.main(["bench", str(stress), "--tracks", "mtl,human", "--json", "-o", str(json_out)]) == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["case_id"] == "ko_webnovel_stress_v1"
    assert [r["track"] for r in payload["reports"]] == ["mtl", "human"]

    md_out = tmp_path / "bench.md"
    assert cli.main(["bench", str(stress), "--tracks", "mtl", "-o", str(md_out)]) == 0
    assert "Benchmark Scoreboard" in md_out.read_text(encoding="utf-8")


def test_cli_translate_txt_and_jsonl_against_local_server(tmp_path: Path) -> None:
    recorded_bodies: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            recorded_bodies.append(body)
            user_prompt = body["messages"][1]["content"]
            count = sum(1 for line in user_prompt.splitlines() if line.startswith("["))
            reply = "\n".join(f"[{i}] Candidate line {i}." for i in range(1, count + 1))
            encoded = json.dumps(
                {"choices": [{"message": {"content": reply}}]}
            ).encode("utf-8")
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
        base_url = f"http://127.0.0.1:{server.server_port}/v1"

        raw_txt = tmp_path / "raw.txt"
        raw_txt.write_text("첫 문장.\n둘째 문장.\n", encoding="utf-8")
        out_txt = tmp_path / "cand.txt"
        assert (
            cli.main(
                [
                    "translate",
                    str(raw_txt),
                    "-o",
                    str(out_txt),
                    "--base-url",
                    base_url,
                    "--model",
                    "local-qwen",
                ]
            )
            == 0
        )
        assert out_txt.read_text(encoding="utf-8") == "Candidate line 1.\nCandidate line 2.\n"

        demo_jsonl = Path(__file__).resolve().parents[1] / "examples" / "synthetic_ko_demo.jsonl"
        out_jsonl = tmp_path / "demo_cand.jsonl"
        assert (
            cli.main(
                [
                    "translate",
                    str(demo_jsonl),
                    "-o",
                    str(out_jsonl),
                    "--base-url",
                    base_url,
                    "--model",
                    "local-qwen",
                ]
            )
            == 0
        )
        reloaded = load_jsonl(out_jsonl.read_text(encoding="utf-8"))
        assert reloaded.segments[0].candidate == "Candidate line 1."
        assert len(reloaded.segments) == 3
        assert "chat_template_kwargs" not in recorded_bodies[0]

        out_think_txt = tmp_path / "cand_think.txt"
        assert (
            cli.main(
                [
                    "translate",
                    str(raw_txt),
                    "-o",
                    str(out_think_txt),
                    "--base-url",
                    base_url,
                    "--model",
                    "local-qwen-think",
                    "--thinking",
                    "--concise-thinking",
                    "--temperature",
                    "0.6",
                    "--top-p",
                    "0.95",
                    "--max-tokens",
                    "3072",
                ]
            )
            == 0
        )
        think_req = recorded_bodies[-1]
        assert think_req["chat_template_kwargs"] == {"enable_thinking": True}
        assert think_req["top_p"] == 0.95
        assert think_req["max_tokens"] == 3072
        assert "Keep internal reasoning concise" in think_req["messages"][0]["content"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_cli_build_sft_and_leakage_rejection(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    seed = root / "benchmarks" / "ko_webnovel_train_seed.jsonl"
    stress = root / "benchmarks" / "ko_webnovel_stress.jsonl"
    out_sft = tmp_path / "seed_sft.jsonl"

    assert (
        cli.main(
            [
                "build-sft",
                str(seed),
                "--eval-holdout",
                str(stress),
                "-o",
                str(out_sft),
            ]
        )
        == 0
    )
    assert out_sft.is_file()
    assert len(out_sft.read_text(encoding="utf-8").splitlines()) >= 6

    # Passing the same file as eval holdout must fail fast with exit code 1
    assert (
        cli.main(
            [
                "build-sft",
                str(seed),
                "--eval-holdout",
                str(seed),
                "-o",
                str(tmp_path / "leaked.jsonl"),
            ]
        )
        == 1
    )


def test_cli_translate_book_directory_natural_order_and_resume(tmp_path: Path) -> None:
    seen_prompts: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_prompt = body["messages"][1]["content"]
            seen_prompts.append(user_prompt)
            count = sum(1 for line in user_prompt.splitlines() if line.startswith("["))
            reply = "\n".join(f"[{i}] En line {len(seen_prompts)}-{i}." for i in range(1, count + 1))
            encoded = json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")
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
        base_url = f"http://127.0.0.1:{server.server_port}/v1"
        book_in = tmp_path / "raw_book"
        book_in.mkdir()
        (book_in / "ch2.txt").write_text("이장 첫 줄.\n이장 둘째 줄.\n", encoding="utf-8")
        (book_in / "ch10.txt").write_text("십장 첫 줄.\n", encoding="utf-8")
        book_out = tmp_path / "tl_book"
        book_out.mkdir()
        # Pre-seed ch2.txt as already translated so --resume skips it and carries its tail into ch10!
        (book_out / "ch2.txt").write_text("Completed ch2 line A.\nCompleted ch2 line B.\n", encoding="utf-8")

        assert (
            cli.main(
                [
                    "translate-book",
                    str(book_in),
                    "-o",
                    str(book_out),
                    "--base-url",
                    base_url,
                    "--model",
                    "local-qwen",
                    "--resume",
                    "--rolling-tail",
                    "2",
                ]
            )
            == 0
        )
        assert len(seen_prompts) == 1
        assert "Completed ch2 line A.\nCompleted ch2 line B." in seen_prompts[0]
        assert (book_out / "ch10.txt").read_text(encoding="utf-8") == "En line 1-1.\n"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
