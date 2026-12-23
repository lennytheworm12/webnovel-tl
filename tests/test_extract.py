"""Tests for webnovel_tl.extract cleaners and TXT/Markdown/HTML/EPUB extractors."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from webnovel_tl.extract import (
    CleanOptions,
    ExtractedChapter,
    InputFormat,
    clean_paragraphs,
    detect_format,
    extract_file,
    extract_from_epub_bytes,
    extract_from_html,
    extract_from_markdown,
    extract_from_txt,
    parse_chapter_range,
    write_extracted_chapters,
)


@pytest.mark.parametrize(
    ("name", "raw_lines", "options", "expected"),
    [
        (
            "hangul_whitespace_and_zero_width",
            ["\ufeff\u200b흑철\u3000길드에   도착했다.\u200c", "   ", "다음\u00a0문장."],
            CleanOptions(),
            ("흑철 길드에 도착했다.", "다음 문장."),
        ),
        (
            "strip_inline_and_standalone_tl_notes",
            [
                "He drew his sword [TL/N: literally 'iron fang'].",
                "(PR/N: fixed tense here)",
                "TL Note: Author took a break this week.",
                "She smiled.",
            ],
            CleanOptions(),
            ("He drew his sword.", "She smiled."),
        ),
        (
            "keep_tl_notes_when_disabled",
            [
                "He drew his sword [TL/N: iron fang].",
                "TL Note: Note kept.",
            ],
            CleanOptions(strip_tl_notes=False),
            ("He drew his sword [TL/N: iron fang].", "TL Note: Note kept."),
        ),
        (
            "boilerplate_exact_only_preserves_dialogue",
            [
                "Previous Chapter",
                "\"Wait until the next chapter begins,\" he muttered.",
                "Next Chapter",
                "Table of Contents",
            ],
            CleanOptions(),
            ("\"Wait until the next chapter begins,\" he muttered.",),
        ),
        (
            "normalize_quotes",
            ["\u201cHello,\u201d he said. \u2018Wait.\u2019"],
            CleanOptions(normalize_quotes=True),
            ('"Hello," he said. \'Wait.\'',),
        ),
    ],
)
def test_clean_paragraphs(
    name: str, raw_lines: list[str], options: CleanOptions, expected: tuple[str, ...]
) -> None:
    assert clean_paragraphs(raw_lines, options=options) == expected, name


def test_extract_from_txt() -> None:
    chap = extract_from_txt(
        "첫 줄.&nbsp;\r\n\r\n&quot;둘째 줄.&quot;\r\nNext Chapter\r\n", title="ch1"
    )
    assert chap.index == 0
    assert chap.title == "ch1"
    assert chap.paragraphs == ("첫 줄.", '"둘째 줄."')
    assert chap.to_text() == '첫 줄.\n"둘째 줄."\n'


def test_extract_from_markdown_strips_frontmatter_and_formatting() -> None:
    md = (
        "---\n"
        "title: Ignored Frontmatter\n"
        "chapter: 1\n"
        "---\n\n"
        "<!-- hidden comment -->\n"
        "# Chapter 1: **The Awakening**\n\n"
        "***\n\n"
        "> *Silence* fell over the [Black Iron Guild](https://example.com).\n\n"
        "![banner](img.png)\n\n"
        "He checked __everything__ carefully [T/N: status window].\n"
        "---\n"
    )
    chap = extract_from_markdown(md)
    assert chap.title == "Chapter 1: The Awakening"
    assert chap.paragraphs == (
        "Silence fell over the Black Iron Guild.",
        "He checked everything carefully.",
    )


def test_extract_from_html_prefers_article_and_splits_br() -> None:
    html = """<!doctype html>
    <html>
      <head>
        <title>Site Name - Chapter 1</title>
        <style>.ads { display: none; }</style>
        <script>console.log("ignore me");</script>
      </head>
      <body>
        <header><nav><a href="/">Home</a><a href="/next">Next Chapter</a></nav></header>
        <aside>Recommended Novels</aside>
        <main>
          <article>
            <h1>제1화 각성 &amp; 시작</h1>
            <p>첫 번째 문장.<br>두 번째 &quot;문장&quot;.</p>
            <p>세 번째 문장. [TL/N: third]</p>
          </article>
        </main>
        <footer>Copyright notice</footer>
      </body>
    </html>"""
    chap = extract_from_html(html)
    assert chap.title == "제1화 각성 & 시작"
    assert chap.paragraphs == (
        "제1화 각성 & 시작",
        "첫 번째 문장.",
        '두 번째 "문장".',
        "세 번째 문장.",
    )


def test_extract_from_html_falls_back_to_divs_without_article() -> None:
    html = """
    <html>
      <head><title>Fallback Chapter</title></head>
      <body>
        <nav>Previous Chapter</nav>
        <div class="content">
          <div>First line inside div.</div>
          <div>Second line inside div.</div>
        </div>
      </body>
    </html>"""
    chap = extract_from_html(html)
    assert chap.title == "Fallback Chapter"
    assert chap.paragraphs == ("First line inside div.", "Second line inside div.")


def _build_synthetic_epub(
    *,
    include_container: bool = True,
    missing_spine_file: bool = False,
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip")
        if include_container:
            zf.writestr(
                "META-INF/container.xml",
                '<?xml version="1.0" encoding="utf-8"?>'
                '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                "<rootfiles>"
                '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
                "</rootfiles></container>",
            )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            "<manifest>"
            '<item id="cover" href="Text/cover.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="ch2" href="Text/z_second.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="ch1" href="Text/a_first.xhtml" media-type="application/xhtml+xml"/>'
            "</manifest>"
            "<spine>"
            '<itemref idref="cover"/>'
            '<itemref idref="ch2"/>'
            '<itemref idref="ch1"/>'
            "</spine></package>",
        )
        zf.writestr(
            "OEBPS/Text/cover.xhtml",
            '<html><body><img src="cover.jpg" alt="Cover"/></body></html>',
        )
        zf.writestr(
            "OEBPS/Text/z_second.xhtml",
            "<html><body><h1>제1화 시작</h1><p>흑철 길드의 문이 열렸다.</p></body></html>",
        )
        if not missing_spine_file:
            zf.writestr(
                "OEBPS/Text/a_first.xhtml",
                "<html><body><h1>제2화 만남</h1><p>각성자가 들어왔다.</p></body></html>",
            )
    return buf.getvalue()


def test_extract_from_epub_bytes_respects_spine_order_and_skips_empty_cover() -> None:
    chapters = extract_from_epub_bytes(_build_synthetic_epub())
    assert len(chapters) == 2
    assert chapters[0].index == 0
    assert chapters[0].title == "제1화 시작"
    assert chapters[0].source_name == "OEBPS/Text/z_second.xhtml"
    assert "흑철 길드의 문이 열렸다." in chapters[0].paragraphs

    assert chapters[1].index == 1
    assert chapters[1].title == "제2화 만남"
    assert chapters[1].source_name == "OEBPS/Text/a_first.xhtml"


@pytest.mark.parametrize(
    ("name", "bad_bytes", "msg"),
    [
        ("not_zip", b"not an epub", "valid EPUB/ZIP"),
        ("missing_container", _build_synthetic_epub(include_container=False), "container.xml"),
        ("missing_spine_item", _build_synthetic_epub(missing_spine_file=True), "missing spine item"),
    ],
)
def test_extract_from_epub_bytes_errors(name: str, bad_bytes: bytes, msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        extract_from_epub_bytes(bad_bytes)


@pytest.mark.parametrize(
    ("spec", "total", "expected"),
    [
        ("1", 5, (0, 1)),
        ("2-4", 5, (1, 4)),
        ("5-5", 5, (4, 5)),
    ],
)
def test_parse_chapter_range_valid(spec: str, total: int, expected: tuple[int, int]) -> None:
    assert parse_chapter_range(spec, total) == expected


@pytest.mark.parametrize(
    ("spec", "total"),
    [
        ("0", 5),
        ("3-2", 5),
        ("1-6", 5),
        ("abc", 5),
        ("1", 0),
    ],
)
def test_parse_chapter_range_invalid(spec: str, total: int) -> None:
    with pytest.raises(ValueError):
        parse_chapter_range(spec, total)


def test_detect_format_and_write_extracted_chapters(tmp_path: Path) -> None:
    assert detect_format(Path("a.EPUB")) == InputFormat.EPUB
    assert detect_format(Path("a.markdown")) == InputFormat.MD
    with pytest.raises(ValueError, match="Unsupported"):
        detect_format(Path("a.pdf"))

    single = (ExtractedChapter(index=0, title="Ch 1: Test?", paragraphs=("Line 1",)),)
    single_out = tmp_path / "out.txt"
    written = write_extracted_chapters(single, single_out)
    assert written == [single_out]
    assert single_out.read_text(encoding="utf-8") == "Line 1\n"

    multi = (
        ExtractedChapter(index=0, title="Ch 1: Start?", paragraphs=("P1",)),
        ExtractedChapter(index=1, title="Ch 2/Next", paragraphs=("P2",)),
    )
    dir_out = tmp_path / "chapters"
    written_dir = write_extracted_chapters(multi, dir_out)
    assert len(written_dir) == 2
    assert written_dir[0].name == "001_Ch_1_Start.txt"
    assert written_dir[1].name == "002_Ch_2Next.txt"
    assert written_dir[0].read_text(encoding="utf-8") == "P1\n"


def test_extract_file_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_file(tmp_path / "missing.html")
