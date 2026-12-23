"""Local file extractor and cleaner for EPUB, HTML, Markdown, and TXT sources."""

from __future__ import annotations

import html
import io
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from enum import Enum
from html.parser import HTMLParser
from pathlib import Path
from typing import Sequence
from urllib.parse import unquote

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_HSPACE_RE = re.compile(r"[ \t]+")
_STANDALONE_TL_RE = re.compile(
    r"^(?:TL/?N|T/?N|TL\s*Note|Translator(?:'s)?\s*Note|PR/?N|ED/?N)\s*[:\-].*$",
    re.IGNORECASE,
)
_INLINE_TL_RE = re.compile(
    r"\s*[\[(]\s*(?:TL/?N|T/?N|TL\s*Note|Translator(?:'s)?\s*Note|PR/?N|ED/?N)\s*[:\-][^\])]*[\])]",
    re.IGNORECASE,
)
_BOILERPLATE_EXACT = frozenset(
    {
        "previous chapter",
        "next chapter",
        "prev chapter",
        "table of contents",
        "toc",
        "prev",
        "next",
        "previous",
        "home",
        "index",
        "advertisement",
        "sponsored content",
        "chapter list",
    }
)
_YAML_FRONTMATTER_RE = re.compile(r"\A---\n[\s\S]*?\n---(?:\n|\Z)")
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_MD_H1_RE = re.compile(r"^#\s+(.+?)\s*#*\s*$")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")
_MD_QUOTE_RE = re.compile(r"^(?:>\s*)+")
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_BOLD_STAR_RE = re.compile(r"\*\*([^*]+)\*\*")
_MD_BOLD_UNDER_RE = re.compile(r"__([^_]+)__")
_MD_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_RANGE_RE = re.compile(r"^(\d+)(?:-(\d+))?$")
_FORBIDDEN_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class InputFormat(str, Enum):
    """Supported local input file formats for extraction."""

    TXT = "txt"
    MD = "md"
    HTML = "html"
    EPUB = "epub"


@dataclass(frozen=True)
class CleanOptions:
    """Normalization and noise-filtering toggles applied to extracted paragraphs."""

    strip_tl_notes: bool = True
    normalize_whitespace: bool = True
    normalize_quotes: bool = False
    drop_boilerplate: bool = True


@dataclass(frozen=True)
class ExtractedChapter:
    """Cleaned chapter paragraphs extracted from a local file."""

    index: int
    title: str
    paragraphs: tuple[str, ...]
    source_name: str = ""

    def to_text(self) -> str:
        """Render paragraphs as UTF-8 line-separated text."""
        if not self.paragraphs:
            return ""
        return "\n".join(self.paragraphs) + "\n"


def clean_paragraphs(
    paragraphs: Sequence[str], options: CleanOptions = CleanOptions()
) -> tuple[str, ...]:
    """Normalize whitespace, strip translator notes and nav boilerplate, and drop empties."""
    cleaned: list[str] = []
    for raw_para in paragraphs:
        line = _ZERO_WIDTH_RE.sub("", html.unescape(raw_para))
        if options.normalize_whitespace:
            line = line.replace("\u00a0", " ").replace("\u3000", " ")
            line = _HSPACE_RE.sub(" ", line).strip()
        else:
            line = line.strip()

        if options.normalize_quotes:
            line = (
                line.replace("\u201c", '"')
                .replace("\u201d", '"')
                .replace("\u2018", "'")
                .replace("\u2019", "'")
            )

        if options.strip_tl_notes:
            line = _INLINE_TL_RE.sub("", line)
            if options.normalize_whitespace:
                line = _HSPACE_RE.sub(" ", line)
            line = line.strip()
            if _STANDALONE_TL_RE.match(line):
                continue

        if options.drop_boilerplate and line.lower() in _BOILERPLATE_EXACT:
            continue

        if line:
            cleaned.append(line)

    return tuple(cleaned)


def extract_from_txt(
    text: str,
    *,
    title: str = "chapter_001",
    source_name: str = "",
    options: CleanOptions = CleanOptions(),
) -> ExtractedChapter:
    """Extract and clean paragraphs from plain text."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = clean_paragraphs(normalized.split("\n"), options=options)
    return ExtractedChapter(
        index=0,
        title=title,
        paragraphs=paragraphs,
        source_name=source_name,
    )


def _strip_inline_markdown(line: str) -> str:
    line = _MD_IMAGE_RE.sub("", line)
    line = _MD_LINK_RE.sub(r"\1", line)
    line = _MD_BOLD_STAR_RE.sub(r"\1", line)
    line = _MD_BOLD_UNDER_RE.sub(r"\1", line)
    line = _MD_ITALIC_STAR_RE.sub(r"\1", line)
    return line


def extract_from_markdown(
    text: str,
    *,
    title: str | None = None,
    source_name: str = "",
    options: CleanOptions = CleanOptions(),
) -> ExtractedChapter:
    """Extract and clean paragraphs from Markdown, stripping frontmatter and formatting."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _YAML_FRONTMATTER_RE.sub("", normalized, count=1)
    normalized = _HTML_COMMENT_RE.sub("", normalized)

    extracted_title: str | None = None
    body_lines: list[str] = []

    for raw_line in normalized.split("\n"):
        if _HR_RE.match(raw_line):
            continue

        stripped = raw_line.strip()
        h1_match = _MD_H1_RE.match(stripped)
        if h1_match and extracted_title is None and title is None:
            candidate_title = _strip_inline_markdown(h1_match.group(1)).strip()
            if candidate_title:
                extracted_title = candidate_title
                continue

        heading_match = _MD_HEADING_RE.match(stripped)
        if heading_match:
            line = heading_match.group(1)
        else:
            line = _MD_QUOTE_RE.sub("", stripped)

        body_lines.append(_strip_inline_markdown(line))

    paragraphs = clean_paragraphs(body_lines, options=options)
    resolved_title = title or extracted_title or "chapter_001"
    return ExtractedChapter(
        index=0,
        title=resolved_title,
        paragraphs=paragraphs,
        source_name=source_name,
    )


_SKIP_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "svg",
        "iframe",
        "head",
        "nav",
        "header",
        "footer",
        "aside",
        "form",
        "button",
        "select",
        "menu",
    }
)
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "li",
        "blockquote",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "section",
        "article",
        "main",
        "tr",
    }
)


class _ChapterHTMLParser(HTMLParser):
    """Lightweight HTML-to-blocks parser preferring <main>/<article> content."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._main_depth = 0
        self._in_title = False
        self._in_h1 = False
        self._title_buf: list[str] = []
        self._h1_buf: list[str] = []
        self._buf: list[str] = []
        self.head_title = ""
        self.h1_title = ""
        self.main_blocks: list[str] = []
        self.all_blocks: list[str] = []

    def _flush(self) -> None:
        if not self._buf:
            return
        text = "".join(self._buf)
        self._buf.clear()
        if text.strip():
            self.all_blocks.append(text)
            if self._main_depth > 0:
                self.main_blocks.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = True
            return
        if tag in _SKIP_TAGS:
            self._flush()
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if tag in ("main", "article"):
            self._flush()
            self._main_depth += 1
            return
        if tag == "br":
            self._flush()
            return
        if tag == "h1" and not self.h1_title:
            self._in_h1 = True
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
            if not self.head_title:
                self.head_title = "".join(self._title_buf).strip()
            self._title_buf.clear()
            return
        if tag in _SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if tag == "h1" and self._in_h1:
            self._in_h1 = False
            if not self.h1_title:
                self.h1_title = "".join(self._h1_buf).strip()
            self._h1_buf.clear()
        if tag in _BLOCK_TAGS:
            self._flush()
        if tag in ("main", "article") and self._main_depth > 0:
            self._main_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_buf.append(data)
        if self._skip_depth > 0:
            return
        if self._in_h1:
            self._h1_buf.append(data)
        self._buf.append(data)


def extract_from_html(
    html: str,
    *,
    title: str | None = None,
    source_name: str = "",
    options: CleanOptions = CleanOptions(),
) -> ExtractedChapter:
    """Extract main prose paragraphs from an HTML/XHTML document."""
    parser = _ChapterHTMLParser()
    parser.feed(html)
    parser.close()
    parser._flush()

    main_cleaned = clean_paragraphs(parser.main_blocks, options=options)
    paragraphs = (
        main_cleaned
        if main_cleaned
        else clean_paragraphs(parser.all_blocks, options=options)
    )
    resolved_title = title or parser.h1_title or parser.head_title or "chapter_001"
    return ExtractedChapter(
        index=0,
        title=resolved_title,
        paragraphs=paragraphs,
        source_name=source_name,
    )


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _decode_xhtml_bytes(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


def _find_opf_path(zf: zipfile.ZipFile) -> str:
    try:
        container_bytes = zf.read("META-INF/container.xml")
    except KeyError as exc:
        raise ValueError("EPUB is missing META-INF/container.xml") from exc

    try:
        root = ET.fromstring(container_bytes)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed META-INF/container.xml: {exc}") from exc

    for elem in root.iter():
        if _local_name(elem.tag) == "rootfile":
            full_path = elem.attrib.get("full-path", "").strip()
            if full_path:
                return full_path
    raise ValueError("EPUB META-INF/container.xml has no rootfile full-path")


def extract_from_epub_bytes(
    data: bytes,
    *,
    options: CleanOptions = CleanOptions(),
    min_paragraphs: int = 1,
) -> tuple[ExtractedChapter, ...]:
    """Extract ordered chapters from an in-memory EPUB archive."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ValueError("Input is not a valid EPUB/ZIP archive") from exc

    with zf:
        opf_path = _find_opf_path(zf)
        try:
            opf_bytes = zf.read(opf_path)
        except KeyError as exc:
            raise ValueError(f"EPUB missing OPF file: {opf_path}") from exc

        try:
            opf_root = ET.fromstring(opf_bytes)
        except ET.ParseError as exc:
            raise ValueError(f"Malformed OPF XML ({opf_path}): {exc}") from exc

        opf_dir = posixpath.dirname(opf_path)
        manifest: dict[str, tuple[str, str]] = {}
        spine_ids: list[str] = []

        for elem in opf_root.iter():
            name = _local_name(elem.tag)
            if name == "item":
                item_id = elem.attrib.get("id", "")
                href = elem.attrib.get("href", "")
                media_type = elem.attrib.get("media-type", "")
                if item_id and href:
                    decoded_href = unquote(href)
                    resolved = (
                        posixpath.normpath(posixpath.join(opf_dir, decoded_href))
                        if opf_dir
                        else posixpath.normpath(decoded_href)
                    )
                    manifest[item_id] = (resolved, media_type)
            elif name == "itemref":
                idref = elem.attrib.get("idref", "")
                if idref:
                    spine_ids.append(idref)

        chapters: list[ExtractedChapter] = []
        for idref in spine_ids:
            if idref not in manifest:
                continue
            href, media_type = manifest[idref]
            suffix = Path(href).suffix.lower()
            if "html" not in media_type.lower() and suffix not in {".xhtml", ".html", ".htm"}:
                continue
            try:
                raw_item = zf.read(href)
            except KeyError as exc:
                raise ValueError(f"EPUB missing spine item: {href}") from exc

            xhtml = _decode_xhtml_bytes(raw_item)
            extracted = extract_from_html(
                xhtml, title=None, source_name=href, options=options
            )
            if len(extracted.paragraphs) < min_paragraphs:
                continue
            idx = len(chapters)
            fallback_title = f"chapter_{idx + 1:03d}"
            resolved_title = (
                extracted.title
                if extracted.title and extracted.title != "chapter_001"
                else fallback_title
            )
            chapters.append(
                ExtractedChapter(
                    index=idx,
                    title=resolved_title,
                    paragraphs=extracted.paragraphs,
                    source_name=href,
                )
            )

        return tuple(chapters)


def detect_format(path: Path) -> InputFormat:
    """Infer InputFormat from file extension."""
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return InputFormat.TXT
    if suffix in {".md", ".markdown"}:
        return InputFormat.MD
    if suffix in {".html", ".htm", ".xhtml"}:
        return InputFormat.HTML
    if suffix == ".epub":
        return InputFormat.EPUB
    raise ValueError(f"Unsupported input file extension: {suffix or '<none>'}")


def parse_chapter_range(spec: str, total: int) -> tuple[int, int]:
    """Parse 1-based 'N' or 'START-END' into a 0-based [start, end) slice."""
    if total < 1:
        raise ValueError("Cannot select chapter range when 0 chapters were extracted")
    match = _RANGE_RE.fullmatch(spec.strip())
    if not match:
        raise ValueError(f"Invalid chapter range {spec!r}; expected N or START-END")
    start = int(match.group(1))
    end = int(match.group(2)) if match.group(2) is not None else start
    if start < 1 or end < start or end > total:
        raise ValueError(
            f"Chapter range {spec!r} out of bounds for {total} available chapter(s)"
        )
    return start - 1, end


def slugify_filename(text: str, fallback: str, max_len: int = 60) -> str:
    """Create a Windows-safe filename stem from a chapter title."""
    cleaned = _FORBIDDEN_FILENAME_RE.sub("", text)
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    if not cleaned:
        return fallback
    return cleaned[:max_len].rstrip("._ ") or fallback


def extract_file(
    path: Path,
    *,
    fmt: InputFormat | None = None,
    options: CleanOptions = CleanOptions(),
) -> tuple[ExtractedChapter, ...]:
    """Read and extract cleaned chapters from a local TXT, Markdown, HTML, or EPUB file."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    resolved_fmt = fmt if fmt is not None else detect_format(path)
    if resolved_fmt == InputFormat.EPUB:
        return extract_from_epub_bytes(path.read_bytes(), options=options)

    text = path.read_text(encoding="utf-8-sig")
    if resolved_fmt == InputFormat.TXT:
        return (extract_from_txt(text, title=path.stem, source_name=path.name, options=options),)
    if resolved_fmt == InputFormat.MD:
        return (extract_from_markdown(text, source_name=path.name, options=options),)
    if resolved_fmt == InputFormat.HTML:
        return (extract_from_html(text, source_name=path.name, options=options),)
    raise ValueError(f"Unsupported format: {resolved_fmt!r}")


def write_extracted_chapters(
    chapters: Sequence[ExtractedChapter], out_path: Path
) -> list[Path]:
    """Write extracted chapters to a single .txt file or a numbered output directory."""
    if not chapters:
        raise ValueError("No chapters to write")

    if len(chapters) == 1 and out_path.suffix.lower() == ".txt":
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(chapters[0].to_text(), encoding="utf-8")
        return [out_path]

    out_path.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for pos, chapter in enumerate(chapters, start=1):
        slug = slugify_filename(chapter.title, fallback=f"chapter_{pos:03d}")
        target = out_path / f"{pos:03d}_{slug}.txt"
        target.write_text(chapter.to_text(), encoding="utf-8")
        written.append(target)
    return written
