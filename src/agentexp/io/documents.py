"""Read articles and papers so experience can be learned from them.

A document is written-down practice: what other people did and found. Reading it is itself
an episode, so a document enters the library as a *reading trajectory*: one step per passage,
with the passage text as the observation. Experience learned from it cites passage spans like
any other evidence, and the formation and support checks apply unchanged. What it does not
carry is an observed outcome: nothing learned from reading has been seen to work yet.

A document's publication time (``Document.published``) is kept with it and stamped on what is
learned from it (``ExperienceUnit.source_time``). It comes from the caller, else from the
document's own metadata (an HTML page's citation/article date tags) or a paper id (arXiv, ACL
Anthology) in its URL or file name; the reading model may also find it stated in the text.
Otherwise it stays unset.
"""

from __future__ import annotations

import re
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from agentexp.model import Step, Trajectory, parse_source_time

DocumentKind = Literal["text", "markdown", "pdf", "html", "skill"]
DOCUMENT_TAG = "document"
DOCUMENT_EXTENSIONS: tuple[str, ...] = (".txt", ".md", ".markdown", ".pdf", ".html", ".htm")
MAX_FETCH_BYTES = 20 * 1024 * 1024


class DocumentError(ValueError):
    """The document could not be read."""


class ReadLimitError(DocumentError):
    """The document needs more model calls to read than allowed."""

    def __init__(self, needed: int, limit: int) -> None:
        super().__init__(
            f"the document needs {needed} model calls to read (limit {limit}); "
            f"raise the limit to at least {needed} or pass a shorter excerpt"
        )
        self.needed = needed
        self.limit = limit


@dataclass
class Document:
    title: str
    text: str
    source: str | None = None
    kind: DocumentKind = "text"
    published: str | None = None
    """When the document was published (``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD``); ``None``
    when not known."""


def published_time(value: str | None) -> str | None:
    """A publication time given by a person, normalized; blank is ``None``, anything else
    that is not a date is refused rather than dropped."""
    if value is None or not str(value).strip():
        return None
    parsed = parse_source_time(value)
    if parsed is None:
        raise DocumentError(f"not a date (YYYY, YYYY-MM or YYYY-MM-DD): {value!r}")
    return parsed


_ARXIV_ID = re.compile(r"(?<![\w.])(\d{2})(\d{2})\.\d{4,5}(?:v\d+)?(?![\w])")
_ARXIV_OLD_ID = re.compile(r"\b[a-z-]+(?:\.[A-Z]{2})?/(\d{2})(\d{2})\d{3}(?:v\d+)?\b")


def arxiv_published(name: str | None) -> str | None:
    """The year and month an arXiv paper was first submitted, from its id in a URL or a file
    name (``2401.12345`` is January 2024; old-style ``hep-th/9901001`` is January 1999)."""
    if not name:
        return None
    new = _ARXIV_ID.search(name) if "arxiv" in name.lower() or _is_bare_id(name) else None
    if new:
        year, month = 2000 + int(new.group(1)), int(new.group(2))
        # New-style ids began in April 2007.
        valid = 1 <= month <= 12 and (year, month) >= (2007, 4)
        return f"{year:04d}-{month:02d}" if valid else None
    old = _ARXIV_OLD_ID.search(name) if "arxiv" in name.lower() else None
    if old:
        yy, month = int(old.group(1)), int(old.group(2))
        year = 1900 + yy if yy >= 91 else 2000 + yy
        return f"{year:04d}-{month:02d}" if 1 <= month <= 12 else None
    return None


def _basename(name: str) -> str:
    """The last part of a path or URL, with Windows or POSIX separators."""
    return re.split(r"[\\/]", name.rstrip("/\\"))[-1]


def _is_bare_id(name: str) -> bool:
    """A file named by its arXiv id alone, such as ``2401.12345v2.pdf``."""
    return bool(re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?(?:\.\w+)?", _basename(name)))


# ACL Anthology ids: ``2024.acl-long.12`` (since 2020) and ``P19-1001`` (before).
_ACL_ID = re.compile(r"(?<![\w.])(\d{4})\.[a-z][a-z0-9-]*\.\d+(?![\w-])")
_ACL_OLD_ID = re.compile(r"(?<![\w-])[A-Z](\d{2})-\d{4}(?![\w-])")


def anthology_published(name: str | None) -> str | None:
    """The year of an ACL Anthology paper, from its id in a URL or a file name named by it
    (``2026.findings-acl.1.md`` is 2026; old-style ``P19-1001`` is 2019). The id gives the year
    alone, so no month is claimed."""
    if not name:
        return None
    in_anthology = "aclanthology" in name.lower() or "aclweb.org/anthology" in name.lower()
    # Outside an anthology URL, only a file named by the id alone (plus its extension).
    base = re.sub(r"\.(?:pdf|md|markdown|txt|html?)$", "", _basename(name), flags=re.I)
    m = _ACL_ID.search(name) if in_anthology else _ACL_ID.fullmatch(base)
    if m and 2020 <= int(m.group(1)) <= 9999:
        return m.group(1)
    old = _ACL_OLD_ID.search(name) if in_anthology else _ACL_OLD_ID.fullmatch(base)
    if old:
        yy = int(old.group(1))
        return f"{1900 + yy if yy >= 65 else 2000 + yy:04d}" if yy >= 65 or yy <= 19 else None
    return None


def published_from_name(*names: str | None) -> str | None:
    """A publication time implied by a paper id (arXiv, ACL Anthology) in one of ``names``:
    URLs, paths, file names or titles."""
    for name in names:
        found = arxiv_published(name) or anthology_published(name)
        if found:
            return found
    return None


def _dated(document: Document, published: str | None, *names: str | None) -> Document:
    """Set the publication time: the one given, else what the document's own metadata said,
    else a paper id in one of ``names``."""
    given = published_time(published)
    document.published = given or document.published or published_from_name(*names)
    return document


# --- reading ------------------------------------------------------------------------------


def read_text(
    text: str,
    title: str | None = None,
    source: str | None = None,
    published: str | None = None,
) -> Document:
    text = _normalize(text)
    if not text.strip():
        raise DocumentError("the document is empty")
    kind: DocumentKind = "markdown" if re.search(r"^#{1,6}\s", text, re.MULTILINE) else "text"
    doc = Document(title=title or _first_line(text), text=text, source=source, kind=kind)
    return _dated(doc, published, source)


def read_bytes(
    data: bytes,
    filename: str,
    title: str | None = None,
    source: str | None = None,
    published: str | None = None,
) -> Document:
    """Read an uploaded file by its extension: ``.pdf``, ``.html``/``.htm``, else text."""
    suffix = Path(filename).suffix.lower()
    source = source or filename
    if suffix == ".pdf":
        doc = read_pdf(data, title=title, source=source)
    elif suffix in (".html", ".htm"):
        doc = read_html(decode(data), title=title, source=source)
    else:
        doc = read_text(decode(data), title=title, source=source)
        if not title and not re.match(r"#\s", doc.text):  # no leading heading to name it
            doc.title = Path(filename).stem
    return _dated(doc, published, source, filename)


def read_file(
    path: str | Path, title: str | None = None, published: str | None = None
) -> Document:
    path = Path(path)
    return read_bytes(
        path.read_bytes(), path.name, title=title, source=path.as_posix(), published=published
    )


def _normalize_extensions(extensions: Sequence[str]) -> set[str]:
    normalized: set[str] = set()
    for ext in extensions:
        item = ext.strip().lower()
        if not item:
            continue
        if not item.startswith("."):
            item = f".{item}"
        normalized.add(item)
    return normalized


def discover_documents(
    path: str | Path,
    *,
    recursive: bool = True,
    extensions: Sequence[str] = DOCUMENT_EXTENSIONS,
) -> list[Path]:
    """Find readable document files under ``path`` (or ``[path]`` if a matching file).
    Skips hidden files and directories (names starting with ``.``). Returns sorted paths."""
    root = Path(path).expanduser()
    if not root.exists():
        raise DocumentError(f"path does not exist: {path}")
    allowed = _normalize_extensions(extensions)
    if not allowed:
        raise DocumentError("at least one file extension is required")
    if root.is_file():
        return [root] if root.suffix.lower() in allowed else []
    if not root.is_dir():
        raise DocumentError(f"path is neither a file nor a directory: {path}")
    candidates = root.rglob("*") if recursive else root.iterdir()
    found: list[Path] = []
    for entry in candidates:
        if not entry.is_file():
            continue
        rel_parts = entry.relative_to(root).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if entry.suffix.lower() in allowed:
            found.append(entry)
    found.sort(key=lambda p: p.as_posix().casefold())
    return found


def read_pdf(
    data: bytes,
    title: str | None = None,
    source: str | None = None,
    published: str | None = None,
) -> Document:
    """A PDF's own creation date is when the file was made, not when the work was published,
    so it is not taken as the publication time."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentError('reading PDF needs: pip install "agentexp[docs]"') from exc
    try:
        reader = PdfReader(BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        meta_title = (reader.metadata.title if reader.metadata else None) or None
    except Exception as exc:  # pypdf raises many kinds of errors on malformed files
        raise DocumentError(f"could not read the PDF: {exc}") from exc
    text = _normalize(_join_pdf_lines("\n\n".join(pages)))
    if not text.strip():
        raise DocumentError("the PDF has no extractable text (a scanned PDF needs OCR first)")
    doc = Document(
        title=title or (str(meta_title).strip() if meta_title else "") or _first_line(text),
        text=text,
        source=source,
        kind="pdf",
    )
    return _dated(doc, published, source)


def read_html(
    html: str,
    title: str | None = None,
    source: str | None = None,
    published: str | None = None,
) -> Document:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    text = _normalize(parser.text())
    if not text.strip():
        raise DocumentError("the page has no readable text")
    doc = Document(
        title=title or parser.title.strip() or _first_line(text),
        text=text,
        source=source,
        kind="html",
        published=parser.published() or _json_ld_published(html),
    )
    return _dated(doc, published, source)


def fetch_url(
    url: str,
    title: str | None = None,
    *,
    published: str | None = None,
    timeout: float = 30.0,
    max_bytes: int = MAX_FETCH_BYTES,
) -> Document:
    """Fetch an article or paper over http(s). An arXiv abstract page is fetched as its PDF."""
    data, content_type = fetch_bytes(
        _arxiv_pdf(url.strip()), timeout=timeout, max_bytes=max_bytes
    )
    if "pdf" in content_type or data[:5] == b"%PDF-":
        return read_pdf(data, title=title, source=url, published=published)
    if "html" in content_type or b"<html" in data[:2048].lower():
        return read_html(decode(data), title=title, source=url, published=published)
    return read_text(decode(data), title=title, source=url, published=published)


def fetch_bytes(
    url: str, *, timeout: float = 30.0, max_bytes: int = MAX_FETCH_BYTES
) -> tuple[bytes, str]:
    """The body and content type of an http(s) URL, refused beyond ``max_bytes``."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise DocumentError("only http and https URLs can be fetched")
    request = urllib.request.Request(url.strip(), headers={"User-Agent": "agentexp"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            content_type = (response.headers.get("Content-Type") or "").lower()
            data = response.read(max_bytes + 1)
    except OSError as exc:
        raise DocumentError(f"could not fetch {url}: {exc}") from exc
    if len(data) > max_bytes:
        raise DocumentError(f"the document is larger than {max_bytes // (1024 * 1024)} MB")
    return data, content_type


def _arxiv_pdf(url: str) -> str:
    m = re.match(r"https?://(?:www\.)?arxiv\.org/abs/([^?#]+)", url)
    return f"https://arxiv.org/pdf/{m.group(1)}" if m else url


# --- segmenting ---------------------------------------------------------------------------

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")

# Headings that mark back matter (references, bibliography, appendices, supplementary
# material) in academic papers. Matches both Markdown headings ("## References",
# "## A Dataset Details", "## Appendix A") and standalone plain-text PDF section headings.
# Intentionally preserves "Limitations" and other pre-reference sections (administrative
# boilerplate like Acknowledgments/Ethics/Broader Impact is filtered separately below).
_BACK_MATTER_MD = re.compile(
    r"^#{1,6}\s+"
    r"(?:"
    r"(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(?:references|bibliography|works\s+cited|参考文献)\b"
    r"|(?:(?:[A-Z]\.?\s+|\d+(?:\.\d+)*\.?\s+)?)?"
    r"(?:appendi(?:x|ces)|supplementary\s+materials?|附录)\b"
    r")",
    re.IGNORECASE,
)
_BACK_MATTER_PLAIN = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(?:references|bibliography|works\s+cited|参考文献"
    r"|appendi(?:x|ces)(?:\s+[A-Z0-9][^\n]{0,60})?"
    r"|supplementary\s+materials?"
    r"|附录(?:\s*[A-Z0-9一二三四五六七八九十][^\n]{0,40})?)"
    r"\s*$",
    re.IGNORECASE,
)


_BOILERPLATE_SECTION = re.compile(
    r"\b(?:acknowledg\w*|ethic(?:s|al)?\s+(?:statement|considerations?|concerns?|impact)|"
    r"broader\s+impact|use\s+of\s+ai(?:\s+assistants?)?)\b",
    re.IGNORECASE,
)


def strip_back_matter(
    text: str, *, min_keep_ratio: float = 0.25, min_keep_chars: int = 4_000
) -> str:
    """Remove trailing references/bibliography and appendix sections from a paper.

    Finds the earliest References/Bibliography or Appendix heading (Markdown or standalone
    plain-text line) and drops everything from that heading onward, preserving earlier
    sections such as Limitations. If cutting would remove almost the
    whole document (leaving fewer than both ``min_keep_ratio`` of the text and
    ``min_keep_chars``), the original text is returned unchanged to avoid false positives on
    short notes or outlines.
    """
    if not text or not text.strip():
        return text
    total_len = len(text)
    min_offset = min(total_len * min_keep_ratio, float(min_keep_chars))
    cut_pos: int | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if (
            stripped
            and offset >= min_offset
            and (
                _BACK_MATTER_MD.match(stripped)
                or (len(stripped) <= 80 and _BACK_MATTER_PLAIN.match(stripped))
            )
        ):
            cut_pos = offset
            break
        offset += len(line)
    if cut_pos is None:
        return text
    kept = text[:cut_pos].rstrip()
    return kept if kept else text


def segment(text: str, max_chars: int = 1200) -> list[tuple[str, str]]:
    """Split a document into passages of at most about ``max_chars`` characters, each with
    the path of Markdown headings it falls under. Paragraphs are kept whole where they fit."""
    passages: list[tuple[str, str]] = []
    headings: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            passages.append((" > ".join(headings), "\n\n".join(buffer)))
            buffer.clear()

    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        first, _, rest = block.partition("\n")
        heading = _HEADING.match(first)
        if heading:
            flush()
            level = len(heading.group(1))
            headings[level - 1 :] = [heading.group(2)]
            block = rest.strip()
            if not block:
                continue
        for piece in _split_long(block, max_chars):
            if buffer and sum(len(b) + 2 for b in buffer) + len(piece) > max_chars:
                flush()
            buffer.append(piece)
    flush()
    return passages


def _split_long(block: str, max_chars: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    # CJK sentence ends are not followed by a space, so they split without one.
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|(?<=[。！？])\s*", block) if s]
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > max_chars:  # no sentence boundary: cut hard
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        joiner = "" if current.endswith(("。", "！", "？")) else " "
        if current and len(current) + len(joiner) + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current}{joiner}{sentence}" if current else sentence
    if current:
        pieces.append(current)
    return pieces


def to_trajectory(
    document: Document,
    *,
    task_family: str | None = None,
    project: str | None = None,
    max_chars: int = 1200,
    strip_backmatter: bool = True,
    strip_boilerplate: bool = True,
) -> Trajectory:
    """The reading trajectory: one step per passage. Its outcome is unknown, since reading
    shows what the author reports, not what happens when an agent acts on it.

    With ``strip_backmatter=True`` (default for non-skill documents), trailing References /
    Bibliography and Appendix sections are stripped before segmenting so model windows focus
    on the paper's main body and limitations. With ``strip_boilerplate=True``, zero-yield
    administrative sections (Acknowledgments, Ethics Statement, Broader Impact, Use of AI) are
    also dropped while preserving Limitations and Related Work."""
    body = (
        strip_back_matter(document.text)
        if strip_backmatter and document.kind != "skill"
        else document.text
    )
    passages = segment(body, max_chars=max_chars)
    if strip_boilerplate and document.kind != "skill":
        filtered = [
            (path, passage)
            for path, passage in passages
            if not _BOILERPLATE_SECTION.search(path.split(" > ")[-1])
        ]
        if filtered:
            passages = filtered
    if not passages:
        raise DocumentError("the document is empty")
    steps = [
        Step(action=f"read: {path} ¶{i}" if path else f"read: ¶{i}", observation=passage)
        for i, (path, passage) in enumerate(passages)
    ]
    return Trajectory(
        task=f"Read: {document.title}",
        steps=steps,
        outcome="unknown",
        environment={
            "document": {
                "title": document.title,
                "source": document.source,
                "kind": document.kind,
                "published": document.published,
            }
        },
        task_family=task_family,
        project=project,
        tags=[DOCUMENT_TAG],
    )


def is_reading(trajectory: Trajectory) -> bool:
    return DOCUMENT_TAG in trajectory.tags


def document_info(trajectory: Trajectory) -> dict[str, str | None] | None:
    info = trajectory.environment.get("document") if is_reading(trajectory) else None
    return info if isinstance(info, dict) else None


def section_path(step: Step) -> str:
    """The heading path of a passage step (``"A > B"``), empty when it has none."""
    return step.action.removeprefix("read:").rsplit("¶", 1)[0].strip()


def passage_section(trajectory: Trajectory, index: int) -> str:
    """The section a passage belongs to, without the document's own title: what the passage
    is about, as opposed to which document it is in. Empty when the passage has no heading
    below the title."""
    info = document_info(trajectory) or {}
    title = str(info.get("title") or "").strip()
    parts = [p for p in section_path(trajectory.steps[index]).split(" > ") if p.strip()]
    if parts and parts[0].strip() == title:
        parts = parts[1:]
    return " > ".join(parts)


# --- helpers ------------------------------------------------------------------------------


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t\f\v]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _join_pdf_lines(text: str) -> str:
    """PDF extraction breaks lines mid-sentence; join them, keeping blank-line paragraphs,
    preserving standalone back-matter heading lines so ``strip_back_matter`` can find them,
    and de-hyphenating words split across lines."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    marked = [
        f"\n{stripped}\n"
        if (stripped := line.strip()) and len(stripped) <= 80 and _BACK_MATTER_PLAIN.match(stripped)
        else line
        for line in text.splitlines()
    ]
    return re.sub(r"(?<!\n)\n(?!\n)", " ", "\n".join(marked))


def _first_line(text: str) -> str:
    line = next((x.strip().lstrip("# ").strip() for x in text.splitlines() if x.strip()), "")
    return line[:120] or "Untitled document"


def decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


# Metadata that names a page's publication date, most specific first: scholarly citation tags
# (Google Scholar / Highwire), Dublin Core, then article and schema.org tags. Modification
# dates are not publication dates and are left out.
_DATE_META = (
    "citation_publication_date",
    "citation_date",
    "citation_online_date",
    "dc.date.issued",
    "dcterms.issued",
    "dc.date",
    "dcterms.date",
    "article:published_time",
    "og:published_time",
    "datepublished",
    "pubdate",
    "publishdate",
    "date",
)

_JSON_LD_DATE = re.compile(r'"datePublished"\s*:\s*"([^"]{4,40})"')


def _json_ld_published(html: str) -> str | None:
    m = _JSON_LD_DATE.search(html)
    return parse_source_time(m.group(1)) if m else None


class _TextExtractor(HTMLParser):
    """Visible text of a page, with headings kept as Markdown so passages know their section."""

    _SKIP = {"script", "style", "nav", "header", "footer", "noscript", "svg", "form", "aside"}
    _BLOCK = {"p", "div", "section", "article", "li", "br", "tr", "pre", "blockquote", "figcaption"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False
        self._heading: int | None = None
        self._dates: dict[str, str] = {}

    def _meta(self, attrs: dict[str, str | None]) -> None:
        name = (attrs.get("name") or attrs.get("property") or attrs.get("itemprop") or "").lower()
        content = attrs.get("content")
        if name in _DATE_META and content and name not in self._dates:
            self._dates[name] = content

    def published(self) -> str | None:
        """The publication date the page's metadata states, in the order of ``_DATE_META``."""
        dates = (parse_source_time(self._dates[n]) for n in _DATE_META if n in self._dates)
        return next((d for d in dates if d), None)

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "meta":
            self._meta(dict(attrs))
        if tag in self._SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif re.fullmatch(r"h[1-6]", tag):
            self._heading = int(tag[1])
            self.parts.append(f"\n\n{'#' * self._heading} ")
        elif tag in self._BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif re.fullmatch(r"h[1-6]", tag):
            self._heading = None
            self.parts.append("\n\n")
        elif tag in self._BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(re.sub(r"\s+", " ", data))

    def text(self) -> str:
        return re.sub(r"[ \t]*\n[ \t]*", "\n", "".join(self.parts))
