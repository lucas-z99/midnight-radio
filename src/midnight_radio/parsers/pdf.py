"""PDF book inspection, Marker JSON cleanup/reflow, and ``BookParser`` adapter."""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import pypdfium2 as pdfium
from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from midnight_radio.chunker.normalize import is_playable
from midnight_radio.models import (
    HEADING_KINDS,
    Paragraph,
    ParagraphKind,
    ParsedBook,
    ParsedChapter,
)
from midnight_radio.parsers.base import BookParseError
from midnight_radio.parsers.epub import reflow_paragraphs
from midnight_radio.parsers.pdf_models import PdfModelManager

PdfConversionMode = Literal["no_ocr", "fast"]
MarkerRunner = Callable[[Path, PdfConversionMode, Path | None], dict[str, Any]]

_HASH_CHUNK_SIZE = 65_536
_SAMPLE_PAGE_TARGET = 12
_DIGITAL_PAGE_MIN_CHARS = 80.0
_COVER_MAX_NATIVE_ALNUM = 400
_COVER_IMAGE_MAX_DIM = 640
_DEFAULT_PAGE_HEIGHT = 792.0

_PAGE_ID_RE = re.compile(r"/page/(\d+)/")
_WHITESPACE_RE = re.compile(r"\s+")
_DIGIT_RUN_RE = re.compile(r"\d+")
_MARKDOWN_BOLD_RE = re.compile(r"\*\*(\S(?:.*?\S)?)\*\*")
_MARKDOWN_ITALIC_RE = re.compile(r"(?<!\*)\*(\S(?:[^*\n]*?\S)?)\*(?!\*)")
_TRAILING_HYPHEN_WORD_RE = re.compile(r"([A-Za-z]{2,})-$")

_BARE_FOOTNOTE_TEXT_RE = re.compile(r"^(?:\[\s*\d{1,3}\s*\]|\d{1,3}|[*†‡§]+)$")
_GLUED_FOOTNOTE_LINK_RE = re.compile(r"^([^\d\s]{1,2})(\d{1,2})$")
_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^(?:page\s*)?(?:\d{1,4}|[ivxlcdm]{1,6})$",
    re.IGNORECASE,
)
_EXPLICIT_CHAPTER_TITLE_RE = re.compile(
    r"^(?:chapter|book|part|section|prologue|epilogue|appendix|"
    r"introduction|preface|foreword|afterword|notes|endnotes)\b",
    re.IGNORECASE,
)
_TRAILING_NOTES_HEADING_RE = re.compile(
    r"^(?:notes|endnotes|appendix|bibliography|references)\b",
    re.IGNORECASE,
)
_JUNK_PDF_TITLE_PREFIX_RE = re.compile(
    r"^(?:microsoft\s+(?:word|powerpoint|excel)|(?:corel\s+)?wordperfect|"
    r"adobe\s+pagemaker|quarkxpress)\s*[-:\u2013\u2014]\s*",
    re.IGNORECASE,
)
_JUNK_PDF_TITLE_EXT_RE = re.compile(
    r"\.(?:docx?|rtf|odt|wpd|pptx?|xlsx?|pdf|ps|eps|dvi|tex|qx[dp]|"
    r"indd|fm|html?|txt|pages|key|md)$",
    re.IGNORECASE,
)
_JUNK_PDF_TITLE_PATH_RE = re.compile(
    r"^(?:[A-Za-z]:\\|\\\\|/(?:Users|home|tmp|var)/)",
)
_JUNK_PDF_TITLE_GENERIC_RE = re.compile(
    r"^(?:untitled(?:\s+document)?(?:\s*\d+)?|document\s*\d*|doc\s*\d+|"
    r"powerpoint\s+presentation|slide\s*\d+|noname|no\s+title|unknown|n/?a)$",
    re.IGNORECASE,
)

_NON_SPOKEN_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        "Table",
        "TableGroup",
        "Figure",
        "FigureGroup",
        "Picture",
        "PictureGroup",
        "Diagram",
        "Form",
        "Handwriting",
        "TableOfContents",
        "ComplexRegion",
        "Footnote",
        "Caption",
        "Equation",
        "ChemicalBlock",
        "TableCell",
    }
)
_HEADER_FOOTER_TYPES: frozenset[str] = frozenset({"PageHeader", "PageFooter"})
_IGNORED_TOC_TITLES: frozenset[str] = frozenset(
    {"table of contents", "contents", "cover", "title page", "half title"}
)
_TERMINAL_PUNCT = frozenset({".", "?", "!", ":", ";", "\u2026"})
_TRAILING_CLOSERS = "\"'\u201d\u2019\u00bb\u203a)]} \t\r\n"
_LEADING_OPENERS = "\"'\u201c\u2018\u00ab\u2039([{ \t\r\n"
_DIALOGUE_QUOTES = frozenset({'"', "\u201c", "\u201d"})
_SENTENCE_OR_DIALOGUE_END_PUNCT = frozenset({".", "!", "?", ",", ";", "\u2026"})

# Common English prefixes that naturally retain a hyphen across line/page wraps.
_COMPOUND_HYPHEN_PREFIXES: frozenset[str] = frozenset(
    {
        "self",
        "well",
        "non",
        "anti",
        "co",
        "ex",
        "half",
        "full",
        "all",
        "mid",
        "pre",
        "post",
        "sub",
        "counter",
        "cross",
        "over",
        "under",
        "multi",
        "semi",
        "quasi",
        "pseudo",
        "re",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
    }
)


@dataclass(frozen=True)
class PdfTocEntry:
    """Normalized bookmark entry extracted from a PDF outline."""

    level: int
    page_index: int
    title: str


@dataclass(frozen=True)
class PdfDocumentInfo:
    """Fast structural and text-layer summary obtained via ``pypdfium2``."""

    page_count: int
    title: str | None
    author: str | None
    toc: list[PdfTocEntry]
    avg_chars_per_page: float
    recommended_mode: PdfConversionMode
    cover_bytes: bytes | None = None
    cover_media_type: str | None = None
    page0_alnum_chars: int | None = None


@dataclass(frozen=True)
class _ExtractedBlock:
    page_index: int
    page_height: float
    block_type: str
    bbox: tuple[float, float, float, float] | None
    kind: ParagraphKind
    text: str
    has_continuation: bool


@dataclass(frozen=True)
class _WorkingParagraph:
    kind: ParagraphKind
    text: str
    has_continuation: bool


def _collapse_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def sanitize_pdf_metadata_title(raw_title: str | None) -> str | None:
    """Reject auto-generated office/printer PDF titles so callers fall back to filename."""
    cleaned = _collapse_ws(str(raw_title or ""))
    if not cleaned:
        return None
    if (
        _JUNK_PDF_TITLE_PREFIX_RE.match(cleaned)
        or _JUNK_PDF_TITLE_EXT_RE.search(cleaned)
        or _JUNK_PDF_TITLE_PATH_RE.match(cleaned)
        or _JUNK_PDF_TITLE_GENERIC_RE.match(cleaned)
    ):
        return None
    return cleaned


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _count_alnum(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def _sample_indices(candidates: Sequence[int], limit: int) -> list[int]:
    if len(candidates) <= limit:
        return list(candidates)
    step = (len(candidates) - 1) / float(limit - 1)
    chosen = [candidates[round(i * step)] for i in range(limit)]
    return list(dict.fromkeys(chosen))


def _render_cover_thumbnail(page: Any) -> tuple[bytes | None, str | None]:
    try:
        width, height = page.get_size()
        max_dim = max(float(width), float(height), 1.0)
        scale = min(1.5, float(_COVER_IMAGE_MAX_DIM) / max_dim)
        bitmap = page.render(scale=max(scale, 0.2))
        try:
            pil_image = bitmap.to_pil().convert("RGB")
            if max(pil_image.size) > _COVER_IMAGE_MAX_DIM:
                pil_image.thumbnail(
                    (_COVER_IMAGE_MAX_DIM, _COVER_IMAGE_MAX_DIM),
                )
            buffer = io.BytesIO()
            pil_image.save(buffer, format="JPEG", quality=85)
            data = buffer.getvalue()
            if data:
                return data, "image/jpeg"
        finally:
            bitmap.close()
    except Exception:
        return None, None
    return None, None


def inspect_pdf(path: Path) -> PdfDocumentInfo:
    """Inspect PDF metadata, TOC outline, text density, and optional page-0 cover."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if not pdf_path.is_file():
        raise BookParseError(f"PDF path is not a file: {pdf_path}")

    try:
        doc = pdfium.PdfDocument(str(pdf_path))
    except Exception as exc:
        raise BookParseError(f"Failed to open PDF {pdf_path}: {exc}") from exc

    try:
        page_count = len(doc)
        if page_count <= 0:
            raise BookParseError(f"PDF contains no pages: {pdf_path}")

        raw_meta = doc.get_metadata_dict() or {}
        raw_title = _collapse_ws(str(raw_meta.get("Title") or ""))
        raw_author = _collapse_ws(str(raw_meta.get("Author") or ""))
        title = sanitize_pdf_metadata_title(raw_title)
        author = raw_author or None

        toc: list[PdfTocEntry] = []
        try:
            for item in doc.get_toc():
                dest = item.get_dest()
                page_idx = dest.get_index() if dest is not None else None
                item_title = _collapse_ws(item.get_title() or "")
                level = int(getattr(item, "level", 0) or 0)
                if (
                    page_idx is not None
                    and 0 <= page_idx < page_count
                    and item_title
                ):
                    toc.append(
                        PdfTocEntry(
                            level=level,
                            page_index=page_idx,
                            title=item_title,
                        )
                    )
        except Exception:
            toc = []

        sample_pool = list(range(1, page_count)) if page_count >= 3 else list(range(page_count))
        sample_pages = _sample_indices(sample_pool, _SAMPLE_PAGE_TARGET)

        page0_alnum: int | None = None
        alnum_counts: list[int] = []
        for idx in sample_pages:
            page = doc[idx]
            try:
                tp = page.get_textpage()
                try:
                    chars = _count_alnum(tp.get_text_bounded())
                finally:
                    tp.close()
            finally:
                page.close()
            alnum_counts.append(chars)
            if idx == 0:
                page0_alnum = chars

        if page0_alnum is None:
            page0 = doc[0]
            try:
                tp0 = page0.get_textpage()
                try:
                    page0_alnum = _count_alnum(tp0.get_text_bounded())
                finally:
                    tp0.close()
            finally:
                page0.close()

        avg_chars = sum(alnum_counts) / float(len(alnum_counts)) if alnum_counts else 0.0
        recommended_mode: PdfConversionMode = (
            "no_ocr" if avg_chars >= _DIGITAL_PAGE_MIN_CHARS else "fast"
        )

        cover_bytes: bytes | None = None
        cover_media_type: str | None = None
        if page_count >= 3 and page0_alnum < _COVER_MAX_NATIVE_ALNUM:
            page0 = doc[0]
            try:
                cover_bytes, cover_media_type = _render_cover_thumbnail(page0)
            finally:
                page0.close()

        return PdfDocumentInfo(
            page_count=page_count,
            title=title,
            author=author,
            toc=toc,
            avg_chars_per_page=avg_chars,
            recommended_mode=recommended_mode,
            cover_bytes=cover_bytes,
            cover_media_type=cover_media_type,
            page0_alnum_chars=page0_alnum,
        )
    except BookParseError:
        raise
    except Exception as exc:
        raise BookParseError(f"Failed to inspect PDF {pdf_path}: {exc}") from exc
    finally:
        doc.close()


def _parse_page_index(page_node: Mapping[str, Any], fallback: int) -> int:
    raw_id = str(page_node.get("id") or "")
    match = _PAGE_ID_RE.search(raw_id)
    if match:
        return int(match.group(1))
    return fallback


def _parse_bbox(raw_bbox: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(raw_bbox, Sequence) or len(raw_bbox) != 4:
        return None
    try:
        return (
            float(raw_bbox[0]),
            float(raw_bbox[1]),
            float(raw_bbox[2]),
            float(raw_bbox[3]),
        )
    except (TypeError, ValueError):
        return None


def _iter_leaf_blocks(node: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    block_type = str(node.get("block_type") or "")
    if block_type in _NON_SPOKEN_BLOCK_TYPES:
        return []
    children = node.get("children")
    if isinstance(children, list) and children:
        collected: list[Mapping[str, Any]] = []
        for child in children:
            if isinstance(child, Mapping):
                collected.extend(_iter_leaf_blocks(child))
        return collected
    return [node]


def _has_class_token(tag: Tag, token: str) -> bool:
    raw_classes = tag.get("class")
    if isinstance(raw_classes, str):
        return token in raw_classes.split()
    if isinstance(raw_classes, list):
        return any(token in str(item).split() for item in raw_classes)
    return False


def _extract_plain_text_from_html(
    block_html: str,
    block_type: str,
) -> tuple[ParagraphKind, str, bool]:
    """Normalize Marker block HTML into ``(kind, plain_text, has_continuation)``."""
    if not block_html:
        return ("p", "", False)

    soup = BeautifulSoup(block_html, "lxml")

    has_continuation = any(
        isinstance(tag, Tag) and _has_class_token(tag, "has-continuation")
        for tag in soup.find_all(True)
    )

    kind: ParagraphKind = "p"
    if block_type == "SectionHeader":
        heading_tag = soup.find(lambda t: isinstance(t, Tag) and t.name in HEADING_KINDS)
        kind = cast(ParagraphKind, heading_tag.name if heading_tag is not None else "h2")
    elif block_type == "ListItem" or (
        soup.find("li") is not None and soup.find("p") is None
    ):
        kind = "li"
    elif soup.find("blockquote") is not None:
        kind = "blockquote"

    for span in list(soup.find_all("span")):
        if not isinstance(span, Tag):
            continue
        span_id = str(span.get("id") or "")
        if span_id.startswith("page-") and not _collapse_ws(span.get_text()):
            span.decompose()

    for anchor in list(soup.find_all("a")):
        if not isinstance(anchor, Tag):
            continue
        href = str(anchor.get("href") or "").strip()
        if not href.startswith("#"):
            continue
        anchor_text = _collapse_ws(anchor.get_text())
        if _BARE_FOOTNOTE_TEXT_RE.fullmatch(anchor_text):
            anchor.decompose()
            continue

        non_ws_children = [
            ch
            for ch in anchor.children
            if not isinstance(ch, Comment)
            and not (isinstance(ch, NavigableString) and not str(ch).strip())
        ]
        if non_ws_children and all(
            isinstance(ch, Tag) and ch.name.lower() == "sup"
            for ch in non_ws_children
        ):
            anchor.decompose()
            continue

        if href.startswith("#page-"):
            glued_match = _GLUED_FOOTNOTE_LINK_RE.fullmatch(anchor_text)
            if glued_match is not None:
                anchor.replace_with(glued_match.group(1))

    for sup in list(soup.find_all("sup")):
        if not isinstance(sup, Tag):
            continue
        sup_text = _collapse_ws(sup.get_text())
        if _BARE_FOOTNOTE_TEXT_RE.fullmatch(sup_text):
            sup.decompose()

    for br in list(soup.find_all("br")):
        if isinstance(br, Tag):
            br.replace_with(" ")

    block_els = [t for t in soup.find_all(["p", "li", "div"]) if isinstance(t, Tag)]
    for block_el in block_els:
        block_el.append(" ")

    for tag in list(soup.find_all(["a", "i", "em", "b", "strong"])):
        if isinstance(tag, Tag) and tag.parent is not None:
            tag.unwrap()

    raw_text = soup.get_text()
    cleaned = _collapse_ws(raw_text.replace("\u00ad", ""))
    if cleaned and is_playable(cleaned):
        cleaned = _MARKDOWN_BOLD_RE.sub(r"\1", cleaned)
        cleaned = _MARKDOWN_ITALIC_RE.sub(r"\1", cleaned)
        cleaned = _collapse_ws(cleaned)
    return kind, cleaned, has_continuation


def _normalize_margin_template(text: str) -> str:
    return _DIGIT_RUN_RE.sub("#", _collapse_ws(text).lower())


def _ends_with_terminal_punct(text: str) -> bool:
    core = text.rstrip(_TRAILING_CLOSERS)
    return bool(core) and core[-1] in _TERMINAL_PUNCT


def _starts_with_lowercase(text: str) -> bool:
    stripped = text.lstrip(_LEADING_OPENERS)
    return bool(stripped) and stripped[0].islower()


def _looks_like_body_continuation(
    block: _ExtractedBlock,
    next_block: _ExtractedBlock | None,
) -> bool:
    text = block.text.strip()
    if not text:
        return False
    if text.endswith("-"):
        return True
    if any(ch in _DIALOGUE_QUOTES for ch in text):
        return True
    if (
        not _ends_with_terminal_punct(text)
        and next_block is not None
        and next_block.page_index > block.page_index
        and _starts_with_lowercase(next_block.text)
    ):
        return True
    return False


def _compile_template_regex(template: str) -> re.Pattern[str]:
    pieces: list[str] = []
    for chunk in template.split("#"):
        words = chunk.split()
        escaped = r"\s+".join(re.escape(word) for word in words)
        if chunk.startswith(" ") and words:
            escaped = r"\s+" + escaped
        if chunk.endswith(" ") and words:
            escaped = escaped + r"\s+"
        if not words and chunk:
            escaped = r"\s+"
        pieces.append(escaped)
    return re.compile(r"\d+".join(pieces), re.IGNORECASE)


def _strip_margin_affixes(
    text: str,
    affix_patterns: Sequence[tuple[re.Pattern[str], re.Pattern[str]]],
) -> str:
    cleaned = text.strip()
    changed = True
    while changed and cleaned:
        changed = False
        for lead_re, trail_re in affix_patterns:
            updated = lead_re.sub("", cleaned)
            updated = trail_re.sub("", updated).strip()
            if updated != cleaned:
                cleaned = updated
                changed = True
    return cleaned


def _filter_margin_noise(
    blocks: list[_ExtractedBlock],
    *,
    page_count: int,
) -> list[_ExtractedBlock]:
    template_pages: dict[str, set[int]] = {}
    for blk in blocks:
        if len(blk.text) <= 120:
            tmpl = _normalize_margin_template(blk.text)
            if tmpl:
                template_pages.setdefault(tmpl, set()).add(blk.page_index)

    min_repeat_pages = 2 if page_count <= 6 else 3
    confirmed_repeated_templates: set[str] = set()
    kept: list[_ExtractedBlock] = []

    for idx, blk in enumerate(blocks):
        y0 = blk.bbox[1] if blk.bbox is not None else blk.page_height * 0.5
        y1 = blk.bbox[3] if blk.bbox is not None else blk.page_height * 0.5
        is_hf_type = blk.block_type in _HEADER_FOOTER_TYPES
        in_margin = (
            is_hf_type
            or y0 < 0.14 * blk.page_height
            or y1 > 0.86 * blk.page_height
        )
        if not in_margin:
            kept.append(blk)
            continue

        if _STANDALONE_PAGE_NUM_RE.fullmatch(blk.text):
            continue

        tmpl = _normalize_margin_template(blk.text)
        if (
            len(blk.text) <= 120
            and tmpl
            and len(template_pages.get(tmpl, ())) >= min_repeat_pages
        ):
            if len(tmpl) >= 4 and any(ch.isalpha() for ch in tmpl):
                confirmed_repeated_templates.add(tmpl)
            continue

        next_blk = blocks[idx + 1] if idx + 1 < len(blocks) else None
        if is_hf_type and len(blk.text) <= 80 and not _looks_like_body_continuation(blk, next_blk):
            continue

        kept.append(blk)

    if not confirmed_repeated_templates:
        return kept

    affix_patterns: list[tuple[re.Pattern[str], re.Pattern[str]]] = []
    for tmpl in sorted(confirmed_repeated_templates, key=len, reverse=True):
        base_pat = _compile_template_regex(tmpl).pattern
        affix_patterns.append(
            (
                re.compile(rf"^(?:{base_pat})\s+", re.IGNORECASE),
                re.compile(rf"\s+(?:{base_pat})$", re.IGNORECASE),
            )
        )

    cleaned_kept: list[_ExtractedBlock] = []
    for blk in kept:
        if blk.bbox is None:
            cleaned_kept.append(blk)
            continue
        y0 = blk.bbox[1]
        y1 = blk.bbox[3]
        touches_margin = y0 < 0.14 * blk.page_height or y1 > 0.86 * blk.page_height
        if not touches_margin:
            cleaned_kept.append(blk)
            continue

        stripped = _strip_margin_affixes(blk.text, affix_patterns)
        if not stripped:
            continue
        if stripped != blk.text:
            cleaned_kept.append(
                _ExtractedBlock(
                    page_index=blk.page_index,
                    page_height=blk.page_height,
                    block_type=blk.block_type,
                    bbox=blk.bbox,
                    kind=blk.kind,
                    text=stripped,
                    has_continuation=blk.has_continuation,
                )
            )
        else:
            cleaned_kept.append(blk)

    return cleaned_kept


def _has_unbalanced_dialogue_quotes(text: str) -> bool:
    if text.count('"') % 2 == 1:
        return True
    return text.count("\u201c") != text.count("\u201d")


def _demote_false_heading(kind: ParagraphKind, text: str) -> ParagraphKind:
    if kind not in HEADING_KINDS:
        return kind
    if len(text) > 140 or _starts_with_lowercase(text):
        return "p"
    if _has_unbalanced_dialogue_quotes(text):
        return "p"

    core = text.rstrip(_TRAILING_CLOSERS)
    if (
        core
        and core[-1] in _SENTENCE_OR_DIALOGUE_END_PUNCT
        and not _EXPLICIT_CHAPTER_TITLE_RE.match(text)
    ):
        return "p"
    return kind


def _join_paragraphs(blocks: Sequence[_ExtractedBlock]) -> list[Paragraph]:
    merged: list[_WorkingParagraph] = []
    for blk in blocks:
        if merged and merged[-1].kind == "p" and blk.kind == "p":
            prev = merged[-1]
            hyphen_match = _TRAILING_HYPHEN_WORD_RE.search(prev.text)
            if (
                hyphen_match is not None
                and blk.text
                and blk.text[0].isascii()
                and blk.text[0].islower()
            ):
                prefix = hyphen_match.group(1).lower()
                if prefix in _COMPOUND_HYPHEN_PREFIXES:
                    joined_text = f"{prev.text}{blk.text}"
                else:
                    joined_text = f"{prev.text[:-1]}{blk.text}"
                merged[-1] = _WorkingParagraph(
                    kind="p",
                    text=joined_text,
                    has_continuation=blk.has_continuation,
                )
                continue

            if prev.has_continuation:
                merged[-1] = _WorkingParagraph(
                    kind="p",
                    text=f"{prev.text} {blk.text}",
                    has_continuation=blk.has_continuation,
                )
                continue

        merged.append(
            _WorkingParagraph(
                kind=blk.kind,
                text=blk.text,
                has_continuation=blk.has_continuation,
            )
        )

    as_paragraphs = [
        Paragraph(index=idx, kind=item.kind, text=item.text)
        for idx, item in enumerate(merged)
    ]
    return reflow_paragraphs(as_paragraphs)


def _select_toc_chapter_starts(
    toc: Sequence[PdfTocEntry],
    *,
    page_count: int,
) -> list[tuple[int, str]] | None:
    playable = [entry for entry in toc if is_playable(entry.title)]
    if len(playable) < 2:
        return None

    non_ignored = [
        entry
        for entry in playable
        if _collapse_ws(entry.title).lower() not in _IGNORED_TOC_TITLES
    ]
    if len(non_ignored) >= 2:
        playable = non_ignored

    by_page: dict[int, PdfTocEntry] = {}
    for entry in playable:
        existing = by_page.get(entry.page_index)
        if existing is None or entry.level >= existing.level:
            by_page[entry.page_index] = entry

    collapsed = sorted(by_page.values(), key=lambda item: item.page_index)
    if len(collapsed) < 2:
        return None
    min_page = min(entry.page_index for entry in collapsed)
    max_page = max(entry.page_index for entry in collapsed)
    if max_page < 2:
        return None
    if page_count > 6 and (
        max_page < 3 or (max_page - min_page) < max(2, int(page_count * 0.15))
    ):
        return None
    return [(entry.page_index, entry.title) for entry in collapsed]


def _split_chapters_by_toc(
    blocks: Sequence[_ExtractedBlock],
    toc_starts: Sequence[tuple[int, str]],
    *,
    book_title: str,
) -> list[tuple[str, list[_ExtractedBlock]]]:
    first_start = toc_starts[0][0]
    front_blocks = [blk for blk in blocks if blk.page_index < first_start]

    buckets: list[tuple[str, list[_ExtractedBlock]]] = []
    for idx, (start_page, title) in enumerate(toc_starts):
        end_page = toc_starts[idx + 1][0] if idx + 1 < len(toc_starts) else None
        chapter_blocks = [
            blk
            for blk in blocks
            if blk.page_index >= start_page
            and (end_page is None or blk.page_index < end_page)
        ]
        buckets.append((title, chapter_blocks))

    if front_blocks:
        front_chars = sum(len(blk.text) for blk in front_blocks if is_playable(blk.text))
        if front_chars >= 200:
            buckets.insert(0, (book_title, front_blocks))
        elif buckets:
            first_title, first_blocks = buckets[0]
            buckets[0] = (first_title, [*front_blocks, *first_blocks])
        else:
            buckets.append((book_title, front_blocks))

    return buckets


def _is_front_title_or_author_heading(
    blk: _ExtractedBlock,
    *,
    normalized_title: str,
    normalized_author: str,
) -> bool:
    if blk.page_index > 1:
        return False
    norm_heading = _collapse_ws(blk.text).lower()
    if not norm_heading:
        return False
    if norm_heading == normalized_title:
        return True
    if (
        normalized_author
        and len(norm_heading) >= 3
        and (norm_heading == normalized_author or norm_heading in normalized_author)
    ):
        return True
    return False


def _split_chapters_by_headings(
    blocks: Sequence[_ExtractedBlock],
    *,
    book_title: str,
    book_author: str,
    page_count: int,
) -> list[tuple[str, list[_ExtractedBlock]]]:
    normalized_title = _collapse_ws(book_title).lower()
    normalized_author = _collapse_ws(book_author).lower()
    heading_indices = [
        idx
        for idx, blk in enumerate(blocks)
        if blk.kind in {"h1", "h2"}
        and is_playable(blk.text)
        and len(blk.text) <= 100
        and not _is_front_title_or_author_heading(
            blk,
            normalized_title=normalized_title,
            normalized_author=normalized_author,
        )
    ]

    if 2 <= len(heading_indices) <= 120:
        heading_pages = {blocks[idx].page_index for idx in heading_indices}
        if len(heading_pages) >= 2:
            buckets: list[tuple[str, list[_ExtractedBlock]]] = []
            first_idx = heading_indices[0]
            if first_idx > 0:
                lead = list(blocks[:first_idx])
                lead_chars = sum(len(b.text) for b in lead if is_playable(b.text))
                if lead_chars >= 200:
                    buckets.append((book_title, lead))
                else:
                    # Prepend short preamble into first heading's chapter below.
                    pass
            for pos, start_idx in enumerate(heading_indices):
                end_idx = (
                    heading_indices[pos + 1]
                    if pos + 1 < len(heading_indices)
                    else len(blocks)
                )
                slice_blocks = list(blocks[start_idx:end_idx])
                if pos == 0 and first_idx > 0 and not buckets:
                    slice_blocks = [*blocks[:first_idx], *slice_blocks]
                buckets.append((blocks[start_idx].text, slice_blocks))
            return buckets

    # Single-chapter book, optionally splitting a trailing Notes / Appendix section.
    notes_threshold = int(page_count * 0.75)
    notes_idx = next(
        (
            idx
            for idx, blk in enumerate(blocks)
            if blk.kind in HEADING_KINDS
            and blk.page_index >= notes_threshold
            and _TRAILING_NOTES_HEADING_RE.match(blk.text)
            and idx > 0
        ),
        None,
    )
    if notes_idx is not None:
        return [
            (book_title, list(blocks[:notes_idx])),
            (blocks[notes_idx].text, list(blocks[notes_idx:])),
        ]

    return [(book_title, list(blocks))]


def build_parsed_book_from_marker_json(
    marker_doc: Mapping[str, Any],
    *,
    info: PdfDocumentInfo,
    file_hash: str,
    fallback_title: str,
) -> ParsedBook:
    """Convert Marker ``--output_format json`` payload into a cleaned ``ParsedBook``."""
    raw_pages = marker_doc.get("children")
    if not isinstance(raw_pages, list) or not raw_pages:
        raise BookParseError("PDF conversion produced no pages")

    extracted: list[_ExtractedBlock] = []
    for pos, page_node in enumerate(raw_pages):
        if not isinstance(page_node, Mapping):
            continue
        page_index = _parse_page_index(page_node, pos)
        page_bbox = _parse_bbox(page_node.get("bbox"))
        page_height = (
            (page_bbox[3] - page_bbox[1])
            if page_bbox is not None and (page_bbox[3] - page_bbox[1]) > 0
            else _DEFAULT_PAGE_HEIGHT
        )

        for leaf in _iter_leaf_blocks(page_node):
            block_type = str(leaf.get("block_type") or "Text")
            if block_type in _NON_SPOKEN_BLOCK_TYPES:
                continue
            raw_html = str(leaf.get("html") or "")
            kind, cleaned_text, has_cont = _extract_plain_text_from_html(
                raw_html,
                block_type,
            )
            if not cleaned_text:
                continue
            kind = _demote_false_heading(kind, cleaned_text)
            extracted.append(
                _ExtractedBlock(
                    page_index=page_index,
                    page_height=page_height,
                    block_type=block_type,
                    bbox=_parse_bbox(leaf.get("bbox")),
                    kind=kind,
                    text=cleaned_text,
                    has_continuation=has_cont,
                )
            )

    if not extracted:
        raise BookParseError("PDF contains no readable text blocks")

    if info.page_count >= 3:
        page0_blocks = [blk for blk in extracted if blk.page_index == 0]
        other_blocks = [blk for blk in extracted if blk.page_index != 0]
        page0_is_low_text = (
            info.page0_alnum_chars < 80
            if info.page0_alnum_chars is not None
            else (
                info.cover_bytes is not None
                and sum(_count_alnum(blk.text) for blk in page0_blocks) < 80
            )
        )
        if page0_blocks and other_blocks and page0_is_low_text:
            extracted = other_blocks

    filtered = _filter_margin_noise(extracted, page_count=info.page_count)
    if not filtered:
        raise BookParseError("PDF contains no readable content after header/footer cleanup")

    book_title = (
        sanitize_pdf_metadata_title(info.title)
        or _collapse_ws(fallback_title)
        or "Untitled"
    )
    book_author = info.author or "Unknown Author"

    toc_starts = _select_toc_chapter_starts(info.toc, page_count=info.page_count)
    if toc_starts is not None:
        raw_chapters = _split_chapters_by_toc(
            filtered,
            toc_starts,
            book_title=book_title,
        )
    else:
        raw_chapters = _split_chapters_by_headings(
            filtered,
            book_title=book_title,
            book_author=book_author,
            page_count=info.page_count,
        )

    chapters: list[ParsedChapter] = []
    for raw_title, block_slice in raw_chapters:
        paragraphs = _join_paragraphs(block_slice)
        if not any(is_playable(para.text) for para in paragraphs):
            continue
        reindexed = [
            Paragraph(index=idx, kind=para.kind, text=para.text)
            for idx, para in enumerate(paragraphs)
        ]
        chapters.append(
            ParsedChapter(
                chapter_index=len(chapters),
                title=_collapse_ws(raw_title) or f"Chapter {len(chapters) + 1}",
                paragraphs=reindexed,
            )
        )

    if not chapters:
        raise BookParseError("PDF contains no playable chapters")

    return ParsedBook(
        title=book_title,
        author=book_author,
        file_hash=file_hash,
        chapters=chapters,
        cover_bytes=info.cover_bytes,
        cover_media_type=info.cover_media_type,
    )


def resolve_worker_python() -> str:
    """Return a console-capable Python executable for spawning PDF worker subprocesses."""
    exe_path = Path(sys.executable)
    if sys.platform == "win32" and exe_path.name.lower() in {
        "pythonw.exe",
        "midnight-radio.exe",
        "midnight-radio-app.exe",
    }:
        sibling = exe_path.with_name("python.exe")
        if sibling.is_file():
            return str(sibling)
    return str(exe_path)


def _run_marker_subprocess_sync(
    pdf_path: Path,
    mode: PdfConversionMode,
    models_dir: Path | None,
) -> dict[str, Any]:
    resolved_models = (
        Path(models_dir)
        if models_dir is not None
        else Path("data") / "models" / "indra"
    )
    manager = PdfModelManager(resolved_models)
    if not manager.has_models():
        manager.download_models()

    with tempfile.TemporaryDirectory(prefix="mr-pdf-") as tmp_dir:
        out_json = Path(tmp_dir) / "marker_output.json"
        cmd = [
            resolve_worker_python(),
            "-m",
            "midnight_radio.parsers.pdf_worker",
            "--input",
            str(pdf_path),
            "--output",
            str(out_json),
            "--models-dir",
            str(resolved_models),
            "--mode",
            mode,
        ]
        kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
            )
        result = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            **kwargs,
        )
        if result.returncode != 0:
            detail = extract_worker_error(result.stdout, result.stderr, result.returncode)
            raise BookParseError(f"PDF conversion failed: {detail}")
        if not out_json.is_file():
            raise BookParseError("PDF conversion completed without producing JSON output")
        try:
            payload = json.loads(out_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BookParseError(f"Failed to read Marker JSON output: {exc}") from exc
        if not isinstance(payload, dict):
            raise BookParseError("Marker JSON output must be an object")
        return payload


def extract_worker_error(stdout: str, stderr: str, returncode: int) -> str:
    """Extract the most informative error message from a failed PDF worker process."""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "error":
            detail = str(event.get("detail") or "").strip()
            if detail:
                return detail
    stderr_lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if stderr_lines:
        return stderr_lines[-1][:240]
    return f"worker exited with code {returncode}"


class PdfParser:
    """``BookParser`` implementation for PDF books using Marker + Indra ONNX."""

    def __init__(
        self,
        models_dir: Path | None = None,
        *,
        marker_runner: MarkerRunner | None = None,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else None
        self._marker_runner = marker_runner or _run_marker_subprocess_sync

    def parse(self, path: Path) -> ParsedBook:
        """Inspect a PDF, run Marker layout extraction, and return cleaned chapters."""
        pdf_path = Path(path)
        info = inspect_pdf(pdf_path)
        file_hash = _compute_sha256(pdf_path)
        marker_doc = self._marker_runner(
            pdf_path,
            info.recommended_mode,
            self.models_dir,
        )
        return build_parsed_book_from_marker_json(
            marker_doc,
            info=info,
            file_hash=file_hash,
            fallback_title=pdf_path.stem or "Untitled",
        )


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a local file path."""
    return _compute_sha256(Path(path))


__all__ = [
    "MarkerRunner",
    "PdfConversionMode",
    "PdfDocumentInfo",
    "PdfParser",
    "PdfTocEntry",
    "build_parsed_book_from_marker_json",
    "compute_file_sha256",
    "extract_worker_error",
    "inspect_pdf",
    "resolve_worker_python",
]
