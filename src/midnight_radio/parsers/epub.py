"""EPUB book parser built on ebooklib and BeautifulSoup (lxml-xml)."""

from __future__ import annotations

import hashlib
import html.entities
import posixpath
import re
import urllib.parse
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import ebooklib
from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from bs4.element import NamespacedAttribute, PageElement
from ebooklib import epub
from lxml import etree

from midnight_radio.chunker.normalize import is_playable
from midnight_radio.models import (
    Paragraph,
    ParagraphKind,
    ParsedBook,
    ParsedChapter,
)
from midnight_radio.parsers.base import BookParseError

_HASH_CHUNK_SIZE = 65_536
_EPUB_OPS_NS = "http://www.idpf.org/2007/ops"
_XML_NAMED_ENTITIES = frozenset({"amp", "lt", "gt", "quot", "apos"})
_NAMED_ENTITY_RE = re.compile(r"&([A-Za-z][A-Za-z0-9]*);")
_HTML_TAG_RE = re.compile(r"<html\b", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

_BLOCK_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "li"})
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_CONTAINER_BLOCK_TAGS = frozenset({"blockquote", "li"})
_NON_SPOKEN_TAGS = frozenset({"script", "style", "nav", "noscript"})
_TOC_NAV_TYPES = ("toc", "landmarks", "page-list")
_EXTERNAL_HREF_SCHEMES = ("http://", "https://", "mailto:", "tel:", "ftp://", "javascript:")
_BARE_FOOTNOTE_TEXT_RE = re.compile(r"^(?:\[\s*\d{1,3}\s*\]|\d{1,3}|[*†‡§]+)$")
_TERMINAL_PUNCT = frozenset({".", "?", "!", ":", ";", "\u2026"})
_TRAILING_CLOSERS = "\"'\u201d\u2019\u00bb\u203a)]} \t\r\n"
_MAX_SUBTITLE_LENGTH = 120
_BOLD_TAGS = frozenset({"b", "strong"})
_ITALIC_TAGS = frozenset({"i", "em"})
_STYLE_TAGS = _BOLD_TAGS | _ITALIC_TAGS
_HEADING_CLASS_RE = re.compile(
    r"(?:^|[-_])(?:(?:chapter|chap|ch|book|part|section|sec)[-_]?)?"
    r"(?:sub[-_]?)?(?:title|head(?:ing|er)?)(?:$|[-_\d])"
)
_HEADING_EPUB_TYPES = ("subtitle", "title", "bridgehead")
_INTERNAL_SENTENCE_PUNCT_RE = re.compile(r"[.!?;…\u2026]")
_TRAILING_CONTINUATION_PUNCT = frozenset({",", "\u2014", "\u2013", "-"})
_LEADING_OPENERS = "\"'\u201c\u2018\u00ab\u2039([{ \t\r\n"
_WORD_TOKEN_RE = re.compile(r"[^\W\d_]+(?:['\u2019-][^\W\d_]+)*")
_LEADING_LIST_MARKER_RE = re.compile(r"^\([a-z]\)\s+")
_TITLE_MINOR_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "but",
        "or",
        "nor",
        "for",
        "yet",
        "so",
        "as",
        "at",
        "by",
        "in",
        "of",
        "off",
        "on",
        "per",
        "to",
        "up",
        "via",
        "from",
        "into",
        "onto",
        "over",
        "with",
        "about",
        "after",
        "down",
        "like",
        "near",
        "out",
        "past",
        "through",
        "under",
        "upon",
    }
)


def _collapse_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _decode_xhtml(raw_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1")


def _replace_html_named_entities(text: str) -> str:
    """Convert non-XML HTML named entities (e.g. &mdash;, &nbsp;) to numeric refs for lxml-xml."""

    def _sub(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in _XML_NAMED_ENTITIES:
            return match.group(0)
        resolved = html.entities.html5.get(f"{name};")
        if resolved is None:
            return match.group(0)
        return "".join(f"&#{ord(ch)};" for ch in resolved)

    return _NAMED_ENTITY_RE.sub(_sub, text)


def _prepare_xml_text(raw_text: str) -> str:
    text = _replace_html_named_entities(raw_text)
    if "epub:" in text and "xmlns:epub" not in text.lower():
        text = _HTML_TAG_RE.sub(f'<html xmlns:epub="{_EPUB_OPS_NS}"', text, count=1)
    return text


def _parse_xhtml_soup(raw_bytes: bytes) -> BeautifulSoup:
    raw_text = _decode_xhtml(raw_bytes)
    xml_text = _prepare_xml_text(raw_text)
    soup = BeautifulSoup(xml_text, "lxml-xml")
    if _find_tag_ci(soup, "body") is not None:
        return soup
    return BeautifulSoup(raw_text, "lxml")


def _find_tag_ci(root: Tag | BeautifulSoup, name: str) -> Tag | None:
    target = name.lower()
    found = root.find(lambda t: isinstance(t, Tag) and t.name.lower() == target)
    return found if isinstance(found, Tag) else None


def _attr_tokens(value: object) -> set[str]:
    if isinstance(value, str):
        return {part.lower() for part in value.split() if part}
    if isinstance(value, list):
        tokens: set[str] = set()
        for item in value:
            tokens.update(part.lower() for part in str(item).split() if part)
        return tokens
    return set()


def _has_epub_type(tag: Tag, token: str) -> bool:
    """Return True when tag declares epub:type=<token> or ARIA role=doc-<token>."""
    target = token.lower()
    role_target = f"doc-{target}"
    for key, value in tag.attrs.items():
        if isinstance(key, NamespacedAttribute):
            is_epub_type = (key.prefix or "").lower() == "epub" and key.name.lower() == "type"
        else:
            key_str = str(key).lower()
            is_epub_type = key_str == "epub:type"
            if key_str == "role" and role_target in _attr_tokens(value):
                return True
        if is_epub_type and target in _attr_tokens(value):
            return True
    return False


def _is_footnote_anchor_only_sup(tag: Tag) -> bool:
    """Return True for <a> wrapping only <sup> marker(s), e.g. <a href="#fn1"><sup>1</sup></a>."""
    if tag.name.lower() != "a":
        return False
    has_sup = False
    for child in tag.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            if child.strip():
                return False
            continue
        if isinstance(child, Tag) and child.name.lower() == "sup":
            has_sup = True
            continue
        return False
    return has_sup


def _is_footnote_sup(tag: Tag) -> bool:
    """Return True for <sup> containing an <a> or marked epub:type="noteref"."""
    if tag.name.lower() != "sup":
        return False
    if _has_epub_type(tag, "noteref"):
        return True
    return tag.find(lambda t: isinstance(t, Tag) and t.name.lower() == "a") is not None


def _is_bare_footnote_link(tag: Tag) -> bool:
    """Return True for inline <a> markers whose text is purely a short footnote cue."""
    if tag.name.lower() != "a":
        return False
    if any(
        isinstance(parent, Tag) and parent.name.lower() in _HEADING_TAGS
        for parent in tag.parents
    ):
        return False

    raw_href = tag.get("href")
    if not isinstance(raw_href, str):
        return False
    href = raw_href.strip()
    if not href or href.lower().startswith(_EXTERNAL_HREF_SCHEMES):
        return False

    if _has_block_descendant(tag):
        return False
    if tag.find(lambda t: isinstance(t, Tag) and t.name.lower() in {"img", "svg"}) is not None:
        return False

    text = _collapse_ws(_node_inline_text(tag))
    if not _BARE_FOOTNOTE_TEXT_RE.fullmatch(text):
        return False

    if "#" not in href:
        enclosing_li = tag.find_parent(
            lambda t: isinstance(t, Tag) and t.name.lower() == "li"
        )
        if enclosing_li is not None and _collapse_ws(_node_inline_text(enclosing_li)) == text:
            return False

    return True


def _node_inline_text(node: PageElement) -> str:
    if isinstance(node, Comment):
        return ""
    if isinstance(node, NavigableString):
        return str(node)
    if isinstance(node, Tag):
        if node.name.lower() == "br":
            return " "
        return "".join(_node_inline_text(child) for child in node.children)
    return ""


def _has_block_descendant(tag: Tag) -> bool:
    return (
        tag.find(lambda t: isinstance(t, Tag) and t.name.lower() in _BLOCK_TAGS) is not None
    )


def _normalize_href(href: str) -> tuple[str, bool]:
    has_fragment = "#" in href
    base = href.split("#", 1)[0]
    unquoted = urllib.parse.unquote(base).replace("\\", "/").strip()
    if not unquoted:
        return "", has_fragment
    stripped = unquoted.lstrip("/")
    normalized = posixpath.normpath(stripped)
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if normalized == ".":
        return "", has_fragment
    return normalized, has_fragment


def _extract_toc_entries(nodes: Iterable[Any]) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for node in nodes:
        if isinstance(node, (tuple, list)):
            entries.extend(_extract_toc_entries(node))
            continue

        href = getattr(node, "href", None) or getattr(node, "file_name", None)
        title = getattr(node, "title", None)
        if href and title:
            entries.append((str(href), str(title)))
    return entries


def _build_toc_title_map(book: epub.EpubBook, spine_hrefs: list[str]) -> dict[str, str]:
    """Map normalized spine hrefs to human-readable TOC titles."""
    basename_counts: dict[str, int] = {}
    for raw_href in spine_hrefs:
        norm, _ = _normalize_href(raw_href)
        if norm:
            base = posixpath.basename(norm)
            basename_counts[base] = basename_counts.get(base, 0) + 1
    unique_basenames = {base for base, count in basename_counts.items() if count == 1}

    exact: dict[str, tuple[str, bool]] = {}
    by_base: dict[str, tuple[str, bool]] = {}

    for raw_href, raw_title in _extract_toc_entries(book.toc):
        title = _collapse_ws(raw_title)
        if not title:
            continue
        norm, has_frag = _normalize_href(raw_href)
        if not norm:
            continue

        prev_exact = exact.get(norm)
        if prev_exact is None or (prev_exact[1] and not has_frag):
            exact[norm] = (title, has_frag)

        base = posixpath.basename(norm)
        if base in unique_basenames:
            prev_base = by_base.get(base)
            if prev_base is None or (prev_base[1] and not has_frag):
                by_base[base] = (title, has_frag)

    resolved: dict[str, str] = {}
    for raw_href in spine_hrefs:
        norm, _ = _normalize_href(raw_href)
        if not norm:
            continue
        if norm in exact:
            resolved[norm] = exact[norm][0]
        else:
            base = posixpath.basename(norm)
            if base in by_base:
                resolved[norm] = by_base[base][0]
    return resolved


def _extract_cover(book: epub.EpubBook) -> tuple[bytes | None, str | None]:
    def _valid_cover(item: Any) -> tuple[bytes | None, str | None]:
        if item is None:
            return None, None
        content = item.get_content()
        if not content:
            return None, None
        media_type = getattr(item, "media_type", None) or None
        return bytes(content), media_type

    items = list(book.get_items())

    for item in items:
        props = getattr(item, "properties", None) or []
        if "cover-image" in props or item.get_type() == ebooklib.ITEM_COVER:
            content, media_type = _valid_cover(item)
            if content is not None:
                return content, media_type

    cover_ids: list[str] = []
    for _val, attrs in book.get_metadata("OPF", "cover"):
        if isinstance(attrs, dict) and attrs.get("content"):
            cover_ids.append(str(attrs["content"]))
    for _val, attrs in book.get_metadata("OPF", "meta"):
        if isinstance(attrs, dict) and attrs.get("name") == "cover" and attrs.get("content"):
            cover_ids.append(str(attrs["content"]))

    for cover_id in cover_ids:
        content, media_type = _valid_cover(book.get_item_with_id(cover_id))
        if content is not None:
            return content, media_type

    for item in items:
        if item.get_type() != ebooklib.ITEM_IMAGE:
            continue
        item_id = str(getattr(item, "id", "") or "").lower()
        item_name = str(item.get_name() or "").lower()
        if "cover" in item_id or "cover" in item_name:
            content, media_type = _valid_cover(item)
            if content is not None:
                return content, media_type

    return None, None


def _is_toc_nav(tag: Tag) -> bool:
    if tag.name.lower() != "nav":
        return False
    return any(_has_epub_type(tag, nav_type) for nav_type in _TOC_NAV_TYPES)


def _strip_non_spoken_elements(body: Tag) -> None:
    non_spoken = body.find_all(
        lambda t: isinstance(t, Tag) and t.name.lower() in _NON_SPOKEN_TAGS
    )
    for el in list(non_spoken):
        if el.parent is not None:
            el.decompose()

    for el in list(body.find_all(lambda t: isinstance(t, Tag) and _has_epub_type(t, "pagebreak"))):
        if el.parent is not None:
            el.decompose()

    for el in list(body.find_all(lambda t: isinstance(t, Tag) and _has_epub_type(t, "noteref"))):
        if el.parent is not None and el.name.lower() in {"sup", "a"}:
            el.decompose()

    for el in list(body.find_all(lambda t: isinstance(t, Tag) and _is_footnote_sup(t))):
        if el.parent is not None:
            el.decompose()

    for el in list(body.find_all(lambda t: isinstance(t, Tag) and _is_footnote_anchor_only_sup(t))):
        if el.parent is not None:
            el.decompose()

    for el in list(body.find_all(lambda t: isinstance(t, Tag) and _is_bare_footnote_link(t))):
        if el.parent is not None:
            el.decompose()


def _ends_with_continuation_punct(text: str) -> bool:
    """Return True when text ends with continuation punctuation like a comma or dash."""
    core = text.rstrip(_TRAILING_CLOSERS)
    return bool(core) and core[-1] in _TRAILING_CONTINUATION_PUNCT


def _starts_with_uppercase(text: str) -> bool:
    """Return True when the first non-opening character of text is uppercase."""
    stripped = text.lstrip(_LEADING_OPENERS)
    return bool(stripped) and stripped[0].isupper()


def _has_heading_or_subtitle_class(tag: Tag) -> bool:
    """Return True when tag carries heading/subtitle class names or epub:type metadata."""
    for epub_type in _HEADING_EPUB_TYPES:
        if _has_epub_type(tag, epub_type):
            return True
    for token in _attr_tokens(tag.get("class")):
        if _HEADING_CLASS_RE.search(token):
            return True
    return False


def _is_wholly_styled(tag: Tag, style_tags: frozenset[str]) -> bool:
    """Return True when every alphanumeric text node inside tag sits within style_tags."""
    has_alnum = False
    for desc in tag.descendants:
        # Comment subclasses NavigableString in BeautifulSoup, so skip comments first.
        if isinstance(desc, Comment):
            continue
        if isinstance(desc, NavigableString):
            text = str(desc)
            if not any(ch.isalnum() for ch in text):
                continue
            has_alnum = True
            cur = desc.parent
            found = False
            while cur is not None and cur is not tag:
                if isinstance(cur, Tag) and cur.name.lower() in style_tags:
                    found = True
                    break
                cur = cur.parent
            if not found:
                return False
    return has_alnum


def _looks_like_title_case_heading(
    text: str,
    *,
    allow_internal_punct: bool = False,
    require_capitalized_last_word: bool = True,
) -> bool:
    """Return True when text resembles a short Title-Case heading or subtitle."""
    if not text or len(text) > _MAX_SUBTITLE_LENGTH:
        return False
    if _ends_with_terminal_punct(text) or _ends_with_continuation_punct(text):
        return False
    if not allow_internal_punct and _INTERNAL_SENTENCE_PUNCT_RE.search(text):
        return False
    words = _WORD_TOKEN_RE.findall(text)
    if not words:
        return False
    start_idx = 1 if len(words) > 1 and _LEADING_LIST_MARKER_RE.match(text) else 0
    check_words = words[start_idx:]
    if not check_words:
        return False
    if not check_words[0][0].isupper():
        return False
    if require_capitalized_last_word and not check_words[-1][0].isupper():
        return False
    cap_count = sum(1 for w in check_words if w[0].isupper())
    sig_words = [
        w
        for idx, w in enumerate(check_words)
        if idx == 0
        or (require_capitalized_last_word and idx == len(check_words) - 1)
        or w.lower() not in _TITLE_MINOR_WORDS
    ]
    if (
        not require_capitalized_last_word
        and not check_words[-1][0].isupper()
        and len(sig_words) < 2
    ):
        return False
    sig_cap = sum(1 for w in sig_words if w[0].isupper())
    return (sig_cap / len(sig_words)) >= 0.8 and (cap_count / len(check_words)) >= 0.5


def _promoted_heading_kind(
    node: Tag,
    cleaned: str,
    paragraphs: Sequence[Paragraph],
) -> ParagraphKind | None:
    """Promote a styled or heading-classed <p> subtitle to h2/h3 when safe."""
    if len(cleaned) > _MAX_SUBTITLE_LENGTH or not is_playable(cleaned):
        return None
    if _ends_with_terminal_punct(cleaned):
        return None

    at_section_start = (not paragraphs) or paragraphs[-1].is_heading
    has_class = _has_heading_or_subtitle_class(node)
    is_bold = _is_wholly_styled(node, _BOLD_TAGS)
    is_styled = is_bold or _is_wholly_styled(node, _STYLE_TAGS)

    promote = False
    if has_class or is_bold:
        promote = True
    elif is_styled and not _ends_with_continuation_punct(cleaned):
        if at_section_start or _looks_like_title_case_heading(
            cleaned,
            allow_internal_punct=True,
            require_capitalized_last_word=False,
        ):
            promote = True

    if not promote:
        return None
    return "h2" if not paragraphs else "h3"


def _extract_standard_paragraphs(body: Tag) -> list[Paragraph]:
    paragraphs: list[Paragraph] = []

    def _emit(kind: ParagraphKind, raw_text: str, source_node: Tag | None = None) -> None:
        cleaned = _collapse_ws(raw_text)
        if cleaned:
            if kind == "p" and source_node is not None and source_node.name.lower() == "p":
                promoted = _promoted_heading_kind(source_node, cleaned, paragraphs)
                if promoted is not None:
                    kind = promoted
            paragraphs.append(Paragraph(index=len(paragraphs), kind=kind, text=cleaned))

    def _walk(node: Tag, inherited_kind: ParagraphKind | None) -> None:
        tag_name = node.name.lower()
        if tag_name in _BLOCK_TAGS:
            own_kind = cast(ParagraphKind, tag_name)
            effective_kind = inherited_kind or own_kind
            if not _has_block_descendant(node):
                _emit(
                    effective_kind,
                    _node_inline_text(node),
                    source_node=node if effective_kind == "p" else None,
                )
                return

            child_inherited = (
                own_kind if tag_name in _CONTAINER_BLOCK_TAGS else inherited_kind
            )
            inline_buf: list[str] = []

            def _flush_inline() -> None:
                if inline_buf:
                    _emit(effective_kind, "".join(inline_buf))
                    inline_buf.clear()

            for child in node.children:
                if isinstance(child, Comment):
                    continue
                if isinstance(child, NavigableString):
                    inline_buf.append(str(child))
                    continue
                if isinstance(child, Tag):
                    child_name = child.name.lower()
                    if child_name in _BLOCK_TAGS or _has_block_descendant(child):
                        _flush_inline()
                        _walk(child, child_inherited)
                    else:
                        inline_buf.append(_node_inline_text(child))
            _flush_inline()
            return

        for child in node.children:
            if isinstance(child, Tag):
                _walk(child, inherited_kind)

    _walk(body, None)
    return paragraphs


def _ends_with_terminal_punct(text: str) -> bool:
    core = text.rstrip(_TRAILING_CLOSERS)
    return bool(core) and core[-1] in _TERMINAL_PUNCT


def reflow_paragraphs(paragraphs: Sequence[Paragraph]) -> list[Paragraph]:
    """Merge consecutive playable body ``p`` paragraphs split mid-sentence."""
    merged: list[Paragraph] = []
    for para in paragraphs:
        if merged:
            prev = merged[-1]
            if (
                prev.kind == "p"
                and para.kind == "p"
                and is_playable(prev.text)
                and is_playable(para.text)
                and not _ends_with_terminal_punct(prev.text)
                and not (
                    _looks_like_title_case_heading(prev.text)
                    and _starts_with_uppercase(para.text)
                )
            ):
                merged[-1] = Paragraph(
                    index=prev.index,
                    kind="p",
                    text=f"{prev.text} {para.text}",
                )
                continue
        merged.append(Paragraph(index=len(merged), kind=para.kind, text=para.text))
    return merged


def _extract_fallback_paragraphs(body: Tag) -> list[Paragraph]:
    paragraphs: list[Paragraph] = []

    def _walk_fallback(container: Tag) -> None:
        buf: list[str] = []

        def _flush() -> None:
            if not buf:
                return
            cleaned = _collapse_ws("".join(buf))
            buf.clear()
            if cleaned:
                paragraphs.append(Paragraph(index=len(paragraphs), kind="p", text=cleaned))

        for child in container.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                buf.append(str(child))
                continue
            if isinstance(child, Tag):
                child_name = child.name.lower()
                if child_name == "br":
                    _flush()
                    continue
                has_nested_split = child_name == "div" or (
                    child.find(lambda t: isinstance(t, Tag) and t.name.lower() in {"div", "br"})
                    is not None
                )
                if has_nested_split:
                    _flush()
                    _walk_fallback(child)
                else:
                    buf.append(_node_inline_text(child))
        _flush()

    _walk_fallback(body)
    return paragraphs


def _extract_document_paragraphs(raw_bytes: bytes) -> tuple[list[Paragraph], str | None]:
    soup = _parse_xhtml_soup(raw_bytes)
    title_tag = _find_tag_ci(soup, "title")
    doc_title = _collapse_ws(title_tag.get_text()) if title_tag is not None else None

    body = _find_tag_ci(soup, "body")
    if body is None:
        return [], doc_title

    has_semantic_nav = any(
        isinstance(nav, Tag) and _is_toc_nav(nav)
        for nav in body.find_all(lambda t: isinstance(t, Tag) and t.name.lower() == "nav")
    )

    _strip_non_spoken_elements(body)

    paragraphs = _extract_standard_paragraphs(body)
    if has_semantic_nav and not any(not p.is_heading for p in paragraphs):
        return [], doc_title

    if paragraphs:
        paragraphs = reflow_paragraphs(paragraphs)
    else:
        paragraphs = _extract_fallback_paragraphs(body)
        if has_semantic_nav and len(paragraphs) <= 1:
            return [], doc_title

    return paragraphs, doc_title


def _resolve_chapter_title(
    *,
    chapter_index: int,
    file_name: str,
    toc_title: str | None,
    doc_title: str | None,
    paragraphs: list[Paragraph],
) -> str:
    if toc_title:
        return toc_title

    for paragraph in paragraphs:
        if paragraph.is_heading and paragraph.text:
            return paragraph.text

    if doc_title:
        lowered = doc_title.lower()
        stem = Path(file_name).stem.lower()
        base = Path(file_name).name.lower()
        if lowered not in {"unknown", stem, base}:
            return doc_title

    return f"Chapter {chapter_index + 1}"


class EpubParser:
    """BookParser implementation for local EPUB2 and EPUB3 archives."""

    def parse(self, path: Path) -> ParsedBook:
        """Extract metadata, optional cover bytes, and cleaned chapters in spine order."""
        epub_path = Path(path)
        if not epub_path.exists():
            raise FileNotFoundError(f"EPUB file not found: {epub_path}")
        if not epub_path.is_file():
            raise BookParseError(f"EPUB path is not a file: {epub_path}")

        file_hash = _compute_sha256(epub_path)

        reader = epub.EpubReader(str(epub_path), options={"ignore_ncx": False})
        try:
            book = reader.load()
            reader.process()
        except (
            zipfile.BadZipFile,
            epub.EpubException,
            KeyError,
            OSError,
            etree.Error,
            ValueError,
        ) as exc:
            raise BookParseError(f"Failed to parse EPUB {epub_path}: {exc}") from exc
        finally:
            if isinstance(reader.zf, zipfile.ZipFile):
                reader.zf.close()

        raw_titles = [
            _collapse_ws(val)
            for val, _attrs in book.get_metadata("DC", "title")
            if val and _collapse_ws(val)
        ]
        book_title = raw_titles[0] if raw_titles else (epub_path.stem or "Untitled")

        raw_authors = [
            _collapse_ws(val)
            for val, _attrs in book.get_metadata("DC", "creator")
            if val and _collapse_ws(val)
        ]
        book_author = ", ".join(raw_authors) if raw_authors else "Unknown Author"

        cover_bytes, cover_media_type = _extract_cover(book)

        spine_items: list[epub.EpubItem] = []
        for entry in book.spine:
            item_id = entry[0] if isinstance(entry, tuple) else entry
            item = book.get_item_with_id(item_id)
            if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
                continue
            props = getattr(item, "properties", None) or []
            if "nav" in props or isinstance(item, epub.EpubNav):
                continue
            spine_items.append(item)

        spine_hrefs = [str(item.get_name() or "") for item in spine_items]
        toc_titles = _build_toc_title_map(book, spine_hrefs)

        chapters: list[ParsedChapter] = []
        for item in spine_items:
            raw_content = (
                item.content
                if getattr(item, "content", None) is not None
                else item.get_content()
            )
            if not raw_content:
                continue
            raw_bytes = (
                raw_content.encode("utf-8")
                if isinstance(raw_content, str)
                else bytes(raw_content)
            )
            paragraphs, doc_title = _extract_document_paragraphs(raw_bytes)
            if not paragraphs:
                continue

            file_name = str(item.get_name() or "")
            norm_href, _ = _normalize_href(file_name)
            chapter_index = len(chapters)
            chapter_title = _resolve_chapter_title(
                chapter_index=chapter_index,
                file_name=file_name,
                toc_title=toc_titles.get(norm_href),
                doc_title=doc_title,
                paragraphs=paragraphs,
            )
            chapters.append(
                ParsedChapter(
                    chapter_index=chapter_index,
                    title=chapter_title,
                    paragraphs=paragraphs,
                )
            )

        if not chapters:
            raise BookParseError(f"EPUB contains no readable chapters: {epub_path}")

        return ParsedBook(
            title=book_title,
            author=book_author,
            file_hash=file_hash,
            chapters=chapters,
            cover_bytes=cover_bytes,
            cover_media_type=cover_media_type,
        )
