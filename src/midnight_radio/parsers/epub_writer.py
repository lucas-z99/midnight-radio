"""Write clean, lightweight EPUB3 files from ``ParsedBook`` domain objects."""

from __future__ import annotations

import html
import os
import uuid
from pathlib import Path

from ebooklib import epub

from midnight_radio.models import ParsedBook, ParsedChapter

_COVER_EXT_BY_MEDIA_TYPE: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/svg+xml": ".svg",
}


def _infer_cover_extension(media_type: str | None) -> str:
    if not media_type:
        return ".jpg"
    normalized = media_type.split(";", 1)[0].strip().lower()
    return _COVER_EXT_BY_MEDIA_TYPE.get(normalized, ".jpg")


def _render_chapter_xhtml(chapter: ParsedChapter) -> bytes:
    """Render a ``ParsedChapter`` into clean semantic XHTML matching ``EpubParser``."""
    parts: list[str] = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">',
        "<head>",
        f"  <title>{html.escape(chapter.title, quote=False)}</title>",
        "</head>",
        "<body>",
    ]

    in_list = False
    for para in chapter.paragraphs:
        escaped = html.escape(para.text, quote=False)
        if para.kind == "li":
            if not in_list:
                parts.append("  <ul>")
                in_list = True
            parts.append(f"    <li>{escaped}</li>")
            continue

        if in_list:
            parts.append("  </ul>")
            in_list = False

        if para.is_heading:
            parts.append(f"  <{para.kind}>{escaped}</{para.kind}>")
        elif para.kind == "blockquote":
            parts.append(f"  <blockquote><p>{escaped}</p></blockquote>")
        else:
            parts.append(f"  <p>{escaped}</p>")

    if in_list:
        parts.append("  </ul>")

    parts.extend(["</body>", "</html>", ""])
    return "\n".join(parts).encode("utf-8")


def write_parsed_book_epub(
    parsed: ParsedBook,
    dest_path: Path,
    *,
    source_hash: str | None = None,
) -> Path:
    """Serialize a ``ParsedBook`` atomically as a clean EPUB file at ``dest_path``."""
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    resolved_hash = (source_hash or parsed.file_hash).strip()
    title = parsed.title.strip() or "Untitled"
    author = parsed.author.strip() or "Unknown Author"

    book = epub.EpubBook()
    book.set_identifier(f"urn:midnight-radio:sha256:{resolved_hash}")
    book.set_title(title)
    book.set_language("en")
    book.add_author(author)
    if resolved_hash:
        book.add_metadata(
            None,
            "meta",
            "",
            {"name": "midnight-radio:source-hash", "content": resolved_hash},
        )

    if parsed.cover_bytes:
        ext = _infer_cover_extension(parsed.cover_media_type)
        book.set_cover(f"cover{ext}", parsed.cover_bytes, create_page=False)

    chapter_items: list[epub.EpubHtml] = []
    toc_links: list[epub.Link] = []
    for idx, chapter in enumerate(parsed.chapters):
        file_name = f"ch{idx:04d}.xhtml"
        item = epub.EpubHtml(
            title=chapter.title or f"Chapter {idx + 1}",
            file_name=file_name,
            lang="en",
        )
        item.content = _render_chapter_xhtml(chapter)
        book.add_item(item)
        chapter_items.append(item)
        toc_links.append(epub.Link(file_name, item.title, f"ch-{idx}"))

    if not chapter_items:
        raise ValueError("Cannot write an EPUB with zero chapters")

    book.toc = tuple(toc_links)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *chapter_items]

    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        epub.write_epub(str(tmp_path), book, options={"raise_exceptions": True})
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return target
