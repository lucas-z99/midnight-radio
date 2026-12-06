"""Domain models for parsed books, stored chapters, and reading progress."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

ParagraphKind = Literal["h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "li"]

HEADING_KINDS: frozenset[str] = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
PARAGRAPH_KINDS: frozenset[str] = HEADING_KINDS | frozenset({"p", "blockquote", "li"})


@dataclass(frozen=True)
class Paragraph:
    """A single cleaned structural paragraph or heading within a chapter."""

    index: int
    kind: ParagraphKind
    text: str

    @property
    def is_heading(self) -> bool:
        """Return True when this paragraph represents a section heading."""
        return self.kind in HEADING_KINDS

    def to_dict(self) -> dict[str, Any]:
        """Serialize paragraph to a JSON-compatible dictionary."""
        return {
            "index": self.index,
            "kind": self.kind,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Paragraph:
        """Deserialize a paragraph from a stored dictionary."""
        raw_kind = str(data["kind"])
        if raw_kind not in PARAGRAPH_KINDS:
            raise ValueError(f"Unsupported paragraph kind: {raw_kind!r}")
        return cls(
            index=int(data["index"]),
            kind=cast(ParagraphKind, raw_kind),
            text=str(data["text"]),
        )


@dataclass(frozen=True)
class ParsedChapter:
    """Cleaned chapter produced by a BookParser."""

    chapter_index: int
    title: str
    paragraphs: list[Paragraph]


@dataclass(frozen=True)
class ParsedBook:
    """Complete parsed book metadata, cover bytes, and cleaned chapters."""

    title: str
    author: str
    file_hash: str
    chapters: list[ParsedChapter]
    cover_bytes: bytes | None = None
    cover_media_type: str | None = None


@dataclass(frozen=True)
class BookRecord:
    """Persisted library metadata row for a book."""

    id: str
    title: str
    author: str
    file_hash: str
    epub_path: str
    chapter_count: int
    created_at: str
    vault_stem: str = ""


@dataclass(frozen=True)
class ChapterSummary:
    """Lightweight chapter metadata for table-of-contents listings."""

    chapter_index: int
    title: str
    paragraph_count: int


@dataclass(frozen=True)
class ChapterRecord:
    """Persisted chapter contents including cleaned paragraphs."""

    book_id: str
    chapter_index: int
    title: str
    paragraphs: list[Paragraph]


@dataclass(frozen=True)
class ReadingState:
    """Offset-stable persisted bookmark and playback settings for a book."""

    book_id: str
    chapter_index: int
    paragraph_index: int
    char_offset: int
    voice: str
    speed: float
    updated_at: str


@dataclass(frozen=True)
class BookSummary:
    """Library listing entry pairing book metadata with optional reading progress."""

    book: BookRecord
    reading_state: ReadingState | None = None


@dataclass(frozen=True)
class SaveBookResult:
    """Outcome of storing a parsed book, indicating duplicate-hash idempotency."""

    book: BookRecord
    already_exists: bool


@dataclass(frozen=True)
class Chunk:
    """A dynamically computed display/TTS chunk mapped back to a source paragraph."""

    seq: int
    paragraph_index: int
    char_start: int
    char_end: int
    kind: ParagraphKind
    playable: bool
    display_text: str
    tts_text: str
    hard_split: bool = False

    def to_api_dict(self) -> dict[str, Any]:
        """Serialize public reader chunk fields matching the chapter API contract."""
        return {
            "seq": self.seq,
            "paragraph_index": self.paragraph_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "kind": self.kind,
            "playable": self.playable,
            "display_text": self.display_text,
        }
