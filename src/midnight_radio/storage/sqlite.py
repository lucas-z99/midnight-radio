"""SQLite persistence for books, cleaned chapter paragraphs, and reading progress."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from midnight_radio.config import sanitize_vault_stem
from midnight_radio.models import (
    BookRecord,
    BookSummary,
    ChapterRecord,
    ChapterSummary,
    Paragraph,
    ParsedBook,
    ReadingState,
    SaveBookResult,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS books (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    author TEXT NOT NULL,
    file_hash TEXT NOT NULL UNIQUE,
    epub_path TEXT NOT NULL,
    chapter_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    vault_stem TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS chapters (
    book_id TEXT NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    chapter_index INTEGER NOT NULL,
    title TEXT NOT NULL,
    paragraphs_json TEXT NOT NULL,
    PRIMARY KEY (book_id, chapter_index)
);

CREATE TABLE IF NOT EXISTS reading_state (
    book_id TEXT PRIMARY KEY REFERENCES books(id) ON DELETE CASCADE,
    chapter_index INTEGER NOT NULL,
    paragraph_index INTEGER NOT NULL,
    char_offset INTEGER NOT NULL,
    voice TEXT NOT NULL,
    speed REAL NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class BookNotFoundError(LookupError):
    """Raised when attempting to update progress for a book that does not exist."""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _row_to_book(row: sqlite3.Row) -> BookRecord:
    return BookRecord(
        id=str(row["id"]),
        title=str(row["title"]),
        author=str(row["author"]),
        file_hash=str(row["file_hash"]),
        epub_path=str(row["epub_path"]),
        chapter_count=int(row["chapter_count"]),
        created_at=str(row["created_at"]),
        vault_stem=str(row["vault_stem"]),
    )


def _disambiguate_stem(base: str, taken_lower: set[str]) -> str:
    if base.lower() not in taken_lower:
        return base
    suffix = 2
    while True:
        candidate = f"{base} ({suffix})"
        if candidate.lower() not in taken_lower:
            return candidate
        suffix += 1


def _row_to_reading_state(row: sqlite3.Row, *, prefix: str = "") -> ReadingState:
    return ReadingState(
        book_id=str(row[f"{prefix}book_id"]),
        chapter_index=int(row[f"{prefix}chapter_index"]),
        paragraph_index=int(row[f"{prefix}paragraph_index"]),
        char_offset=int(row[f"{prefix}char_offset"]),
        voice=str(row[f"{prefix}voice"]),
        speed=float(row[f"{prefix}speed"]),
        updated_at=str(row[f"{prefix}updated_at"]),
    )


class LibraryStore:
    """SQLite repository storing library books, cleaned chapters, and reading state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(_SCHEMA_SQL)
            columns = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(books)").fetchall()
            }
            if "vault_stem" not in columns:
                conn.execute(
                    "ALTER TABLE books ADD COLUMN vault_stem TEXT NOT NULL DEFAULT ''"
                )

            existing_stems = {
                str(row["vault_stem"]).strip().lower()
                for row in conn.execute(
                    "SELECT vault_stem FROM books WHERE TRIM(vault_stem) != ''"
                ).fetchall()
            }
            missing_rows = conn.execute(
                """
                SELECT id, title
                FROM books
                WHERE vault_stem IS NULL OR TRIM(vault_stem) = ''
                ORDER BY created_at ASC, rowid ASC
                """
            ).fetchall()
            for row in missing_rows:
                base = sanitize_vault_stem(str(row["title"]))
                resolved = _disambiguate_stem(base, existing_stems)
                existing_stems.add(resolved.lower())
                conn.execute(
                    "UPDATE books SET vault_stem = ? WHERE id = ?",
                    (resolved, str(row["id"])),
                )

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_books_vault_stem "
                "ON books(vault_stem COLLATE NOCASE);"
            )

    def save_book(
        self,
        parsed: ParsedBook,
        *,
        epub_path: Path | str,
        book_id: str | None = None,
        vault_stem: str | None = None,
    ) -> SaveBookResult:
        """Persist a parsed book and its chapters idempotently by content hash."""
        if book_id is not None and not book_id.strip():
            raise ValueError("book_id must not be empty")

        resolved_id = book_id or uuid.uuid4().hex
        created_at = _utc_now_iso()
        stored_path = str(epub_path)
        chapter_count = len(parsed.chapters)
        resolved_stem = ""

        try:
            with self._connection() as conn:
                existing_row = conn.execute(
                    "SELECT * FROM books WHERE file_hash = ?",
                    (parsed.file_hash,),
                ).fetchone()
                if existing_row is not None:
                    return SaveBookResult(book=_row_to_book(existing_row), already_exists=True)

                if vault_stem is not None:
                    resolved_stem = sanitize_vault_stem(vault_stem)
                else:
                    taken = {
                        str(row["vault_stem"]).strip().lower()
                        for row in conn.execute("SELECT vault_stem FROM books").fetchall()
                        if str(row["vault_stem"]).strip()
                    }
                    resolved_stem = _disambiguate_stem(
                        sanitize_vault_stem(parsed.title),
                        taken,
                    )

                conn.execute(
                    """
                    INSERT INTO books (
                        id, title, author, file_hash, epub_path, chapter_count,
                        created_at, vault_stem
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        resolved_id,
                        parsed.title,
                        parsed.author,
                        parsed.file_hash,
                        stored_path,
                        chapter_count,
                        created_at,
                        resolved_stem,
                    ),
                )
                chapter_rows = [
                    (
                        resolved_id,
                        chapter.chapter_index,
                        chapter.title,
                        json.dumps(
                            [paragraph.to_dict() for paragraph in chapter.paragraphs],
                            ensure_ascii=False,
                        ),
                    )
                    for chapter in parsed.chapters
                ]
                conn.executemany(
                    """
                    INSERT INTO chapters (book_id, chapter_index, title, paragraphs_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    chapter_rows,
                )
        except sqlite3.IntegrityError:
            existing = self.get_book_by_hash(parsed.file_hash)
            if existing is not None:
                return SaveBookResult(book=existing, already_exists=True)
            raise

        return SaveBookResult(
            book=BookRecord(
                id=resolved_id,
                title=parsed.title,
                author=parsed.author,
                file_hash=parsed.file_hash,
                epub_path=stored_path,
                chapter_count=chapter_count,
                created_at=created_at,
                vault_stem=resolved_stem,
            ),
            already_exists=False,
        )

    def get_book(self, book_id: str) -> BookRecord | None:
        """Fetch a single book record by ID, or None if missing."""
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM books WHERE id = ?", (book_id,)).fetchone()
            return _row_to_book(row) if row is not None else None

    def get_latest_book(self) -> BookRecord | None:
        """Fetch the most recently imported book record, or None if the library is empty."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM books ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
            return _row_to_book(row) if row is not None else None

    def get_book_by_hash(self, file_hash: str) -> BookRecord | None:
        """Fetch a single book record by SHA-256 content hash, or None if missing."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM books WHERE file_hash = ?",
                (file_hash,),
            ).fetchone()
            return _row_to_book(row) if row is not None else None

    def get_book_by_vault_stem(self, vault_stem: str) -> BookRecord | None:
        """Fetch a book record matching ``vault_stem`` case-insensitively, or None."""
        cleaned = vault_stem.strip()
        if not cleaned:
            return None
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM books WHERE vault_stem = ? COLLATE NOCASE LIMIT 1",
                (cleaned,),
            ).fetchone()
            return _row_to_book(row) if row is not None else None

    def list_vault_stems(self) -> set[str]:
        """Return all non-empty ``vault_stem`` values currently registered in SQLite."""
        with self._connection() as conn:
            rows = conn.execute("SELECT vault_stem FROM books").fetchall()
        return {str(row["vault_stem"]).strip() for row in rows if str(row["vault_stem"]).strip()}

    def resolve_unique_vault_stem(
        self,
        desired_name: str,
        *,
        existing_epub_dir: Path | None = None,
    ) -> str:
        """Sanitize ``desired_name`` and disambiguate against SQLite and existing EPUBs."""
        base = sanitize_vault_stem(desired_name)
        taken = {stem.lower() for stem in self.list_vault_stems()}
        if existing_epub_dir is not None and existing_epub_dir.is_dir():
            for entry in existing_epub_dir.iterdir():
                if (
                    entry.is_file()
                    and not entry.name.startswith(".")
                    and entry.suffix.lower() == ".epub"
                    and entry.stem.strip()
                ):
                    taken.add(entry.stem.strip().lower())
        return _disambiguate_stem(base, taken)

    def list_books(self) -> list[BookSummary]:
        """List all library books paired with their saved reading state."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    b.*,
                    r.book_id AS rs_book_id,
                    r.chapter_index AS rs_chapter_index,
                    r.paragraph_index AS rs_paragraph_index,
                    r.char_offset AS rs_char_offset,
                    r.voice AS rs_voice,
                    r.speed AS rs_speed,
                    r.updated_at AS rs_updated_at
                FROM books b
                LEFT JOIN reading_state r ON r.book_id = b.id
                ORDER BY b.created_at DESC, b.id ASC
                """
            ).fetchall()

        summaries: list[BookSummary] = []
        for row in rows:
            reading_state = (
                _row_to_reading_state(row, prefix="rs_")
                if row["rs_book_id"] is not None
                else None
            )
            summaries.append(BookSummary(book=_row_to_book(row), reading_state=reading_state))
        return summaries

    def list_chapters(self, book_id: str) -> list[ChapterSummary]:
        """Return ordered chapter summaries with paragraph counts for a book."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    chapter_index,
                    title,
                    json_array_length(paragraphs_json) AS paragraph_count
                FROM chapters
                WHERE book_id = ?
                ORDER BY chapter_index ASC
                """,
                (book_id,),
            ).fetchall()

        return [
            ChapterSummary(
                chapter_index=int(row["chapter_index"]),
                title=str(row["title"]),
                paragraph_count=int(row["paragraph_count"]),
            )
            for row in rows
        ]

    def get_chapter(self, book_id: str, chapter_index: int) -> ChapterRecord | None:
        """Load a chapter and deserialize its cleaned paragraphs."""
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT book_id, chapter_index, title, paragraphs_json
                FROM chapters
                WHERE book_id = ? AND chapter_index = ?
                """,
                (book_id, chapter_index),
            ).fetchone()
            if row is None:
                return None
            raw_paragraphs = json.loads(str(row["paragraphs_json"]))

        paragraphs = [Paragraph.from_dict(item) for item in raw_paragraphs]
        return ChapterRecord(
            book_id=str(row["book_id"]),
            chapter_index=int(row["chapter_index"]),
            title=str(row["title"]),
            paragraphs=paragraphs,
        )

    def get_chapters(self, book_id: str) -> list[ChapterRecord]:
        """Load all chapters for a book in ascending chapter order."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT book_id, chapter_index, title, paragraphs_json
                FROM chapters
                WHERE book_id = ?
                ORDER BY chapter_index ASC
                """,
                (book_id,),
            ).fetchall()

        chapters: list[ChapterRecord] = []
        for row in rows:
            raw_paragraphs = json.loads(str(row["paragraphs_json"]))
            paragraphs = [Paragraph.from_dict(item) for item in raw_paragraphs]
            chapters.append(
                ChapterRecord(
                    book_id=str(row["book_id"]),
                    chapter_index=int(row["chapter_index"]),
                    title=str(row["title"]),
                    paragraphs=paragraphs,
                )
            )
        return chapters

    def get_reading_state(self, book_id: str) -> ReadingState | None:
        """Fetch saved reading position and audio preferences for a book."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM reading_state WHERE book_id = ?",
                (book_id,),
            ).fetchone()
            return _row_to_reading_state(row) if row is not None else None

    def upsert_reading_state(
        self,
        book_id: str,
        *,
        chapter_index: int,
        paragraph_index: int,
        char_offset: int,
        voice: str,
        speed: float,
    ) -> ReadingState:
        """Insert or update the saved bookmark and playback preferences for a book."""
        if chapter_index < 0:
            raise ValueError(f"chapter_index must be >= 0, got {chapter_index}")
        if paragraph_index < 0:
            raise ValueError(f"paragraph_index must be >= 0, got {paragraph_index}")
        if char_offset < 0:
            raise ValueError(f"char_offset must be >= 0, got {char_offset}")
        if speed <= 0:
            raise ValueError(f"speed must be > 0, got {speed}")
        if not voice.strip():
            raise ValueError("voice must not be empty")

        updated_at = _utc_now_iso()
        try:
            with self._connection() as conn:
                exists = conn.execute(
                    "SELECT 1 FROM books WHERE id = ?",
                    (book_id,),
                ).fetchone()
                if exists is None:
                    raise BookNotFoundError(f"Book not found: {book_id}")

                conn.execute(
                    """
                    INSERT INTO reading_state (
                        book_id, chapter_index, paragraph_index, char_offset,
                        voice, speed, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(book_id) DO UPDATE SET
                        chapter_index = excluded.chapter_index,
                        paragraph_index = excluded.paragraph_index,
                        char_offset = excluded.char_offset,
                        voice = excluded.voice,
                        speed = excluded.speed,
                        updated_at = excluded.updated_at
                    """,
                    (
                        book_id,
                        chapter_index,
                        paragraph_index,
                        char_offset,
                        voice,
                        speed,
                        updated_at,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise BookNotFoundError(f"Book not found: {book_id}") from exc

        return ReadingState(
            book_id=book_id,
            chapter_index=chapter_index,
            paragraph_index=paragraph_index,
            char_offset=char_offset,
            voice=voice,
            speed=speed,
            updated_at=updated_at,
        )

    def delete_book(self, book_id: str, *, delete_file: bool = False) -> BookRecord | None:
        """Cascade-delete a book and optionally unlink its stored EPUB file."""
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM books WHERE id = ?", (book_id,)).fetchone()
            if row is None:
                return None
            record = _row_to_book(row)
            conn.execute("DELETE FROM books WHERE id = ?", (book_id,))

        if delete_file:
            Path(record.epub_path).unlink(missing_ok=True)

        return record
