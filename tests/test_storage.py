"""Offline unit tests for AppConfig and SQLite LibraryStore."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from ebooklib import epub

from midnight_radio.config import (
    DEFAULT_AUDIO_CACHE_SIZE,
    DEFAULT_DATA_DIR,
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_SPEED,
    DEFAULT_TARGET_CHUNK_CHARS,
    DEFAULT_VOICE,
    AppConfig,
)
from midnight_radio.models import Paragraph, ParsedBook, ParsedChapter
from midnight_radio.parsers import EpubParser
from midnight_radio.storage import BookNotFoundError, LibraryStore


def _make_parsed_book(
    *,
    title: str = "Test Book",
    author: str = "Test Author",
    file_hash: str = "hash-abc",
) -> ParsedBook:
    return ParsedBook(
        title=title,
        author=author,
        file_hash=file_hash,
        chapters=[
            ParsedChapter(
                chapter_index=0,
                title="Chapter 1",
                paragraphs=[
                    Paragraph(index=0, kind="h1", text="Chapter 1"),
                    Paragraph(index=1, kind="p", text="Hello midnight — world."),
                    Paragraph(index=2, kind="p", text="* * *"),
                ],
            ),
            ParsedChapter(
                chapter_index=1,
                title="Chapter 2",
                paragraphs=[
                    Paragraph(index=0, kind="blockquote", text="Quoted wisdom — café."),
                ],
            ),
        ],
    )


def test_app_config_defaults_dirs_and_from_env(tmp_path: Path) -> None:
    default_cfg = AppConfig()
    assert default_cfg.data_dir == DEFAULT_DATA_DIR
    assert default_cfg.books_dir == DEFAULT_DATA_DIR / "books"
    assert default_cfg.models_dir == DEFAULT_DATA_DIR / "models"
    assert default_cfg.db_path == DEFAULT_DATA_DIR / "library.db"
    assert default_cfg.target_chunk_chars == DEFAULT_TARGET_CHUNK_CHARS
    assert default_cfg.max_chunk_chars == DEFAULT_MAX_CHUNK_CHARS
    assert default_cfg.audio_cache_size == DEFAULT_AUDIO_CACHE_SIZE
    assert default_cfg.default_voice == DEFAULT_VOICE
    assert default_cfg.default_speed == DEFAULT_SPEED

    env = {
        "MIDNIGHT_DATA_DIR": str(tmp_path / "custom_data"),
        "MIDNIGHT_BOOKS_DIR": str(tmp_path / "books_override"),
        "MIDNIGHT_MODEL_DIR": str(tmp_path / "models_override"),
        "MIDNIGHT_DB_PATH": str(tmp_path / "db_override" / "lib.sqlite"),
        "MIDNIGHT_TARGET_CHUNK_CHARS": "280",
        "MIDNIGHT_MAX_CHUNK_CHARS": "420",
        "MIDNIGHT_AUDIO_CACHE_SIZE": "16",
        "MIDNIGHT_DEFAULT_VOICE": "bf_emma",
        "MIDNIGHT_DEFAULT_SPEED": "1.25",
    }
    cfg = AppConfig.from_env(env)
    assert cfg.data_dir == tmp_path / "custom_data"
    assert cfg.books_dir == tmp_path / "books_override"
    assert cfg.models_dir == tmp_path / "models_override"
    assert cfg.db_path == tmp_path / "db_override" / "lib.sqlite"
    assert cfg.target_chunk_chars == 280
    assert cfg.max_chunk_chars == 420
    assert cfg.audio_cache_size == 16
    assert cfg.default_voice == "bf_emma"
    assert cfg.default_speed == 1.25

    cfg.ensure_dirs()
    assert cfg.data_dir.is_dir()
    assert cfg.books_dir.is_dir()
    assert cfg.models_dir.is_dir()
    assert cfg.db_path.parent.is_dir()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_chunk_chars": 0},
        {"target_chunk_chars": 400, "max_chunk_chars": 300},
        {"audio_cache_size": 0},
        {"default_speed": 0.5},
        {"default_speed": 2.5},
        {"default_voice": "   "},
    ],
)
def test_app_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        AppConfig(**kwargs)  # type: ignore[arg-type]


def test_sqlite_pragmas_enabled(tmp_path: Path) -> None:
    db_path = tmp_path / "library.db"
    store = LibraryStore(db_path)

    with store._connection() as conn:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]

    assert str(journal_mode).lower() == "wal"
    assert int(foreign_keys) == 1


def test_save_retrieve_and_idempotent_hash(tmp_path: Path) -> None:
    store = LibraryStore(tmp_path / "library.db")
    parsed = _make_parsed_book()
    epub_path = tmp_path / "books" / "b1.epub"

    first = store.save_book(parsed, epub_path=epub_path, book_id="book-1")
    assert first.already_exists is False
    assert first.book.id == "book-1"
    assert first.book.chapter_count == 2
    assert first.book.epub_path == str(epub_path)

    duplicate = store.save_book(parsed, epub_path=tmp_path / "books" / "dup.epub")
    assert duplicate.already_exists is True
    assert duplicate.book == first.book
    assert len(store.list_books()) == 1

    fetched = store.get_book("book-1")
    assert fetched == first.book
    assert store.get_book_by_hash("hash-abc") == first.book
    assert store.get_book("missing") is None

    summaries = store.list_chapters("book-1")
    assert [(s.chapter_index, s.title, s.paragraph_count) for s in summaries] == [
        (0, "Chapter 1", 3),
        (1, "Chapter 2", 1),
    ]

    ch0 = store.get_chapter("book-1", 0)
    assert ch0 is not None
    assert ch0.paragraphs == parsed.chapters[0].paragraphs
    ch1 = store.get_chapter("book-1", 1)
    assert ch1 is not None
    assert ch1.paragraphs == parsed.chapters[1].paragraphs
    assert store.get_chapter("book-1", 99) is None


def test_reading_state_lifecycle_and_validation(tmp_path: Path) -> None:
    store = LibraryStore(tmp_path / "library.db")
    store.save_book(_make_parsed_book(), epub_path="data/books/b1.epub", book_id="b1")

    assert store.get_reading_state("b1") is None
    assert store.list_books()[0].reading_state is None

    initial = store.upsert_reading_state(
        "b1",
        chapter_index=0,
        paragraph_index=1,
        char_offset=12,
        voice="af_heart",
        speed=1.0,
    )
    assert initial.book_id == "b1"
    assert initial.char_offset == 12

    updated = store.upsert_reading_state(
        "b1",
        chapter_index=1,
        paragraph_index=0,
        char_offset=5,
        voice="bf_emma",
        speed=1.25,
    )
    assert updated.chapter_index == 1
    assert updated.voice == "bf_emma"
    assert updated.speed == 1.25

    loaded = store.get_reading_state("b1")
    assert loaded == updated
    assert store.list_books()[0].reading_state == updated

    with pytest.raises(BookNotFoundError):
        store.upsert_reading_state(
            "nonexistent",
            chapter_index=0,
            paragraph_index=0,
            char_offset=0,
            voice="af_heart",
            speed=1.0,
        )

    for bad_kwargs in (
        {"chapter_index": -1, "paragraph_index": 0, "char_offset": 0, "voice": "v", "speed": 1.0},
        {"chapter_index": 0, "paragraph_index": -1, "char_offset": 0, "voice": "v", "speed": 1.0},
        {"chapter_index": 0, "paragraph_index": 0, "char_offset": -1, "voice": "v", "speed": 1.0},
        {"chapter_index": 0, "paragraph_index": 0, "char_offset": 0, "voice": "v", "speed": 0.0},
        {"chapter_index": 0, "paragraph_index": 0, "char_offset": 0, "voice": "  ", "speed": 1.0},
    ):
        with pytest.raises(ValueError):
            store.upsert_reading_state("b1", **bad_kwargs)  # type: ignore[arg-type]


def test_delete_book_cascades_and_unlinks_file(tmp_path: Path) -> None:
    db_path = tmp_path / "library.db"
    store = LibraryStore(db_path)

    epub_file = tmp_path / "books" / "b1.epub"
    epub_file.parent.mkdir(parents=True)
    epub_file.write_bytes(b"epub-data")

    store.save_book(_make_parsed_book(), epub_path=epub_file, book_id="b1")
    store.upsert_reading_state(
        "b1",
        chapter_index=0,
        paragraph_index=0,
        char_offset=0,
        voice="af_heart",
        speed=1.0,
    )

    assert store.delete_book("missing") is None

    deleted = store.delete_book("b1", delete_file=True)
    assert deleted is not None
    assert deleted.id == "b1"
    assert not epub_file.exists()
    assert store.get_book("b1") is None
    assert store.get_reading_state("b1") is None
    assert store.list_chapters("b1") == []

    # Verify raw SQLite rows were cascaded cleanly
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM books").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chapters").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM reading_state").fetchone()[0] == 0
    finally:
        conn.close()

    # delete_file=True ignores missing files on disk
    store.save_book(_make_parsed_book(file_hash="hash-2"), epub_path=epub_file, book_id="b2")
    assert store.delete_book("b2", delete_file=True) is not None


def test_end_to_end_parse_save_and_reload(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data")
    cfg.ensure_dirs()

    epub_path = cfg.books_dir / "story.epub"
    book = epub.EpubBook()
    book.set_identifier("e2e-1")
    book.set_title("Midnight Story")
    book.set_language("en")
    book.add_author("Ada Lovelace")

    c1 = epub.EpubHtml(title="Start", file_name="ch1.xhtml", lang="en")
    c1.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body><h1>Start</h1><p>First night on the air.</p></body>"
        "</html>"
    )
    book.add_item(c1)
    book.toc = (epub.Link("ch1.xhtml", "Chapter One", "c1"),)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", c1]
    epub.write_epub(str(epub_path), book, options={"raise_exceptions": True})

    parsed = EpubParser().parse(epub_path)
    store1 = LibraryStore(cfg.db_path)
    saved = store1.save_book(parsed, epub_path=epub_path)
    store1.upsert_reading_state(
        saved.book.id,
        chapter_index=0,
        paragraph_index=1,
        char_offset=6,
        voice=cfg.default_voice,
        speed=cfg.default_speed,
    )

    store2 = LibraryStore(cfg.db_path)
    reloaded = store2.get_book(saved.book.id)
    assert reloaded == saved.book
    chapter = store2.get_chapter(saved.book.id, 0)
    assert chapter is not None
    assert chapter.title == "Chapter One"
    assert chapter.paragraphs == [
        Paragraph(index=0, kind="h1", text="Start"),
        Paragraph(index=1, kind="p", text="First night on the air."),
    ]
    state = store2.get_reading_state(saved.book.id)
    assert state is not None
    assert state.paragraph_index == 1
    assert state.char_offset == 6


def test_get_chapters_and_get_latest_book(tmp_path: Path) -> None:
    store = LibraryStore(tmp_path / "library.db")
    assert store.get_latest_book() is None
    assert store.get_chapters("missing") == []

    first = store.save_book(
        _make_parsed_book(title="First Book", file_hash="hash-1"),
        epub_path="data/books/b1.epub",
        book_id="b1",
    )
    second = store.save_book(
        _make_parsed_book(title="Second Book", file_hash="hash-2"),
        epub_path="data/books/b2.epub",
        book_id="b2",
    )

    latest = store.get_latest_book()
    assert latest == second.book

    chapters = store.get_chapters(first.book.id)
    assert [ch.chapter_index for ch in chapters] == [0, 1]
    assert chapters[0].title == "Chapter 1"
    assert chapters[1].paragraphs == [
        Paragraph(index=0, kind="blockquote", text="Quoted wisdom — café.")
    ]
