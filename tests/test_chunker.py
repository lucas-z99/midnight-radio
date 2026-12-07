"""Offline unit tests for Phase 2: ChunkerConfig, Normalizer, Packed Chunker, and Bench."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from ebooklib import epub

from midnight_radio.chunker import (
    DEFAULT_CAP_LIMIT,
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_OOV_LIMIT,
    DEFAULT_TARGET_CHUNK_CHARS,
    ENV_MAX_CHUNK_CHARS,
    ENV_TARGET_CHUNK_CHARS,
    MISAKI_ENGLISH_PHONEME_SYMBOLS,
    ChunkerConfig,
    PronunciationStore,
    apply_pronunciation_overrides,
    build_misaki_lexicon_checker,
    build_misaki_lexicon_lookup,
    build_pronunciation_prompt,
    chunk_chapter,
    chunk_chapter_with_outliers,
    format_oov_report,
    format_outlier_summary,
    is_playable,
    normalize_for_tts,
    resolve_bookmark_chunk,
    sanitize_filename_stem,
    scan_book_oov,
    split_sentences,
    summarize_book_outliers,
    summarize_chapter_outliers,
)
from midnight_radio.chunker.bench import (
    KOKORO_PHONEME_LIMIT,
    benchmark_book,
    format_benchmark_report,
    parse_chapter_selection,
    parse_config_spec,
)
from midnight_radio.chunker.bench import (
    main as bench_main,
)
from midnight_radio.config import AppConfig
from midnight_radio.models import (
    ChapterRecord,
    Chunk,
    Paragraph,
    ParagraphKind,
    ParsedBook,
    ParsedChapter,
)
from midnight_radio.storage import LibraryStore


def _assert_chunk_invariants(
    paragraphs: list[Paragraph],
    chunks: list[Chunk],
    config: ChunkerConfig,
) -> None:
    by_index = {p.index: p for p in paragraphs}
    assert [c.seq for c in chunks] == list(range(len(chunks)))

    prev_para_order: dict[int, int] = {}
    prev_end_by_para: dict[int, int] = {}
    para_pos = {p.index: idx for idx, p in enumerate(paragraphs)}

    last_para_order = -1
    for chunk in chunks:
        para = by_index[chunk.paragraph_index]
        assert para_pos[chunk.paragraph_index] >= last_para_order
        last_para_order = para_pos[chunk.paragraph_index]

        assert chunk.kind == para.kind
        assert 0 <= chunk.char_start < chunk.char_end <= len(para.text)
        assert para.text[chunk.char_start : chunk.char_end] == chunk.display_text
        assert chunk.display_text == chunk.display_text.strip()

        if chunk.paragraph_index in prev_end_by_para:
            assert chunk.char_start >= prev_end_by_para[chunk.paragraph_index]
        prev_end_by_para[chunk.paragraph_index] = chunk.char_end
        prev_para_order[chunk.paragraph_index] = last_para_order

        if chunk.playable:
            assert chunk.tts_text != ""
            assert any(ch.isalnum() for ch in chunk.tts_text)
        else:
            assert chunk.tts_text == ""

        if chunk.hard_split:
            assert len(chunk.display_text) <= config.max_chars


def _write_test_epub(dest: Path) -> Path:
    book = epub.EpubBook()
    book.set_identifier("bench-test-1")
    book.set_title("Bench Test Book")
    book.set_language("en")
    book.add_author("Ada Tester")

    marathon = (
        "When the clock struck twelve in the quiet square, "
        + ", ".join(
            f"a distant watchman paused beneath lantern {idx} to check the wind"
            for idx in range(1, 8)
        )
        + "."
    )

    ch0 = epub.EpubHtml(title="Chapter One", file_name="ch1.xhtml", lang="en")
    ch0.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body>"
        "<h1>Chapter 1 - Arrival</h1>"
        "<p>Dr. Watson stepped off the train. It was 8 p.m. in London.</p>"
        "<p>* * *</p>"
        "<p>“Wait—” she cried. “Did you hear that?”</p>"
        "</body></html>"
    )

    ch1 = epub.EpubHtml(title="Chapter Two", file_name="ch2.xhtml", lang="en")
    ch1.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body>"
        "<h2>Chapter 2</h2>"
        f"<p>{marathon}</p>"
        "<p>❦</p>"
        "<p>All was still again.</p>"
        "</body></html>"
    )

    book.add_item(ch0)
    book.add_item(ch1)
    book.toc = (
        epub.Link("ch1.xhtml", "Chapter One", "c1"),
        epub.Link("ch2.xhtml", "Chapter Two", "c2"),
    )
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", ch0, ch1]
    epub.write_epub(str(dest), book, options={"raise_exceptions": True})
    return dest


# --- ChunkerConfig & AppConfig ---


def test_chunker_config_defaults_env_overrides_and_validation() -> None:
    cfg = ChunkerConfig()
    assert cfg.target_chars == DEFAULT_TARGET_CHUNK_CHARS == 350
    assert cfg.max_chars == DEFAULT_MAX_CHUNK_CHARS == 450
    assert cfg.to_dict() == {"target_chars": 350, "max_chars": 450}

    env_cfg = ChunkerConfig.from_env(
        {
            ENV_TARGET_CHUNK_CHARS: " 280 ",
            ENV_MAX_CHUNK_CHARS: "400",
        }
    )
    assert env_cfg == ChunkerConfig(target_chars=280, max_chars=400)

    overridden = env_cfg.with_overrides(max_chars=420)
    assert overridden == ChunkerConfig(target_chars=280, max_chars=420)
    assert env_cfg.with_overrides(target_chars=300) == ChunkerConfig(
        target_chars=300, max_chars=400
    )

    app_cfg = AppConfig(target_chunk_chars=260, max_chunk_chars=380)
    assert app_cfg.chunker_config == ChunkerConfig(target_chars=260, max_chars=380)

    for bad_env in (
        {ENV_TARGET_CHUNK_CHARS: "abc"},
        {ENV_TARGET_CHUNK_CHARS: "   "},
        {ENV_MAX_CHUNK_CHARS: "100"},
    ):
        with pytest.raises(ValueError):
            ChunkerConfig.from_env(bad_env)

    for kwargs in (
        {"target_chars": 0, "max_chars": 100},
        {"target_chars": -10, "max_chars": 100},
        {"target_chars": 300, "max_chars": 250},
        {"target_chars": True, "max_chars": 100},
        {"target_chars": 100, "max_chars": False},
    ):
        with pytest.raises(ValueError):
            ChunkerConfig(**kwargs)  # type: ignore[arg-type]


# --- Normalization & Playability ---


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("“Hello,” ‘she’ said.", '"Hello," \'she\' said.'),
        ("«Bonjour» — dit-il.", '"Bonjour", dit-il.'),
        ("Hello—world", "Hello, world"),
        ("Hello — world", "Hello, world"),
        ("“Wait—” she cried.", '"Wait," she cried.'),
        ("He paused—“not today.”", 'He paused, "not today."'),
        ("He paused — “not today.”", 'He paused, "not today."'),
        ("— Hello there.", "Hello there."),
        ("“— Hello there.”", '"Hello there."'),
        ("Wait!—No!", "Wait! No!"),
        ("Wait!—", "Wait!"),
        ("“Wait!”—he cried.", '"Wait!" he cried.'),
        ("1914–1918", "1914 to 1918"),
        ("London – Paris", "London, Paris"),
        ("mother–daughter bond", "mother-daughter bond"),
        ("Chapter 1 - Father Ferapont", "Chapter 1, Father Ferapont"),
        ("5 - 3 = 2", "5 - 3 = 2"),
        ("Wait… what? . . . Maybe… .", "Wait... what? ... Maybe..."),
        ("Tom & Jerry at AT&T", "Tom and Jerry at AT&T"),
        ("Soft\u00adhyphen\u200bword café Łódź", "Softhyphenword café Łódź"),
    ],
)
def test_normalize_for_tts_speech_rules(raw: str, expected: str) -> None:
    assert normalize_for_tts(raw) == expected


@pytest.mark.parametrize(
    ("raw", "kind", "expected"),
    [
        ("Chapter 1", "h1", "Chapter 1."),
        ("Chapter 1 - Father Ferapont", "h2", "Chapter 1, Father Ferapont."),
        ("Who Did It?", "h2", "Who Did It?"),
        ("Prologue:", "h3", "Prologue:"),
        ("Part One;", "h4", "Part One;"),
        ("“It’s Always Interesting”", "h2", '"It\'s Always Interesting".'),
        ("* * *", "h2", ""),
        ("Body line", "p", "Body line"),
    ],
)
def test_normalize_for_tts_heading_cues(
    raw: str, kind: ParagraphKind, expected: str
) -> None:
    assert normalize_for_tts(raw, kind=kind) == expected
    if kind == "h1":
        assert normalize_for_tts(raw, kind=kind, add_heading_cue=False) == "Chapter 1"


@pytest.mark.parametrize(
    "divider",
    ["* * *", "***", "—", "―", "• • •", "❦", "---", "...", "† ‡ †", "   \u00a0  "],
)
def test_non_playable_dividers_return_empty_and_unplayable(divider: str) -> None:
    assert is_playable(divider) is False
    assert normalize_for_tts(divider) == ""
    assert normalize_for_tts(divider, kind="h2") == ""


def test_normalize_for_tts_is_idempotent() -> None:
    samples: list[tuple[str, ParagraphKind]] = [
        ("“Wait—” she cried… 1914–1918 & beyond.", "p"),
        ("Chapter 4 - Rebellion", "h2"),
        ("“It’s Always Interesting”", "h2"),
        ("He paused—“not today.”", "p"),
        ("* * *", "p"),
    ]
    for raw, kind in samples:
        once = normalize_for_tts(raw, kind=kind)
        twice = normalize_for_tts(once, kind=kind)
        assert twice == once


# --- Abbreviation-Aware Sentence Splitting ---


@pytest.mark.parametrize(
    ("text", "expected_sentences"),
    [
        (
            "Dr. Watson met Mr. and Mrs. Smith at St. Paul's. Prof. Reed joined Ms. Lee.",
            [
                "Dr. Watson met Mr. and Mrs. Smith at St. Paul's.",
                "Prof. Reed joined Ms. Lee.",
            ],
        ),
        (
            "We visited the U.S. coast, e.g. Maine, i.e. Portland. Then we flew home.",
            [
                "We visited the U.S. coast, e.g. Maine, i.e. Portland.",
                "Then we flew home.",
            ],
        ),
        (
            "Bring apples, pears, etc. for the picnic. Pack plates, cups, etc. Next we drive.",
            [
                "Bring apples, pears, etc. for the picnic.",
                "Pack plates, cups, etc.",
                "Next we drive.",
            ],
        ),
        (
            "See Ch. 2, No. 4, pp. 12–18 vs. Fig. 1. Read carefully.",
            [
                "See Ch. 2, No. 4, pp. 12–18 vs. Fig. 1.",
                "Read carefully.",
            ],
        ),
        (
            "J. R. R. Tolkien wrote it. John F. Kennedy spoke. Nor did I. He left.",
            [
                "J. R. R. Tolkien wrote it.",
                "John F. Kennedy spoke.",
                "Nor did I.",
                "He left.",
            ],
        ),
        (
            "Plan A. The team moved immediately. A. A. Milne wrote Winnie.",
            [
                "Plan A.",
                "The team moved immediately.",
                "A. A. Milne wrote Winnie.",
            ],
        ),
        (
            "Pi is 3.14 and costs $12.99 for v1.2.3 today. That is cheap.",
            [
                "Pi is 3.14 and costs $12.99 for v1.2.3 today.",
                "That is cheap.",
            ],
        ),
        (
            "Wait... what? Well... I suppose so. “I tried…” She sighed. “I tried…” she whispered.",
            [
                "Wait... what?",
                "Well... I suppose so.",
                "“I tried…”",
                "She sighed.",
                "“I tried…” she whispered.",
            ],
        ),
        (
            "Do not grieve … . Never until now have I cried.",
            [
                "Do not grieve … .",
                "Never until now have I cried.",
            ],
        ),
        (
            "“Stop!” she cried. “Run!” He ran. “What?!” she gasped.",
            [
                "“Stop!” she cried.",
                "“Run!”",
                "He ran.",
                "“What?!” she gasped.",
            ],
        ),
        (
            "1. First item. 2. Second item. He arrived in 1999. Then he left.",
            [
                "1. First item.",
                "2. Second item.",
                "He arrived in 1999.",
                "Then he left.",
            ],
        ),
    ],
)
def test_split_sentences_preserves_abbreviations_initials_and_quotes(
    text: str, expected_sentences: list[str]
) -> None:
    spans = split_sentences(text)
    assert [span.slice(text) for span in spans] == expected_sentences
    for span in spans:
        assert span.slice(text) == span.slice(text).strip()


# --- Packed Chunker & Multi-Config Behavior ---


def test_chunk_chapter_respects_paragraph_boundaries_and_config_sizes() -> None:
    paragraphs = [
        Paragraph(index=0, kind="h1", text="Chapter 1 - Night Watch"),
        Paragraph(
            index=1,
            kind="p",
            text=(
                "Short first sentence. Short second sentence. "
                "Short third sentence. Short fourth sentence. "
                "Short fifth sentence. Short sixth sentence. "
                "Short seventh sentence. Short eighth sentence."
            ),
        ),
        Paragraph(index=2, kind="p", text="* * *"),
        Paragraph(
            index=3,
            kind="blockquote",
            text="A single medium sentence that comfortably sits between target and max bounds.",
        ),
        Paragraph(index=4, kind="li", text="Final list item."),
    ]

    for cfg in (
        ChunkerConfig(target_chars=50, max_chars=90),
        ChunkerConfig(target_chars=120, max_chars=200),
        ChunkerConfig(target_chars=350, max_chars=450),
    ):
        chunks = chunk_chapter(paragraphs, cfg)
        _assert_chunk_invariants(paragraphs, chunks, cfg)

        # Paragraph 0 heading never merges with paragraph 1
        assert [c for c in chunks if c.paragraph_index == 0][0].tts_text == (
            "Chapter 1, Night Watch."
        )
        # Paragraph 2 divider is always non-playable
        div_chunks = [c for c in chunks if c.paragraph_index == 2]
        assert len(div_chunks) == 1
        assert div_chunks[0].playable is False
        assert div_chunks[0].tts_text == ""
        # API dict omits internal tts_text / hard_split
        api_dict = chunks[0].to_api_dict()
        assert set(api_dict.keys()) == {
            "seq",
            "paragraph_index",
            "char_start",
            "char_end",
            "kind",
            "playable",
            "display_text",
        }

    small = chunk_chapter(paragraphs, ChunkerConfig(target_chars=50, max_chars=90))
    medium = chunk_chapter(paragraphs, ChunkerConfig(target_chars=120, max_chars=200))
    large = chunk_chapter(paragraphs, ChunkerConfig(target_chars=350, max_chars=450))
    assert len(small) > len(medium) > len(large)

    # Single sentence between target_chars (50) and max_chars (90) stays intact, not hard-split
    p3_chunks = [c for c in small if c.paragraph_index == 3]
    assert len(p3_chunks) == 1
    assert p3_chunks[0].hard_split is False


def test_hard_split_tiers_and_numeric_guards() -> None:
    cfg = ChunkerConfig(target_chars=60, max_chars=80)

    # 1. Clause boundary near midpoint (; / : / —), never splitting 12:30
    clause_text = (
        "At 12:30 the train arrived at the quiet station; "
        "every passenger stepped out onto the damp stone platform."
    )
    # 2. Comma boundary near midpoint, never splitting 1,000
    comma_text = (
        "Over 1,000 lanterns flickered softly above the river, "
        "casting pale golden reflections across the midnight water."
    )
    # 3. Whitespace fallback (no punctuation)
    ws_text = " ".join(["lantern"] * 18)
    # 4. Unbroken no-space token fallback
    token_text = "a" * 190

    paragraphs = [
        Paragraph(index=0, kind="p", text=clause_text),
        Paragraph(index=1, kind="p", text=comma_text),
        Paragraph(index=2, kind="p", text=ws_text),
        Paragraph(index=3, kind="p", text=token_text),
    ]

    chunks, hard_splits, dividers = chunk_chapter_with_outliers(paragraphs, cfg)
    _assert_chunk_invariants(paragraphs, chunks, cfg)
    assert dividers == []
    assert len(hard_splits) == 4

    for item in hard_splits:
        assert all(length <= cfg.max_chars for length in item.chunk_lengths)
        assert item.chunk_count >= 2

    assert hard_splits[0].split_boundaries == ["clause"]
    p0 = [c.display_text for c in chunks if c.paragraph_index == 0]
    assert p0[0].endswith(";")
    assert "12:30" in p0[0]

    assert hard_splits[1].split_boundaries == ["comma"]
    p1 = [c.display_text for c in chunks if c.paragraph_index == 1]
    assert p1[0].endswith(",")
    assert "1,000" in p1[0]

    assert hard_splits[2].split_boundaries == ["whitespace"]
    assert hard_splits[3].split_boundaries == ["char"]
    assert sum(len(c.display_text) for c in chunks if c.paragraph_index == 3) == 190


def test_hard_split_never_creates_orphan_punctuation_and_heading_cue_is_last() -> None:
    cfg = ChunkerConfig(target_chars=40, max_chars=50)
    paragraphs = [
        Paragraph(
            index=0,
            kind="h2",
            text="A Very Long Chapter Title That Requires Two Parts to Read Aloud",
        ),
        Paragraph(
            index=1,
            kind="p",
            text=("word " * 14).strip() + " ... ",
        ),
    ]
    chunks = chunk_chapter(paragraphs, cfg)
    _assert_chunk_invariants(paragraphs, chunks, cfg)

    heading_chunks = [c for c in chunks if c.paragraph_index == 0]
    assert len(heading_chunks) >= 2
    assert not heading_chunks[0].tts_text.endswith(".")
    assert heading_chunks[-1].tts_text.endswith(".")

    p1_chunks = [c for c in chunks if c.paragraph_index == 1]
    assert all(c.playable for c in p1_chunks)


# --- Bookmark Resolution ---


def test_resolve_bookmark_chunk_across_configs_gaps_and_dividers() -> None:
    paragraphs = [
        Paragraph(index=0, kind="h1", text="Heading"),
        Paragraph(
            index=1,
            kind="p",
            text="Sentence one is short. Sentence two is also short. Sentence three ends here.",
        ),
        Paragraph(index=2, kind="p", text="* * *"),
        Paragraph(index=3, kind="p", text=""),
        Paragraph(index=4, kind="p", text="After the break."),
        Paragraph(index=5, kind="p", text="***"),
    ]

    anchor_word = "Sentence three"
    anchor_offset = paragraphs[1].text.index(anchor_word)

    for cfg in (
        ChunkerConfig(target_chars=30, max_chars=50),
        ChunkerConfig(target_chars=55, max_chars=80),
        ChunkerConfig(target_chars=350, max_chars=450),
    ):
        chunks = chunk_chapter(paragraphs, cfg)
        resolved = resolve_bookmark_chunk(chunks, paragraph_index=1, char_offset=anchor_offset)
        assert resolved is not None
        assert resolved.paragraph_index == 1
        assert resolved.char_start <= anchor_offset < resolved.char_end
        assert anchor_word in resolved.display_text

    small_chunks = chunk_chapter(paragraphs, ChunkerConfig(target_chars=30, max_chars=50))
    # Inter-chunk whitespace offset advances to next chunk in same paragraph
    space_offset = small_chunks[1].char_end
    between = resolve_bookmark_chunk(small_chunks, paragraph_index=1, char_offset=space_offset)
    assert between is not None
    assert between.seq == small_chunks[2].seq

    # Bookmark on divider (paragraph 2) advances to next playable chunk (paragraph 4)
    from_div = resolve_bookmark_chunk(small_chunks, paragraph_index=2, char_offset=0)
    assert from_div is not None
    assert from_div.paragraph_index == 4

    # Bookmark on skipped empty paragraph (paragraph 3) advances to paragraph 4
    from_empty = resolve_bookmark_chunk(small_chunks, paragraph_index=3, char_offset=0)
    assert from_empty is not None
    assert from_empty.paragraph_index == 4

    # Bookmark on trailing divider (paragraph 5) falls back to last playable chunk (paragraph 4)
    from_end_div = resolve_bookmark_chunk(small_chunks, paragraph_index=5, char_offset=0)
    assert from_end_div is not None
    assert from_end_div.paragraph_index == 4

    # Past-end paragraph falls back to last playable chunk
    past_end = resolve_bookmark_chunk(small_chunks, paragraph_index=99, char_offset=0)
    assert past_end is not None
    assert past_end.paragraph_index == 4

    # Divider-only or empty chapter returns None
    div_only_chunks = chunk_chapter([Paragraph(index=0, kind="p", text="* * *")])
    assert resolve_bookmark_chunk(div_only_chunks, paragraph_index=0, char_offset=0) is None
    assert resolve_bookmark_chunk([], paragraph_index=0, char_offset=0) is None

    with pytest.raises(ValueError):
        resolve_bookmark_chunk(small_chunks, paragraph_index=-1, char_offset=0)
    with pytest.raises(ValueError):
        resolve_bookmark_chunk(small_chunks, paragraph_index=0, char_offset=-1)


# --- Outlier Summaries ---


def test_outlier_summaries_for_chapter_and_book() -> None:
    cfg = ChunkerConfig(target_chars=80, max_chars=100)
    marathon = "Word " * 25 + "end."
    book = ParsedBook(
        title="Outlier Novel",
        author="Author",
        file_hash="hash-1",
        chapters=[
            ParsedChapter(
                chapter_index=0,
                title="Clean Chapter",
                paragraphs=[Paragraph(index=0, kind="p", text="Clean short sentence.")],
            ),
            ParsedChapter(
                chapter_index=1,
                title="Outlier Chapter",
                paragraphs=[
                    Paragraph(index=0, kind="p", text=marathon),
                    Paragraph(index=1, kind="p", text="* * *"),
                ],
            ),
        ],
    )

    clean_summary = summarize_chapter_outliers(book.chapters[0], cfg)
    assert clean_summary.has_outliers is False
    assert clean_summary.hard_split_sentence_count == 0
    assert clean_summary.non_playable_divider_count == 0

    record = ChapterRecord(
        book_id="b1",
        chapter_index=1,
        title="Outlier Chapter",
        paragraphs=book.chapters[1].paragraphs,
    )
    ch_summary = summarize_chapter_outliers(record, cfg)
    assert ch_summary.has_outliers is True
    assert ch_summary.hard_split_sentence_count == 1
    assert ch_summary.hard_split_chunk_count == 2
    assert ch_summary.non_playable_divider_count == 1
    assert ch_summary.non_playable_dividers[0].display_text == "* * *"

    book_summary = summarize_book_outliers(book, cfg)
    assert book_summary.has_outliers is True
    assert book_summary.chapter_count == 2
    assert len(book_summary.outlier_chapters) == 1
    assert book_summary.hard_split_sentence_count == 1
    assert book_summary.non_playable_divider_count == 1

    serialized = book_summary.to_dict()
    assert serialized["hard_split_sentence_count"] == 1
    assert serialized["non_playable_divider_count"] == 1
    assert serialized["outlier_chapter_count"] == 1

    rendered = format_outlier_summary(book_summary, max_examples=5)
    assert "Outlier Novel" in rendered
    assert "Hard-split examples:" in rendered
    assert "Non-playable divider examples:" in rendered
    assert "'* * *'" in rendered


# --- Benchmark Utility ---


def test_bench_parsers_hooks_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert parse_config_spec("280:400") == ChunkerConfig(280, 400)
    with pytest.raises(ValueError):
        parse_config_spec("bad")
    with pytest.raises(ValueError):
        parse_config_spec("400:200")

    assert parse_chapter_selection("0,2-3", 5) == [0, 2, 3]
    with pytest.raises(ValueError):
        parse_chapter_selection("0-5", 5)
    with pytest.raises(ValueError):
        parse_chapter_selection("3-1", 5)

    epub_path = _write_test_epub(tmp_path / "sample.epub")

    # Direct library benchmark with optional Phase 3 hooks (in-memory only unless sample_dir set)
    from midnight_radio.parsers import EpubParser

    parsed = EpubParser().parse(epub_path)
    configs = [ChunkerConfig(120, 180), ChunkerConfig(350, 450)]

    def fake_phonemes(tts_text: str) -> int:
        # Push one split chunk over 510 and another near threshold to verify flagging
        return len(tts_text) * 2 + 15

    def fake_synth(tts_text: str, voice: str, speed: float) -> tuple[bytes, int]:
        return (b"RIFFfakewav", 24_000)

    results = benchmark_book(
        parsed,
        configs,
        phoneme_counter=fake_phonemes,
        phoneme_warn_threshold=200,
        synthesizer=fake_synth,
        audio_sample_limit=2,
    )
    assert len(results) == 2
    assert results[0].total_chunks > results[1].total_chunks
    assert results[0].non_playable_dividers == 2
    assert results[1].phoneme_stats is not None
    assert results[1].phoneme_stats.hard_limit == KOKORO_PHONEME_LIMIT
    assert results[1].phoneme_stats.near_limit_count == 2
    assert results[1].phoneme_stats.over_limit_count == 1
    assert results[0].audio_stats is not None
    assert results[0].audio_stats.chunks_synthesized == 2
    assert results[0].audio_stats.sample_paths == []

    report = format_benchmark_report(parsed.title, results, max_outliers=3)
    assert "Midnight Radio Chunker Benchmark" in report
    assert "120:180" in report
    assert "350:450" in report

    # Verify WAV files are written only when sample_dir is explicitly provided
    sample_dir = tmp_path / "samples"
    with_samples = benchmark_book(
        parsed,
        [ChunkerConfig(350, 450)],
        synthesizer=fake_synth,
        audio_sample_limit=2,
        sample_dir=sample_dir,
    )
    assert with_samples[0].audio_stats is not None
    assert len(with_samples[0].audio_stats.sample_paths) == 2
    assert all(Path(p).is_file() for p in with_samples[0].audio_stats.sample_paths)

    # CLI execution: Phase 3 phoneme & audio hooks wired cleanly via _build_kokoro_hooks
    hook_calls: list[dict[str, object]] = []

    def _fake_build_kokoro_hooks(
        *,
        enable_phonemes: bool,
        enable_audio: bool,
        voice: str,
        model_dir: Path | None,
    ) -> tuple[object | None, object | None]:
        hook_calls.append(
            {
                "enable_phonemes": enable_phonemes,
                "enable_audio": enable_audio,
                "voice": voice,
                "model_dir": model_dir,
            }
        )
        return (
            fake_phonemes if enable_phonemes else None,
            fake_synth if enable_audio else None,
        )

    import midnight_radio.chunker.bench as bench_module

    orig_builder = bench_module._build_kokoro_hooks
    bench_module._build_kokoro_hooks = _fake_build_kokoro_hooks  # type: ignore[assignment]
    try:
        exit_code = bench_main(
            [
                str(epub_path),
                "--config",
                "140:200",
                "--config",
                "350:450",
                "--phonemes",
                "--audio-samples",
                "2",
                "--voice",
                "bf_emma",
                "--speed",
                "1.15",
            ]
        )
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "Bench Test Book" in captured.out
        assert "140:200" in captured.out
        assert "Phonemes mean/p95/max" in captured.out
        assert "Audio mean/p95 ms" in captured.out
        assert hook_calls == [
            {
                "enable_phonemes": True,
                "enable_audio": True,
                "voice": "bf_emma",
                "model_dir": None,
            }
        ]
    finally:
        bench_module._build_kokoro_hooks = orig_builder  # type: ignore[assignment]

    # Invalid CLI speed / missing model directory failures return non-zero exit codes
    assert bench_main([str(epub_path), "--speed", "3.0"]) == 2
    assert bench_main([str(epub_path), "--sample-dir", str(sample_dir)]) == 2
    assert (
        bench_main(
            [
                str(epub_path),
                "--audio-samples",
                "1",
                "--model-dir",
                str(tmp_path / "missing_models"),
            ]
        )
        == 1
    )

    # CLI execution: JSON mode on selected chapter
    json_code = bench_main(
        [str(epub_path), "--chapters", "1", "--config", "140:200", "--json"]
    )
    assert json_code == 0
    json_out = json.loads(capsys.readouterr().out)
    assert json_out["book_title"] == "Bench Test Book"
    assert len(json_out["results"]) == 1
    assert json_out["results"][0]["chapters_analyzed"] == 1
    assert json_out["results"][0]["outliers"]["hard_split_sentence_count"] >= 1


# --- Live Pronunciation Overrides ---


def test_apply_pronunciation_overrides_case_boundaries_and_misaki_syntax() -> None:
    overrides = {
        "_book": "Should Not Match",
        "_note": "ignored metadata",
        "Fyodor": "[Fyodor](/fjˈoʊdɔɹ/)",
        "Fyodor Pavlovich": "[Fyodor Pavlovich](/fjˈoʊdɔɹ pˈɑːvləvɪtʃ/)",
        "kopeck": "koh-peck",
        "US": "U.S.",
        "Polish": "Poh-lish",
        "a": "b",
        "b": "c",
    }
    text = (
        "Fyodor met Fyodor Pavlovich and FYODOR's brother Fyodorov. "
        "One kopeck, Kopeck, KOPECK. Keep us in the US, Polish vs polish. "
        "Already [Fyodor](/kˈʌstəm/). Letters a and b. Preserve _book and _note."
    )
    applied = apply_pronunciation_overrides(text, overrides)
    assert applied == (
        "[Fyodor](/fjˈoʊdɔɹ/) met [Fyodor Pavlovich](/fjˈoʊdɔɹ pˈɑːvləvɪtʃ/) "
        "and [Fyodor](/fjˈoʊdɔɹ/)'s brother Fyodorov. "
        "One koh-peck, Koh-peck, koh-peck. Keep us in the U.S., Poh-lish vs polish. "
        "Already [Fyodor](/kˈʌstəm/). Letters b and c. Preserve _book and _note."
    )


def test_pronunciation_store_precedence_mtime_cache_and_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault_dir = tmp_path / "vault"
    global_path = vault_dir / "phonemes.json"
    books_dir = vault_dir / "books"
    store = PronunciationStore(global_path=global_path, books_dir=books_dir)

    # Missing directory/files safely return empty and leave text untouched
    assert store.get_overrides("book1") == {}
    assert store.apply("Fyodor walked.", vault_stem="book1") == "Fyodor walked."

    books_dir.mkdir(parents=True)
    book_path = books_dir / "book1.json"

    global_path.write_text(
        json.dumps({"_note": "global metadata", "Fyodor": "Fyoh-dor", "kopeck": "koh-peck"}),
        encoding="utf-8",
    )
    book_path.write_text(
        json.dumps(
            {
                "_book": "Book One",
                " _comment ": "also ignored",
                "Fyodor": "[Fyodor](/fjˈoʊdɔɹ/)",
                "Mitya": "Meet-ya",
            }
        ),
        encoding="utf-8",
    )

    assert store.get_overrides("book1") == {
        "Fyodor": "[Fyodor](/fjˈoʊdɔɹ/)",
        "kopeck": "koh-peck",
        "Mitya": "Meet-ya",
    }
    assert store.apply("Fyodor paid Mitya a kopeck. _book _note", vault_stem="book1") == (
        "[Fyodor](/fjˈoʊdɔɹ/) paid Meet-ya a koh-peck. _book _note"
    )
    # Path traversal falls back to global-only overrides
    assert store.get_overrides("../secret") == {"Fyodor": "Fyoh-dor", "kopeck": "koh-peck"}
    assert store.get_overrides("sub/dir") == {"Fyodor": "Fyoh-dor", "kopeck": "koh-peck"}

    # Unchanged files use cached data without reading disk again
    read_calls = 0
    orig_read_text = Path.read_text

    def _counting_read_text(self: Path, *args: object, **kwargs: object) -> str:
        nonlocal read_calls
        read_calls += 1
        return orig_read_text(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", _counting_read_text)
    assert store.apply("Fyodor paid Mitya a kopeck.", vault_stem="book1") == (
        "[Fyodor](/fjˈoʊdɔɹ/) paid Meet-ya a koh-peck."
    )
    assert read_calls == 0

    # Editing JSON + bumping mtime reloads live without recreating store
    monkeypatch.undo()
    stat_before = book_path.stat()
    book_path.write_text(json.dumps({"Mitya": "Mee-tyah"}), encoding="utf-8")
    os.utime(book_path, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns + 5_000_000))
    assert store.apply("Fyodor paid Mitya.", vault_stem="book1") == "Fyoh-dor paid Mee-tyah."

    # Invalid JSON degrades gracefully and recovers on next valid write
    stat_bad = book_path.stat()
    book_path.write_text("{not valid json", encoding="utf-8")
    os.utime(book_path, ns=(stat_bad.st_atime_ns, stat_bad.st_mtime_ns + 5_000_000))
    assert store.apply("Fyodor paid Mitya.", vault_stem="book1") == "Fyoh-dor paid Mitya."

    stat_recover = book_path.stat()
    book_path.write_text(json.dumps({"Mitya": "Mit-ya"}), encoding="utf-8")
    os.utime(book_path, ns=(stat_recover.st_atime_ns, stat_recover.st_mtime_ns + 5_000_000))
    assert store.apply("Fyodor paid Mitya.", vault_stem="book1") == "Fyoh-dor paid Mit-ya."

    # Deleting file invalidates cached overrides cleanly
    book_path.unlink()
    assert store.apply("Fyodor paid Mitya.", vault_stem="book1") == "Fyoh-dor paid Mitya."


# --- OOV Scanner ---


def test_oov_scanner_lexicon_and_bench_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    book = ParsedBook(
        title="OOV Sample",
        author="Author",
        file_hash="hash-oov",
        chapters=[
            ParsedChapter(
                chapter_index=0,
                title="Ch 1",
                paragraphs=[
                    Paragraph(index=0, kind="h1", text="FYODOR AND ALYOSHA"),
                    Paragraph(
                        index=1,
                        kind="p",
                        text=(
                            "Fyodor's friend Alyosha met Fyodor and Mitya. "
                            "Well-known Smerdyakov paid a kopeck, kopeck."
                        ),
                    ),
                    Paragraph(index=2, kind="p", text="* * *"),
                ],
            ),
            ParsedChapter(
                chapter_index=1,
                title="Ch 2",
                paragraphs=[
                    Paragraph(index=0, kind="p", text="Alyosha walked with Zosima."),
                ],
            ),
        ],
    )

    known_words = {"and", "friend", "met", "well", "known", "paid", "a", "walked", "with"}
    report = scan_book_oov(
        book,
        limit=3,
        word_known=lambda w: w.lower() in known_words,
    )
    assert report.chapters_analyzed == 2
    assert report.unique_oov_words == 6
    # Fyodor (h1 FYODOR + Fyodor's + Fyodor = 3), Alyosha (3), kopeck (2)
    assert [(item.word, item.count) for item in report.top_words] == [
        ("Alyosha", 3),
        ("Fyodor", 3),
        ("kopeck", 2),
    ]
    formatted = format_oov_report(report)
    assert "Midnight Radio OOV Lexicon Scan" in formatted
    assert "Alyosha" in formatted
    assert "vault/phonemes.json" in formatted

    # Chapter selection restricts scan scope
    ch1_only = scan_book_oov(
        book,
        chapter_indices=[1],
        limit=10,
        word_known=lambda w: w.lower() in known_words,
    )
    assert [(item.word, item.count) for item in ch1_only.top_words] == [
        ("Alyosha", 1),
        ("Zosima", 1),
    ]

    with pytest.raises(ValueError):
        scan_book_oov(book, limit=0, word_known=lambda w: True)

    # Real misaki[en] offline lexicon check (no spaCy / ONNX / audio synthesis)
    misaki_checker = build_misaki_lexicon_checker(british=False)
    assert misaki_checker("chapter") is True
    assert misaki_checker("CHAPTER") is True
    assert misaki_checker("IV") is True
    assert misaki_checker("USA") is True
    assert misaki_checker("Fyodor") is False
    assert misaki_checker("FYODOR") is False
    assert misaki_checker("Karamazov") is False

    # CLI --oov and --oov-limit with mocked lookup (isolated from repo data/ and vault/)
    monkeypatch.setenv("MIDNIGHT_DATA_DIR", str(tmp_path / "cli_data"))
    monkeypatch.setenv("MIDNIGHT_VAULT_DIR", str(tmp_path / "cli_vault"))
    epub_path = _write_test_epub(tmp_path / "oov_cli.epub")
    import midnight_radio.chunker.bench as bench_module

    monkeypatch.setattr(
        bench_module,
        "_build_lexicon_lookup",
        lambda *, british=False: (
            lambda w: f"ph:{w.lower()}" if w.lower() in {"chapter", "in", "it", "was"} else None
        ),
    )

    assert bench_main([str(epub_path), "--oov", "--oov-limit", "5"]) == 0
    cli_out = capsys.readouterr().out
    assert "Midnight Radio OOV Lexicon Scan" in cli_out
    assert "Rank | Word" in cli_out
    assert "Prompt written to:" in cli_out
    assert (tmp_path / "cli_vault" / "_scan_prompt.txt").is_file()

    assert bench_main([str(epub_path), "--oov", "--oov-limit", "3", "--json"]) == 0
    oov_json = json.loads(capsys.readouterr().out)
    assert oov_json["limit"] == 3
    assert len(oov_json["top_words"]) == 3

    assert bench_main([str(epub_path), "--oov", "--oov-limit", "0"]) == 2
    assert bench_main([str(epub_path), "--oov", "--cap-limit", "-1"]) == 2
    assert bench_main([str(epub_path), "--out", str(tmp_path / "p.txt")]) == 2
    assert bench_main([str(epub_path), "--oov", "--voice", "xx_bad"]) == 2


def test_scanner_mid_sentence_capitalized_filtering_and_oov_deduplication() -> None:
    assert DEFAULT_OOV_LIMIT == 100
    assert DEFAULT_CAP_LIMIT == 100

    book = ParsedBook(
        title="Russian Saga",
        author="Author Name",
        file_hash="hash-cap",
        chapters=[
            ParsedChapter(
                chapter_index=0,
                title="Chapter 1",
                paragraphs=[
                    Paragraph(index=0, kind="h1", text="Chapter One — Ivan"),
                    Paragraph(
                        index=1,
                        kind="p",
                        text=(
                            "Alyosha met Ivan in Moscow. Next, Dr. Watson greeted Ivan's "
                            'brother Boris! He whispered, "Never trust Ivan." '
                            "“Wait,” Boris sighed. I told I'm on Monday in January. "
                            "NATO and Fyodor watched FYODOR and Smerdyakov."
                        ),
                    ),
                ],
            )
        ],
    )

    phoneme_map = {
        "chapter": "ʧˈæptəɹ",
        "one": "wˈʌn",
        "ivan": "ˈIvən",
        "ivan's": "ˈIvənz",
        "in": "ɪn",
        "moscow": "mˈɑskˌW",
        "next": "nˈɛkst",
        "dr": "dˈɑktəɹ",
        "watson": "wˈɑtsən",
        "greeted": "ɡɹˈitəd",
        "brother": "bɹˈʌðəɹ",
        "boris": "bˈɔɹɪs",
        "he": "hi",
        "whispered": "wˈɪspəɹd",
        "never": "nˈɛvəɹ",
        "trust": "tɹˈʌst",
        "wait": "wˈAt",
        "sighed": "sˈId",
        "i": "ˈI",
        "told": "tˈOld",
        "i'm": "ˌIm",
        "on": "ˈɑn",
        "monday": "mˈʌndˌA",
        "january": "ʤˈænjəwˌɛɹi",
        "nato": "nˈAtO",
        "and": "ænd",
        "watched": "wˈɑʧt",
        "met": "mˈɛt",
    }

    report = scan_book_oov(
        book,
        limit=1,
        cap_limit=10,
        lexicon_lookup=lambda w: phoneme_map.get(w.lower()),
    )

    # OOVs: Alyosha (1), Fyodor (2: Fyodor + FYODOR), Smerdyakov (1) -> top 1 is Fyodor
    assert report.unique_oov_words == 3
    assert [(item.word, item.count) for item in report.top_words] == [("Fyodor", 2)]

    # Mid-sentence capitalized words:
    # - Alyosha is OOV + paragraph start -> excluded
    # - Ivan appears mid-sentence 3 times (Ivan, Ivan's->Ivan, Ivan) -> count 3
    # - Boris appears twice (once mid-sentence, once after `"Wait," `) -> count 2
    # - Moscow, Watson appear once -> count 1
    # - Headings, sentence starters (Next, He, I), quote openers ("Never, “Wait),
    #   contractions (I'm), stopwords (Dr, Monday, January), and NATO are excluded.
    # - OOVs (Fyodor, Smerdyakov) remain excluded even though oov_limit=1 truncated them.
    assert [(item.word, item.count, item.phonemes) for item in report.top_capitalized] == [
        ("Ivan", 3, "ˈIvən"),
        ("Boris", 2, "bˈɔɹɪs"),
        ("Moscow", 1, "mˈɑskˌW"),
        ("Watson", 1, "wˈɑtsən"),
    ]

    # Real offline misaki[en] lexicon lookup spot check
    real_lookup = build_misaki_lexicon_lookup(british=False)
    assert real_lookup("Ivan") == "ˈIvən"
    assert real_lookup("Karamazov") is None


def test_build_pronunciation_prompt_and_filename_sanitizer() -> None:
    book = ParsedBook(
        title="The Brothers Karamazov",
        author="Fyodor Dostoevsky",
        file_hash="hash-prompt",
        chapters=[
            ParsedChapter(
                chapter_index=0,
                title="Ch 1",
                paragraphs=[
                    Paragraph(
                        index=0,
                        kind="p",
                        text="First, Ivan met Karamazov and Ivan laughed.",
                    )
                ],
            )
        ],
    )
    lex = {
        "first": "fˈɜɹst",
        "ivan": "ˈIvən",
        "met": "mˈɛt",
        "and": "ænd",
        "laughed": "lˈæft",
    }
    report = scan_book_oov(
        book,
        book_id="bk123",
        vault_stem="The Brothers Karamazov",
        lexicon_lookup=lambda w: lex.get(w.lower()),
    )

    prompt = build_pronunciation_prompt(report)
    assert "Book: The Brothers Karamazov" in prompt
    assert "Author: Fyodor Dostoevsky" in prompt
    assert "Target override file: vault/books/The Brothers Karamazov.json" in prompt
    assert "ONLY a valid JSON object" in prompt
    assert '"[Word](/phonemes/)"' in prompt
    assert MISAKI_ENGLISH_PHONEME_SYMBOLS in prompt
    assert "Karamazov" in prompt
    assert "Ivan" in prompt
    assert "ˈIvən" in prompt

    # Fallback target path and empty-table rendering
    empty_book = ParsedBook(title="Empty", author="", file_hash="h0", chapters=[])
    empty_report = scan_book_oov(empty_book, lexicon_lookup=lambda _w: "ok")
    empty_prompt = build_pronunciation_prompt(empty_report)
    assert "Target override file: vault/books/<vault_stem>.json" in empty_prompt
    assert "(None found)" in empty_prompt

    assert sanitize_filename_stem("Crime & Punishment: Vol. 1") == "Crime_Punishment_Vol._1"
    assert sanitize_filename_stem("Café — Łódź") == "Cafe_odz"
    assert sanitize_filename_stem("   ***   ") == "book"


def test_pronunciation_store_save_book_overrides_atomic_and_validation(
    tmp_path: Path,
) -> None:
    vault_dir = tmp_path / "vault"
    books_dir = vault_dir / "books"
    store = PronunciationStore(
        global_path=vault_dir / "phonemes.json",
        books_dir=books_dir,
    )

    saved = store.save_book_overrides(
        "My Novel",
        {
            "_book": "Stale Title",
            "_note": 42,
            " Fyodor ": " [Fyodor](/fjˈoʊdɔɹ/) ",
            "Blank": "   ",
            "": "ignored",
        },
        book_title="My Novel",
    )
    assert saved == {"Fyodor": "[Fyodor](/fjˈoʊdɔɹ/)"}
    disk_data = json.loads((books_dir / "My Novel.json").read_text(encoding="utf-8"))
    assert list(disk_data.keys()) == ["_book", "Fyodor"]
    assert disk_data["_book"] == "My Novel"
    assert (
        store.apply("Fyodor spoke. _book", vault_stem="My Novel")
        == "[Fyodor](/fjˈoʊdɔɹ/) spoke. _book"
    )

    # Rapid second overwrite updates live cache without needing mtime change
    saved2 = store.save_book_overrides("My Novel", {"Fyodor": "Fyo-dor"})
    assert saved2 == {"Fyodor": "Fyo-dor"}
    assert store.apply("Fyodor spoke.", vault_stem="My Novel") == "Fyo-dor spoke."

    for bad_stem in ("", ".", "..", "../escape", "sub/dir", "bad."):
        with pytest.raises(ValueError):
            store.save_book_overrides(bad_stem, {"a": "b"})

    with pytest.raises(ValueError):
        store.save_book_overrides("My Novel", ["not", "a", "dict"])  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        store.save_book_overrides("My Novel", {"Fyodor": 123})


def test_bench_cli_oov_sqlite_latest_book_and_prompt_overwrite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    vault_dir = tmp_path / "vault"
    monkeypatch.setenv("MIDNIGHT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MIDNIGHT_VAULT_DIR", str(vault_dir))
    db_path = data_dir / "library.db"
    store = LibraryStore(db_path)

    book1 = store.save_book(
        ParsedBook(
            title="First Novel",
            author="Author A",
            file_hash="hash-b1",
            chapters=[
                ParsedChapter(
                    chapter_index=0,
                    title="One",
                    paragraphs=[Paragraph(index=0, kind="p", text="Well, Dasha smiled.")],
                )
            ],
        ),
        epub_path=vault_dir / "books" / "First Novel.epub",
        book_id="book-one",
    ).book
    book2 = store.save_book(
        ParsedBook(
            title="Second Novel",
            author="Author B",
            file_hash="hash-b2",
            chapters=[
                ParsedChapter(
                    chapter_index=0,
                    title="One",
                    paragraphs=[
                        Paragraph(index=0, kind="p", text="Look, Ivan met Karamazov.")
                    ],
                )
            ],
        ),
        epub_path=vault_dir / "books" / "Second Novel.epub",
        book_id="book-two",
    ).book

    import midnight_radio.chunker.bench as bench_module

    lex = {"well": "wˈɛl", "smiled": "smˈIld", "look": "lˈʊk", "ivan": "ˈIvən", "met": "mˈɛt"}
    monkeypatch.setattr(
        bench_module,
        "_build_lexicon_lookup",
        lambda *, british=False: (lambda w: lex.get(w.lower())),
    )

    prompt_file = vault_dir / "_scan_prompt.txt"
    assert bench_main(["--latest", "--oov"]) == 0
    _ = capsys.readouterr()
    assert prompt_file.is_file()
    latest_prompt = prompt_file.read_text(encoding="utf-8")
    assert "Book: Second Novel" in latest_prompt
    assert f"vault/books/{book2.vault_stem}.json" in latest_prompt
    assert "Karamazov" in latest_prompt
    assert "Ivan" in latest_prompt
    assert "ˈIvən" in latest_prompt

    # Running again for book1 overwrites _scan_prompt.txt cleanly
    assert bench_main(["--book", book1.id, "--oov"]) == 0
    _ = capsys.readouterr()
    overwritten_prompt = prompt_file.read_text(encoding="utf-8")
    assert "Book: First Novel" in overwritten_prompt
    assert f"vault/books/{book1.vault_stem}.json" in overwritten_prompt
    assert "Dasha" in overwritten_prompt
    assert "Karamazov" not in overwritten_prompt

    # Custom --out writes to specified file without modifying _scan_prompt.txt
    custom_out = tmp_path / "custom" / "prompt.txt"
    assert bench_main(["--latest", "--oov", "--out", str(custom_out)]) == 0
    _ = capsys.readouterr()
    assert "Book: Second Novel" in custom_out.read_text(encoding="utf-8")
    assert "Book: First Novel" in prompt_file.read_text(encoding="utf-8")

    # Validation / missing DB / missing book errors
    assert bench_main(["--oov"]) == 2
    assert bench_main(["--latest", "--book", book1.id, "--oov"]) == 2
    assert bench_main(["--book", "missing-id", "--oov"]) == 1
    assert bench_main(["--latest", "--db", str(tmp_path / "missing.db"), "--oov"]) == 1


def test_normalize_for_tts_fast_paths_and_divider_handling() -> None:
    plain = "Plain ASCII prose with numbers 123, commas, and a period."
    assert normalize_for_tts(plain) == plain

    assert normalize_for_tts("Wait--really -- yes...") == "Wait, really, yes..."
    assert normalize_for_tts("One . . . two\t\n - three & four") == (
        "One ... two, three and four"
    )
    assert normalize_for_tts("Hello , world ! ,") == "Hello, world!"
    assert normalize_for_tts("Wait , . Yes , , no") == "Wait. Yes, no"
    assert normalize_for_tts("', ; Wait") == "'Wait"

    assert normalize_for_tts("Cafe\u0301\u200b \u201cquote\u201d") == 'Caf\u00e9 "quote"'
    assert normalize_for_tts("A \u2022 B \u2014 10\u201220 and 30\u201340\u2026") == (
        "A B, 10 to 20 and 30 to 40..."
    )
    assert normalize_for_tts("word \u2013 next") == "word, next"
    assert normalize_for_tts("Chapter 1", kind="h1") == "Chapter 1."

    chunks = chunk_chapter(
        [
            Paragraph(index=0, kind="p", text="* * *"),
            Paragraph(index=1, kind="p", text="( & )"),
            Paragraph(index=2, kind="p", text="Back to prose."),
        ]
    )
    assert [(c.playable, c.tts_text) for c in chunks] == [
        (False, ""),
        (True, "( and )"),
        (True, "Back to prose."),
    ]
