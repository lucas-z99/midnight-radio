"""Runtime chunker configuration, TTS speech normalization, and packed chunking."""

from midnight_radio.chunker.config import (
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_TARGET_CHUNK_CHARS,
    ENV_MAX_CHUNK_CHARS,
    ENV_TARGET_CHUNK_CHARS,
    ChunkerConfig,
)
from midnight_radio.chunker.normalize import is_playable, normalize_for_tts
from midnight_radio.chunker.packer import (
    BookOutlierSummary,
    ChapterOutlierSummary,
    DividerOutlier,
    HardSplitSentenceOutlier,
    TextSpan,
    chunk_chapter,
    chunk_chapter_with_outliers,
    format_outlier_summary,
    resolve_bookmark_chunk,
    split_sentences,
    summarize_book_outliers,
    summarize_chapter_outliers,
)
from midnight_radio.chunker.pronunciations import (
    MISAKI_INLINE_LINK_RE,
    PronunciationStore,
    apply_pronunciation_overrides,
)

__all__ = [
    "BookOutlierSummary",
    "ChapterOutlierSummary",
    "ChunkerConfig",
    "DEFAULT_MAX_CHUNK_CHARS",
    "DEFAULT_TARGET_CHUNK_CHARS",
    "DividerOutlier",
    "ENV_MAX_CHUNK_CHARS",
    "ENV_TARGET_CHUNK_CHARS",
    "HardSplitSentenceOutlier",
    "MISAKI_INLINE_LINK_RE",
    "PronunciationStore",
    "TextSpan",
    "apply_pronunciation_overrides",
    "chunk_chapter",
    "chunk_chapter_with_outliers",
    "format_outlier_summary",
    "is_playable",
    "normalize_for_tts",
    "resolve_bookmark_chunk",
    "split_sentences",
    "summarize_book_outliers",
    "summarize_chapter_outliers",
]
