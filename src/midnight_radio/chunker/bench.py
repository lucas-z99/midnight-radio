"""Empirical chunk-size benchmarking and outlier analysis CLI."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from midnight_radio.chunker.config import ChunkerConfig
from midnight_radio.chunker.normalize import normalize_for_tts
from midnight_radio.chunker.packer import (
    BookOutlierSummary,
    ChapterOutlierSummary,
    chunk_chapter_with_outliers,
    format_outlier_summary,
)
from midnight_radio.config import DEFAULT_SPEED, DEFAULT_VOICE, MAX_SPEED, MIN_SPEED
from midnight_radio.models import ParsedBook, ParsedChapter
from midnight_radio.parsers import BookParseError, EpubParser

KOKORO_PHONEME_LIMIT = 510
KOKORO_PHONEME_WARN_THRESHOLD = 460
DEFAULT_OOV_LIMIT = 25

_WORD_TOKEN_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*", re.UNICODE)
_ROMAN_NUMERAL_RE = re.compile(r"^[IVXLCDM]+$")


class WordKnownChecker(Protocol):
    """Predicate returning True when a token is covered by the pronunciation lexicon."""

    def __call__(self, word: str) -> bool: ...


class PhonemeCounter(Protocol):
    """Optional Phase 3 hook returning Kokoro phoneme length for normalized TTS text."""

    def __call__(self, tts_text: str) -> int: ...


class AudioSynthesizer(Protocol):
    """Optional Phase 3 hook synthesizing ``(wav_bytes, sample_rate)`` for a chunk."""

    def __call__(self, tts_text: str, voice: str, speed: float) -> tuple[bytes, int]: ...


def _percentile_int(sorted_values: Sequence[int], pct: float) -> int:
    n = len(sorted_values)
    if n == 0:
        return 0
    idx = max(0, min(n - 1, math.ceil((pct / 100.0) * n) - 1))
    return sorted_values[idx]


def _percentile_float(sorted_values: Sequence[float], pct: float) -> float:
    n = len(sorted_values)
    if n == 0:
        return 0.0
    idx = max(0, min(n - 1, math.ceil((pct / 100.0) * n) - 1))
    return sorted_values[idx]


@dataclass(frozen=True)
class LengthStats:
    """Summary distribution statistics for integer chunk lengths."""

    count: int
    min: int
    mean: float
    median: float
    p90: int
    p95: int
    max: int

    @classmethod
    def from_values(cls, values: Sequence[int]) -> LengthStats:
        """Compute distribution statistics from integer values."""
        if not values:
            return cls(count=0, min=0, mean=0.0, median=0.0, p90=0, p95=0, max=0)
        ordered = sorted(values)
        return cls(
            count=len(ordered),
            min=ordered[0],
            mean=round(statistics.fmean(ordered), 2),
            median=round(float(statistics.median(ordered)), 2),
            p90=_percentile_int(ordered, 90.0),
            p95=_percentile_int(ordered, 95.0),
            max=ordered[-1],
        )

    def to_dict(self) -> dict[str, int | float]:
        """Serialize distribution metrics for JSON reporting."""
        return {
            "count": self.count,
            "min": self.min,
            "mean": self.mean,
            "median": self.median,
            "p90": self.p90,
            "p95": self.p95,
            "max": self.max,
        }


@dataclass(frozen=True)
class PhonemeOutlier:
    """Playable chunk whose phoneme count is near or above Kokoro's 510 limit."""

    chapter_index: int
    seq: int
    paragraph_index: int
    phonemes: int
    display_chars: int
    tts_chars: int
    preview: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize phoneme outlier record."""
        return {
            "chapter_index": self.chapter_index,
            "seq": self.seq,
            "paragraph_index": self.paragraph_index,
            "phonemes": self.phonemes,
            "display_chars": self.display_chars,
            "tts_chars": self.tts_chars,
            "preview": self.preview,
        }


@dataclass(frozen=True)
class PhonemeBenchStats:
    """Optional phoneme distribution statistics supplied by a Phase 3 G2P hook."""

    stats: LengthStats
    warn_threshold: int
    hard_limit: int
    near_limit_count: int
    over_limit_count: int
    flagged: list[PhonemeOutlier]

    def to_dict(self) -> dict[str, Any]:
        """Serialize phoneme benchmark statistics."""
        return {
            "stats": self.stats.to_dict(),
            "warn_threshold": self.warn_threshold,
            "hard_limit": self.hard_limit,
            "near_limit_count": self.near_limit_count,
            "over_limit_count": self.over_limit_count,
            "flagged": [item.to_dict() for item in self.flagged],
        }


@dataclass(frozen=True)
class AudioBenchStats:
    """Optional synthesis latency and sample output stats from a Phase 3 TTS hook."""

    chunks_synthesized: int
    total_ms: float
    mean_ms: float
    p95_ms: float
    max_ms: float
    sample_paths: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize audio synthesis benchmark statistics."""
        return {
            "chunks_synthesized": self.chunks_synthesized,
            "total_ms": self.total_ms,
            "mean_ms": self.mean_ms,
            "p95_ms": self.p95_ms,
            "max_ms": self.max_ms,
            "sample_paths": list(self.sample_paths),
        }


@dataclass(frozen=True)
class BenchmarkResult:
    """Complete benchmark metrics and outlier summary for one ChunkerConfig."""

    config: ChunkerConfig
    chapters_analyzed: int
    total_paragraphs: int
    total_chunks: int
    playable_chunks: int
    non_playable_dividers: int
    display_char_stats: LengthStats
    tts_char_stats: LengthStats
    outliers: BookOutlierSummary
    phoneme_stats: PhonemeBenchStats | None = None
    audio_stats: AudioBenchStats | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark result to JSON-friendly dictionary."""
        data: dict[str, Any] = {
            "config": self.config.to_dict(),
            "chapters_analyzed": self.chapters_analyzed,
            "total_paragraphs": self.total_paragraphs,
            "total_chunks": self.total_chunks,
            "playable_chunks": self.playable_chunks,
            "non_playable_dividers": self.non_playable_dividers,
            "display_char_stats": self.display_char_stats.to_dict(),
            "tts_char_stats": self.tts_char_stats.to_dict(),
            "outliers": self.outliers.to_dict(),
            "phoneme_stats": (
                self.phoneme_stats.to_dict() if self.phoneme_stats is not None else None
            ),
            "audio_stats": (
                self.audio_stats.to_dict() if self.audio_stats is not None else None
            ),
        }
        return data


@dataclass(frozen=True)
class OovWord:
    """Out-of-vocabulary word aggregated with its occurrence count."""

    word: str
    count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize OOV word entry for JSON output."""
        return {"word": self.word, "count": self.count}


@dataclass(frozen=True)
class OovReport:
    """Summary of out-of-vocabulary words scanned from an EPUB."""

    book_title: str
    chapters_analyzed: int
    total_words: int
    unique_words: int
    total_oov_occurrences: int
    unique_oov_words: int
    top_words: list[OovWord]
    limit: int
    british: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize OOV report for JSON output."""
        return {
            "book_title": self.book_title,
            "chapters_analyzed": self.chapters_analyzed,
            "total_words": self.total_words,
            "unique_words": self.unique_words,
            "total_oov_occurrences": self.total_oov_occurrences,
            "unique_oov_words": self.unique_oov_words,
            "limit": self.limit,
            "british": self.british,
            "top_words": [item.to_dict() for item in self.top_words],
        }


def parse_config_spec(spec: str) -> ChunkerConfig:
    """Parse ``TARGET:MAX`` string (e.g. ``'350:450'``) into a ChunkerConfig."""
    parts = spec.strip().split(":")
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(f"Config spec must use TARGET:MAX format, got {spec!r}")
    try:
        target_chars = int(parts[0].strip())
        max_chars = int(parts[1].strip())
    except ValueError as exc:
        raise ValueError(f"Config spec values must be integers, got {spec!r}") from exc
    return ChunkerConfig(target_chars=target_chars, max_chars=max_chars)


def parse_chapter_selection(spec: str, chapter_count: int) -> list[int]:
    """Parse chapter indices/ranges like ``'0,2,5'`` or ``'0-3'``."""
    if chapter_count < 0:
        raise ValueError(f"chapter_count must be >= 0, got {chapter_count}")
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Chapter selection must not be empty")

    selected: set[int] = set()
    for part in cleaned.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Invalid empty token in chapter selection {spec!r}")
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not bounds[0].strip() or not bounds[1].strip():
                raise ValueError(f"Invalid chapter range {token!r}")
            try:
                start = int(bounds[0].strip())
                end = int(bounds[1].strip())
            except ValueError as exc:
                raise ValueError(f"Invalid integer in chapter range {token!r}") from exc
            if start < 0 or end < start or end >= chapter_count:
                raise ValueError(
                    f"Chapter range {token!r} out of bounds for {chapter_count} chapter(s)"
                )
            selected.update(range(start, end + 1))
        else:
            try:
                idx = int(token)
            except ValueError as exc:
                raise ValueError(f"Invalid chapter index {token!r}") from exc
            if idx < 0 or idx >= chapter_count:
                raise ValueError(
                    f"Chapter index {idx} out of bounds for {chapter_count} chapter(s)"
                )
            selected.add(idx)

    return sorted(selected)


def _preview_text(text: str, max_len: int = 80) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3].rstrip() + "..."


def _select_chapters(
    book: ParsedBook,
    chapter_indices: Sequence[int] | None,
) -> list[ParsedChapter]:
    if chapter_indices is None:
        return list(book.chapters)
    by_idx = {ch.chapter_index: ch for ch in book.chapters}
    selected: list[ParsedChapter] = []
    for idx in chapter_indices:
        if idx not in by_idx:
            raise ValueError(f"Chapter index {idx} not found in book {book.title!r}")
        selected.append(by_idx[idx])
    return selected


def _benchmark_single_config(
    book: ParsedBook,
    chapters: Sequence[ParsedChapter],
    config: ChunkerConfig,
    *,
    phoneme_counter: PhonemeCounter | None,
    phoneme_warn_threshold: int,
    synthesizer: AudioSynthesizer | None,
    voice: str,
    speed: float,
    audio_sample_limit: int,
    sample_dir: Path | None,
) -> BenchmarkResult:
    chapter_summaries: list[ChapterOutlierSummary] = []
    display_lengths: list[int] = []
    tts_lengths: list[int] = []
    playable_items: list[tuple[int, int, int, str, int]] = []
    total_chunks = 0
    playable_chunks = 0
    divider_count = 0

    for chapter in chapters:
        chunks, hard_splits, dividers = chunk_chapter_with_outliers(
            chapter.paragraphs,
            config=config,
        )
        ch_playable = 0
        for chunk in chunks:
            total_chunks += 1
            if chunk.playable:
                playable_chunks += 1
                ch_playable += 1
                display_lengths.append(len(chunk.display_text))
                tts_lengths.append(len(chunk.tts_text))
                playable_items.append(
                    (
                        chapter.chapter_index,
                        chunk.seq,
                        chunk.paragraph_index,
                        chunk.tts_text,
                        len(chunk.display_text),
                    )
                )
            else:
                divider_count += 1

        chapter_summaries.append(
            ChapterOutlierSummary(
                chapter_index=chapter.chapter_index,
                title=chapter.title,
                total_paragraphs=len(chapter.paragraphs),
                total_chunks=len(chunks),
                playable_chunks=ch_playable,
                hard_split_sentences=hard_splits,
                non_playable_dividers=dividers,
            )
        )

    outliers = BookOutlierSummary(
        title=book.title,
        config=config,
        chapter_count=len(chapter_summaries),
        total_paragraphs=sum(ch.total_paragraphs for ch in chapter_summaries),
        total_chunks=total_chunks,
        playable_chunks=playable_chunks,
        chapters=chapter_summaries,
    )

    phoneme_stats: PhonemeBenchStats | None = None
    if phoneme_counter is not None:
        phoneme_lengths: list[int] = []
        flagged: list[PhonemeOutlier] = []
        near_limit = 0
        over_limit = 0
        for ch_idx, seq, p_idx, tts_text, disp_len in playable_items:
            p_count = int(phoneme_counter(tts_text))
            phoneme_lengths.append(p_count)
            if p_count >= phoneme_warn_threshold:
                near_limit += 1
            if p_count > KOKORO_PHONEME_LIMIT:
                over_limit += 1
            if p_count >= phoneme_warn_threshold:
                flagged.append(
                    PhonemeOutlier(
                        chapter_index=ch_idx,
                        seq=seq,
                        paragraph_index=p_idx,
                        phonemes=p_count,
                        display_chars=disp_len,
                        tts_chars=len(tts_text),
                        preview=_preview_text(tts_text),
                    )
                )
        phoneme_stats = PhonemeBenchStats(
            stats=LengthStats.from_values(phoneme_lengths),
            warn_threshold=phoneme_warn_threshold,
            hard_limit=KOKORO_PHONEME_LIMIT,
            near_limit_count=near_limit,
            over_limit_count=over_limit,
            flagged=flagged,
        )

    audio_stats: AudioBenchStats | None = None
    if synthesizer is not None:
        if audio_sample_limit < 0:
            raise ValueError(
                f"audio_sample_limit must be >= 0, got {audio_sample_limit}"
            )
        target_items = (
            playable_items[:audio_sample_limit]
            if audio_sample_limit > 0
            else playable_items
        )
        write_samples = sample_dir is not None and audio_sample_limit > 0
        if write_samples and sample_dir is not None:
            sample_dir.mkdir(parents=True, exist_ok=True)

        latencies_ms: list[float] = []
        sample_paths: list[str] = []
        for ch_idx, seq, _p_idx, tts_text, _disp_len in target_items:
            t0 = time.perf_counter()
            wav_bytes, _sample_rate = synthesizer(tts_text, voice, speed)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            if write_samples and sample_dir is not None:
                filename = f"c{config.target_chars}_{config.max_chars}_ch{ch_idx}_seq{seq}.wav"
                out_path = sample_dir / filename
                out_path.write_bytes(wav_bytes)
                sample_paths.append(str(out_path))

        ordered_ms = sorted(latencies_ms)
        total_ms = round(sum(ordered_ms), 2)
        mean_ms = round(statistics.fmean(ordered_ms), 2) if ordered_ms else 0.0
        p95_ms = round(_percentile_float(ordered_ms, 95.0), 2)
        max_ms = round(ordered_ms[-1], 2) if ordered_ms else 0.0
        audio_stats = AudioBenchStats(
            chunks_synthesized=len(target_items),
            total_ms=total_ms,
            mean_ms=mean_ms,
            p95_ms=p95_ms,
            max_ms=max_ms,
            sample_paths=sample_paths,
        )

    return BenchmarkResult(
        config=config,
        chapters_analyzed=len(chapters),
        total_paragraphs=outliers.total_paragraphs,
        total_chunks=total_chunks,
        playable_chunks=playable_chunks,
        non_playable_dividers=divider_count,
        display_char_stats=LengthStats.from_values(display_lengths),
        tts_char_stats=LengthStats.from_values(tts_lengths),
        outliers=outliers,
        phoneme_stats=phoneme_stats,
        audio_stats=audio_stats,
    )


def benchmark_book(
    book: ParsedBook,
    configs: Sequence[ChunkerConfig],
    *,
    chapter_indices: Sequence[int] | None = None,
    phoneme_counter: PhonemeCounter | None = None,
    phoneme_warn_threshold: int = KOKORO_PHONEME_WARN_THRESHOLD,
    synthesizer: AudioSynthesizer | None = None,
    voice: str = DEFAULT_VOICE,
    speed: float = DEFAULT_SPEED,
    audio_sample_limit: int = 0,
    sample_dir: Path | None = None,
) -> list[BenchmarkResult]:
    """Run character, chunk, outlier, and optional phoneme/audio stats across configs."""
    if not configs:
        raise ValueError("At least one ChunkerConfig is required")
    selected = _select_chapters(book, chapter_indices)
    return [
        _benchmark_single_config(
            book,
            selected,
            config,
            phoneme_counter=phoneme_counter,
            phoneme_warn_threshold=phoneme_warn_threshold,
            synthesizer=synthesizer,
            voice=voice,
            speed=speed,
            audio_sample_limit=audio_sample_limit,
            sample_dir=sample_dir,
        )
        for config in configs
    ]


def format_benchmark_report(
    book_title: str,
    results: Sequence[BenchmarkResult],
    *,
    max_outliers: int = 10,
) -> str:
    """Format a comparison table and per-config outlier summary."""
    if not results:
        return f"No benchmark results for {book_title}."

    lines: list[str] = [
        f"Midnight Radio Chunker Benchmark — {book_title}",
        f"Chapters analyzed: {results[0].chapters_analyzed} | "
        f"Paragraphs: {results[0].total_paragraphs}",
        "",
    ]

    has_phonemes = any(item.phoneme_stats is not None for item in results)
    has_audio = any(item.audio_stats is not None for item in results)

    headers = [
        "Config",
        "Chunks",
        "Playable",
        "Dividers",
        "HardSplit(S/C)",
        "Display mean/p95/max",
        "TTS mean/p95/max",
    ]
    if has_phonemes:
        headers.append("Phonemes mean/p95/max (>=warn/>510)")
    if has_audio:
        headers.append("Audio mean/p95 ms")

    rows: list[list[str]] = []
    for res in results:
        row = [
            f"{res.config.target_chars}:{res.config.max_chars}",
            str(res.total_chunks),
            str(res.playable_chunks),
            str(res.non_playable_dividers),
            f"{res.outliers.hard_split_sentence_count}/{res.outliers.hard_split_chunk_count}",
            (
                f"{res.display_char_stats.mean:.1f}/"
                f"{res.display_char_stats.p95}/"
                f"{res.display_char_stats.max}"
            ),
            (
                f"{res.tts_char_stats.mean:.1f}/"
                f"{res.tts_char_stats.p95}/"
                f"{res.tts_char_stats.max}"
            ),
        ]
        if has_phonemes:
            if res.phoneme_stats is None:
                row.append("-")
            else:
                ps = res.phoneme_stats
                row.append(
                    f"{ps.stats.mean:.1f}/{ps.stats.p95}/{ps.stats.max} "
                    f"({ps.near_limit_count}/{ps.over_limit_count})"
                )
        if has_audio:
            if res.audio_stats is None:
                row.append("-")
            else:
                row.append(f"{res.audio_stats.mean_ms:.1f}/{res.audio_stats.p95_ms:.1f}")
        rows.append(row)

    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows))
        for col in range(len(headers))
    ]
    lines.append(" | ".join(headers[col].ljust(widths[col]) for col in range(len(headers))))
    lines.append("-+-".join("-" * widths[col] for col in range(len(headers))))
    for row in rows:
        lines.append(" | ".join(row[col].ljust(widths[col]) for col in range(len(headers))))

    for res in results:
        lines.append("")
        lines.append(format_outlier_summary(res.outliers, max_examples=max_outliers))
        if res.phoneme_stats is not None and res.phoneme_stats.flagged:
            lines.append(
                f"  Phoneme warnings (>= {res.phoneme_stats.warn_threshold}, "
                f"limit {res.phoneme_stats.hard_limit}):"
            )
            for item in res.phoneme_stats.flagged[:max_outliers]:
                lines.append(
                    f"    - ch {item.chapter_index} seq {item.seq} p{item.paragraph_index}: "
                    f"{item.phonemes} phonemes (tts={item.tts_chars} chars) | {item.preview!r}"
                )
        if res.audio_stats is not None and res.audio_stats.sample_paths:
            lines.append(f"  Audio sample WAVs written: {len(res.audio_stats.sample_paths)}")

    return "\n".join(lines)


def build_misaki_lexicon_checker(*, british: bool = False) -> WordKnownChecker:
    """Build a memoized predicate checking words against ``misaki[en]``'s lexicon."""
    from misaki.en import Lexicon, TokenContext

    lex = Lexicon(british)
    ctx = TokenContext()
    memo: dict[str, bool] = {}

    def _is_known(word: str) -> bool:
        cached = memo.get(word)
        if cached is not None:
            return cached

        if word.isupper() and len(word) > 3:
            if _ROMAN_NUMERAL_RE.fullmatch(word):
                known = True
            else:
                known = (
                    lex.get_word(word.lower(), "NN", None, ctx)[0] is not None
                    or lex.get_word(word.capitalize(), "NN", None, ctx)[0] is not None
                )
        else:
            known = lex.get_word(word, "NN", None, ctx)[0] is not None

        memo[word] = known
        return known

    return _is_known


def _build_oov_checker(*, british: bool = False) -> WordKnownChecker:
    return build_misaki_lexicon_checker(british=british)


def _surface_rank(item: tuple[str, int]) -> tuple[int, int, str]:
    form, freq = item
    if form.isupper():
        case_pref = 2
    elif form.islower():
        case_pref = 1
    else:
        case_pref = 0
    return (-freq, case_pref, form)


def scan_book_oov(
    book: ParsedBook,
    *,
    chapter_indices: Sequence[int] | None = None,
    limit: int = DEFAULT_OOV_LIMIT,
    british: bool = False,
    word_known: WordKnownChecker | None = None,
) -> OovReport:
    """Scan normalized chapter text and return top out-of-vocabulary words."""
    if isinstance(limit, bool) or limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit!r}")

    selected = _select_chapters(book, chapter_indices)
    checker = (
        word_known
        if word_known is not None
        else build_misaki_lexicon_checker(british=british)
    )

    total_words = 0
    unique_words: set[str] = set()
    oov_counts: Counter[str] = Counter()
    surface_counts: dict[str, Counter[str]] = {}

    for chapter in selected:
        for paragraph in chapter.paragraphs:
            tts_text = normalize_for_tts(paragraph.text, kind=paragraph.kind)
            if not tts_text:
                continue
            for match in _WORD_TOKEN_RE.finditer(tts_text):
                token = match.group(0).strip("'")
                if not token:
                    continue
                total_words += 1
                unique_words.add(token.lower())
                if checker(token):
                    continue

                candidate = token
                if len(token) > 2 and (token.endswith("'s") or token.endswith("'S")):
                    base = token[:-2]
                    if checker(base):
                        continue
                    candidate = base

                key = candidate.lower()
                oov_counts[key] += 1
                bucket = surface_counts.setdefault(key, Counter())
                bucket[candidate] += 1

    all_oov: list[OovWord] = []
    for key, count in oov_counts.items():
        display_word = min(surface_counts[key].items(), key=_surface_rank)[0]
        all_oov.append(OovWord(word=display_word, count=count))

    all_oov.sort(key=lambda item: (-item.count, item.word.lower(), item.word))
    top_words = all_oov[:limit]

    return OovReport(
        book_title=book.title,
        chapters_analyzed=len(selected),
        total_words=total_words,
        unique_words=len(unique_words),
        total_oov_occurrences=sum(oov_counts.values()),
        unique_oov_words=len(oov_counts),
        top_words=top_words,
        limit=limit,
        british=british,
    )


def format_oov_report(report: OovReport) -> str:
    """Format an OOV scan summary and top-words table for terminal output."""
    accent = "en-gb" if report.british else "en-us"
    lines: list[str] = [
        f"Midnight Radio OOV Lexicon Scan — {report.book_title}",
        f"Chapters analyzed: {report.chapters_analyzed} | Accent: {accent}",
        (
            f"Words scanned: {report.total_words} ({report.unique_words} unique) | "
            f"OOV occurrences: {report.total_oov_occurrences} ({report.unique_oov_words} unique)"
        ),
        "",
    ]

    if not report.top_words:
        lines.append("No out-of-vocabulary words found.")
        return "\n".join(lines)

    headers = ("Rank", "Word", "Count")
    rows = [
        (str(idx), item.word, str(item.count))
        for idx, item in enumerate(report.top_words, start=1)
    ]
    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows))
        for col in range(len(headers))
    ]
    lines.append(
        f"{headers[0].rjust(widths[0])} | {headers[1].ljust(widths[1])} | "
        f"{headers[2].rjust(widths[2])}"
    )
    lines.append("-+-".join("-" * widths[col] for col in range(len(headers))))
    for rank, word, count in rows:
        lines.append(
            f"{rank.rjust(widths[0])} | {word.ljust(widths[1])} | {count.rjust(widths[2])}"
        )

    lines.append("")
    lines.append(
        "Tip: Add overrides to data/pronunciations/global.json "
        "or data/pronunciations/<book_id>.json."
    )
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="midnight_radio.chunker.bench",
        description="Benchmark packed chunk sizes and summarize chapter outliers for an EPUB.",
    )
    parser.add_argument("epub_path", type=Path, help="Path to an .epub file")
    parser.add_argument(
        "--config",
        action="append",
        dest="configs",
        metavar="TARGET:MAX",
        help="Candidate chunker config (repeatable, default: 350:450)",
    )
    parser.add_argument(
        "--chapters",
        type=str,
        default=None,
        help="Optional chapter indices or ranges, e.g. '0,2,5' or '0-3'",
    )
    parser.add_argument(
        "--max-outliers",
        type=int,
        default=10,
        help="Maximum outlier examples printed per category (default: 10)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output",
    )
    parser.add_argument(
        "--phonemes",
        action="store_true",
        help="Measure exact Kokoro phoneme lengths via misaki[en] G2P",
    )
    parser.add_argument(
        "--phoneme-warn",
        type=int,
        default=KOKORO_PHONEME_WARN_THRESHOLD,
        help=f"Flag chunks with phoneme counts >= N (default: {KOKORO_PHONEME_WARN_THRESHOLD})",
    )
    parser.add_argument(
        "--audio-samples",
        type=int,
        default=0,
        help="Synthesize up to N playable chunks per config with Kokoro (0 skips audio)",
    )
    parser.add_argument(
        "--sample-dir",
        type=Path,
        default=None,
        help="Directory to write temporary WAV samples when --audio-samples > 0",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default=DEFAULT_VOICE,
        help=f"Kokoro voice ID for --phonemes / --audio-samples (default: {DEFAULT_VOICE})",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=DEFAULT_SPEED,
        help=(
            f"Playback speed [{MIN_SPEED}-{MAX_SPEED}] for --audio-samples "
            f"(default: {DEFAULT_SPEED})"
        ),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Override Kokoro model directory (defaults to MIDNIGHT_MODEL_DIR or data/models)",
    )
    parser.add_argument(
        "--oov",
        action="store_true",
        help="Scan EPUB words against misaki[en]'s lexicon and print top OOV words",
    )
    parser.add_argument(
        "--oov-limit",
        type=int,
        default=DEFAULT_OOV_LIMIT,
        help=f"Maximum number of OOV words printed with --oov (default: {DEFAULT_OOV_LIMIT})",
    )
    return parser


def _build_kokoro_hooks(
    *,
    enable_phonemes: bool,
    enable_audio: bool,
    voice: str,
    model_dir: Path | None,
) -> tuple[PhonemeCounter | None, AudioSynthesizer | None]:
    if not enable_phonemes and not enable_audio:
        return None, None

    from midnight_radio.tts import KokoroEngine, ModelNotReadyError

    engine = KokoroEngine(models_dir=model_dir)
    cleaned_voice = voice.strip()
    engine.validate_voice(cleaned_voice)

    if enable_audio and not engine.models_present():
        raise ModelNotReadyError(
            f"Kokoro model files not found in {engine.models_dir}. "
            "Run `uv run python -m midnight_radio.tts.kokoro --download` first."
        )

    phoneme_counter: PhonemeCounter | None = (
        (lambda text: len(engine.phonemize(text, voice=cleaned_voice)))
        if enable_phonemes
        else None
    )
    synthesizer: AudioSynthesizer | None = engine.synthesize if enable_audio else None
    return phoneme_counter, synthesizer


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for chunker benchmarking."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.max_outliers < 0:
        print("--max-outliers must be >= 0", file=sys.stderr)
        return 2
    if args.phoneme_warn < 1:
        print("--phoneme-warn must be >= 1", file=sys.stderr)
        return 2
    if args.audio_samples < 0:
        print("--audio-samples must be >= 0", file=sys.stderr)
        return 2
    if args.sample_dir is not None and args.audio_samples == 0:
        print("--sample-dir requires --audio-samples > 0", file=sys.stderr)
        return 2
    if args.oov_limit < 1:
        print("--oov-limit must be >= 1", file=sys.stderr)
        return 2
    if not math.isfinite(args.speed) or not (MIN_SPEED <= args.speed <= MAX_SPEED):
        print(
            f"--speed must be between {MIN_SPEED} and {MAX_SPEED}, got {args.speed!r}",
            file=sys.stderr,
        )
        return 2

    try:
        configs = (
            [parse_config_spec(spec) for spec in args.configs]
            if args.configs
            else [ChunkerConfig()]
        )
    except ValueError as exc:
        print(f"Invalid --config: {exc}", file=sys.stderr)
        return 2

    try:
        book = EpubParser().parse(args.epub_path)
    except (FileNotFoundError, BookParseError) as exc:
        print(f"Failed to parse EPUB: {exc}", file=sys.stderr)
        return 1

    try:
        chapter_indices = (
            parse_chapter_selection(args.chapters, len(book.chapters))
            if args.chapters is not None
            else None
        )
    except ValueError as exc:
        print(f"Invalid --chapters: {exc}", file=sys.stderr)
        return 2

    if args.oov:
        from midnight_radio.tts import TTSError, is_british_voice, validate_voice_spec

        try:
            validate_voice_spec(args.voice)
            british = is_british_voice(args.voice)
        except TTSError as exc:
            print(f"Invalid --voice: {exc}", file=sys.stderr)
            return 2

        checker = _build_oov_checker(british=british)
        report = scan_book_oov(
            book,
            chapter_indices=chapter_indices,
            limit=args.oov_limit,
            british=british,
            word_known=checker,
        )
        if args.as_json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(format_oov_report(report))
        return 0

    from midnight_radio.tts import TTSError

    try:
        phoneme_counter, synthesizer = _build_kokoro_hooks(
            enable_phonemes=args.phonemes,
            enable_audio=args.audio_samples > 0,
            voice=args.voice,
            model_dir=args.model_dir,
        )
    except (TTSError, RuntimeError) as exc:
        print(f"Failed to initialize Kokoro hooks: {exc}", file=sys.stderr)
        return 1

    results = benchmark_book(
        book,
        configs,
        chapter_indices=chapter_indices,
        phoneme_counter=phoneme_counter,
        phoneme_warn_threshold=args.phoneme_warn,
        synthesizer=synthesizer,
        voice=args.voice.strip(),
        speed=args.speed,
        audio_sample_limit=args.audio_samples,
        sample_dir=args.sample_dir,
    )

    if args.as_json:
        payload = {
            "book_title": book.title,
            "results": [item.to_dict() for item in results],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(format_benchmark_report(book.title, results, max_outliers=args.max_outliers))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
