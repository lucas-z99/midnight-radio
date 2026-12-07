"""Abbreviation-aware sentence segmentation, packed chunking, and outlier reporting."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from midnight_radio.chunker.config import ChunkerConfig
from midnight_radio.chunker.normalize import is_playable, normalize_for_tts
from midnight_radio.models import (
    ChapterRecord,
    Chunk,
    Paragraph,
    ParagraphKind,
    ParsedBook,
    ParsedChapter,
)

_SENTENCE_BOUNDARY_RE = re.compile(
    r'(?P<punct>\.{2,}|\u2026|[.!?]+)(?P<closers>["\'”’»)\]}]*)(?P<ws>\s+)'
)
_CLAUSE_SPLIT_RE = re.compile(
    r'(?:;|:|\u2014|\u2015|--+|\s+\u2013(?=\s)|\u2026|\.{3,})["\'”’»)\]}]*'
)
_COMMA_SPLIT_RE = re.compile(r',["\'”’»)\]}]*')
_WS_RUN_RE = re.compile(r"\s+")
_MULTI_DOT_INITIALISM_RE = re.compile(r"^(?:[A-Za-z]\.)+[A-Za-z]$")
_NEXT_INITIAL_RE = re.compile(r"^[A-Z]\.")
_NEXT_WORD_RE = re.compile(r"[A-Za-z]+")

_CLOSING_QUOTE_CHARS = "\"'”’»"
_OPENING_SKIP_CHARS = "\"'“‘«([{\u2014\u2013-"

_NON_BREAKING_ABBREVS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "miss",
        "dr",
        "prof",
        "rev",
        "fr",
        "st",
        "gen",
        "col",
        "lt",
        "capt",
        "cmdr",
        "sgt",
        "cpl",
        "pvt",
        "maj",
        "adm",
        "gov",
        "sen",
        "rep",
        "pres",
        "hon",
        "messrs",
        "mmes",
        "mlle",
        "mme",
        "mons",
        "vs",
        "v",
        "no",
        "nos",
        "vol",
        "vols",
        "ch",
        "chap",
        "sec",
        "fig",
        "pp",
        "p",
        "cf",
        "ca",
        "approx",
        "ed",
        "eds",
        "trans",
        "est",
        "mt",
        "ft",
        "dept",
        "univ",
        "assn",
        "bros",
        "op",
        "cit",
        "al",
    }
)

_LOWERCASE_CONTINUING_ABBREVS: frozenset[str] = frozenset(
    {
        "etc",
        "jr",
        "sr",
        "esq",
        "inc",
        "ltd",
        "co",
        "corp",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "mon",
        "tue",
        "tues",
        "wed",
        "thu",
        "thur",
        "thurs",
        "fri",
        "sat",
        "sun",
        "ave",
        "blvd",
        "rd",
        "ln",
        "ct",
        "pl",
        "sq",
        "ste",
        "apt",
        "bldg",
    }
)

_SENTENCE_END_MULTI_DOT_ABBREVS: frozenset[str] = frozenset(
    {"a.m", "p.m", "b.c", "a.d", "b.c.e", "c.e", "ph.d", "m.d"}
)

_SENTENCE_STARTER_WORDS: frozenset[str] = frozenset(
    {
        "The",
        "He",
        "She",
        "It",
        "They",
        "We",
        "There",
        "This",
        "That",
        "Then",
        "Next",
        "However",
        "Now",
        "Soon",
        "Later",
        "After",
        "Before",
        "When",
        "While",
        "But",
        "And",
        "So",
        "Yet",
        "If",
    }
)


@dataclass(frozen=True)
class TextSpan:
    """Half-open character range ``[start, end)`` within a paragraph's text."""

    start: int
    end: int

    @property
    def length(self) -> int:
        """Character length of the span."""
        return self.end - self.start

    def slice(self, text: str) -> str:
        """Extract the substring covered by this span."""
        return text[self.start : self.end]


@dataclass(frozen=True)
class HardSplitSentenceOutlier:
    """Metadata for a single marathon sentence split at ``config.max_chars``."""

    paragraph_index: int
    kind: ParagraphKind
    char_start: int
    char_end: int
    original_chars: int
    chunk_seqs: list[int]
    chunk_lengths: list[int]
    split_boundaries: list[str]
    preview: str

    @property
    def chunk_count(self) -> int:
        """Number of chunks produced from this single sentence."""
        return len(self.chunk_seqs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize outlier record for JSON reporting."""
        return {
            "paragraph_index": self.paragraph_index,
            "kind": self.kind,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "original_chars": self.original_chars,
            "chunk_seqs": list(self.chunk_seqs),
            "chunk_lengths": list(self.chunk_lengths),
            "chunk_count": self.chunk_count,
            "split_boundaries": list(self.split_boundaries),
            "preview": self.preview,
        }


@dataclass(frozen=True)
class DividerOutlier:
    """Metadata for a non-playable divider chunk omitted from TTS synthesis."""

    seq: int
    paragraph_index: int
    kind: ParagraphKind
    char_start: int
    char_end: int
    display_text: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize divider record for JSON reporting."""
        return {
            "seq": self.seq,
            "paragraph_index": self.paragraph_index,
            "kind": self.kind,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "display_text": self.display_text,
        }


@dataclass(frozen=True)
class ChapterOutlierSummary:
    """Per-chapter summary of hard-split marathon sentences and non-playable dividers."""

    chapter_index: int
    title: str
    total_paragraphs: int
    total_chunks: int
    playable_chunks: int
    hard_split_sentences: list[HardSplitSentenceOutlier]
    non_playable_dividers: list[DividerOutlier]

    @property
    def hard_split_sentence_count(self) -> int:
        """Number of marathon sentences that required hard splitting."""
        return len(self.hard_split_sentences)

    @property
    def hard_split_chunk_count(self) -> int:
        """Total chunks generated by hard-split sentences."""
        return sum(item.chunk_count for item in self.hard_split_sentences)

    @property
    def non_playable_divider_count(self) -> int:
        """Number of non-playable divider chunks in this chapter."""
        return len(self.non_playable_dividers)

    @property
    def has_outliers(self) -> bool:
        """Return True if this chapter contains any hard splits or dividers."""
        return bool(self.hard_split_sentences or self.non_playable_dividers)

    def to_dict(self) -> dict[str, Any]:
        """Serialize chapter outlier summary for JSON reporting."""
        return {
            "chapter_index": self.chapter_index,
            "title": self.title,
            "total_paragraphs": self.total_paragraphs,
            "total_chunks": self.total_chunks,
            "playable_chunks": self.playable_chunks,
            "hard_split_sentence_count": self.hard_split_sentence_count,
            "hard_split_chunk_count": self.hard_split_chunk_count,
            "non_playable_divider_count": self.non_playable_divider_count,
            "hard_split_sentences": [item.to_dict() for item in self.hard_split_sentences],
            "non_playable_dividers": [item.to_dict() for item in self.non_playable_dividers],
        }


@dataclass(frozen=True)
class BookOutlierSummary:
    """Book-wide import/chunking outlier summary across chapters."""

    title: str
    config: ChunkerConfig
    chapter_count: int
    total_paragraphs: int
    total_chunks: int
    playable_chunks: int
    chapters: list[ChapterOutlierSummary]

    @property
    def hard_split_sentence_count(self) -> int:
        """Total marathon sentences hard-split across all analyzed chapters."""
        return sum(chapter.hard_split_sentence_count for chapter in self.chapters)

    @property
    def hard_split_chunk_count(self) -> int:
        """Total chunks emitted by hard-split marathon sentences."""
        return sum(chapter.hard_split_chunk_count for chapter in self.chapters)

    @property
    def non_playable_divider_count(self) -> int:
        """Total non-playable divider chunks across all analyzed chapters."""
        return sum(chapter.non_playable_divider_count for chapter in self.chapters)

    @property
    def outlier_chapters(self) -> list[ChapterOutlierSummary]:
        """Chapters containing at least one outlier."""
        return [chapter for chapter in self.chapters if chapter.has_outliers]

    @property
    def has_outliers(self) -> bool:
        """Return True if any chapter contains hard splits or non-playable dividers."""
        return any(chapter.has_outliers for chapter in self.chapters)

    def to_dict(self) -> dict[str, Any]:
        """Serialize book outlier summary for JSON reporting."""
        return {
            "title": self.title,
            "config": self.config.to_dict(),
            "chapter_count": self.chapter_count,
            "total_paragraphs": self.total_paragraphs,
            "total_chunks": self.total_chunks,
            "playable_chunks": self.playable_chunks,
            "hard_split_sentence_count": self.hard_split_sentence_count,
            "hard_split_chunk_count": self.hard_split_chunk_count,
            "non_playable_divider_count": self.non_playable_divider_count,
            "outlier_chapter_count": len(self.outlier_chapters),
            "chapters": [chapter.to_dict() for chapter in self.outlier_chapters],
        }


def _trim_bounds(text: str, start: int, end: int) -> TextSpan | None:
    lo = start
    hi = end
    while lo < hi and text[lo].isspace():
        lo += 1
    while hi > lo and text[hi - 1].isspace():
        hi -= 1
    if lo >= hi:
        return None
    return TextSpan(start=lo, end=hi)


def _has_alnum(text: str, span: TextSpan) -> bool:
    return any(text[idx].isalnum() for idx in range(span.start, span.end))


def _make_preview(text: str, max_len: int = 100) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    if max_len <= 3:
        return collapsed[:max_len]
    return collapsed[: max_len - 3].rstrip() + "..."


def _peek_next_token(text: str, start: int, end: int) -> tuple[str, str]:
    idx = start
    while idx < end and (text[idx].isspace() or text[idx] in _OPENING_SKIP_CHARS):
        idx += 1
    if idx >= end:
        return "", ""
    next_char = text[idx]
    word_match = _NEXT_WORD_RE.match(text, idx, end)
    next_word = word_match.group(0) if word_match is not None else ""
    return next_char, next_word


def _extract_preceding_token(text: str, sent_start: int, punct_start: int) -> str:
    idx = punct_start - 1
    while idx >= sent_start and (text[idx].isalnum() or text[idx] in ".'’"):
        idx -= 1
    return text[idx + 1 : punct_start].strip("'’.")


def _should_split_at_boundary(
    text: str,
    sent_start: int,
    end: int,
    match: re.Match[str],
) -> bool:
    punct = match.group("punct")
    closers = match.group("closers")
    punct_start = match.start("punct")
    after_ws_pos = match.end()

    if after_ws_pos < end and text[after_ws_pos] in ".!?\u2026":
        return False

    has_closing_quote = any(ch in _CLOSING_QUOTE_CHARS for ch in closers)
    next_char, next_word = _peek_next_token(text, after_ws_pos, end)
    if not next_char:
        return False

    is_ellipsis = punct == "\u2026" or punct.startswith("..")
    if is_ellipsis:
        if len(punct) >= 4 and set(punct) == {"."}:
            if has_closing_quote and next_char.islower():
                return False
            return next_char.isupper() or next_char.isdigit()
        if has_closing_quote and (next_char.isupper() or next_char.isdigit()):
            return True
        return False

    if has_closing_quote:
        return not next_char.islower()

    if "!" in punct or "?" in punct:
        return not next_char.islower()

    prefix = text[sent_start:punct_start].lstrip(" \"'“‘«([{-")
    if prefix.isdigit() and 1 <= len(prefix) <= 4:
        return False

    token = _extract_preceding_token(text, sent_start, punct_start)
    if not token:
        return True

    lower_token = token.lower()
    if "." in token:
        if lower_token in _SENTENCE_END_MULTI_DOT_ABBREVS:
            return not (next_char.islower() or next_char.isdigit())
        if _MULTI_DOT_INITIALISM_RE.fullmatch(token):
            return False

    if lower_token in _NON_BREAKING_ABBREVS:
        return False

    if lower_token in _LOWERCASE_CONTINUING_ABBREVS:
        return not (next_char.islower() or next_char.isdigit())

    if len(token) == 1 and token.islower() and (next_char.islower() or next_char.isdigit()):
        return False

    if len(token) == 1 and token.isupper() and token != "I":
        if _NEXT_INITIAL_RE.match(text, after_ws_pos, end) is not None:
            return False
        if next_char.isupper() and next_word not in _SENTENCE_STARTER_WORDS:
            return False

    return True


def split_sentences(text: str) -> list[TextSpan]:
    """Segment a paragraph into offset-stable sentence spans."""
    outer = _trim_bounds(text, 0, len(text))
    if outer is None:
        return []

    spans: list[TextSpan] = []
    sent_start = outer.start

    for match in _SENTENCE_BOUNDARY_RE.finditer(text, outer.start, outer.end):
        if not _should_split_at_boundary(text, sent_start, outer.end, match):
            continue
        split_end = match.end("closers")
        span = _trim_bounds(text, sent_start, split_end)
        if span is not None:
            spans.append(span)
        sent_start = match.end()

    tail = _trim_bounds(text, sent_start, outer.end)
    if tail is not None:
        spans.append(tail)

    return spans


def _validate_halves(
    text: str,
    span: TextSpan,
    split_pos: int,
    *,
    require_alnum: bool,
) -> tuple[TextSpan, TextSpan] | None:
    left = _trim_bounds(text, span.start, split_pos)
    right = _trim_bounds(text, split_pos, span.end)
    if left is None or right is None:
        return None
    if left.length >= span.length or right.length >= span.length:
        return None
    if require_alnum and _has_alnum(text, span):
        if not (_has_alnum(text, left) and _has_alnum(text, right)):
            return None
    return left, right


def _collect_candidates(
    text: str,
    span: TextSpan,
    pattern: re.Pattern[str],
    *,
    kind: str,
) -> list[tuple[int, TextSpan, TextSpan]]:
    candidates: list[tuple[int, TextSpan, TextSpan]] = []
    for match in pattern.finditer(text, span.start, span.end):
        if kind == "clause":
            raw_char = text[match.start()]
            if (
                raw_char == ":"
                and match.start() > span.start
                and match.end() < span.end
                and text[match.start() - 1].isdigit()
                and text[match.end()].isdigit()
            ):
                continue
            split_pos = match.end()
        elif kind == "comma":
            if (
                match.start() > span.start
                and match.end() < span.end
                and text[match.start() - 1].isdigit()
                and text[match.end()].isdigit()
            ):
                continue
            split_pos = match.end()
        else:
            split_pos = match.start()

        halves = _validate_halves(text, span, split_pos, require_alnum=True)
        if halves is not None:
            candidates.append((split_pos, halves[0], halves[1]))
    return candidates


def _pick_closest(
    candidates: Sequence[tuple[int, TextSpan, TextSpan]],
    mid: int,
    *,
    min_pos: int | None = None,
    max_pos: int | None = None,
) -> tuple[TextSpan, TextSpan] | None:
    filtered = [
        item
        for item in candidates
        if (min_pos is None or item[0] >= min_pos) and (max_pos is None or item[0] <= max_pos)
    ]
    if not filtered:
        return None
    _pos, left, right = min(filtered, key=lambda item: (abs(item[0] - mid), item[0]))
    return left, right


def _choose_hard_split(
    text: str,
    span: TextSpan,
) -> tuple[TextSpan, TextSpan, str]:
    mid = span.start + span.length // 2
    win_start = span.start + span.length // 4
    win_end = span.start + (span.length * 3) // 4

    clause_cands = _collect_candidates(text, span, _CLAUSE_SPLIT_RE, kind="clause")
    comma_cands = _collect_candidates(text, span, _COMMA_SPLIT_RE, kind="comma")

    for candidates, boundary in ((clause_cands, "clause"), (comma_cands, "comma")):
        chosen = _pick_closest(candidates, mid, min_pos=win_start, max_pos=win_end)
        if chosen is not None:
            return chosen[0], chosen[1], boundary

    for candidates, boundary in ((clause_cands, "clause"), (comma_cands, "comma")):
        chosen = _pick_closest(candidates, mid)
        if chosen is not None:
            return chosen[0], chosen[1], boundary

    ws_cands = _collect_candidates(text, span, _WS_RUN_RE, kind="whitespace")
    chosen = _pick_closest(ws_cands, mid)
    if chosen is not None:
        return chosen[0], chosen[1], "whitespace"

    for require_alnum in (True, False):
        halves = _validate_halves(text, span, mid, require_alnum=require_alnum)
        if halves is not None:
            return halves[0], halves[1], "char"

    for offset in range(1, span.length):
        for candidate_pos in (mid - offset, mid + offset):
            if span.start < candidate_pos < span.end:
                halves = _validate_halves(text, span, candidate_pos, require_alnum=False)
                if halves is not None:
                    return halves[0], halves[1], "char"

    raise AssertionError(f"Unable to split span of length {span.length}")


def _hard_split_span(
    text: str,
    span: TextSpan,
    max_chars: int,
) -> tuple[list[TextSpan], list[str]]:
    if span.length <= max_chars:
        return [span], []

    left, right, boundary = _choose_hard_split(text, span)
    left_spans, left_boundaries = _hard_split_span(text, left, max_chars)
    right_spans, right_boundaries = _hard_split_span(text, right, max_chars)
    return (
        left_spans + right_spans,
        [boundary, *left_boundaries, *right_boundaries],
    )


def _dedupe_preserving_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _pack_paragraph_sentences(
    text: str,
    sentences: Sequence[TextSpan],
    cfg: ChunkerConfig,
) -> tuple[list[tuple[TextSpan, bool]], list[tuple[TextSpan, int, int, list[str]]]]:
    groups: list[tuple[TextSpan, bool]] = []
    pending_hard_records: list[tuple[TextSpan, int, int, list[str]]] = []
    current_start: int | None = None
    current_end: int | None = None

    for sent in sentences:
        if sent.length > cfg.max_chars:
            if current_start is not None and current_end is not None:
                groups.append((TextSpan(start=current_start, end=current_end), False))
                current_start = None
                current_end = None
            sub_spans, boundaries = _hard_split_span(text, sent, cfg.max_chars)
            group_start_idx = len(groups)
            for sub_span in sub_spans:
                groups.append((sub_span, True))
            group_end_idx = len(groups)
            pending_hard_records.append(
                (
                    sent,
                    group_start_idx,
                    group_end_idx,
                    _dedupe_preserving_order(boundaries),
                )
            )
        elif current_start is None:
            current_start = sent.start
            current_end = sent.end
        elif (sent.end - current_start) <= cfg.target_chars:
            current_end = sent.end
        else:
            groups.append((TextSpan(start=current_start, end=current_end), False))
            current_start = sent.start
            current_end = sent.end

    if current_start is not None and current_end is not None:
        groups.append((TextSpan(start=current_start, end=current_end), False))

    return groups, pending_hard_records


def chunk_chapter_with_outliers(
    paragraphs: Sequence[Paragraph],
    config: ChunkerConfig | None = None,
) -> tuple[list[Chunk], list[HardSplitSentenceOutlier], list[DividerOutlier]]:
    """Pack chapter paragraphs into chunks and collect hard-split / divider outliers."""
    cfg = config or ChunkerConfig()
    chunks: list[Chunk] = []
    hard_splits: list[HardSplitSentenceOutlier] = []
    dividers: list[DividerOutlier] = []

    for paragraph in paragraphs:
        outer = _trim_bounds(paragraph.text, 0, len(paragraph.text))
        if outer is None:
            continue

        whole_display = outer.slice(paragraph.text)
        if not is_playable(whole_display):
            whole_tts = normalize_for_tts(whole_display, kind=paragraph.kind)
            if not is_playable(whole_tts):
                seq = len(chunks)
                chunks.append(
                    Chunk(
                        seq=seq,
                        paragraph_index=paragraph.index,
                        char_start=outer.start,
                        char_end=outer.end,
                        kind=paragraph.kind,
                        playable=False,
                        display_text=whole_display,
                        tts_text="",
                        hard_split=False,
                    )
                )
                dividers.append(
                    DividerOutlier(
                        seq=seq,
                        paragraph_index=paragraph.index,
                        kind=paragraph.kind,
                        char_start=outer.start,
                        char_end=outer.end,
                        display_text=whole_display,
                    )
                )
                continue

        sentences = split_sentences(paragraph.text)
        groups, pending_hard_records = _pack_paragraph_sentences(
            paragraph.text, sentences, cfg
        )

        emitted_for_paragraph: list[Chunk] = []
        last_group_idx = len(groups) - 1
        for group_idx, (span, is_hard_split) in enumerate(groups):
            seq = len(chunks)
            display_text = span.slice(paragraph.text)
            tts_text = normalize_for_tts(
                display_text,
                kind=paragraph.kind,
                add_heading_cue=(group_idx == last_group_idx),
            )
            playable = is_playable(tts_text)
            if not playable:
                tts_text = ""
                dividers.append(
                    DividerOutlier(
                        seq=seq,
                        paragraph_index=paragraph.index,
                        kind=paragraph.kind,
                        char_start=span.start,
                        char_end=span.end,
                        display_text=display_text,
                    )
                )
            chunk = Chunk(
                seq=seq,
                paragraph_index=paragraph.index,
                char_start=span.start,
                char_end=span.end,
                kind=paragraph.kind,
                playable=playable,
                display_text=display_text,
                tts_text=tts_text,
                hard_split=is_hard_split,
            )
            chunks.append(chunk)
            emitted_for_paragraph.append(chunk)

        for sent, g_start, g_end, boundaries in pending_hard_records:
            slice_chunks = emitted_for_paragraph[g_start:g_end]
            hard_splits.append(
                HardSplitSentenceOutlier(
                    paragraph_index=paragraph.index,
                    kind=paragraph.kind,
                    char_start=sent.start,
                    char_end=sent.end,
                    original_chars=sent.length,
                    chunk_seqs=[chunk.seq for chunk in slice_chunks],
                    chunk_lengths=[len(chunk.display_text) for chunk in slice_chunks],
                    split_boundaries=boundaries,
                    preview=_make_preview(sent.slice(paragraph.text)),
                )
            )

    return chunks, hard_splits, dividers


def chunk_chapter(
    paragraphs: Sequence[Paragraph],
    config: ChunkerConfig | None = None,
) -> list[Chunk]:
    """Compute packed display/TTS chunks on demand without crossing paragraphs."""
    chunks, _hard_splits, _dividers = chunk_chapter_with_outliers(paragraphs, config=config)
    return chunks


def resolve_bookmark_chunk(
    chunks: Sequence[Chunk],
    paragraph_index: int,
    char_offset: int,
) -> Chunk | None:
    """Resolve an offset-stable bookmark to a playable chunk under any ChunkerConfig."""
    if paragraph_index < 0:
        raise ValueError(f"paragraph_index must be >= 0, got {paragraph_index}")
    if char_offset < 0:
        raise ValueError(f"char_offset must be >= 0, got {char_offset}")
    if not chunks:
        return None

    para_indices = [
        idx for idx, chunk in enumerate(chunks) if chunk.paragraph_index == paragraph_index
    ]
    target_idx: int | None = None

    if para_indices:
        for idx in para_indices:
            chunk = chunks[idx]
            if chunk.char_start <= char_offset < chunk.char_end:
                target_idx = idx
                break

        if target_idx is None:
            first_start = chunks[para_indices[0]].char_start
            last_end = chunks[para_indices[-1]].char_end
            if first_start <= char_offset < last_end:
                for idx in para_indices:
                    if chunks[idx].char_start >= char_offset:
                        target_idx = idx
                        break

    if target_idx is None:
        for idx, chunk in enumerate(chunks):
            if chunk.paragraph_index >= paragraph_index:
                target_idx = idx
                break

    if target_idx is None:
        target_idx = len(chunks) - 1

    if chunks[target_idx].playable:
        return chunks[target_idx]

    for idx in range(target_idx + 1, len(chunks)):
        if chunks[idx].playable:
            return chunks[idx]

    for idx in range(target_idx - 1, -1, -1):
        if chunks[idx].playable:
            return chunks[idx]

    return None


def summarize_chapter_outliers(
    chapter: ParsedChapter | ChapterRecord | Sequence[Paragraph],
    config: ChunkerConfig | None = None,
    *,
    chapter_index: int = 0,
    title: str = "",
) -> ChapterOutlierSummary:
    """Chunk a single chapter and summarize hard-split sentences and dividers."""
    if isinstance(chapter, (ParsedChapter, ChapterRecord)):
        paragraphs = chapter.paragraphs
        resolved_index = chapter.chapter_index
        resolved_title = chapter.title
    else:
        paragraphs = chapter
        resolved_index = chapter_index
        resolved_title = title

    chunks, hard_splits, dividers = chunk_chapter_with_outliers(paragraphs, config=config)
    playable_count = sum(1 for chunk in chunks if chunk.playable)
    return ChapterOutlierSummary(
        chapter_index=resolved_index,
        title=resolved_title,
        total_paragraphs=len(paragraphs),
        total_chunks=len(chunks),
        playable_chunks=playable_count,
        hard_split_sentences=hard_splits,
        non_playable_dividers=dividers,
    )


def summarize_book_outliers(
    book: ParsedBook,
    config: ChunkerConfig | None = None,
) -> BookOutlierSummary:
    """Summarize hard-split marathon sentences and non-playable dividers across a book."""
    cfg = config or ChunkerConfig()
    chapter_summaries = [
        summarize_chapter_outliers(chapter, config=cfg) for chapter in book.chapters
    ]
    return BookOutlierSummary(
        title=book.title,
        config=cfg,
        chapter_count=len(chapter_summaries),
        total_paragraphs=sum(item.total_paragraphs for item in chapter_summaries),
        total_chunks=sum(item.total_chunks for item in chapter_summaries),
        playable_chunks=sum(item.playable_chunks for item in chapter_summaries),
        chapters=chapter_summaries,
    )


def format_outlier_summary(
    summary: BookOutlierSummary | ChapterOutlierSummary,
    *,
    max_examples: int = 10,
) -> str:
    """Render a human-readable outlier report for import or chapter inspection."""
    if max_examples < 0:
        raise ValueError(f"max_examples must be >= 0, got {max_examples}")

    lines: list[str] = []
    if isinstance(summary, BookOutlierSummary):
        lines.append(
            f"Outlier Summary: {summary.title} "
            f"(target={summary.config.target_chars}, max={summary.config.max_chars})"
        )
        outlier_count = len(summary.outlier_chapters)
        lines.append(
            f"  Chapters: {summary.chapter_count} ({outlier_count} with outliers) | "
            f"Paragraphs: {summary.total_paragraphs} | "
            f"Chunks: {summary.total_chunks} "
            f"(playable={summary.playable_chunks}, dividers={summary.non_playable_divider_count})"
        )
        lines.append(
            f"  Hard-split marathon sentences: {summary.hard_split_sentence_count} "
            f"({summary.hard_split_chunk_count} chunks)"
        )
        chapter_list = summary.outlier_chapters
    else:
        label = summary.title or f"Chapter {summary.chapter_index + 1}"
        lines.append(f"Chapter {summary.chapter_index} ({label}) Outlier Summary")
        lines.append(
            f"  Paragraphs: {summary.total_paragraphs} | "
            f"Chunks: {summary.total_chunks} "
            f"(playable={summary.playable_chunks}, dividers={summary.non_playable_divider_count})"
        )
        lines.append(
            f"  Hard-split marathon sentences: {summary.hard_split_sentence_count} "
            f"({summary.hard_split_chunk_count} chunks)"
        )
        chapter_list = [summary] if summary.has_outliers else []

    hard_entries: list[tuple[int, str, HardSplitSentenceOutlier]] = []
    divider_entries: list[tuple[int, str, DividerOutlier]] = []
    for ch in chapter_list:
        ch_label = ch.title or f"Chapter {ch.chapter_index + 1}"
        for hard_item in ch.hard_split_sentences:
            hard_entries.append((ch.chapter_index, ch_label, hard_item))
        for div_item in ch.non_playable_dividers:
            divider_entries.append((ch.chapter_index, ch_label, div_item))

    if hard_entries:
        lines.append("  Hard-split examples:")
        shown = hard_entries[:max_examples]
        for ch_idx, ch_label, hard_item in shown:
            boundaries = ",".join(hard_item.split_boundaries) or "none"
            lines.append(
                f"    - ch {ch_idx} ({ch_label}) p{hard_item.paragraph_index} "
                f"[{hard_item.kind}]: {hard_item.original_chars} chars -> "
                f"{hard_item.chunk_count} chunks {hard_item.chunk_lengths} "
                f"via [{boundaries}] | {hard_item.preview!r}"
            )
        remaining = len(hard_entries) - len(shown)
        if remaining > 0:
            lines.append(f"    ... and {remaining} more hard-split sentence(s)")

    if divider_entries:
        lines.append("  Non-playable divider examples:")
        shown_divs = divider_entries[:max_examples]
        for ch_idx, ch_label, div_item in shown_divs:
            lines.append(
                f"    - ch {ch_idx} ({ch_label}) seq {div_item.seq} "
                f"p{div_item.paragraph_index} [{div_item.kind}]: {div_item.display_text!r}"
            )
        remaining_divs = len(divider_entries) - len(shown_divs)
        if remaining_divs > 0:
            lines.append(f"    ... and {remaining_divs} more non-playable divider(s)")

    return "\n".join(lines)
