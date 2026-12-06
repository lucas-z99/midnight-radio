"""Shared OOV + mid-sentence proper-noun scanner and pronunciation prompt builder."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from midnight_radio.chunker.normalize import normalize_for_tts
from midnight_radio.chunker.packer import split_sentences
from midnight_radio.models import ChapterRecord, ParsedBook, ParsedChapter

DEFAULT_OOV_LIMIT = 100
DEFAULT_CAP_LIMIT = 100
MISAKI_ENGLISH_PHONEME_SYMBOLS = "ˈ ˌ ə ɑ ɔ ɛ ɪ ʊ ʌ ʃ ʒ ʧ ʤ ŋ ɹ A I O Q W Y"

_WORD_TOKEN_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*", re.UNICODE)
_ROMAN_NUMERAL_RE = re.compile(r"^[IVXLCDM]+$")
_FILENAME_BAD_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MISSING = object()

_CAPITALIZED_STOPWORDS: frozenset[str] = frozenset(
    {
        # Contractions of "I"
        "i'm",
        "i'll",
        "i've",
        "i'd",
        # Days of week and common abbreviations
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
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
        # Months and common abbreviations
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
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
        # Common titles, honorifics, and structural nouns
        "mr",
        "mrs",
        "ms",
        "miss",
        "dr",
        "prof",
        "rev",
        "st",
        "saint",
        "sir",
        "madam",
        "madame",
        "lady",
        "lord",
        "doctor",
        "professor",
        "father",
        "mother",
        "brother",
        "sister",
        "uncle",
        "aunt",
        "captain",
        "capt",
        "colonel",
        "col",
        "general",
        "gen",
        "major",
        "maj",
        "lieutenant",
        "lt",
        "sergeant",
        "sgt",
        "king",
        "queen",
        "prince",
        "princess",
        "duke",
        "duchess",
        "count",
        "countess",
        "baron",
        "baroness",
        "emperor",
        "empress",
        "president",
        "governor",
        "senator",
        "judge",
        "inspector",
        "detective",
        "master",
        "mistress",
        "monsieur",
        "mademoiselle",
        "herr",
        "frau",
        "don",
        "dona",
        "signor",
        "signora",
        "chapter",
        "book",
        "part",
        "volume",
        "section",
        "prologue",
        "epilogue",
        "appendix",
    }
)


class WordKnownChecker(Protocol):
    """Predicate returning True when a token is covered by the pronunciation lexicon."""

    def __call__(self, word: str) -> bool: ...


class LexiconLookup(Protocol):
    """Callable returning a Misaki phoneme string when known, or None when OOV."""

    def __call__(self, word: str) -> str | None: ...


@dataclass(frozen=True)
class OovWord:
    """Out-of-vocabulary word aggregated with its occurrence count."""

    word: str
    count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize OOV word entry for JSON output."""
        return {"word": self.word, "count": self.count}


@dataclass(frozen=True)
class CapitalizedWord:
    """Mid-sentence capitalized proper-noun candidate with count and current phonemes."""

    word: str
    count: int
    phonemes: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize capitalized word entry for JSON output."""
        return {"word": self.word, "count": self.count, "phonemes": self.phonemes}


@dataclass(frozen=True)
class OovReport:
    """Combined OOV and mid-sentence capitalized proper-noun scan report."""

    book_title: str
    chapters_analyzed: int
    total_words: int
    unique_words: int
    total_oov_occurrences: int
    unique_oov_words: int
    top_words: list[OovWord]
    limit: int
    british: bool = False
    book_author: str = ""
    book_id: str | None = None
    vault_stem: str | None = None
    total_cap_occurrences: int = 0
    unique_cap_words: int = 0
    top_capitalized: list[CapitalizedWord] = field(default_factory=list)
    cap_limit: int = DEFAULT_CAP_LIMIT

    def to_dict(self) -> dict[str, Any]:
        """Serialize combined pronunciation scan report for JSON output."""
        return {
            "book_title": self.book_title,
            "book_author": self.book_author,
            "book_id": self.book_id,
            "vault_stem": self.vault_stem,
            "chapters_analyzed": self.chapters_analyzed,
            "total_words": self.total_words,
            "unique_words": self.unique_words,
            "total_oov_occurrences": self.total_oov_occurrences,
            "unique_oov_words": self.unique_oov_words,
            "limit": self.limit,
            "british": self.british,
            "top_words": [item.to_dict() for item in self.top_words],
            "cap_limit": self.cap_limit,
            "total_cap_occurrences": self.total_cap_occurrences,
            "unique_cap_words": self.unique_cap_words,
            "top_capitalized": [item.to_dict() for item in self.top_capitalized],
        }


def build_misaki_lexicon_lookup(*, british: bool = False) -> LexiconLookup:
    """Build a memoized ``misaki[en]`` lexicon lookup returning phonemes or ``None``."""
    from misaki.en import Lexicon, TokenContext

    lex = Lexicon(british)
    ctx = TokenContext()
    memo: dict[str, Any] = {}

    def _lookup(word: str) -> str | None:
        cached = memo.get(word, _MISSING)
        if cached is not _MISSING:
            return cached

        if word.isupper() and len(word) > 3:
            if _ROMAN_NUMERAL_RE.fullmatch(word):
                phonemes = lex.get_word(word, "NN", None, ctx)[0] or ""
            else:
                phonemes = (
                    lex.get_word(word.lower(), "NN", None, ctx)[0]
                    or lex.get_word(word.capitalize(), "NN", None, ctx)[0]
                )
        else:
            phonemes = lex.get_word(word, "NN", None, ctx)[0]

        memo[word] = phonemes
        return phonemes

    return _lookup


def build_misaki_lexicon_checker(*, british: bool = False) -> WordKnownChecker:
    """Build a memoized predicate checking words against ``misaki[en]``'s lexicon."""
    lookup = build_misaki_lexicon_lookup(british=british)

    def _is_known(word: str) -> bool:
        return lookup(word) is not None

    return _is_known


def _surface_rank(item: tuple[str, int]) -> tuple[int, int, str]:
    form, freq = item
    if form.isupper():
        case_pref = 2
    elif form.islower():
        case_pref = 1
    else:
        case_pref = 0
    return (-freq, case_pref, form)


def _is_after_opening_quote(text: str, pos: int) -> bool:
    idx = pos - 1
    saw_quote = False
    while idx >= 0 and text[idx] in "\"'([{":
        if text[idx] in "\"'":
            saw_quote = True
        idx -= 1
    return saw_quote and (idx < 0 or not text[idx].isalnum())


def sanitize_filename_stem(
    title: str,
    *,
    fallback: str = "book",
    max_length: int = 80,
) -> str:
    """Sanitize a book title into a safe ASCII filename stem."""
    ascii_title = (
        unicodedata.normalize("NFKD", title)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    cleaned = _FILENAME_BAD_CHARS_RE.sub("_", ascii_title).strip("._-")
    if max_length > 0 and len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip("._-")
    return cleaned or fallback


def scan_chapters_pronunciations(
    chapters: Sequence[ParsedChapter | ChapterRecord],
    *,
    book_title: str,
    book_author: str = "",
    book_id: str | None = None,
    vault_stem: str | None = None,
    oov_limit: int = DEFAULT_OOV_LIMIT,
    cap_limit: int = DEFAULT_CAP_LIMIT,
    british: bool = False,
    lexicon_lookup: LexiconLookup | None = None,
    word_known: WordKnownChecker | None = None,
) -> OovReport:
    """Scan chapters for top OOV words and mid-sentence capitalized proper nouns."""
    if isinstance(oov_limit, bool) or oov_limit < 1:
        raise ValueError(f"oov_limit must be >= 1, got {oov_limit!r}")
    if isinstance(cap_limit, bool) or cap_limit < 0:
        raise ValueError(f"cap_limit must be >= 0, got {cap_limit!r}")

    if lexicon_lookup is not None:
        lookup = lexicon_lookup
    elif word_known is not None:
        lookup = lambda w: "" if word_known(w) else None  # noqa: E731
    else:
        lookup = build_misaki_lexicon_lookup(british=british)

    total_words = 0
    unique_words: set[str] = set()
    oov_counts: Counter[str] = Counter()
    oov_surfaces: dict[str, Counter[str]] = {}
    cap_counts: Counter[str] = Counter()
    cap_surfaces: dict[str, Counter[str]] = {}

    for chapter in chapters:
        for paragraph in chapter.paragraphs:
            tts_text = normalize_for_tts(paragraph.text, kind=paragraph.kind)
            if not tts_text:
                continue

            for span in split_sentences(tts_text):
                sentence_text = span.slice(tts_text)
                word_pos = 0
                for match in _WORD_TOKEN_RE.finditer(sentence_text):
                    token = match.group(0).strip("'")
                    if not token:
                        continue

                    current_pos = word_pos
                    word_pos += 1
                    total_words += 1
                    unique_words.add(token.lower())

                    phonemes = lookup(token)
                    base_token = token
                    if phonemes is None and len(token) > 2 and token.endswith(("'s", "'S")):
                        stripped = token[:-2]
                        base_phonemes = lookup(stripped)
                        base_token = stripped
                        if base_phonemes is not None:
                            phonemes = base_phonemes

                    if phonemes is None:
                        key = base_token.lower()
                        oov_counts[key] += 1
                        oov_surfaces.setdefault(key, Counter())[base_token] += 1
                        continue

                    if (
                        paragraph.is_heading
                        or current_pos == 0
                        or _is_after_opening_quote(sentence_text, match.start())
                    ):
                        continue

                    if (
                        len(base_token) > 2
                        and base_token.endswith(("'s", "'S"))
                        and lookup(base_token[:-2]) is not None
                    ):
                        cap_candidate = base_token[:-2]
                    else:
                        cap_candidate = base_token

                    if (
                        len(cap_candidate) > 1
                        and cap_candidate[0].isupper()
                        and any(ch.islower() for ch in cap_candidate)
                        and cap_candidate.lower() not in _CAPITALIZED_STOPWORDS
                    ):
                        cap_key = cap_candidate.lower()
                        cap_counts[cap_key] += 1
                        cap_surfaces.setdefault(cap_key, Counter())[cap_candidate] += 1

    all_oov: list[OovWord] = [
        OovWord(
            word=min(oov_surfaces[key].items(), key=_surface_rank)[0],
            count=count,
        )
        for key, count in oov_counts.items()
    ]
    all_oov.sort(key=lambda item: (-item.count, item.word.lower(), item.word))
    top_words = all_oov[:oov_limit]

    all_cap: list[CapitalizedWord] = []
    total_cap_occurrences = 0
    for key, count in cap_counts.items():
        if key in oov_counts:
            continue
        total_cap_occurrences += count
        display_word = min(cap_surfaces[key].items(), key=_surface_rank)[0]
        word_phonemes = lookup(display_word) or ""
        all_cap.append(
            CapitalizedWord(word=display_word, count=count, phonemes=word_phonemes)
        )
    all_cap.sort(key=lambda item: (-item.count, item.word.lower(), item.word))
    top_capitalized = all_cap[:cap_limit] if cap_limit > 0 else []

    return OovReport(
        book_title=book_title,
        chapters_analyzed=len(chapters),
        total_words=total_words,
        unique_words=len(unique_words),
        total_oov_occurrences=sum(oov_counts.values()),
        unique_oov_words=len(oov_counts),
        top_words=top_words,
        limit=oov_limit,
        british=british,
        book_author=book_author,
        book_id=book_id,
        vault_stem=vault_stem,
        total_cap_occurrences=total_cap_occurrences,
        unique_cap_words=len(all_cap),
        top_capitalized=top_capitalized,
        cap_limit=cap_limit,
    )


def scan_book_oov(
    book: ParsedBook,
    *,
    chapter_indices: Sequence[int] | None = None,
    limit: int = DEFAULT_OOV_LIMIT,
    cap_limit: int = DEFAULT_CAP_LIMIT,
    british: bool = False,
    lexicon_lookup: LexiconLookup | None = None,
    word_known: WordKnownChecker | None = None,
    book_id: str | None = None,
    vault_stem: str | None = None,
) -> OovReport:
    """Scan normalized chapter text and return top OOV and capitalized words."""
    if chapter_indices is None:
        selected = list(book.chapters)
    else:
        by_idx = {ch.chapter_index: ch for ch in book.chapters}
        selected = []
        for idx in chapter_indices:
            if idx not in by_idx:
                raise ValueError(f"Chapter index {idx} not found in book {book.title!r}")
            selected.append(by_idx[idx])

    return scan_chapters_pronunciations(
        selected,
        book_title=book.title,
        book_author=book.author,
        book_id=book_id,
        vault_stem=vault_stem,
        oov_limit=limit,
        cap_limit=cap_limit,
        british=british,
        lexicon_lookup=lexicon_lookup,
        word_known=word_known,
    )


def _format_table(
    headers: tuple[str, ...],
    rows: list[tuple[str, ...]],
    right_align_cols: set[int],
) -> list[str]:
    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows))
        for col in range(len(headers))
    ]

    def _align(text: str, col: int) -> str:
        return text.rjust(widths[col]) if col in right_align_cols else text.ljust(widths[col])

    lines = [
        " | ".join(_align(headers[col], col) for col in range(len(headers))),
        "-+-".join("-" * widths[col] for col in range(len(headers))),
    ]
    for row in rows:
        lines.append(" | ".join(_align(row[col], col) for col in range(len(headers))))
    return lines


def format_oov_report(report: OovReport) -> str:
    """Format an OOV + capitalized proper-noun scan summary for terminal output."""
    accent = "en-gb" if report.british else "en-us"
    lines: list[str] = [
        f"Midnight Radio OOV Lexicon Scan — {report.book_title}",
        f"Chapters analyzed: {report.chapters_analyzed} | Accent: {accent}",
        (
            f"Words scanned: {report.total_words} ({report.unique_words} unique) | "
            f"OOV occurrences: {report.total_oov_occurrences} ({report.unique_oov_words} unique) | "
            f"Mid-sentence capitalized: {report.total_cap_occurrences} "
            f"({report.unique_cap_words} unique)"
        ),
        "",
    ]

    if not report.top_words:
        lines.append("No out-of-vocabulary words found.")
    else:
        lines.append(
            f"Top OOV Words (showing {len(report.top_words)} of {report.unique_oov_words}):"
        )
        oov_rows = [
            (str(idx), item.word, str(item.count))
            for idx, item in enumerate(report.top_words, start=1)
        ]
        lines.extend(_format_table(("Rank", "Word", "Count"), oov_rows, {0, 2}))

    if report.top_capitalized:
        lines.append("")
        lines.append(
            f"Top Mid-Sentence Capitalized Words (showing {len(report.top_capitalized)} "
            f"of {report.unique_cap_words}):"
        )
        cap_rows = [
            (str(idx), item.word, str(item.count), item.phonemes or "-")
            for idx, item in enumerate(report.top_capitalized, start=1)
        ]
        lines.extend(
            _format_table(("Rank", "Word", "Count", "Current Phonemes"), cap_rows, {0, 2})
        )

    target_file = (
        f"vault/books/{report.vault_stem}.json"
        if report.vault_stem
        else "vault/books/<vault_stem>.json"
    )
    lines.append("")
    lines.append(f"Tip: Add overrides to vault/phonemes.json or {target_file}.")
    return "\n".join(lines)


def build_pronunciation_prompt(
    report: OovReport,
    *,
    vault_stem: str | None = None,
    book_id: str | None = None,
) -> str:
    """Build a self-contained plain-text LLM prompt for Misaki pronunciation overrides."""
    resolved_stem = vault_stem if vault_stem is not None else report.vault_stem
    target_filename = (
        f"vault/books/{resolved_stem}.json"
        if resolved_stem
        else "vault/books/<vault_stem>.json"
    )
    accent = "en-gb" if report.british else "en-us"
    author = report.book_author.strip() or "Unknown"

    lines: list[str] = [
        f"Book: {report.book_title}",
        f"Author: {author}",
        f"Accent: {accent}",
        f"Target override file: {target_filename}",
        "",
        "Task:",
        (
            "Generate a pronunciation override JSON object for Kokoro / Misaki English TTS "
            f"based on the scanned vocabulary tables below (to save into `{target_filename}`)."
        ),
        "",
        "Output rules:",
        '- Return ONLY a valid JSON object (no markdown code fences, no prose, no comments).',
        (
            '- Map each word that needs fixing to Misaki inline phoneme syntax: '
            '`"[Word](/phonemes/)"`.'
        ),
        (
            f"- Use Misaki English phoneme symbols: `{MISAKI_ENGLISH_PHONEME_SYMBOLS}` "
            "(where `ˈ`/`ˌ` mark primary/secondary stress, plus standard IPA/ASCII consonants "
            "and vowels `p b t d k g f v θ ð s z h m n l w j r i u e o a`)."
        ),
        (
            "- Include out-of-vocabulary (OOV) character names, places, honorifics, and foreign "
            "or archaic words from Table 1 that Misaki does not know."
        ),
        (
            "- For Table 2 (mid-sentence capitalized words), inspect each word's current Misaki "
            "phonemes: skip plain English words whose current phonemes are already natural, and "
            "ONLY include English false friends or foreign names whose current phonemes sound "
            "wrong for this book (for example, `Ivan (842) -> ˈIvən` should be overridden to "
            '`"[Ivan](/ɪvˈɑn/)"` in a Russian novel).'
        ),
        "- Keep keys matching the exact spelling/capitalization from the tables.",
        "",
        f"=== 1. Top OOV Words (missing from misaki[en], top {report.limit}) ===",
    ]

    if not report.top_words:
        lines.append("(None found)")
    else:
        oov_rows = [
            (str(idx), item.word, str(item.count))
            for idx, item in enumerate(report.top_words, start=1)
        ]
        lines.extend(_format_table(("Rank", "Word", "Count"), oov_rows, {0, 2}))

    lines.extend(
        [
            "",
            (
                "=== 2. Top Mid-Sentence Capitalized Words "
                f"(known in misaki[en], top {report.cap_limit}) ==="
            ),
        ]
    )

    if not report.top_capitalized:
        lines.append("(None found)")
    else:
        cap_rows = [
            (str(idx), item.word, str(item.count), item.phonemes or "-")
            for idx, item in enumerate(report.top_capitalized, start=1)
        ]
        lines.extend(
            _format_table(("Rank", "Word", "Count", "Current Phonemes"), cap_rows, {0, 2})
        )

    return "\n".join(lines) + "\n"
