"""Speech normalization and playability filtering for TTS chunks."""

from __future__ import annotations

import re
import unicodedata

from midnight_radio.models import HEADING_KINDS, ParagraphKind

_INVISIBLE_CHARS_RE = re.compile(r"[\u00ad\u200b\u200c\u200d\u2060\ufeff]")
_DOUBLE_QUOTE_TRANS = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u2033": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
    }
)
_ORNAMENT_RE = re.compile(r"[•◦▪▫‣●○■□◆◇★☆❦❧✦✧❖※†‡]+")
_SPACED_ELLIPSIS_RE = re.compile(r"(?:\.\s+){2,}\.")
_TRAILING_DOT_ELLIPSIS_RE = re.compile(r"\.{3,}(?:\s*\.)+")
_FIGURE_RANGE_RE = re.compile(r"(?<=\d)\s*\u2012\s*(?=\d)")
_EN_RANGE_RE = re.compile(r"(?<=\d)\s*\u2013\s*(?=\d)")
_SPACED_EN_DASH_RE = re.compile(r"\s+\u2013\s+")
_TRAILING_EN_DASH_RE = re.compile(r'\s+\u2013(?=$|["\')\]}])')
_LEADING_DASH_RE = re.compile(r'^(\s*["\'(\[]?\s*)(?:[\u2014\u2015]+|--+)\s*')
_EM_OR_MULTI_DASH_RE = re.compile(r"\s*(?:[\u2014\u2015]+|--+)\s*")
_SPACED_HYPHEN_RE = re.compile(r"(?<!\d)\s+-\s+|\s+-\s+(?!\d)")
_STANDALONE_AMP_RE = re.compile(r"(?<=\s)&(?=\s)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,;:!?])")
_EXCLAIM_Q_COMMA_RE = re.compile(r"([!?])\s*,+")
_COMMA_BEFORE_PUNCT_RE = re.compile(r",\s*([.!?;:])")
_MULTI_COMMA_RE = re.compile(r",\s*,+")
_LEADING_STRAY_PUNCT_RE = re.compile(r'^([\'\"(\[]*\s*)[,;:]+\s*')

_CLOSERS = "\"')\\]}"
_SENTENCE_OR_CLAUSE_PUNCT = ".!?,;:"
_HEADING_TERMINAL_PUNCT = ".!?:;"
_HEADING_TRAILING_CLOSERS = "\"'”’)]}"


def is_playable(text: str) -> bool:
    """Return True iff text contains at least one alphanumeric character."""
    return bool(text) and any(ch.isalnum() for ch in text)


def _prev_non_closer_char(text: str, start: int) -> str:
    idx = start - 1
    while idx >= 0 and text[idx] in _CLOSERS:
        idx -= 1
    return text[idx] if idx >= 0 else ""


def _is_closing_quote_at(text: str, pos: int) -> bool:
    quote = text[pos]
    if quote in ")]}":
        return True
    if quote not in "\"'":
        return False
    next_idx = pos + 1
    if next_idx >= len(text):
        return True
    nxt = text[next_idx]
    return nxt.isspace() or nxt in ",.;:!?)]}\"'"


def _replace_em_dash(match: re.Match[str]) -> str:
    text = match.string
    start, end = match.span()
    if start == 0 or all(ch.isspace() or ch in "\"'([{" for ch in text[:start]):
        return ""

    prev_core = _prev_non_closer_char(text, start)
    next_ch = text[end] if end < len(text) else ""

    if prev_core in _SENTENCE_OR_CLAUSE_PUNCT:
        if end >= len(text) or _is_closing_quote_at(text, end) or next_ch in ",.;:!?":
            return ""
        return " "

    if next_ch in ",.;:!?":
        return ""

    if end >= len(text) or _is_closing_quote_at(text, end):
        return ","

    return ", "


def normalize_for_tts(
    text: str,
    *,
    kind: ParagraphKind = "p",
    add_heading_cue: bool = True,
) -> str:
    """Normalize display text into speakable plain text for Kokoro TTS.

    Returns ``""`` when the normalized text contains no alphanumeric characters
    (e.g., scene-break dividers such as ``* * *``, ``—``, or ``❦``).
    """
    if not text:
        return ""

    normalized = text
    if not normalized.isascii():
        normalized = unicodedata.normalize("NFC", normalized)
        normalized = _INVISIBLE_CHARS_RE.sub("", normalized)
        normalized = normalized.translate(_DOUBLE_QUOTE_TRANS)
        normalized = _ORNAMENT_RE.sub(" ", normalized)

        if "\u2026" in normalized:
            normalized = normalized.replace("\u2026", "...")
        if "\u2011" in normalized:
            normalized = normalized.replace("\u2011", "-")
        if "\u2012" in normalized:
            normalized = _FIGURE_RANGE_RE.sub(" to ", normalized)
            normalized = normalized.replace("\u2012", "-")
        if "\u2013" in normalized:
            normalized = _EN_RANGE_RE.sub(" to ", normalized)
            normalized = _SPACED_EN_DASH_RE.sub(", ", normalized)
            normalized = _TRAILING_EN_DASH_RE.sub(",", normalized)
            normalized = normalized.replace("\u2013", "-")

    if normalized.count(".") >= 3:
        normalized = _SPACED_ELLIPSIS_RE.sub("...", normalized)
        if "..." in normalized:
            normalized = _TRAILING_DOT_ELLIPSIS_RE.sub("...", normalized)

    if "--" in normalized or "\u2014" in normalized or "\u2015" in normalized:
        normalized = _LEADING_DASH_RE.sub(r"\1", normalized)
        normalized = _EM_OR_MULTI_DASH_RE.sub(_replace_em_dash, normalized)

    if "-" in normalized:
        normalized = _SPACED_HYPHEN_RE.sub(", ", normalized)

    if "&" in normalized:
        normalized = _STANDALONE_AMP_RE.sub("and", normalized)

    normalized = " ".join(normalized.split())

    if (
        " ," in normalized
        or " ;" in normalized
        or " :" in normalized
        or " !" in normalized
        or " ?" in normalized
    ):
        normalized = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", normalized)

    if "," in normalized:
        if "!" in normalized or "?" in normalized:
            normalized = _EXCLAIM_Q_COMMA_RE.sub(r"\1", normalized)
        normalized = _COMMA_BEFORE_PUNCT_RE.sub(r"\1", normalized)
        normalized = _MULTI_COMMA_RE.sub(",", normalized)

    if normalized and normalized[0] in "'\"([,;:":
        cleaned_leading = _LEADING_STRAY_PUNCT_RE.sub(r"\1", normalized)
        if cleaned_leading != normalized:
            normalized = " ".join(cleaned_leading.split())

    if not is_playable(normalized):
        return ""

    if add_heading_cue and kind in HEADING_KINDS:
        core = normalized.rstrip(_HEADING_TRAILING_CLOSERS)
        if core and core[-1] not in _HEADING_TERMINAL_PUNCT:
            normalized = f"{normalized}."

    return normalized
