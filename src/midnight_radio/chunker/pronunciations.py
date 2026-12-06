"""Case-aware pronunciation overrides and mtime-cached JSON dictionary store."""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

MISAKI_INLINE_LINK_RE = re.compile(r"\[[^\]]+\]\([^)]*\)")

_FileSignature = tuple[int, int] | None


def _clean_overrides(overrides: Mapping[str, str]) -> dict[str, str]:
    cleaned: dict[str, str] = {}
    for raw_key, raw_value in overrides.items():
        if not isinstance(raw_key, str) or not isinstance(raw_value, str):
            continue
        key = raw_key.strip()
        value = raw_value.strip()
        if key and not key.startswith("_") and value:
            cleaned[key] = value
    return cleaned


@dataclass(frozen=True)
class _CompiledOverrides:
    pattern: re.Pattern[str]
    exact_map: dict[str, str]
    lower_map: dict[str, str]
    proper_upper_map: dict[str, str]

    def apply(self, text: str) -> str:
        if not text:
            return text

        def _replace(match: re.Match[str]) -> str:
            token = match.group(0)
            if MISAKI_INLINE_LINK_RE.fullmatch(token) and token not in self.exact_map:
                return token
            if token in self.exact_map:
                return self.exact_map[token]

            lowered = token.lower()
            if token.isupper() and lowered in self.proper_upper_map:
                return self.proper_upper_map[lowered]

            if lowered in self.lower_map:
                rep = self.lower_map[lowered]
                if MISAKI_INLINE_LINK_RE.search(rep):
                    return rep
                if token[0].isupper() and not token.isupper() and rep[0].islower():
                    return rep[0].upper() + rep[1:]
                return rep

            return token

        return self.pattern.sub(_replace, text)


def _compile_overrides(overrides: Mapping[str, str]) -> _CompiledOverrides | None:
    cleaned = _clean_overrides(overrides)
    if not cleaned:
        return None

    exact_map: dict[str, str] = dict(cleaned)
    lower_map: dict[str, str] = {}
    proper_upper_map: dict[str, str] = {}
    alternatives: list[str] = [MISAKI_INLINE_LINK_RE.pattern]

    ordered_keys = sorted(
        cleaned.keys(),
        key=lambda k: (-len(k), 0 if k != k.lower() else 1, k),
    )

    for key in ordered_keys:
        val = cleaned[key]
        prefix = r"(?<!\w)" if (key[0].isalnum() or key[0] == "_") else ""
        suffix = r"(?!\w)" if (key[-1].isalnum() or key[-1] == "_") else ""

        if key == key.lower() and key != key.upper():
            lower_map[key] = val
            alternatives.append(f"{prefix}(?i:{re.escape(key)}){suffix}")
        elif key == key.upper() and key != key.lower():
            alternatives.append(f"{prefix}{re.escape(key)}{suffix}")
        elif key[0].isupper():
            proper_upper_map[key.lower()] = val
            alternatives.append(f"{prefix}(?:{re.escape(key)}|{re.escape(key.upper())}){suffix}")
        else:
            alternatives.append(f"{prefix}{re.escape(key)}{suffix}")

    pattern = re.compile("|".join(alternatives))
    return _CompiledOverrides(
        pattern=pattern,
        exact_map=exact_map,
        lower_map=lower_map,
        proper_upper_map=proper_upper_map,
    )


def apply_pronunciation_overrides(text: str, overrides: Mapping[str, str]) -> str:
    """Apply case-aware word-boundary pronunciation overrides in a single pass."""
    if not text or not overrides:
        return text
    compiled = _compile_overrides(overrides)
    if compiled is None:
        return text
    return compiled.apply(text)


def _stat_signature(path: Path) -> _FileSignature:
    try:
        st = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return (st.st_mtime_ns, st.st_size)


class PronunciationStore:
    """Live-reloading store for ``vault/phonemes.json`` and ``vault/books/<stem>.json``."""

    def __init__(
        self,
        global_path: Path | None = None,
        books_dir: Path | None = None,
    ) -> None:
        if global_path is None or books_dir is None:
            from midnight_radio.config import AppConfig

            cfg = AppConfig.from_env()
            self.global_path = (
                Path(global_path) if global_path is not None else cfg.global_phonemes_path
            )
            self.books_dir = Path(books_dir) if books_dir is not None else cfg.books_dir
        else:
            self.global_path = Path(global_path)
            self.books_dir = Path(books_dir)
        self._lock = threading.Lock()
        self._file_cache: dict[Path, tuple[_FileSignature, dict[str, str]]] = {}
        self._compiled_cache: dict[
            str | None, tuple[tuple[_FileSignature, _FileSignature], _CompiledOverrides | None]
        ] = {}

    def _book_path(self, vault_stem: str | None) -> Path | None:
        if vault_stem is None:
            return None
        cleaned = vault_stem.strip()
        if (
            not cleaned
            or cleaned in {".", ".."}
            or "/" in cleaned
            or "\\" in cleaned
            or "\x00" in cleaned
            or cleaned.endswith(".")
            or Path(cleaned).name != cleaned
        ):
            return None
        try:
            books_root = self.books_dir.resolve()
            candidate = (books_root / f"{cleaned}.json").resolve()
            candidate.relative_to(books_root)
        except (ValueError, OSError):
            return None
        if candidate.parent != books_root:
            return None
        return candidate

    def _load_file_locked(self, path: Path) -> tuple[_FileSignature, dict[str, str]]:
        sig = _stat_signature(path)
        cached = self._file_cache.get(path)
        if cached is not None and cached[0] == sig:
            return cached

        if sig is None:
            entry: tuple[_FileSignature, dict[str, str]] = (None, {})
            self._file_cache[path] = entry
            return entry

        try:
            raw_text = path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load pronunciation overrides from %s: %s", path, exc)
            entry = (sig, {})
            self._file_cache[path] = entry
            return entry

        if not isinstance(data, dict):
            logger.warning(
                "Ignoring pronunciation overrides in %s: expected JSON object, got %s",
                path,
                type(data).__name__,
            )
            entry = (sig, {})
            self._file_cache[path] = entry
            return entry

        cleaned = _clean_overrides(data)
        entry = (sig, cleaned)
        self._file_cache[path] = entry
        return entry

    def get_overrides(self, vault_stem: str | None = None) -> dict[str, str]:
        """Return merged global and book-specific overrides (book takes precedence)."""
        with self._lock:
            _g_sig, global_entries = self._load_file_locked(self.global_path)
            book_path = self._book_path(vault_stem)
            if book_path is not None:
                _b_sig, book_entries = self._load_file_locked(book_path)
                return {**global_entries, **book_entries}
            return dict(global_entries)

    def save_book_overrides(
        self,
        vault_stem: str,
        overrides: Mapping[str, object],
        *,
        book_title: str | None = None,
    ) -> dict[str, str]:
        """Validate, atomically write, and cache-refresh ``<vault_stem>.json`` overrides."""
        book_path = self._book_path(vault_stem)
        if book_path is None:
            raise ValueError(
                f"Invalid vault_stem for pronunciation overrides: {vault_stem!r}"
            )
        if not isinstance(overrides, Mapping):
            raise ValueError("Pronunciation overrides must be a JSON object")

        validated: dict[str, str] = {}
        for raw_key, raw_val in overrides.items():
            if not isinstance(raw_key, str):
                raise ValueError(
                    "Pronunciation overrides must map string words to string replacements"
                )
            if raw_key.strip().startswith("_"):
                continue
            if not isinstance(raw_val, str):
                raise ValueError(
                    "Pronunciation overrides must map string words to string replacements"
                )
            validated[raw_key] = raw_val

        cleaned = _clean_overrides(validated)
        disk_payload: dict[str, str] = {}
        if book_title is not None and book_title.strip():
            disk_payload["_book"] = book_title.strip()
        disk_payload.update(cleaned)
        payload = json.dumps(disk_payload, indent=2, ensure_ascii=False) + "\n"

        with self._lock:
            self.books_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = self.books_dir / f".{book_path.name}.{uuid.uuid4().hex}.tmp"
            try:
                tmp_path.write_text(payload, encoding="utf-8")
                os.replace(tmp_path, book_path)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise

            self._file_cache[book_path] = (_stat_signature(book_path), dict(cleaned))
            self._compiled_cache.pop(book_path.name, None)

        return dict(cleaned)

    def apply(self, tts_text: str, *, vault_stem: str | None = None) -> str:
        """Apply mtime-cached pronunciation overrides to ``tts_text``."""
        if not tts_text:
            return tts_text

        with self._lock:
            g_sig, global_entries = self._load_file_locked(self.global_path)
            book_path = self._book_path(vault_stem)
            if book_path is not None:
                b_sig, book_entries = self._load_file_locked(book_path)
                cache_key: str | None = book_path.name
            else:
                b_sig, book_entries = None, {}
                cache_key = None

            combined_sig = (g_sig, b_sig)
            cached = self._compiled_cache.get(cache_key)
            if cached is not None and cached[0] == combined_sig:
                compiled = cached[1]
            else:
                merged = {**global_entries, **book_entries}
                compiled = _compile_overrides(merged)
                self._compiled_cache[cache_key] = (combined_sig, compiled)

        if compiled is None:
            return tts_text
        return compiled.apply(tts_text)
