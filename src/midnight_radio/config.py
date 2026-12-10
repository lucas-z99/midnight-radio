"""Application configuration and environment overrides for Midnight Radio."""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import threading
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from midnight_radio.chunker.config import (
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_TARGET_CHUNK_CHARS,
    ENV_MAX_CHUNK_CHARS,
    ENV_TARGET_CHUNK_CHARS,
    ChunkerConfig,
)

if TYPE_CHECKING:
    from midnight_radio.tts.base import VoiceAccent, VoiceGender, VoiceInfo

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data")
DEFAULT_VAULT_DIR = Path("vault")
DEFAULT_AUDIO_CACHE_SIZE = 32
DEFAULT_VOICE = "af_heart"
DEFAULT_SPEED = 1.0
MIN_SPEED = 0.75
MAX_SPEED = 2.0

_FileSignature = tuple[int, int] | None
_ILLEGAL_VAULT_CHARS_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f\x7f]')
_WHITESPACE_RE = re.compile(r"\s+")
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def sanitize_vault_stem(
    name: str,
    *,
    fallback: str = "book",
    max_length: int = 120,
) -> str:
    """Sanitize a book title or filename into a readable, cross-OS filename stem."""
    normalized = unicodedata.normalize("NFC", name)
    cleaned = _ILLEGAL_VAULT_CHARS_RE.sub(" ", normalized)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(". ")
    if max_length > 0 and len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip(". ")
    if not cleaned:
        return fallback
    stem_head = cleaned.split(".", 1)[0].strip().upper()
    if stem_head in _WINDOWS_RESERVED_NAMES:
        cleaned = f"{cleaned}_"
    return cleaned


def _parse_optional_path(env: Mapping[str, str], key: str) -> Path | None:
    raw = env.get(key)
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"{key} must not be empty when set")
    return Path(stripped)


def _parse_int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer, got {raw!r}") from exc


def _parse_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{key} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class AppConfig:
    """Immutable application settings with derived runtime storage paths."""

    data_dir: Path = DEFAULT_DATA_DIR
    vault_dir: Path = DEFAULT_VAULT_DIR
    books_dir_override: Path | None = None
    models_dir_override: Path | None = None
    db_path_override: Path | None = None
    target_chunk_chars: int = DEFAULT_TARGET_CHUNK_CHARS
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS
    audio_cache_size: int = DEFAULT_AUDIO_CACHE_SIZE
    default_voice: str = DEFAULT_VOICE
    default_speed: float = DEFAULT_SPEED

    def __post_init__(self) -> None:
        if self.target_chunk_chars <= 0:
            raise ValueError(
                f"target_chunk_chars must be > 0, got {self.target_chunk_chars}"
            )
        if self.max_chunk_chars < self.target_chunk_chars:
            raise ValueError(
                "max_chunk_chars must be >= target_chunk_chars "
                f"({self.max_chunk_chars} < {self.target_chunk_chars})"
            )
        if self.audio_cache_size < 1:
            raise ValueError(
                f"audio_cache_size must be >= 1, got {self.audio_cache_size}"
            )
        if not (MIN_SPEED <= self.default_speed <= MAX_SPEED):
            raise ValueError(
                f"default_speed must be between {MIN_SPEED} and {MAX_SPEED}, "
                f"got {self.default_speed}"
            )
        if not self.default_voice.strip():
            raise ValueError("default_voice must not be empty")

    @property
    def books_dir(self) -> Path:
        """Directory holding portable sidecar EPUBs and per-book phoneme JSON files."""
        return (
            self.books_dir_override
            if self.books_dir_override is not None
            else self.vault_dir / "books"
        )

    @property
    def models_dir(self) -> Path:
        """Directory holding Kokoro ONNX model and voice weights."""
        return (
            self.models_dir_override
            if self.models_dir_override is not None
            else self.data_dir / "models"
        )

    @property
    def pdf_models_dir(self) -> Path:
        """Directory holding Indra ONNX layout and OCR models for PDF ingestion."""
        return self.models_dir / "indra"

    @property
    def temp_dir(self) -> Path:
        """Scratch directory for transient PDF conversion files."""
        return self.data_dir / "tmp"

    @property
    def db_path(self) -> Path:
        """SQLite database path."""
        return (
            self.db_path_override
            if self.db_path_override is not None
            else self.data_dir / "library.db"
        )

    @property
    def settings_path(self) -> Path:
        """Path to optional human-edited ``vault/settings.json`` configuration."""
        return self.vault_dir / "settings.json"

    @property
    def global_phonemes_path(self) -> Path:
        """Path to optional global pronunciation overrides at ``vault/phonemes.json``."""
        return self.vault_dir / "phonemes.json"

    @property
    def chunker_config(self) -> ChunkerConfig:
        """Runtime chunker sizing derived from application configuration."""
        return ChunkerConfig(
            target_chars=self.target_chunk_chars,
            max_chars=self.max_chunk_chars,
        )

    def ensure_dirs(self) -> None:
        """Create configured runtime data, models, temp, and database parent directories."""
        for directory in (self.data_dir, self.models_dir, self.temp_dir, self.db_path.parent):
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AppConfig:
        """Construct an AppConfig from environment variables with defaults."""
        source = os.environ if env is None else env
        data_dir = _parse_optional_path(source, "MIDNIGHT_DATA_DIR") or DEFAULT_DATA_DIR
        vault_dir = _parse_optional_path(source, "MIDNIGHT_VAULT_DIR") or DEFAULT_VAULT_DIR
        return cls(
            data_dir=data_dir,
            vault_dir=vault_dir,
            books_dir_override=_parse_optional_path(source, "MIDNIGHT_BOOKS_DIR"),
            models_dir_override=_parse_optional_path(source, "MIDNIGHT_MODEL_DIR"),
            db_path_override=_parse_optional_path(source, "MIDNIGHT_DB_PATH"),
            target_chunk_chars=_parse_int(
                source, ENV_TARGET_CHUNK_CHARS, DEFAULT_TARGET_CHUNK_CHARS
            ),
            max_chunk_chars=_parse_int(
                source, ENV_MAX_CHUNK_CHARS, DEFAULT_MAX_CHUNK_CHARS
            ),
            audio_cache_size=_parse_int(
                source, "MIDNIGHT_AUDIO_CACHE_SIZE", DEFAULT_AUDIO_CACHE_SIZE
            ),
            default_voice=source.get("MIDNIGHT_DEFAULT_VOICE", DEFAULT_VOICE),
            default_speed=_parse_float(source, "MIDNIGHT_DEFAULT_SPEED", DEFAULT_SPEED),
        )


def seed_vault_files(config: AppConfig) -> Path:
    """Create vault dirs and starter JSON files when missing without overwriting existing ones."""
    config.vault_dir.mkdir(parents=True, exist_ok=True)
    config.settings_path.parent.mkdir(parents=True, exist_ok=True)
    config.global_phonemes_path.parent.mkdir(parents=True, exist_ok=True)
    config.books_dir.mkdir(parents=True, exist_ok=True)

    starter_settings = {
        "target_chars": config.target_chunk_chars,
        "max_chars": config.max_chunk_chars,
        "custom_voices": {},
    }
    try:
        with config.settings_path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(starter_settings, indent=2, ensure_ascii=False) + "\n")
    except FileExistsError:
        pass

    try:
        with config.global_phonemes_path.open("x", encoding="utf-8") as handle:
            handle.write("{}\n")
    except FileExistsError:
        pass

    return config.vault_dir.resolve()


def _stat_signature(path: Path) -> _FileSignature:
    try:
        st = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return (st.st_mtime_ns, st.st_size)


def _parse_positive_int_field(
    data: Mapping[str, object],
    field_name: str,
    path: Path,
) -> int | None:
    raw = data.get(field_name)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        logger.warning(
            "Ignoring invalid %s in %s: expected positive integer, got %r",
            field_name,
            path,
            raw,
        )
        return None
    return raw


def _parse_custom_voices(raw: object, path: Path) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        logger.warning(
            "Ignoring custom_voices in %s: expected JSON object, got %s",
            path,
            type(raw).__name__,
        )
        return {}

    from midnight_radio.tts import InvalidVoiceError, validate_voice_spec

    parsed: dict[str, str] = {}
    for raw_name, raw_spec in raw.items():
        if not isinstance(raw_name, str) or not isinstance(raw_spec, str):
            logger.warning(
                "Skipping custom_voices entry in %s: expected string key/value, got %r: %r",
                path,
                raw_name,
                raw_spec,
            )
            continue
        name = raw_name.strip()
        spec = raw_spec.strip()
        if not name or not spec:
            continue
        try:
            validate_voice_spec(spec)
        except InvalidVoiceError as exc:
            logger.warning(
                "Skipping invalid custom voice %r (%r) in %s: %s",
                name,
                spec,
                path,
                exc,
            )
            continue
        parsed[name] = spec
    return parsed


@dataclass(frozen=True)
class UserSettings:
    """Live-reloaded user overrides from ``vault/settings.json``."""

    target_chars: int | None = None
    max_chars: int | None = None
    custom_voices: dict[str, str] = field(default_factory=dict)


class UserSettingsStore:
    """Live-reloading store for optional ``vault/settings.json`` overrides."""

    def __init__(self, settings_path: Path | None = None) -> None:
        self.settings_path = (
            Path(settings_path)
            if settings_path is not None
            else AppConfig.from_env().settings_path
        )
        self._lock = threading.Lock()
        self._cache: tuple[_FileSignature, UserSettings] | None = None

    def _load_locked(self) -> UserSettings:
        sig = _stat_signature(self.settings_path)
        if self._cache is not None and self._cache[0] == sig:
            return self._cache[1]

        if sig is None:
            settings = UserSettings()
            self._cache = (None, settings)
            return settings

        try:
            raw_text = self.settings_path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load user settings from %s: %s", self.settings_path, exc)
            settings = UserSettings()
            self._cache = (sig, settings)
            return settings

        if not isinstance(data, dict):
            logger.warning(
                "Ignoring user settings in %s: expected JSON object, got %s",
                self.settings_path,
                type(data).__name__,
            )
            settings = UserSettings()
            self._cache = (sig, settings)
            return settings

        target_chars = _parse_positive_int_field(data, "target_chars", self.settings_path)
        max_chars = _parse_positive_int_field(data, "max_chars", self.settings_path)
        if target_chars is not None and max_chars is not None and max_chars < target_chars:
            logger.warning(
                "Ignoring chunk bounds in %s: max_chars (%d) < target_chars (%d)",
                self.settings_path,
                max_chars,
                target_chars,
            )
            target_chars = None
            max_chars = None

        custom_voices = _parse_custom_voices(data.get("custom_voices"), self.settings_path)
        settings = UserSettings(
            target_chars=target_chars,
            max_chars=max_chars,
            custom_voices=custom_voices,
        )
        self._cache = (sig, settings)
        return settings

    def get(self) -> UserSettings:
        """Return current live-reloaded user settings."""
        with self._lock:
            loaded = self._load_locked()
            return UserSettings(
                target_chars=loaded.target_chars,
                max_chars=loaded.max_chars,
                custom_voices=dict(loaded.custom_voices),
            )

    def resolve_chunker_config(
        self,
        base: ChunkerConfig,
        *,
        target_chars: int | None = None,
        max_chars: int | None = None,
    ) -> ChunkerConfig:
        """Resolve chunker bounds with precedence: explicit overrides > settings.json > base."""
        settings = self.get()
        eff_target = (
            settings.target_chars if settings.target_chars is not None else base.target_chars
        )
        eff_max = settings.max_chars if settings.max_chars is not None else base.max_chars
        if eff_max < eff_target:
            logger.warning(
                "Ignoring conflicting chunk bounds from %s (%d:%d); falling back to %d:%d",
                self.settings_path,
                eff_target,
                eff_max,
                base.target_chars,
                base.max_chars,
            )
            effective_base = base
        else:
            effective_base = ChunkerConfig(target_chars=eff_target, max_chars=eff_max)
        return effective_base.with_overrides(target_chars=target_chars, max_chars=max_chars)

    def list_custom_voices(self) -> list[VoiceInfo]:
        """Return validated custom voices formatted as ``VoiceInfo`` entries."""
        settings = self.get()
        if not settings.custom_voices:
            return []

        from midnight_radio.tts import (
            CURATED_BASE_VOICES_BY_ID,
            VoiceInfo,
            is_british_voice,
            parse_voice_spec,
        )

        voices: list[VoiceInfo] = []
        for name, spec in settings.custom_voices.items():
            accent: VoiceAccent = "en-gb" if is_british_voice(spec) else "en-us"
            components = parse_voice_spec(spec)
            dominant_id, _weight = max(components, key=lambda item: item[1])
            base_info = CURATED_BASE_VOICES_BY_ID.get(dominant_id)
            if base_info is not None:
                gender: VoiceGender = base_info.gender
            else:
                is_female = (
                    len(dominant_id) >= 3
                    and dominant_id[1].lower() == "f"
                    and dominant_id[2] == "_"
                )
                gender = "female" if is_female else "male"
            voices.append(VoiceInfo(id=spec, name=name, accent=accent, gender=gender))
        return voices
