"""Application configuration and environment overrides for Midnight Radio."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from midnight_radio.chunker.config import (
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_TARGET_CHUNK_CHARS,
    ENV_MAX_CHUNK_CHARS,
    ENV_TARGET_CHUNK_CHARS,
    ChunkerConfig,
)

DEFAULT_DATA_DIR = Path("data")
DEFAULT_AUDIO_CACHE_SIZE = 32
DEFAULT_VOICE = "af_heart"
DEFAULT_SPEED = 1.0
MIN_SPEED = 0.75
MAX_SPEED = 2.0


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
    books_dir_override: Path | None = None
    models_dir_override: Path | None = None
    db_path_override: Path | None = None
    pronunciations_dir_override: Path | None = None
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
        """Directory holding imported EPUB files."""
        return (
            self.books_dir_override
            if self.books_dir_override is not None
            else self.data_dir / "books"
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
    def db_path(self) -> Path:
        """SQLite database path."""
        return (
            self.db_path_override
            if self.db_path_override is not None
            else self.data_dir / "library.db"
        )

    @property
    def pronunciations_dir(self) -> Path:
        """Directory holding optional global and per-book pronunciation JSON overrides."""
        return (
            self.pronunciations_dir_override
            if self.pronunciations_dir_override is not None
            else self.data_dir / "pronunciations"
        )

    @property
    def chunker_config(self) -> ChunkerConfig:
        """Runtime chunker sizing derived from application configuration."""
        return ChunkerConfig(
            target_chars=self.target_chunk_chars,
            max_chars=self.max_chunk_chars,
        )

    def ensure_dirs(self) -> None:
        """Create configured data, books, models, and database parent directories."""
        for directory in (self.data_dir, self.books_dir, self.models_dir, self.db_path.parent):
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AppConfig:
        """Construct an AppConfig from environment variables with defaults."""
        source = os.environ if env is None else env
        data_dir = _parse_optional_path(source, "MIDNIGHT_DATA_DIR") or DEFAULT_DATA_DIR
        return cls(
            data_dir=data_dir,
            books_dir_override=_parse_optional_path(source, "MIDNIGHT_BOOKS_DIR"),
            models_dir_override=_parse_optional_path(source, "MIDNIGHT_MODEL_DIR"),
            db_path_override=_parse_optional_path(source, "MIDNIGHT_DB_PATH"),
            pronunciations_dir_override=_parse_optional_path(
                source, "MIDNIGHT_PRONUNCIATIONS_DIR"
            ),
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
