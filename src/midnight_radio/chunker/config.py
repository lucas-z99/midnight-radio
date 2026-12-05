"""Runtime chunker configuration and environment overrides."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_TARGET_CHUNK_CHARS = 350
DEFAULT_MAX_CHUNK_CHARS = 450

ENV_TARGET_CHUNK_CHARS = "MIDNIGHT_TARGET_CHUNK_CHARS"
ENV_MAX_CHUNK_CHARS = "MIDNIGHT_MAX_CHUNK_CHARS"


def _parse_int_setting(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key)
    if raw is None:
        return default
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"{key} must be an integer, got {raw!r}")
    try:
        return int(stripped)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class ChunkerConfig:
    """Runtime packing configuration injected into the dynamic chapter chunker."""

    target_chars: int = DEFAULT_TARGET_CHUNK_CHARS
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS

    def __post_init__(self) -> None:
        if isinstance(self.target_chars, bool) or not isinstance(self.target_chars, int):
            raise ValueError(
                f"target_chars must be an integer, got {self.target_chars!r}"
            )
        if isinstance(self.max_chars, bool) or not isinstance(self.max_chars, int):
            raise ValueError(
                f"max_chars must be an integer, got {self.max_chars!r}"
            )
        if self.target_chars <= 0:
            raise ValueError(f"target_chars must be > 0, got {self.target_chars}")
        if self.max_chars < self.target_chars:
            raise ValueError(
                "max_chars must be >= target_chars "
                f"({self.max_chars} < {self.target_chars})"
            )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ChunkerConfig:
        """Construct a ChunkerConfig from environment variables with defaults."""
        source = os.environ if env is None else env
        return cls(
            target_chars=_parse_int_setting(
                source, ENV_TARGET_CHUNK_CHARS, DEFAULT_TARGET_CHUNK_CHARS
            ),
            max_chars=_parse_int_setting(
                source, ENV_MAX_CHUNK_CHARS, DEFAULT_MAX_CHUNK_CHARS
            ),
        )

    def with_overrides(
        self,
        *,
        target_chars: int | None = None,
        max_chars: int | None = None,
    ) -> ChunkerConfig:
        """Return a new validated ChunkerConfig with optional field overrides."""
        return ChunkerConfig(
            target_chars=self.target_chars if target_chars is None else target_chars,
            max_chars=self.max_chars if max_chars is None else max_chars,
        )

    def to_dict(self) -> dict[str, int]:
        """Serialize chunker bounds for API responses and benchmark reports."""
        return {
            "target_chars": self.target_chars,
            "max_chars": self.max_chars,
        }
