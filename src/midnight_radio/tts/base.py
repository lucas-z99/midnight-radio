"""TTS engine protocol, shared voice metadata, exceptions, and WAV encoding."""

from __future__ import annotations

import io
import math
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from midnight_radio.config import MAX_SPEED, MIN_SPEED

ModelStatus = Literal["ready", "missing_model", "loading"]
VoiceAccent = Literal["en-us", "en-gb"]
VoiceGender = Literal["female", "male"]
VoiceCategory = Literal[
    "storytelling",
    "classic",
    "late_night",
    "documentary",
    "special",
    "base",
]


@dataclass(frozen=True)
class VoiceInfo:
    """Metadata describing an available TTS voice."""

    id: str
    name: str
    accent: VoiceAccent
    gender: VoiceGender
    category: VoiceCategory | None = None
    description: str | None = None

    def to_dict(self) -> dict[str, str]:
        """Serialize voice metadata for HTTP API responses."""
        data: dict[str, str] = {
            "id": self.id,
            "name": self.name,
            "accent": self.accent,
            "gender": self.gender,
        }
        if self.category is not None:
            data["category"] = self.category
        if self.description is not None:
            data["description"] = self.description
        return data


class TTSError(Exception):
    """Base error raised by TTS engines and synthesis services."""


class ModelNotReadyError(TTSError):
    """Raised when synthesis is requested before required model weights exist."""


class InvalidVoiceError(TTSError, ValueError):
    """Raised when a requested voice identifier is blank or unsupported."""


class InvalidSpeedError(TTSError, ValueError):
    """Raised when playback speed falls outside the supported finite range."""


class InvalidSpeechTextError(TTSError, ValueError):
    """Raised when input text is empty or contains no speakable characters."""


class SynthesisCancelledError(TTSError):
    """Raised when a client disconnects before synthesis begins."""


@runtime_checkable
class TTSEngine(Protocol):
    """Swappable protocol implemented by TTS synthesis backends."""

    def list_voices(self) -> list[VoiceInfo]:
        """Return available voices supported by this engine."""
        ...

    def synthesize(self, text: str, voice: str, speed: float) -> tuple[bytes, int]:
        """Synthesize normalized text and return ``(wav_bytes, sample_rate)``."""
        ...


@runtime_checkable
class VoiceValidatingEngine(Protocol):
    """Optional protocol for engines supporting custom voice specs (such as blends)."""

    def validate_voice(self, voice: str) -> Any:
        """Validate a single voice ID or composite voice specification."""
        ...


@runtime_checkable
class ModelLifecycleEngine(Protocol):
    """Optional protocol for engines managing downloadable model weights."""

    def model_status(self) -> ModelStatus:
        """Report current model readiness (``ready``, ``missing_model``, or ``loading``)."""
        ...

    def download_models(self, *, force: bool = False) -> Any:
        """Ensure required model weights exist on disk."""
        ...


def validate_speed(speed: float) -> float:
    """Validate finite playback speed within ``[MIN_SPEED, MAX_SPEED]``."""
    if isinstance(speed, bool):
        raise InvalidSpeedError(f"Speed must be a number, got {speed!r}")
    try:
        numeric = float(speed)
    except (TypeError, ValueError) as exc:
        raise InvalidSpeedError(f"Speed must be a number, got {speed!r}") from exc
    if not math.isfinite(numeric) or not (MIN_SPEED <= numeric <= MAX_SPEED):
        raise InvalidSpeedError(
            f"Speed must be between {MIN_SPEED} and {MAX_SPEED}, got {speed!r}"
        )
    return numeric


def pcm_to_wav_bytes(samples: NDArray[Any] | Sequence[float], sample_rate: int) -> bytes:
    """Encode mono float PCM samples into in-memory 16-bit PCM WAV bytes."""
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive integer, got {sample_rate!r}")

    float_pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
    clean_pcm = np.nan_to_num(float_pcm, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(clean_pcm, -1.0, 1.0)
    int16_pcm = np.round(clipped * 32767.0).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(int16_pcm.tobytes())
    return buf.getvalue()
