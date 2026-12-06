"""Thread-safe TTS orchestration, bounded in-memory audio LRU cache, and lifecycle."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import threading
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from midnight_radio.chunker.normalize import is_playable
from midnight_radio.config import DEFAULT_AUDIO_CACHE_SIZE
from midnight_radio.tts.base import (
    InvalidSpeechTextError,
    InvalidVoiceError,
    ModelLifecycleEngine,
    ModelStatus,
    SynthesisCancelledError,
    TTSEngine,
    VoiceInfo,
    VoiceValidatingEngine,
    validate_speed,
)

AudioCacheKey = tuple[str, str, float]
CancelPredicate = Callable[[], Awaitable[bool]]


@dataclass(frozen=True)
class CachedAudio:
    """In-memory synthesized WAV payload paired with its sample rate."""

    wav_bytes: bytes
    sample_rate: int


def make_audio_cache_key(tts_text: str, voice: str, speed: float) -> AudioCacheKey:
    """Build a cache key from SHA-256 of normalized TTS text, voice, and speed."""
    text_hash = hashlib.sha256(tts_text.encode("utf-8")).hexdigest()
    return (text_hash, voice, round(float(speed), 4))


class AudioLRUCache:
    """Thread-safe bounded in-memory LRU cache for synthesized WAV chunks."""

    def __init__(self, max_size: int = DEFAULT_AUDIO_CACHE_SIZE) -> None:
        if isinstance(max_size, bool) or max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size!r}")
        self._max_size = int(max_size)
        self._entries: OrderedDict[AudioCacheKey, CachedAudio] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @property
    def max_size(self) -> int:
        """Maximum number of cached audio chunks retained in memory."""
        return self._max_size

    @property
    def hits(self) -> int:
        """Total cache hits observed since initialization or clear."""
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        """Total cache misses observed since initialization or clear."""
        with self._lock:
            return self._misses

    @property
    def total_bytes(self) -> int:
        """Total size in bytes of WAV buffers currently cached in memory."""
        with self._lock:
            return sum(len(entry.wav_bytes) for entry in self._entries.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, key: AudioCacheKey) -> CachedAudio | None:
        """Fetch cached audio and promote it to most-recently-used on hit."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key, last=True)
            self._hits += 1
            return entry

    def put(self, key: AudioCacheKey, value: CachedAudio) -> None:
        """Insert or update cached audio, evicting least-recently-used entries if full."""
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key, last=True)
            self._entries[key] = value
            while len(self._entries) > self._max_size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Remove all cached entries and reset hit/miss counters."""
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0


class TTSService:
    """Async synthesis coordinator with single-worker lock, disconnect guard, and LRU cache."""

    def __init__(
        self,
        engine: TTSEngine,
        *,
        cache_size: int = DEFAULT_AUDIO_CACHE_SIZE,
    ) -> None:
        self.engine = engine
        self.cache = AudioLRUCache(max_size=cache_size)
        self._synth_lock = asyncio.Lock()
        self._download_state_lock = asyncio.Lock()
        self._download_task: asyncio.Task[None] | None = None
        self._download_error: str | None = None

    def list_voices(self) -> list[VoiceInfo]:
        """Return voices exposed by the configured TTS engine."""
        return self.engine.list_voices()

    def health_status(self) -> ModelStatus:
        """Report model readiness (``ready``, ``missing_model``, or ``loading``)."""
        if self._download_task is not None and not self._download_task.done():
            return "loading"
        if isinstance(self.engine, ModelLifecycleEngine):
            return self.engine.model_status()
        return "ready"

    def health_info(self) -> dict[str, Any]:
        """Return structured health status and any recorded model download error."""
        status = self.health_status()
        return {
            "status": status,
            "error": None if status == "ready" else self._download_error,
        }

    async def _run_download(self, engine: ModelLifecycleEngine) -> None:
        current = asyncio.current_task()
        try:
            await asyncio.to_thread(engine.download_models)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._download_error = str(exc)
        else:
            self._download_error = None
        finally:
            if self._download_task is current:
                self._download_task = None

    async def start_model_download(self) -> dict[str, Any]:
        """Start or join background model download without blocking the event loop."""
        async with self._download_state_lock:
            status = self.health_status()
            if status == "ready":
                self._download_error = None
                return {"status": "ready", "started": False, "error": None}
            if self._download_task is not None and not self._download_task.done():
                return {"status": "loading", "started": False, "error": None}
            if isinstance(self.engine, ModelLifecycleEngine):
                self._download_error = None
                self._download_task = asyncio.create_task(self._run_download(self.engine))
                return {"status": "loading", "started": True, "error": None}
            return {"status": status, "started": False, "error": self._download_error}

    async def synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        *,
        is_cancelled: CancelPredicate | None = None,
    ) -> tuple[bytes, int]:
        """Synthesize speech in memory with LRU caching and disconnect cancellation."""
        if not is_playable(text):
            raise InvalidSpeechTextError(
                "Speech text must contain at least one alphanumeric character"
            )
        validated_speed = validate_speed(speed)
        cleaned_voice = voice.strip()
        if not cleaned_voice:
            raise InvalidVoiceError("Voice ID must not be empty")
        if isinstance(self.engine, VoiceValidatingEngine):
            self.engine.validate_voice(cleaned_voice)
        else:
            voices = self.engine.list_voices()
            if voices and cleaned_voice not in {item.id for item in voices}:
                raise InvalidVoiceError(f"Unsupported voice ID: {voice!r}")

        key = make_audio_cache_key(text, cleaned_voice, validated_speed)
        cached = self.cache.get(key)
        if cached is not None:
            return cached.wav_bytes, cached.sample_rate

        if is_cancelled is not None and await is_cancelled():
            raise SynthesisCancelledError("Client disconnected before synthesis")

        async with self._synth_lock:
            if is_cancelled is not None and await is_cancelled():
                raise SynthesisCancelledError(
                    "Client disconnected while waiting for synthesis lock"
                )

            cached = self.cache.get(key)
            if cached is not None:
                return cached.wav_bytes, cached.sample_rate

            wav_bytes, sample_rate = await asyncio.to_thread(
                self.engine.synthesize,
                text,
                cleaned_voice,
                validated_speed,
            )
            self.cache.put(key, CachedAudio(wav_bytes=wav_bytes, sample_rate=sample_rate))
            return wav_bytes, sample_rate

    async def shutdown(self) -> None:
        """Cancel any active background model download during server shutdown."""
        task = self._download_task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
