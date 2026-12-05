"""Offline unit tests for TTSEngine, KokoroEngine, AudioLRUCache, and TTSService."""

from __future__ import annotations

import asyncio
import io
import math
import threading
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest

from midnight_radio.tts import (
    CURATED_ENGLISH_VOICES,
    KOKORO_MAX_PHONEMES,
    MODEL_FILENAME,
    VOICES_FILENAME,
    AudioLRUCache,
    CachedAudio,
    InvalidSpeechTextError,
    InvalidSpeedError,
    InvalidVoiceError,
    KokoroEngine,
    ModelLifecycleEngine,
    ModelNotReadyError,
    SynthesisCancelledError,
    TTSEngine,
    TTSService,
    VoiceInfo,
    make_audio_cache_key,
    pcm_to_wav_bytes,
    split_phoneme_segments,
)
from midnight_radio.tts import (
    kokoro as kokoro_module,
)


def _read_wav_info(wav_bytes: bytes) -> tuple[int, int, int, int]:
    """Return (channels, sampwidth, sample_rate, nframes) from WAV bytes."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        return (
            wav_file.getnchannels(),
            wav_file.getsampwidth(),
            wav_file.getframerate(),
            wav_file.getnframes(),
        )


class _StubEngine:
    """Minimal synchronous TTSEngine for TTSService unit tests."""

    def __init__(
        self,
        *,
        on_synthesize: threading.Event | None = None,
        gate_release: threading.Event | None = None,
    ) -> None:
        self.calls: list[tuple[str, str, float]] = []
        self._lock = threading.Lock()
        self._on_synthesize = on_synthesize
        self._gate_release = gate_release

    def list_voices(self) -> list[VoiceInfo]:
        return list(CURATED_ENGLISH_VOICES[:3])

    def synthesize(self, text: str, voice: str, speed: float) -> tuple[bytes, int]:
        with self._lock:
            self.calls.append((text, voice, speed))
        if self._on_synthesize is not None:
            self._on_synthesize.set()
        if self._gate_release is not None:
            self._gate_release.wait(timeout=5.0)
        pcm = np.full(240, 0.25, dtype=np.float32)
        return pcm_to_wav_bytes(pcm, 24_000), 24_000


class _LifecycleStubEngine(_StubEngine):
    """Stub TTSEngine implementing ModelLifecycleEngine."""

    def __init__(self, *, ready: bool = False, fail_download: bool = False) -> None:
        super().__init__()
        self._ready = ready
        self._fail_download = fail_download
        self.download_calls = 0
        self.download_started = threading.Event()
        self.download_release = threading.Event()

    def model_status(self) -> str:
        return "ready" if self._ready else "missing_model"

    def download_models(self, *, force: bool = False) -> tuple[Path, Path]:
        self.download_calls += 1
        self.download_started.set()
        self.download_release.wait(timeout=5.0)
        if self._fail_download:
            raise RuntimeError("Simulated download failure")
        self._ready = True
        return Path("kokoro.onnx"), Path("voices.bin")


def test_protocol_conformance_and_pcm_to_wav_bytes() -> None:
    stub = _StubEngine()
    kokoro_engine = KokoroEngine(models_dir=Path("nonexistent-models"))
    assert isinstance(stub, TTSEngine)
    assert isinstance(kokoro_engine, TTSEngine)
    assert isinstance(kokoro_engine, ModelLifecycleEngine)

    wav = pcm_to_wav_bytes([0.0, 2.0, -2.0, float("nan"), float("inf"), float("-inf")], 24_000)
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"
    channels, sampwidth, sample_rate, nframes = _read_wav_info(wav)
    assert (channels, sampwidth, sample_rate, nframes) == (1, 2, 24_000, 6)

    with pytest.raises(ValueError):
        pcm_to_wav_bytes([0.0], 0)


def test_split_phoneme_segments_priorities_and_invariants() -> None:
    assert split_phoneme_segments("   \n\t  ") == []

    short = "həˈloʊ wˈɜːld."
    assert split_phoneme_segments(short, max_phonemes=510) == [short]

    exact = "a" * 510
    assert split_phoneme_segments(exact, max_phonemes=510) == [exact]

    # Sentence boundary near midpoint preferred over clause/whitespace
    sent_text = f"{'a' * 220}, {'b' * 60}. {'c' * 260}."
    sent_parts = split_phoneme_segments(sent_text, max_phonemes=510)
    assert len(sent_parts) == 2
    assert sent_parts[0].endswith(".")
    assert sent_parts[1].startswith("c")
    assert all(1 <= len(part) <= 510 for part in sent_parts)

    # Clause boundary preferred when no sentence punctuation exists
    clause_text = f"{'a' * 270}, {'b' * 270}"
    clause_parts = split_phoneme_segments(clause_text, max_phonemes=510)
    assert len(clause_parts) == 2
    assert clause_parts[0].endswith(",")
    assert all(1 <= len(part) <= 510 for part in clause_parts)

    # Whitespace fallback when no punctuation exists
    words = " ".join(["fəˈnɛtɪk"] * 80)
    word_parts = split_phoneme_segments(words, max_phonemes=120)
    assert len(word_parts) > 1
    assert all(1 <= len(part) <= 120 for part in word_parts)
    assert " ".join(word_parts) == words

    # Unbroken phoneme string falls back to character midpoint split
    unbroken = "x" * 1050
    char_parts = split_phoneme_segments(unbroken, max_phonemes=510)
    assert len(char_parts) == 4
    assert all(1 <= len(part) <= 510 for part in char_parts)
    assert "".join(char_parts) == unbroken

    with pytest.raises(ValueError):
        split_phoneme_segments("abc", max_phonemes=0)


def test_kokoro_engine_missing_models_voices_and_validation(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    engine = KokoroEngine(models_dir=models_dir)

    assert engine.model_status() == "missing_model"
    assert not engine.models_present()

    # Curated catalog stays available before model weights exist
    voices = engine.list_voices()
    assert len(voices) == len(CURATED_ENGLISH_VOICES)
    assert voices[0].id == "af_heart"

    # Never auto-downloads on synthesize
    with pytest.raises(ModelNotReadyError):
        engine.synthesize("Hello midnight radio.", "af_heart", 1.0)
    assert not models_dir.exists()

    # Input validation
    with pytest.raises(InvalidSpeechTextError):
        engine.synthesize("* * *", "af_heart", 1.0)
    with pytest.raises(InvalidSpeechTextError):
        engine.synthesize("   ", "af_heart", 1.0)
    with pytest.raises(InvalidSpeedError):
        engine.synthesize("Hello.", "af_heart", 0.5)
    with pytest.raises(InvalidSpeedError):
        engine.synthesize("Hello.", "af_heart", 2.1)
    with pytest.raises(InvalidSpeedError):
        engine.synthesize("Hello.", "af_heart", math.nan)
    with pytest.raises(InvalidVoiceError):
        engine.synthesize("Hello.", "   ", 1.0)
    with pytest.raises(InvalidVoiceError):
        engine.synthesize("Hello.", "xx_unknown", 1.0)


def test_kokoro_engine_g2p_caching_and_510_phoneme_split(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / MODEL_FILENAME).write_bytes(b"fake-onnx")
    (models_dir / VOICES_FILENAME).write_bytes(b"fake-voices")

    g2p_created: list[bool] = []
    create_calls: list[tuple[str, str, float, bool]] = []

    class _FakeG2P:
        def __init__(self, british: bool) -> None:
            self.british = british

        def __call__(self, text: str) -> tuple[str, list[str]]:
            if "LONG" in text:
                # 1,100+ phoneme characters with sentence boundaries
                segment = ("pəˈnɛtɪk " * 35).strip() + "."
                return f"{segment} {segment} {segment}", []
            accent = "uk" if self.british else "us"
            return f"{accent}: {text}", []

    class _FakeKokoro:
        def get_voices(self) -> list[str]:
            return ["af_heart", "bf_emma"]

        def create(
            self,
            text: str,
            voice: str,
            speed: float = 1.0,
            is_phonemes: bool = False,
        ) -> tuple[np.ndarray, int]:
            create_calls.append((text, voice, speed, is_phonemes))
            # Return 100 samples per segment so frame count verifies concatenation
            return np.full(100, 0.1, dtype=np.float32), 24_000

    def _g2p_factory(british: bool) -> _FakeG2P:
        g2p_created.append(british)
        return _FakeG2P(british)

    engine = KokoroEngine(
        models_dir=models_dir,
        kokoro_factory=lambda _m, _v: _FakeKokoro(),
        g2p_factory=_g2p_factory,
    )
    assert engine.model_status() == "ready"

    # US & UK G2P lazily cached separately; loaded voice filtering applies after init
    wav_us, sr_us = engine.synthesize("Hello world.", "af_heart", 1.15)
    assert sr_us == 24_000
    assert _read_wav_info(wav_us)[3] == 100
    assert [v.id for v in engine.list_voices()] == ["af_heart", "bf_emma"]

    with pytest.raises(InvalidVoiceError):
        engine.synthesize("Hello.", "am_adam", 1.0)

    wav_uk, sr_uk = engine.synthesize("London fog.", "bf_emma", 1.0)
    assert sr_uk == 24_000
    assert _read_wav_info(wav_uk)[3] == 100

    # Repeating US voice reuses cached G2P without creating a third instance
    engine.synthesize("Second US line.", "af_heart", 1.0)
    assert g2p_created == [False, True]

    # Long phoneme output > 510 is split into segments <= 510 and concatenated cleanly
    create_calls.clear()
    wav_long, sr_long = engine.synthesize("LONG chapter sentence.", "af_heart", 1.25)
    assert sr_long == 24_000
    assert len(create_calls) >= 2
    assert all(is_phonemes is True for *_rest, is_phonemes in create_calls)
    assert all(1 <= len(seg) <= KOKORO_MAX_PHONEMES for seg, *_ in create_calls)
    assert all(spd == 1.25 for _, _, spd, _ in create_calls)
    assert _read_wav_info(wav_long)[3] == 100 * len(create_calls)


def test_kokoro_engine_atomic_download_and_error_cleanup(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    requested_urls: list[str] = []

    model_payload = b"ONNX-MODEL-BYTES" * 16
    voices_payload = b"VOICES-BIN-BYTES" * 8

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if request.url.path.endswith(MODEL_FILENAME):
            return httpx.Response(
                200,
                content=model_payload,
                headers={"Content-Length": str(len(model_payload))},
            )
        if request.url.path.endswith(VOICES_FILENAME):
            return httpx.Response(
                200,
                content=voices_payload,
                headers={"Content-Length": str(len(voices_payload))},
            )
        return httpx.Response(404)

    engine = KokoroEngine(
        models_dir=models_dir,
        http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_ok_handler)),
    )
    m_path, v_path = engine.download_models()
    assert m_path.read_bytes() == model_payload
    assert v_path.read_bytes() == voices_payload
    assert engine.model_status() == "ready"
    assert engine.last_download_error is None
    assert not list(models_dir.glob("*.tmp"))

    # Idempotent when models already exist
    requested_urls.clear()
    engine.download_models()
    assert requested_urls == []

    # Concurrent download_models() calls serialize behind _download_lock and download once
    conc_dir = tmp_path / "conc_models"
    conc_urls: list[str] = []
    conc_lock = threading.Lock()
    first_started = threading.Event()
    allow_finish = threading.Event()

    def _slow_handler(request: httpx.Request) -> httpx.Response:
        with conc_lock:
            conc_urls.append(str(request.url))
        if request.url.path.endswith(MODEL_FILENAME):
            first_started.set()
            allow_finish.wait(timeout=5.0)
            return httpx.Response(200, content=model_payload)
        if request.url.path.endswith(VOICES_FILENAME):
            return httpx.Response(200, content=voices_payload)
        return httpx.Response(404)

    conc_engine = KokoroEngine(
        models_dir=conc_dir,
        http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_slow_handler)),
    )
    results: list[tuple[Path, Path]] = []
    t1 = threading.Thread(target=lambda: results.append(conc_engine.download_models()))
    t2 = threading.Thread(target=lambda: results.append(conc_engine.download_models()))
    t1.start()
    assert first_started.wait(timeout=2.0)
    t2.start()
    allow_finish.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert len(results) == 2
    assert len(conc_urls) == 2
    assert not list(conc_dir.glob("*.tmp"))

    # Failed / truncated download cleans up .tmp files and preserves missing state
    fail_dir = tmp_path / "fail_models"

    def _truncated_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"short",
            headers={"Content-Length": "9999"},
        )

    failing_engine = KokoroEngine(
        models_dir=fail_dir,
        http_client_factory=lambda: httpx.Client(
            transport=httpx.MockTransport(_truncated_handler)
        ),
    )
    with pytest.raises(RuntimeError, match="Incomplete download"):
        failing_engine.download_models()
    assert failing_engine.model_status() == "missing_model"
    assert failing_engine.last_download_error is not None
    assert not list(fail_dir.glob("*.tmp"))
    assert not failing_engine.model_path.exists()

    # CLI --status smoke test
    assert kokoro_module.main(["--status", "--model-dir", str(models_dir)]) == 0


def test_audio_lru_cache_eviction_and_recency() -> None:
    cache = AudioLRUCache(max_size=2)
    k1 = make_audio_cache_key("One.", "af_heart", 1.0)
    k2 = make_audio_cache_key("Two.", "af_heart", 1.0)
    k3 = make_audio_cache_key("Two.", "af_heart", 1.25)

    assert k2 != k3

    cache.put(k1, CachedAudio(b"w1", 24_000))
    cache.put(k2, CachedAudio(b"w2", 24_000))
    assert len(cache) == 2
    assert cache.total_bytes == 4

    # Access k1 to make k2 least-recently-used
    assert cache.get(k1) == CachedAudio(b"w1", 24_000)
    assert cache.hits == 1

    cache.put(k3, CachedAudio(b"w33", 24_000))
    assert len(cache) == 2
    assert cache.get(k2) is None
    assert cache.misses == 1
    assert cache.get(k1) == CachedAudio(b"w1", 24_000)
    assert cache.get(k3) == CachedAudio(b"w33", 24_000)

    cache.clear()
    assert len(cache) == 0
    assert cache.hits == 0
    assert cache.misses == 0

    with pytest.raises(ValueError):
        AudioLRUCache(max_size=0)


def test_tts_service_caching_and_lock_disconnect_guard() -> None:
    async def _run() -> None:
        # 1. Cache hit skips duplicate engine calls
        fast_engine = _StubEngine()
        fast_service = TTSService(fast_engine, cache_size=4)
        wav1, sr1 = await fast_service.synthesize("Hello world.", "af_heart", 1.0)
        wav2, sr2 = await fast_service.synthesize("Hello world.", "af_heart", 1.0)
        assert (wav1, sr1) == (wav2, sr2)
        assert len(fast_engine.calls) == 1

        # 2. Pre-lock cancellation check
        cancelled_calls = 0

        async def _always_cancelled() -> bool:
            nonlocal cancelled_calls
            cancelled_calls += 1
            return True

        with pytest.raises(SynthesisCancelledError):
            await fast_service.synthesize(
                "Never synthesized.", "af_heart", 1.0, is_cancelled=_always_cancelled
            )
        assert cancelled_calls == 1
        assert len(fast_engine.calls) == 1

        # 3. Post-lock disconnect guard: B aborts after acquiring lock without calling engine
        on_synth = threading.Event()
        release_a = threading.Event()
        gated_engine = _StubEngine(on_synthesize=on_synth, gate_release=release_a)
        gated_service = TTSService(gated_engine, cache_size=8)

        b_disconnected = False

        async def _b_cancelled() -> bool:
            return b_disconnected

        async def _never_cancelled() -> bool:
            return False

        task_a = asyncio.create_task(
            gated_service.synthesize("Chunk A.", "af_heart", 1.0, is_cancelled=_never_cancelled)
        )
        # Wait until Request A holds _synth_lock inside gated_engine.synthesize
        await asyncio.to_thread(on_synth.wait, 2.0)

        task_b = asyncio.create_task(
            gated_service.synthesize("Chunk B.", "af_heart", 1.0, is_cancelled=_b_cancelled)
        )
        task_c = asyncio.create_task(
            gated_service.synthesize("Chunk C.", "af_heart", 1.0, is_cancelled=_never_cancelled)
        )
        await asyncio.sleep(0.05)

        # Client B disconnects while waiting behind Request A
        b_disconnected = True
        release_a.set()

        res_a = await task_a
        assert res_a[1] == 24_000
        with pytest.raises(SynthesisCancelledError):
            await task_b
        res_c = await task_c
        assert res_c[1] == 24_000

        # Only Chunk A and Chunk C hit the engine; Chunk B never ran synthesis
        assert [text for text, _v, _s in gated_engine.calls] == ["Chunk A.", "Chunk C."]

        # 4. Concurrent duplicate cache miss only synthesizes once
        on_dup = threading.Event()
        release_dup = threading.Event()
        dup_engine = _StubEngine(on_synthesize=on_dup, gate_release=release_dup)
        dup_service = TTSService(dup_engine, cache_size=4)

        dup_1 = asyncio.create_task(dup_service.synthesize("Same text.", "af_heart", 1.0))
        await asyncio.to_thread(on_dup.wait, 2.0)
        dup_2 = asyncio.create_task(dup_service.synthesize("Same text.", "af_heart", 1.0))
        await asyncio.sleep(0.02)
        release_dup.set()

        assert await dup_1 == await dup_2
        assert len(dup_engine.calls) == 1

    asyncio.run(_run())


def test_tts_service_background_download_lifecycle() -> None:
    async def _run() -> None:
        engine = _LifecycleStubEngine(ready=False, fail_download=False)
        service = TTSService(engine, cache_size=4)
        assert service.health_status() == "missing_model"

        first = await service.start_model_download()
        assert first == {"status": "loading", "started": True, "error": None}
        assert service.health_status() == "loading"

        # Second call joins existing task instead of starting another
        joined = await service.start_model_download()
        assert joined == {"status": "loading", "started": False, "error": None}

        await asyncio.to_thread(engine.download_started.wait, 2.0)
        engine.download_release.set()
        if service._download_task is not None:
            await service._download_task

        assert service.health_status() == "ready"
        assert engine.download_calls == 1
        assert await service.start_model_download() == {
            "status": "ready",
            "started": False,
            "error": None,
        }

        # Failure captures error without breaking status
        bad_engine = _LifecycleStubEngine(ready=False, fail_download=True)
        bad_service = TTSService(bad_engine, cache_size=4)
        await bad_service.start_model_download()
        bad_engine.download_release.set()
        if bad_service._download_task is not None:
            await bad_service._download_task

        info = bad_service.health_info()
        assert info["status"] == "missing_model"
        assert "Simulated download failure" in str(info["error"])

    asyncio.run(_run())
