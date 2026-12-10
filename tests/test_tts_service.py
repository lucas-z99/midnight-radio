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
    ALLOWED_KOKORO_COMPONENT_VOICES,
    CURATED_BASE_ENGLISH_VOICES,
    CURATED_BLEND_VOICES,
    CURATED_ENGLISH_VOICES,
    DEFAULT_SAMPLES_DIR,
    KOKORO_EXTENDED_VOICE_IDS,
    KOKORO_MAX_PHONEMES,
    MODEL_FILENAME,
    SUPPORTED_VOICE_EFFECTS,
    VOICE_SAMPLE_SPEED,
    VOICE_SAMPLE_TEXT,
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
    apply_voice_effect,
    find_voice_sample_file,
    generate_voice_samples,
    is_british_voice,
    make_audio_cache_key,
    parse_full_voice_spec,
    parse_voice_spec,
    pcm_to_wav_bytes,
    split_phoneme_segments,
    validate_voice_spec,
    voice_sample_slug,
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


def test_voice_blend_parsing_validation_and_accent_selection() -> None:
    assert parse_voice_spec("af_heart") == (("af_heart", 1.0),)

    parsed_two = parse_voice_spec("af_heart:0.6+af_bella:0.4")
    assert parsed_two[0][0] == "af_heart"
    assert parsed_two[1][0] == "af_bella"
    assert math.isclose(parsed_two[0][1], 0.6)
    assert math.isclose(parsed_two[1][1], 0.4)

    # Arbitrary positive weights normalize cleanly and duplicate components sum
    parsed_norm = parse_voice_spec("af_heart:1 + bf_emma:2 + af_heart:1")
    assert parsed_norm[0][0] == "af_heart"
    assert parsed_norm[1][0] == "bf_emma"
    assert math.isclose(parsed_norm[0][1], 0.5)
    assert math.isclose(parsed_norm[1][1], 0.5)

    assert len(CURATED_BLEND_VOICES) >= 2
    assert len(CURATED_ENGLISH_VOICES) == len(CURATED_BASE_ENGLISH_VOICES) + len(
        CURATED_BLEND_VOICES
    )
    assert {v.id for v in CURATED_BLEND_VOICES} >= {
        "af_heart:0.6+af_bella:0.4",
        "bm_george:0.6+bm_fable:0.4",
    }

    assert is_british_voice("af_heart:0.6+af_bella:0.4") is False
    assert is_british_voice("bm_george:0.6+bm_fable:0.4") is True
    assert is_british_voice("bf_emma:0.6+af_heart:0.4") is True
    assert is_british_voice("bf_emma:0.3+af_heart:0.7") is False

    for bad_spec in (
        "",
        "   ",
        "af heart",
        "af_heart:0.5",
        "af_heart:0.5+",
        "+af_bella:0.5",
        "af_heart:0+af_bella:1",
        "af_heart:-0.2+af_bella:1",
        "af_heart:nan+af_bella:1",
        "af_heart:inf+af_bella:1",
        "af_heart:abc+af_bella:1",
        "af_heart:0.5:1+af_bella:0.5",
        "xx_unknown:0.5+af_heart:0.5",
    ):
        with pytest.raises(InvalidVoiceError):
            validate_voice_spec(bad_spec)


def test_kokoro_engine_blended_embedding_synthesis_and_service(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / MODEL_FILENAME).write_bytes(b"fake-onnx")
    (models_dir / VOICES_FILENAME).write_bytes(b"fake-voices")

    style_heart = np.full((1, 256), 1.0, dtype=np.float32)
    style_bella = np.full((1, 256), 3.0, dtype=np.float32)
    style_george = np.full((1, 256), 5.0, dtype=np.float32)
    style_fable = np.full((1, 256), 7.0, dtype=np.float32)

    styles = {
        "af_heart": style_heart,
        "af_bella": style_bella,
        "bm_george": style_george,
        "bm_fable": style_fable,
    }
    create_calls: list[tuple[str, object, float, bool]] = []

    class _FakeG2P:
        def __init__(self, british: bool) -> None:
            self.british = british

        def __call__(self, text: str) -> tuple[str, list[str]]:
            return (f"{'uk' if self.british else 'us'}:{text}", [])

    class _FakeKokoro:
        def get_voices(self) -> list[str]:
            return ["af_heart", "af_bella", "bm_george", "bm_fable"]

        def get_voice_style(self, name: str) -> np.ndarray:
            return styles[name]

        def create(
            self,
            text: str,
            voice: object,
            speed: float = 1.0,
            is_phonemes: bool = False,
        ) -> tuple[np.ndarray, int]:
            create_calls.append((text, voice, speed, is_phonemes))
            return np.full(120, 0.2, dtype=np.float32), 24_000

    engine = KokoroEngine(
        models_dir=models_dir,
        kokoro_factory=lambda _m, _v: _FakeKokoro(),
        g2p_factory=lambda british: _FakeG2P(british),
    )

    # Blend 3:1 between af_heart (1.0) and bm_george (5.0) -> 0.75*1 + 0.25*5 = 2.0, US accent
    wav_us, sr_us = engine.synthesize("Test US blend.", "af_heart:3+bm_george:1", 1.0)
    assert sr_us == 24_000
    assert _read_wav_info(wav_us)[3] == 120
    phonemes_us, voice_vec_us, _spd, _is_ph = create_calls[-1]
    assert phonemes_us.startswith("us:")
    assert isinstance(voice_vec_us, np.ndarray)
    assert voice_vec_us.dtype == np.float32
    assert voice_vec_us.shape == (1, 256)
    assert np.allclose(voice_vec_us, np.full((1, 256), 2.0, dtype=np.float32))

    # Dominant UK component selects british=True G2P
    engine.synthesize("Test UK blend.", "bm_george:0.6+af_heart:0.4", 1.15)
    phonemes_uk, voice_vec_uk, spd_uk, _is_ph2 = create_calls[-1]
    assert phonemes_uk.startswith("uk:")
    assert spd_uk == 1.15
    assert isinstance(voice_vec_uk, np.ndarray)
    assert np.allclose(voice_vec_uk, np.full((1, 256), 3.4, dtype=np.float32))

    # list_voices keeps blend presets whose components are loaded and drops incomplete ones
    available_ids = {v.id for v in engine.list_voices()}
    assert "af_heart:0.6+af_bella:0.4" in available_ids
    assert "bm_george:0.6+bm_fable:0.4" in available_ids
    assert "bf_emma:0.6+bf_isabella:0.4" not in available_ids

    # Unloaded component in a custom blend fails clearly
    with pytest.raises(InvalidVoiceError):
        engine.synthesize("Missing voice.", "af_heart:0.5+bf_emma:0.5", 1.0)

    # TTSService accepts both curated presets and arbitrary blends via VoiceValidatingEngine
    async def _run_service() -> None:
        service = TTSService(engine, cache_size=4)
        w1, s1 = await service.synthesize("Hello blend.", "af_heart:0.6+af_bella:0.4", 1.0)
        w2, s2 = await service.synthesize("Custom blend.", "af_heart:0.7+bm_fable:0.3", 1.0)
        assert s1 == 24_000 and len(w1) > 44
        assert s2 == 24_000 and len(w2) > 44
        with pytest.raises(InvalidVoiceError):
            await service.synthesize("Bad blend.", "af_heart:0.5", 1.0)

    asyncio.run(_run_service())


def test_curated_book_voices_catalog_and_three_component_blend(tmp_path: Path) -> None:
    book_categories = {"storytelling", "classic", "late_night", "documentary", "special"}

    # Base voices all carry "base" category and concise descriptions
    assert len(CURATED_BASE_ENGLISH_VOICES) == 28
    for base_voice in CURATED_BASE_ENGLISH_VOICES:
        assert base_voice.category == "base"
        assert base_voice.description and base_voice.description.strip()

    # Curated book blends have unique IDs/names, valid components, and full mood coverage
    blend_ids = [v.id for v in CURATED_BLEND_VOICES]
    blend_names = [v.name for v in CURATED_BLEND_VOICES]
    assert len(CURATED_BLEND_VOICES) == 23
    assert len(blend_ids) == len(set(blend_ids))
    assert len(blend_names) == len(set(blend_names))
    removed_names = {
        "Orbital AI",
        "Midnight Noir",
        "Uncanny Chronicle",
        "Glass Horizon",
        "Adventure & Wit",
        "Measured American Prose",
        "Velvet Baritone",
    }
    assert not removed_names.intersection(blend_names)
    assert {"2 AM Tube Radio", "Deep-Space Intercom"}.issubset(blend_names)

    seen_categories: set[str] = set()
    seen_accents: set[str] = set()
    seen_genders: set[str] = set()
    for blend in CURATED_BLEND_VOICES:
        components = validate_voice_spec(blend.id)
        assert len(components) >= 2
        assert blend.category in book_categories
        assert blend.description and blend.description.strip()
        expected_accent = "en-gb" if is_british_voice(blend.id) else "en-us"
        assert blend.accent == expected_accent
        seen_categories.add(blend.category)
        seen_accents.add(blend.accent)
        seen_genders.add(blend.gender)

    assert seen_categories == book_categories
    assert seen_accents == {"en-us", "en-gb"}
    assert seen_genders == {"female", "male"}

    # VoiceInfo.to_dict includes optional metadata only when present
    plain = VoiceInfo(id="af_heart:0.5+af_bella:0.5", name="Plain", accent="en-us", gender="female")
    assert plain.to_dict() == {
        "id": "af_heart:0.5+af_bella:0.5",
        "name": "Plain",
        "accent": "en-us",
        "gender": "female",
    }
    described = VoiceInfo(
        id="af_heart:0.6+af_bella:0.4",
        name="Warm US Narrator",
        accent="en-us",
        gender="female",
        category="storytelling",
        description="Warm fiction",
    )
    assert described.to_dict()["category"] == "storytelling"
    assert described.to_dict()["description"] == "Warm fiction"

    # Three-component book blend computes exact weighted embedding & dominant accent G2P
    models_dir = tmp_path / "models3"
    models_dir.mkdir()
    (models_dir / MODEL_FILENAME).write_bytes(b"fake-onnx")
    (models_dir / VOICES_FILENAME).write_bytes(b"fake-voices")

    styles = {
        "bm_george": np.full((1, 256), 2.0, dtype=np.float32),
        "bm_lewis": np.full((1, 256), 4.0, dtype=np.float32),
        "am_santa": np.full((1, 256), 10.0, dtype=np.float32),
    }
    captured: list[tuple[str, object]] = []

    class _FakeG2P:
        def __init__(self, british: bool) -> None:
            self.british = british

        def __call__(self, text: str) -> tuple[str, list[str]]:
            return (f"{'uk' if self.british else 'us'}:{text}", [])

    class _FakeKokoro:
        def get_voices(self) -> list[str]:
            return list(styles.keys())

        def get_voice_style(self, name: str) -> np.ndarray:
            return styles[name]

        def create(
            self,
            text: str,
            voice: object,
            speed: float = 1.0,
            is_phonemes: bool = False,
        ) -> tuple[np.ndarray, int]:
            captured.append((text, voice))
            return np.full(80, 0.1, dtype=np.float32), 24_000

    engine = KokoroEngine(
        models_dir=models_dir,
        kokoro_factory=lambda _m, _v: _FakeKokoro(),
        g2p_factory=lambda british: _FakeG2P(british),
    )
    wav, sr = engine.synthesize(
        "Long ago, in an old city.",
        "bm_george:0.55+bm_lewis:0.3+am_santa:0.15",
        1.0,
    )
    assert sr == 24_000
    assert _read_wav_info(wav)[3] == 80
    phonemes, voice_vec = captured[-1]
    assert phonemes.startswith("uk:")
    assert isinstance(voice_vec, np.ndarray)
    expected_val = 0.55 * 2.0 + 0.3 * 4.0 + 0.15 * 10.0  # 3.8
    assert np.allclose(voice_vec, np.full((1, 256), expected_val, dtype=np.float32))


def test_voice_sample_slug_lookup_and_atomic_generation(tmp_path: Path) -> None:
    # All 51 curated voices map to unique, filesystem-safe ASCII slugs
    slugs = [voice_sample_slug(v.id) for v in CURATED_ENGLISH_VOICES]
    assert len(slugs) == 51
    assert len(set(slugs)) == len(slugs)
    assert all(slug.isascii() and "/" not in slug and ":" not in slug for slug in slugs)
    assert voice_sample_slug("af_heart:0.6+af_bella:0.4") == "af_heart-0p6__af_bella-0p4"
    assert (
        voice_sample_slug("am_onyx:0.55+am_michael:0.45@en-gb")
        == "am_onyx-0p55__am_michael-0p45_at_en-gb"
    )
    assert (
        voice_sample_slug("bm_george:0.5+am_onyx:0.5@en-gb~tube_radio")
        == "bm_george-0p5__am_onyx-0p5_at_en-gb_fx_tube_radio"
    )
    assert (
        voice_sample_slug("af_nicole:0.72+af_heart:0.28|bm_fable:0.55+af_heart:0.45@en-us")
        == "af_nicole-0p72__af_heart-0p28_split_bm_fable-0p55__af_heart-0p45_at_en-us"
    )

    for blank in ("", "   ", "\t\n"):
        with pytest.raises(ValueError):
            voice_sample_slug(blank)

    # find_voice_sample_file prefers .mp3, falls back to .wav, ignores empty files
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    assert find_voice_sample_file(samples_dir, "af_heart") is None
    assert find_voice_sample_file(samples_dir, "   ") is None

    slug = voice_sample_slug("af_heart")
    wav_path = samples_dir / f"{slug}.wav"
    mp3_path = samples_dir / f"{slug}.mp3"

    wav_path.write_bytes(b"")
    assert find_voice_sample_file(samples_dir, "af_heart") is None

    wav_path.write_bytes(b"RIFFfakewav")
    assert find_voice_sample_file(samples_dir, "af_heart") == (wav_path, "audio/wav")

    mp3_path.write_bytes(b"")
    assert find_voice_sample_file(samples_dir, "af_heart") == (wav_path, "audio/wav")

    mp3_path.write_bytes(b"ID3fakemp3")
    assert find_voice_sample_file(samples_dir, "af_heart") == (mp3_path, "audio/mpeg")

    # generate_voice_samples writes atomically, skips existing unless force=True
    gen_dir = tmp_path / "generated"
    stub = _StubEngine()
    target_voices = list(CURATED_ENGLISH_VOICES[:2])

    progress_events: list[tuple[int, int, str, bool]] = []
    written = generate_voice_samples(
        gen_dir,
        engine=stub,
        voices=target_voices,
        fmt="wav",
        force=False,
        progress_callback=lambda idx, total, v, _p, skipped: progress_events.append(
            (idx, total, v.id, skipped)
        ),
    )
    assert len(written) == 2
    assert all(p.is_file() and p.suffix == ".wav" and p.stat().st_size > 44 for p in written)
    assert not list(gen_dir.glob("*.tmp"))
    assert stub.calls == [
        (VOICE_SAMPLE_TEXT, target_voices[0].id, VOICE_SAMPLE_SPEED),
        (VOICE_SAMPLE_TEXT, target_voices[1].id, VOICE_SAMPLE_SPEED),
    ]
    assert progress_events == [
        (1, 2, target_voices[0].id, False),
        (2, 2, target_voices[1].id, False),
    ]

    # Second run without force skips already generated files
    stub.calls.clear()
    progress_events.clear()
    generate_voice_samples(
        gen_dir,
        engine=stub,
        voices=target_voices,
        fmt="wav",
        force=False,
        progress_callback=lambda idx, total, v, _p, skipped: progress_events.append(
            (idx, total, v.id, skipped)
        ),
    )
    assert stub.calls == []
    assert progress_events == [
        (1, 2, target_voices[0].id, True),
        (2, 2, target_voices[1].id, True),
    ]

    # force=True re-synthesizes existing samples
    generate_voice_samples(
        gen_dir,
        engine=stub,
        voices=target_voices,
        fmt="wav",
        force=True,
    )
    assert len(stub.calls) == 2
    assert DEFAULT_SAMPLES_DIR.name == "samples"


def test_extended_voice_spec_parsing_validation_and_accent_override() -> None:
    assert len(KOKORO_EXTENDED_VOICE_IDS) == 26
    assert len(ALLOWED_KOKORO_COMPONENT_VOICES) == 54
    assert SUPPORTED_VOICE_EFFECTS == frozenset({"tube_radio", "scifi_intercom"})

    split_spec = parse_full_voice_spec(
        "af_nicole:0.72+af_heart:0.28|bm_fable:0.55+af_heart:0.45@en-us"
    )
    assert split_spec.accent_override == "en-us"
    assert split_spec.effect is None
    assert split_spec.prosody is not None
    assert split_spec.component_ids == ("af_nicole", "af_heart", "bm_fable")
    assert math.isclose(split_spec.timbre[0][1], 0.72)
    assert math.isclose(split_spec.prosody[0][1], 0.55)

    for valid_spec in (
        "bf_emma:0.55+ff_siwis:0.45@en-gb",
        "bm_lewis:0.5+hm_omega:0.3+zm_yunyang:0.2@en-gb",
        "af_bella:0.65+jf_gongitsune:0.35|jf_tebukuro:0.5+af_heart:0.5@en-us",
        "af_nicole:0.45+jm_kumo:0.35+af_sky:0.2@en-us",
        "bm_george:0.5+am_onyx:0.5@en-gb~tube_radio",
        "bf_lily:0.52+bm_daniel:0.48@en-gb~scifi_intercom",
    ):
        validate_voice_spec(valid_spec)

    fx_spec = parse_full_voice_spec("bm_george:0.5+am_onyx:0.5@en-gb~tube_radio")
    assert fx_spec.accent_override == "en-gb"
    assert fx_spec.effect == "tube_radio"

    assert is_british_voice("am_onyx:0.55+am_michael:0.45@en-gb") is True
    assert is_british_voice("bm_george:0.6+bm_fable:0.4@en-us") is False
    assert is_british_voice("am_fenrir:0.42+bm_fable:0.38+am_santa:0.2@en-gb") is True

    for bad_spec in (
        "af_heart|af_bella|bm_fable",
        "af_heart|",
        "|bm_fable",
        "af_heart@fr-fr",
        "af_heart@",
        "@en-gb",
        "af_heart@en-us@en-gb",
        "af_heart~reverb",
        "af_heart~",
        "~tube_radio",
        "af_heart~tube_radio~scifi_intercom",
        "af_heart~tube_radio@en-gb",
        "xx_unknown:0.5+af_heart:0.5@en-gb",
    ):
        with pytest.raises(InvalidVoiceError):
            validate_voice_spec(bad_spec)


def test_kokoro_engine_split_timbre_prosody_accent_override_and_fx(tmp_path: Path) -> None:
    models_dir = tmp_path / "models_split"
    models_dir.mkdir()
    (models_dir / MODEL_FILENAME).write_bytes(b"fake-onnx")
    (models_dir / VOICES_FILENAME).write_bytes(b"fake-voices")

    def _make_style(timbre_val: float, prosody_val: float) -> np.ndarray:
        vec = np.empty((1, 256), dtype=np.float32)
        vec[:, :128] = timbre_val
        vec[:, 128:] = prosody_val
        return vec

    styles = {
        "af_nicole": _make_style(1.0, 10.0),
        "af_heart": _make_style(3.0, 20.0),
        "bm_fable": _make_style(5.0, 40.0),
        "am_onyx": _make_style(7.0, 50.0),
        "am_michael": _make_style(9.0, 60.0),
        "bm_george": _make_style(11.0, 70.0),
        "bf_lily": _make_style(13.0, 80.0),
        "bm_daniel": _make_style(15.0, 90.0),
        "ff_siwis": _make_style(17.0, 100.0),
        "bf_emma": _make_style(19.0, 110.0),
    }
    create_calls: list[tuple[str, object, float]] = []

    class _FakeG2P:
        def __init__(self, british: bool) -> None:
            self.british = british

        def __call__(self, text: str) -> tuple[str, list[str]]:
            return (f"{'uk' if self.british else 'us'}:{text}", [])

    class _FakeKokoro:
        def get_voices(self) -> list[str]:
            return list(styles.keys())

        def get_voice_style(self, name: str) -> np.ndarray:
            return styles[name]

        def create(
            self,
            text: str,
            voice: object,
            speed: float = 1.0,
            is_phonemes: bool = False,
        ) -> tuple[np.ndarray, int]:
            create_calls.append((text, voice, speed))
            t = np.arange(2400, dtype=np.float32) / 24_000.0
            pcm = (0.12 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            return pcm, 24_000

    engine = KokoroEngine(
        models_dir=models_dir,
        kokoro_factory=lambda _m, _v: _FakeKokoro(),
        g2p_factory=lambda british: _FakeG2P(british),
    )

    # Split timbre|prosody + @en-gb accent override
    wav_split, sr_split = engine.synthesize(
        "At midnight the empire was quiet.",
        "af_nicole:0.5+af_heart:0.5|bm_fable:0.5+af_heart:0.5@en-gb",
        1.0,
    )
    assert sr_split == 24_000
    assert _read_wav_info(wav_split)[3] == 2400
    ph_split, vec_split, _ = create_calls[-1]
    assert ph_split.startswith("uk:")
    assert isinstance(vec_split, np.ndarray)
    assert vec_split.shape == (1, 256)
    assert np.allclose(vec_split[:, :128], 2.0)  # 0.5*1 + 0.5*3
    assert np.allclose(vec_split[:, 128:], 30.0)  # 0.5*40 + 0.5*20

    # @en-gb forces UK G2P even when both components are US voices
    engine.synthesize("Mid-Atlantic test.", "am_onyx:0.55+am_michael:0.45@en-gb", 1.0)
    assert create_calls[-1][0].startswith("uk:")

    # In-memory FX transform PCM without changing length
    wav_dry, _ = engine.synthesize("Broadcast dry.", "bm_george:0.5+am_onyx:0.5@en-gb", 1.0)
    wav_tube, _ = engine.synthesize(
        "Broadcast tube.",
        "bm_george:0.5+am_onyx:0.5@en-gb~tube_radio",
        1.0,
    )
    wav_comm, _ = engine.synthesize(
        "Starship comm.",
        "bf_lily:0.52+bm_daniel:0.48@en-gb~scifi_intercom",
        1.0,
    )
    assert _read_wav_info(wav_tube)[3] == _read_wav_info(wav_dry)[3] == 2400
    assert _read_wav_info(wav_comm)[3] == 2400
    assert wav_tube != wav_dry
    assert wav_comm != wav_dry

    # list_voices keeps presets whose extended components are loaded and drops unloaded ones
    available_ids = {v.id for v in engine.list_voices()}
    assert "bf_emma:0.55+ff_siwis:0.45@en-gb" in available_ids
    assert "bm_lewis:0.5+hm_omega:0.3+zm_yunyang:0.2@en-gb" not in available_ids


def test_voice_effects_processing_edge_cases() -> None:
    sr = 24_000
    t = np.arange(4800, dtype=np.float32) / float(sr)
    signal = (
        0.12 * np.sin(2.0 * np.pi * 440.0 * t) + 0.05 * np.sin(2.0 * np.pi * 1200.0 * t)
    ).astype(np.float32)

    for fx in ("tube_radio", "scifi_intercom"):
        processed = apply_voice_effect(signal, sr, fx)
        assert processed.shape == signal.shape
        assert processed.dtype == np.float32
        assert np.all(np.isfinite(processed))
        assert float(np.max(np.abs(processed))) <= 0.905
        assert float(np.sqrt(np.mean(processed * processed))) > 0.03

        short = np.linspace(-0.2, 0.2, num=16, dtype=np.float32)
        short_out = apply_voice_effect(short, sr, fx)
        assert short_out.shape == short.shape
        assert np.all(np.isfinite(short_out))

        silent = np.zeros(480, dtype=np.float32)
        silent_out = apply_voice_effect(silent, sr, fx)
        assert np.array_equal(silent_out, silent)

    with pytest.raises(InvalidVoiceError):
        apply_voice_effect(signal, sr, "reverb")
