"""FastAPI integration tests using FakeTTSEngine and temporary SQLite/EPUB storage."""

from __future__ import annotations

import io
import json
import os
import threading
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from ebooklib import epub
from fastapi import Request
from fastapi.testclient import TestClient

from midnight_radio.chunker import MISAKI_ENGLISH_PHONEME_SYMBOLS, LexiconLookup
from midnight_radio.config import AppConfig
from midnight_radio.main import create_app
from midnight_radio.tts import (
    CURATED_BLEND_VOICES,
    CURATED_ENGLISH_VOICES,
    MODEL_FILENAME,
    VOICES_FILENAME,
    InvalidVoiceError,
    KokoroEngine,
    ModelNotReadyError,
    ModelStatus,
    VoiceInfo,
    pcm_to_wav_bytes,
)


def _build_sample_epub_bytes(*, title: str = "Midnight API Book") -> bytes:
    book = epub.EpubBook()
    book.set_identifier(f"id-{title}")
    book.set_title(title)
    book.set_language("en")
    book.add_author("Test Author")

    ch0 = epub.EpubHtml(title="One", file_name="ch0.xhtml", lang="en")
    ch0.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body>"
        "<h1>Chapter One</h1>"
        "<p>First short sentence. Second sentence is longer for runtime chunking tests. "
        "Third sentence completes the opening paragraph.</p>"
        "<p>* * *</p>"
        "<p>After the visual divider comes the closing line.</p>"
        "</body></html>"
    )
    ch1 = epub.EpubHtml(title="Two", file_name="ch1.xhtml", lang="en")
    ch1.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body><h1>Chapter Two</h1><p>Second chapter text.</p></body>"
        "</html>"
    )
    book.add_item(ch0)
    book.add_item(ch1)
    book.toc = (
        epub.Link("ch0.xhtml", "Chapter One", "c0"),
        epub.Link("ch1.xhtml", "Chapter Two", "c1"),
    )
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", ch0, ch1]

    buf = io.BytesIO()
    epub.write_epub(buf, book, options={"raise_exceptions": True})
    return buf.getvalue()


class FakeTTSEngine:
    """Fast in-memory TTSEngine with optional missing-model lifecycle for API tests."""

    def __init__(self, *, ready: bool = True) -> None:
        self.ready = ready
        self.calls: list[tuple[str, str, float]] = []
        self.download_calls = 0
        self.download_gate = threading.Event()
        self.download_started = threading.Event()
        if ready:
            self.download_gate.set()

    def model_status(self) -> ModelStatus:
        return "ready" if self.ready else "missing_model"

    def download_models(self, *, force: bool = False) -> tuple[str, str]:
        self.download_calls += 1
        self.download_started.set()
        self.download_gate.wait(timeout=5.0)
        self.ready = True
        return ("fake.onnx", "fake.bin")

    def list_voices(self) -> list[VoiceInfo]:
        return list(CURATED_ENGLISH_VOICES[:4])

    def synthesize(self, text: str, voice: str, speed: float) -> tuple[bytes, int]:
        if not self.ready:
            raise ModelNotReadyError("Model weights are not downloaded")
        if voice not in {v.id for v in self.list_voices()}:
            raise InvalidVoiceError(f"Unknown voice {voice!r}")
        self.calls.append((text, voice, speed))
        pcm = np.linspace(-0.25, 0.25, num=240, dtype=np.float32)
        return pcm_to_wav_bytes(pcm, 24_000), 24_000


def _make_test_app(
    tmp_path: Path,
    *,
    ready: bool = True,
    static_dir: Path | None = None,
    lexicon_lookup_factory: Callable[[bool], LexiconLookup] | None = None,
    folder_opener: Callable[[Path], None] | None = None,
) -> tuple[TestClient, FakeTTSEngine, AppConfig]:
    cfg = AppConfig(data_dir=tmp_path / "data", config_dir=tmp_path / "config")
    engine = FakeTTSEngine(ready=ready)
    resolved_static = static_dir or (tmp_path / "empty_web")
    app = create_app(
        cfg,
        engine=engine,
        lexicon_lookup_factory=lexicon_lookup_factory,
        folder_opener=folder_opener,
        static_dir=resolved_static,
    )
    return TestClient(app), engine, cfg


def test_root_placeholder_and_static_mount(tmp_path: Path) -> None:
    client, _engine, _cfg = _make_test_app(tmp_path)
    with client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers["content-type"]
        assert "Midnight Radio" in root_resp.text

        missing_static = client.get("/static/missing.js")
        assert missing_static.status_code == 404

    # Custom static_dir with index.html and static asset is served directly
    web_dir = tmp_path / "web"
    web_dir.mkdir()
    (web_dir / "index.html").write_text("<html><body>Custom Index</body></html>", encoding="utf-8")
    (web_dir / "app.css").write_text("body { color: #eee; }", encoding="utf-8")

    custom_client, _e2, _c2 = _make_test_app(tmp_path / "c2", static_dir=web_dir)
    with custom_client:
        idx_resp = custom_client.get("/")
        assert idx_resp.status_code == 200
        assert "Custom Index" in idx_resp.text

        css_resp = custom_client.get("/static/app.css")
        assert css_resp.status_code == 200
        assert "color: #eee" in css_resp.text


def test_default_web_ui_assets_served(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data", config_dir=tmp_path / "config")
    app = create_app(cfg, engine=FakeTTSEngine(ready=True))
    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers["content-type"]
        assert "/static/styles.css" in root_resp.text
        assert "/static/js/app.js" in root_resp.text
        for element_id in (
            'id="tools-menu-btn"',
            'id="tools-menu"',
            'id="font-size-dec-btn"',
            'id="font-size-reset-btn"',
            'id="font-size-inc-btn"',
            'id="download-prompt-btn"',
            'id="import-pronunciations-btn"',
            'id="open-config-btn"',
            'aria-pressed="false"',
        ):
            assert element_id in root_resp.text

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers["content-type"]
        assert css_resp.text.strip()

        for module_name in ("api.js", "player.js", "reader.js", "app.js"):
            js_resp = client.get(f"/static/js/{module_name}")
            assert js_resp.status_code == 200
            assert "javascript" in js_resp.headers["content-type"]
            assert js_resp.text.strip()


def test_health_voices_and_model_download_lifecycle(tmp_path: Path) -> None:
    client, engine, _cfg = _make_test_app(tmp_path, ready=False)
    with client:
        # Voices remain available even when model weights are missing
        voices_resp = client.get("/api/voices")
        assert voices_resp.status_code == 200
        voices = voices_resp.json()
        assert len(voices) == 4
        assert voices[0]["id"] == "af_heart"

        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "missing_model", "error": None}

        # Trigger background download while gate keeps it in loading state
        dl_resp = client.post("/api/models/download")
        assert dl_resp.status_code == 202
        assert dl_resp.json()["status"] == "loading"
        assert dl_resp.json()["started"] is True

        # Second download call joins without starting a duplicate download
        dl_join = client.post("/api/models/download")
        assert dl_join.status_code == 202
        assert dl_join.json()["status"] == "loading"
        assert dl_join.json()["started"] is False

        assert engine.download_started.wait(timeout=2.0)
        engine.download_gate.set()

        # Poll briefly until background task finishes
        for _ in range(50):
            if client.get("/api/health").json()["status"] == "ready":
                break
        assert client.get("/api/health").json() == {"status": "ready", "error": None}
        assert engine.download_calls == 1

        already_ready = client.post("/api/models/download")
        assert already_ready.status_code == 200
        assert already_ready.json() == {"status": "ready", "started": False, "error": None}


def test_books_crud_chunking_progress_and_delete(tmp_path: Path) -> None:
    client, _engine, cfg = _make_test_app(tmp_path)
    epub_bytes = _build_sample_epub_bytes()

    with client:
        assert client.get("/api/books").json() == []

        # Reject invalid uploads cleanly without leaving temp files
        bad_ext = client.post(
            "/api/books",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_ext.status_code == 400

        empty_upload = client.post(
            "/api/books",
            files={"file": ("empty.epub", b"", "application/epub+zip")},
        )
        assert empty_upload.status_code == 400

        corrupt_upload = client.post(
            "/api/books",
            files={"file": ("corrupt.epub", b"not-a-zip", "application/epub+zip")},
        )
        assert corrupt_upload.status_code == 400
        assert list(cfg.books_dir.glob("*")) == []

        # Create new book -> 201 Created
        created = client.post(
            "/api/books",
            files={"file": ("sample.epub", epub_bytes, "application/epub+zip")},
        )
        assert created.status_code == 201
        created_body = created.json()
        assert created_body["already_exists"] is False
        book = created_body["book"]
        book_id = book["id"]
        assert book["title"] == "Midnight API Book"
        assert book["chapter_count"] == 2
        assert (cfg.books_dir / f"{book_id}.epub").is_file()

        # Re-upload identical EPUB -> idempotent 200 OK with no extra files
        dup = client.post(
            "/api/books",
            files={"file": ("duplicate.epub", epub_bytes, "application/epub+zip")},
        )
        assert dup.status_code == 200
        assert dup.json()["already_exists"] is True
        assert dup.json()["book"]["id"] == book_id
        assert len(list(cfg.books_dir.glob("*.epub"))) == 1

        # Book detail & TOC
        detail = client.get(f"/api/books/{book_id}")
        assert detail.status_code == 200
        detail_json = detail.json()
        assert detail_json["book"]["id"] == book_id
        assert len(detail_json["chapters"]) == 2
        assert detail_json["reading_state"] is None
        assert detail_json["chunker_config"] == {"target_chars": 350, "max_chars": 450}
        assert client.get("/api/books/missing-id").status_code == 404

        # Dynamic chapter chunking with default & runtime overrides
        default_chunks = client.get(f"/api/books/{book_id}/chapters/0").json()
        small_chunks = client.get(
            f"/api/books/{book_id}/chapters/0",
            params={"target_chars": 40, "max_chars": 60},
        ).json()
        assert len(small_chunks) > len(default_chunks)
        assert any(chunk["playable"] is False for chunk in default_chunks)
        assert all("tts_text" not in chunk for chunk in default_chunks)

        bad_cfg = client.get(
            f"/api/books/{book_id}/chapters/0",
            params={"target_chars": 300, "max_chars": 100},
        )
        assert bad_cfg.status_code == 400
        assert client.get(f"/api/books/{book_id}/chapters/99").status_code == 404

        # Progress persistence & validation
        progress_resp = client.put(
            f"/api/books/{book_id}/progress",
            json={
                "chapter_index": 1,
                "paragraph_index": 0,
                "char_offset": 4,
                "voice": "af_alloy",
                "speed": 1.25,
            },
        )
        assert progress_resp.status_code == 200
        assert progress_resp.json()["chapter_index"] == 1
        assert progress_resp.json()["voice"] == "af_alloy"

        listed = client.get("/api/books").json()
        assert len(listed) == 1
        assert listed[0]["reading_state"]["char_offset"] == 4

        assert (
            client.put(
                f"/api/books/{book_id}/progress",
                json={
                    "chapter_index": 5,
                    "paragraph_index": 0,
                    "char_offset": 0,
                    "voice": "af_heart",
                    "speed": 1.0,
                },
            ).status_code
            == 400
        )
        assert (
            client.put(
                "/api/books/missing-id/progress",
                json={
                    "chapter_index": 0,
                    "paragraph_index": 0,
                    "char_offset": 0,
                    "voice": "af_heart",
                    "speed": 1.0,
                },
            ).status_code
            == 404
        )
        assert (
            client.put(
                f"/api/books/{book_id}/progress",
                json={
                    "chapter_index": 0,
                    "paragraph_index": 0,
                    "char_offset": 0,
                    "voice": "   ",
                    "speed": 1.0,
                },
            ).status_code
            == 422
        )

        # Delete book cascades and unlinks stored EPUB
        del_resp = client.delete(f"/api/books/{book_id}")
        assert del_resp.status_code == 204
        assert not (cfg.books_dir / f"{book_id}.epub").exists()
        assert client.get(f"/api/books/{book_id}").status_code == 404
        assert client.delete(f"/api/books/{book_id}").status_code == 404


def test_audio_endpoint_caching_validation_disconnect_and_zero_disk_wavs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, engine, _cfg = _make_test_app(tmp_path, ready=True)
    epub_bytes = _build_sample_epub_bytes()

    with client:
        book_id = client.post(
            "/api/books",
            files={"file": ("sample.epub", epub_bytes, "application/epub+zip")},
        ).json()["book"]["id"]

        chunks = client.get(f"/api/books/{book_id}/chapters/0").json()
        playable_seq = next(c["seq"] for c in chunks if c["playable"])
        divider_seq = next(c["seq"] for c in chunks if not c["playable"])

        # Playable chunk returns WAV in memory with Cache-Control: no-store
        audio_resp = client.get(
            f"/api/books/{book_id}/chapters/0/chunks/{playable_seq}/audio",
            params={"voice": "af_heart", "speed": 1.15},
        )
        assert audio_resp.status_code == 200
        assert audio_resp.headers["content-type"].startswith("audio/wav")
        assert audio_resp.headers["cache-control"] == "no-store"
        assert audio_resp.headers["x-sample-rate"] == "24000"
        with wave.open(io.BytesIO(audio_resp.content), "rb") as wav_file:
            assert wav_file.getframerate() == 24_000
            assert wav_file.getnframes() == 240
        assert len(engine.calls) == 1

        # Second identical request hits LRU cache without invoking engine again
        cached_resp = client.get(
            f"/api/books/{book_id}/chapters/0/chunks/{playable_seq}/audio",
            params={"voice": "af_heart", "speed": 1.15},
        )
        assert cached_resp.status_code == 200
        assert cached_resp.content == audio_resp.content
        assert len(engine.calls) == 1

        # Non-playable divider chunk returns 400 and never hits TTS engine
        divider_resp = client.get(
            f"/api/books/{book_id}/chapters/0/chunks/{divider_seq}/audio"
        )
        assert divider_resp.status_code == 400
        assert len(engine.calls) == 1

        # Bad parameters and missing targets
        assert (
            client.get(
                f"/api/books/{book_id}/chapters/0/chunks/{playable_seq}/audio",
                params={"speed": 3.0},
            ).status_code
            == 400
        )
        assert (
            client.get(
                f"/api/books/{book_id}/chapters/0/chunks/{playable_seq}/audio",
                params={"voice": "zz_missing"},
            ).status_code
            == 400
        )
        assert (
            client.get(
                f"/api/books/{book_id}/chapters/0/chunks/999/audio"
            ).status_code
            == 404
        )
        assert (
            client.get(
                "/api/books/missing/chapters/0/chunks/0/audio"
            ).status_code
            == 404
        )

        # Disconnect guard: uncached chunk aborts with 499 without hitting engine
        async def _always_disconnected(self: Request) -> bool:
            return True

        with monkeypatch.context() as mp:
            mp.setattr(Request, "is_disconnected", _always_disconnected)
            disc_resp = client.get(
                f"/api/books/{book_id}/chapters/1/chunks/0/audio",
                params={"voice": "af_heart", "speed": 1.0},
            )
            assert disc_resp.status_code == 499
            assert len(engine.calls) == 1

    # Missing model returns 503 without auto-downloading
    missing_client, missing_engine, _mcfg = _make_test_app(tmp_path / "m2", ready=False)
    with missing_client:
        b2 = missing_client.post(
            "/api/books",
            files={"file": ("sample.epub", epub_bytes, "application/epub+zip")},
        ).json()["book"]["id"]
        not_ready = missing_client.get(f"/api/books/{b2}/chapters/0/chunks/0/audio")
        assert not_ready.status_code == 503
        assert missing_engine.download_calls == 0

    # Zero audio files written anywhere on disk
    assert list(tmp_path.rglob("*.wav")) == []


def test_live_pronunciation_overrides_bust_cache_and_preserve_display_text(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data", config_dir=tmp_path / "config")
    engine = FakeTTSEngine(ready=True)
    app = create_app(cfg, engine=engine, static_dir=tmp_path / "empty_web")

    book = epub.EpubBook()
    book.set_identifier("id-pron-api")
    book.set_title("Pronunciation Test")
    book.set_language("en")
    ch0 = epub.EpubHtml(title="One", file_name="ch0.xhtml", lang="en")
    ch0.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body><p>Fyodor visited Mitya in Moscow.</p></body>"
        "</html>"
    )
    book.add_item(ch0)
    book.add_item(epub.EpubNcx())
    book.spine = [ch0]
    buf = io.BytesIO()
    epub.write_epub(buf, book, options={"raise_exceptions": True})

    with TestClient(app) as client:
        book_id = client.post(
            "/api/books",
            files={"file": ("pron.epub", buf.getvalue(), "application/epub+zip")},
        ).json()["book"]["id"]

        # Without overrides: display_text untouched, engine receives original tts_text
        chunks_before = client.get(f"/api/books/{book_id}/chapters/0").json()
        assert chunks_before[0]["display_text"] == "Fyodor visited Mitya in Moscow."

        resp1 = client.get(f"/api/books/{book_id}/chapters/0/chunks/0/audio")
        assert resp1.status_code == 200
        assert engine.calls[-1][0] == "Fyodor visited Mitya in Moscow."

        # Add global.json -> immediately takes effect without restarting app
        cfg.pronunciations_dir.mkdir(parents=True, exist_ok=True)
        (cfg.pronunciations_dir / "global.json").write_text(
            json.dumps({"Fyodor": "Fyoh-dor", "Mitya": "Meet-ya"}),
            encoding="utf-8",
        )
        resp2 = client.get(f"/api/books/{book_id}/chapters/0/chunks/0/audio")
        assert resp2.status_code == 200
        assert engine.calls[-1][0] == "Fyoh-dor visited Meet-ya in Moscow."

        # Add book-specific override -> overrides global + supports Misaki inline syntax
        book_json = cfg.pronunciations_dir / f"{book_id}.json"
        book_json.write_text(
            json.dumps({"Fyodor": "[Fyodor](/fjˈoʊdɔɹ/)"}),
            encoding="utf-8",
        )
        resp3 = client.get(f"/api/books/{book_id}/chapters/0/chunks/0/audio")
        assert resp3.status_code == 200
        assert engine.calls[-1][0] == "[Fyodor](/fjˈoʊdɔɹ/) visited Meet-ya in Moscow."

        # Edit book JSON again -> busts LRU cache immediately
        st = book_json.stat()
        book_json.write_text(
            json.dumps({"Fyodor": "Fyo-dor", "Mitya": "Mee-tyah"}),
            encoding="utf-8",
        )
        os.utime(book_json, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        resp4 = client.get(f"/api/books/{book_id}/chapters/0/chunks/0/audio")
        assert resp4.status_code == 200
        assert engine.calls[-1][0] == "Fyo-dor visited Mee-tyah in Moscow."

        # Reader display_text stays untouched throughout
        chunks_after = client.get(f"/api/books/{book_id}/chapters/0").json()
        assert chunks_after[0]["display_text"] == "Fyodor visited Mitya in Moscow."

    assert list(tmp_path.rglob("*.wav")) == []


def test_api_voices_presets_and_blended_audio_synthesis(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data", config_dir=tmp_path / "config")
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    (cfg.models_dir / MODEL_FILENAME).write_bytes(b"fake-onnx")
    (cfg.models_dir / VOICES_FILENAME).write_bytes(b"fake-voices")

    create_calls: list[tuple[str, object, float]] = []

    class _FakeG2P:
        def __init__(self, british: bool) -> None:
            self.british = british

        def __call__(self, text: str) -> tuple[str, list[str]]:
            return (f"{'uk' if self.british else 'us'}:{text}", [])

    class _FakeKokoro:
        def get_voices(self) -> list[str]:
            return ["af_heart", "af_bella", "bm_george", "bm_fable", "bf_emma", "bf_isabella"]

        def get_voice_style(self, name: str) -> np.ndarray:
            val = 1.0 if name == "af_heart" else 3.0
            return np.full((1, 256), val, dtype=np.float32)

        def create(
            self,
            text: str,
            voice: object,
            speed: float = 1.0,
            is_phonemes: bool = False,
        ) -> tuple[np.ndarray, int]:
            create_calls.append((text, voice, speed))
            return np.full(120, 0.15, dtype=np.float32), 24_000

    kokoro_engine = KokoroEngine(
        models_dir=cfg.models_dir,
        kokoro_factory=lambda _m, _v: _FakeKokoro(),
        g2p_factory=lambda british: _FakeG2P(british),
    )
    app = create_app(cfg, engine=kokoro_engine, static_dir=tmp_path / "empty_web")
    epub_bytes = _build_sample_epub_bytes(title="Voice Blend Book")

    with TestClient(app) as client:
        voices_resp = client.get("/api/voices")
        assert voices_resp.status_code == 200
        voice_ids = {item["id"] for item in voices_resp.json()}
        for preset in CURATED_BLEND_VOICES:
            assert preset.id in voice_ids

        book_id = client.post(
            "/api/books",
            files={"file": ("blend.epub", epub_bytes, "application/epub+zip")},
        ).json()["book"]["id"]

        blend_resp = client.get(
            f"/api/books/{book_id}/chapters/0/chunks/0/audio",
            params={"voice": "af_heart:0.6+af_bella:0.4", "speed": 1.0},
        )
        assert blend_resp.status_code == 200
        assert blend_resp.headers["content-type"].startswith("audio/wav")
        assert len(create_calls) == 1
        blended_vec = create_calls[0][1]
        assert isinstance(blended_vec, np.ndarray)
        assert np.allclose(blended_vec, np.full((1, 256), 1.8, dtype=np.float32))

        bad_blend = client.get(
            f"/api/books/{book_id}/chapters/0/chunks/0/audio",
            params={"voice": "af_heart:0.5", "speed": 1.0},
        )
        assert bad_blend.status_code == 400

        unknown_blend = client.get(
            f"/api/books/{book_id}/chapters/0/chunks/0/audio",
            params={"voice": "xx_missing:0.5+af_heart:0.5", "speed": 1.0},
        )
        assert unknown_blend.status_code == 400

    assert list(tmp_path.rglob("*.wav")) == []


def test_pronunciation_prompt_download_and_override_upload(tmp_path: Path) -> None:
    factory_calls: list[bool] = []
    us_lex = {
        "crime": "kɹˈIm",
        "punishment": "pˈʌnɪʃmənt",
        "one": "wˈʌn",
        "in": "ɪn",
        "met": "mˈɛt",
        "ivan": "ˈIvən",
        "moscow": "mˈɑskˌW",
        "never": "nˈɛvəɹ",
        "trust": "tɹˈʌst",
        "mr": "mˈɪstəɹ",
        "monday": "mˈʌndˌA",
        "on": "ˈɑn",
        "spoke": "spˈOk",
    }
    uk_lex = {**us_lex, "ivan": "ˈIvən-uk", "moscow": "mˈɒskəʊ"}

    def _fake_factory(british: bool) -> LexiconLookup:
        factory_calls.append(british)
        table = uk_lex if british else us_lex
        return lambda word: table.get(word.lower())

    client, engine, cfg = _make_test_app(
        tmp_path,
        ready=True,
        lexicon_lookup_factory=_fake_factory,
    )
    # Lexicon factory stays lazy until a prompt scan endpoint is requested
    assert factory_calls == []

    book = epub.EpubBook()
    book.set_identifier("id-prompt-api")
    book.set_title("Crime & Punishment: Vol. 1")
    book.set_language("en")
    book.add_author("Fyodor Dostoevsky")
    ch0 = epub.EpubHtml(title="One", file_name="ch0.xhtml", lang="en")
    ch0.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body>"
        "<h1>One</h1>"
        "<p>In Moscow, Ivan met Raskolnikov and Raskolnikov spoke. "
        'Ivan laughed on Monday with Mr. Ivan. "Never trust Kopeck\'s cousin."</p>'
        "</body>"
        "</html>"
    )
    book.add_item(ch0)
    book.add_item(epub.EpubNcx())
    book.spine = [ch0]
    buf = io.BytesIO()
    epub.write_epub(buf, book, options={"raise_exceptions": True})

    with client:
        assert client.get("/api/books/missing-id/pronunciation-prompt").status_code == 404

        book_id = client.post(
            "/api/books",
            files={"file": ("crime.epub", buf.getvalue(), "application/epub+zip")},
        ).json()["book"]["id"]

        prompt_resp = client.get(f"/api/books/{book_id}/pronunciation-prompt")
        assert prompt_resp.status_code == 200
        assert prompt_resp.headers["content-type"].startswith("text/plain; charset=utf-8")
        assert prompt_resp.headers["cache-control"] == "no-store"
        assert (
            prompt_resp.headers["content-disposition"]
            == 'attachment; filename="Crime_Punishment_Vol._1_pronunciation_prompt.txt"'
        )
        assert factory_calls == [False]

        body = prompt_resp.text
        assert "Book: Crime & Punishment: Vol. 1" in body
        assert "Author: Fyodor Dostoevsky" in body
        assert f"Target override file: config/pronunciations/{book_id}.json" in body
        assert MISAKI_ENGLISH_PHONEME_SYMBOLS in body
        assert "Raskolnikov" in body
        assert "Kopeck" in body
        assert "Ivan" in body
        assert "ˈIvən" in body
        assert "Moscow" in body
        assert "Monday" not in body
        assert "Never" not in body

        # Query overrides (oov_limit, cap_limit, British voice) and validation
        uk_resp = client.get(
            f"/api/books/{book_id}/pronunciation-prompt",
            params={"oov_limit": 1, "cap_limit": 1, "voice": "bf_emma"},
        )
        assert uk_resp.status_code == 200
        assert "Accent: en-gb" in uk_resp.text
        assert "ˈIvən-uk" in uk_resp.text
        assert "Kopeck" not in uk_resp.text
        assert "Moscow" not in uk_resp.text
        assert factory_calls == [False, True]

        assert (
            client.get(
                f"/api/books/{book_id}/pronunciation-prompt",
                params={"oov_limit": 0},
            ).status_code
            == 422
        )
        assert (
            client.get(
                f"/api/books/{book_id}/pronunciation-prompt",
                params={"cap_limit": -1},
            ).status_code
            == 422
        )
        assert (
            client.get(
                f"/api/books/{book_id}/pronunciation-prompt",
                params={"voice": "zz_unknown"},
            ).status_code
            == 400
        )

        # Upload pronunciation overrides JSON and confirm audio immediately uses them
        assert (
            client.put(
                "/api/books/missing-id/pronunciations",
                json={"Raskolnikov": "[Raskolnikov](/ɹʌskˈɔlnɪkɔf/)"},
            ).status_code
            == 404
        )
        assert (
            client.put(
                f"/api/books/{book_id}/pronunciations",
                content=b"{bad json",
                headers={"content-type": "application/json"},
            ).status_code
            == 400
        )
        assert (
            client.put(
                f"/api/books/{book_id}/pronunciations",
                json=["not", "an", "object"],
            ).status_code
            == 400
        )
        assert (
            client.put(
                f"/api/books/{book_id}/pronunciations",
                json={"Raskolnikov": 42},
            ).status_code
            == 400
        )

        put_resp = client.put(
            f"/api/books/{book_id}/pronunciations",
            json={
                "_note": "custom note ignored",
                "Raskolnikov": "[Raskolnikov](/ɹʌskˈɔlnɪkɔf/)",
                "Ivan": "[Ivan](/ɪvˈɑn/)",
            },
        )
        assert put_resp.status_code == 200
        assert put_resp.json()["count"] == 2
        assert "_note" not in put_resp.json()["overrides"]
        saved_file = cfg.pronunciations_dir / f"{book_id}.json"
        assert saved_file.is_file()
        disk_payload = json.loads(saved_file.read_text(encoding="utf-8"))
        assert list(disk_payload.keys())[0] == "_book"
        assert disk_payload["_book"] == "Crime & Punishment: Vol. 1"

        audio_resp = client.get(f"/api/books/{book_id}/chapters/0/chunks/1/audio")
        assert audio_resp.status_code == 200
        sent_text = engine.calls[-1][0]
        assert "[Raskolnikov](/ɹʌskˈɔlnɪkɔf/)" in sent_text
        assert "[Ivan](/ɪvˈɑn/)" in sent_text

    assert list(tmp_path.rglob("*.wav")) == []


def test_user_settings_chunking_precedence_and_custom_voices_api(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data", config_dir=tmp_path / "config")
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    (cfg.models_dir / MODEL_FILENAME).write_bytes(b"fake-onnx")
    (cfg.models_dir / VOICES_FILENAME).write_bytes(b"fake-voices")

    class _FakeG2P:
        def __init__(self, british: bool) -> None:
            self.british = british

        def __call__(self, text: str) -> tuple[str, list[str]]:
            return (f"{'uk' if self.british else 'us'}:{text}", [])

    class _FakeKokoro:
        def get_voices(self) -> list[str]:
            return ["af_heart", "af_bella", "bm_george"]

        def get_voice_style(self, name: str) -> np.ndarray:
            val = 1.0 if name == "af_heart" else 3.0
            return np.full((1, 256), val, dtype=np.float32)

        def create(
            self,
            text: str,
            voice: object,
            speed: float = 1.0,
            is_phonemes: bool = False,
        ) -> tuple[np.ndarray, int]:
            return np.full(120, 0.1, dtype=np.float32), 24_000

    kokoro_engine = KokoroEngine(
        models_dir=cfg.models_dir,
        kokoro_factory=lambda _m, _v: _FakeKokoro(),
        g2p_factory=lambda british: _FakeG2P(british),
    )
    app = create_app(cfg, engine=kokoro_engine, static_dir=tmp_path / "empty_web")
    epub_bytes = _build_sample_epub_bytes(title="Settings Precedence Book")

    with TestClient(app) as client:
        book_id = client.post(
            "/api/books",
            files={"file": ("settings.epub", epub_bytes, "application/epub+zip")},
        ).json()["book"]["id"]

        # Without settings.json -> AppConfig defaults
        detail_default = client.get(f"/api/books/{book_id}").json()
        assert detail_default["chunker_config"] == {"target_chars": 350, "max_chars": 450}
        default_chunks = client.get(f"/api/books/{book_id}/chapters/0").json()

        # Write settings.json -> live reload updates chunking defaults and custom voices
        cfg.settings_path.parent.mkdir(parents=True, exist_ok=True)
        cfg.settings_path.write_text(
            json.dumps(
                {
                    "target_chars": 40,
                    "max_chars": 60,
                    "custom_voices": {
                        "Late Night": "bm_george:0.5+af_heart:0.5",
                        "Broken Blend": "xx_missing:0.5+af_heart:0.5",
                    },
                }
            ),
            encoding="utf-8",
        )

        detail_custom = client.get(f"/api/books/{book_id}").json()
        assert detail_custom["chunker_config"] == {"target_chars": 40, "max_chars": 60}

        settings_chunks = client.get(f"/api/books/{book_id}/chapters/0").json()
        assert len(settings_chunks) > len(default_chunks)

        # Explicit query parameters override settings.json
        override_chunks = client.get(
            f"/api/books/{book_id}/chapters/0",
            params={"target_chars": 350, "max_chars": 450},
        ).json()
        assert len(override_chunks) == len(default_chunks)

        # Audio endpoint honors settings.json when query bounds omitted and query bounds when set
        audio_from_settings = client.get(
            f"/api/books/{book_id}/chapters/0/chunks/{len(settings_chunks) - 1}/audio",
            params={"voice": "bm_george:0.5+af_heart:0.5"},
        )
        assert audio_from_settings.status_code == 200
        assert audio_from_settings.headers["content-type"].startswith("audio/wav")

        audio_out_of_range_override = client.get(
            f"/api/books/{book_id}/chapters/0/chunks/{len(settings_chunks) - 1}/audio",
            params={"target_chars": 350, "max_chars": 450},
        )
        assert audio_out_of_range_override.status_code == 404

        voices_payload = client.get("/api/voices").json()
        custom_matches = [
            v for v in voices_payload if v["id"] == "bm_george:0.5+af_heart:0.5"
        ]
        assert custom_matches == [
            {
                "id": "bm_george:0.5+af_heart:0.5",
                "name": "Late Night",
                "accent": "en-gb",
                "gender": "male",
            }
        ]
        assert all(v["name"] != "Broken Blend" for v in voices_payload)

        # Malformed settings.json falls back cleanly to AppConfig defaults
        st = cfg.settings_path.stat()
        cfg.settings_path.write_text("{malformed json", encoding="utf-8")
        os.utime(cfg.settings_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        detail_fallback = client.get(f"/api/books/{book_id}").json()
        assert detail_fallback["chunker_config"] == {"target_chars": 350, "max_chars": 450}
        assert all(
            v["name"] != "Late Night" for v in client.get("/api/voices").json()
        )

    assert list(tmp_path.rglob("*.wav")) == []


def test_open_config_endpoint_seeds_without_clobbering_and_invokes_opener(
    tmp_path: Path,
) -> None:
    opened_paths: list[Path] = []
    client, _engine, cfg = _make_test_app(
        tmp_path,
        folder_opener=lambda path: opened_paths.append(path),
    )

    with client:
        assert not cfg.config_dir.exists()

        first_resp = client.post("/api/system/open-config")
        assert first_resp.status_code == 200
        expected_path = cfg.config_dir.resolve()
        assert first_resp.json() == {"path": str(expected_path)}
        assert opened_paths == [expected_path]

        assert cfg.config_dir.is_dir()
        assert cfg.pronunciations_dir.is_dir()
        assert json.loads(cfg.settings_path.read_text(encoding="utf-8")) == {
            "target_chars": 350,
            "max_chars": 450,
            "custom_voices": {},
        }
        global_pron_path = cfg.pronunciations_dir / "global.json"
        assert json.loads(global_pron_path.read_text(encoding="utf-8")) == {}

        # Existing edited files must never be overwritten on subsequent calls
        custom_settings = {
            "target_chars": 240,
            "max_chars": 360,
            "custom_voices": {"Reader Mix": "af_heart:0.5+af_bella:0.5"},
        }
        custom_global = {"Fyodor": "Fyo-dor"}
        cfg.settings_path.write_text(json.dumps(custom_settings), encoding="utf-8")
        global_pron_path.write_text(json.dumps(custom_global), encoding="utf-8")

        second_resp = client.post("/api/system/open-config")
        assert second_resp.status_code == 200
        assert opened_paths == [expected_path, expected_path]
        assert json.loads(cfg.settings_path.read_text(encoding="utf-8")) == custom_settings
        assert json.loads(global_pron_path.read_text(encoding="utf-8")) == custom_global

    # Opener failure returns clean 500 error
    def _failing_opener(_path: Path) -> None:
        raise OSError("desktop file manager unavailable")

    fail_client, _e2, _c2 = _make_test_app(
        tmp_path / "fail_open",
        folder_opener=_failing_opener,
    )
    with fail_client:
        err_resp = fail_client.post("/api/system/open-config")
        assert err_resp.status_code == 500
        assert "Failed to open config folder" in err_resp.json()["detail"]

    assert list(tmp_path.rglob("*.wav")) == []
