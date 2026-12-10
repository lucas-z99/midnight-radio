"""FastAPI integration tests using FakeTTSEngine and temporary SQLite/EPUB storage."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import subprocess
import threading
import wave
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import httpx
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
    DEFAULT_SAMPLES_DIR,
    MODEL_FILENAME,
    VOICE_SAMPLE_SPEED,
    VOICE_SAMPLE_TEXT,
    VOICES_FILENAME,
    InvalidVoiceError,
    KokoroEngine,
    ModelNotReadyError,
    ModelStatus,
    VoiceInfo,
    find_voice_sample_file,
    pcm_to_wav_bytes,
    voice_sample_slug,
)
from midnight_radio.vault_sync import GitCommandRunner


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
    git_runner: GitCommandRunner | None = None,
) -> tuple[TestClient, FakeTTSEngine, AppConfig]:
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
    engine = FakeTTSEngine(ready=ready)
    resolved_static = static_dir or (tmp_path / "empty_web")
    app = create_app(
        cfg,
        engine=engine,
        lexicon_lookup_factory=lexicon_lookup_factory,
        folder_opener=folder_opener,
        git_runner=git_runner,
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
        assert idx_resp.headers.get("cache-control") == "no-cache"
        assert "Custom Index" in idx_resp.text

        css_resp = custom_client.get("/static/app.css")
        assert css_resp.status_code == 200
        assert css_resp.headers.get("cache-control") == "no-cache"
        assert "color: #eee" in css_resp.text


def test_default_web_ui_assets_served(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
    engine = FakeTTSEngine(ready=True)
    app = create_app(cfg, engine=engine)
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
            'id="open-vault-btn"',
            'id="sync-vault-btn"',
            'id="voice-filter-bar"',
            'aria-pressed="false"',
        ):
            assert element_id in root_resp.text
        assert 'id="scan-vault-btn"' not in root_resp.text
        assert 'data-voice-filter="special"' in root_resp.text
        assert 'data-voice-filter="scifi_odd"' not in root_resp.text

        sync_btn_start = root_resp.text.index('id="sync-vault-btn"')
        sync_btn_end = root_resp.text.index(">", sync_btn_start)
        assert "hidden" in root_resp.text[sync_btn_start:sync_btn_end]

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers["content-type"]
        assert css_resp.text.strip()

        for module_name in ("api.js", "player.js", "reader.js", "app.js"):
            js_resp = client.get(f"/static/js/{module_name}")
            assert js_resp.status_code == 200
            assert "javascript" in js_resp.headers["content-type"]
            assert js_resp.text.strip()

        for voice in CURATED_ENGLISH_VOICES:
            sample_hit = find_voice_sample_file(DEFAULT_SAMPLES_DIR, voice.id)
            assert sample_hit is not None, f"Missing bundled sample for {voice.id}"

        expected_mp3s = {f"{voice_sample_slug(v.id)}.mp3" for v in CURATED_ENGLISH_VOICES}
        actual_mp3s = {p.name for p in DEFAULT_SAMPLES_DIR.glob("*.mp3")}
        assert actual_mp3s == expected_mp3s

        sample_resp = client.get("/api/voices/sample", params={"voice": "af_heart"})
        assert sample_resp.status_code == 200
        assert sample_resp.headers["content-type"].startswith("audio/mpeg")
        assert sample_resp.headers["cache-control"] == "public, max-age=86400"
        assert len(sample_resp.content) > 0
        assert engine.calls == []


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
        assert health_resp.json() == {
            "status": "missing_model",
            "error": None,
            "vault_git_enabled": False,
        }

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
        assert client.get("/api/health").json() == {
            "status": "ready",
            "error": None,
            "vault_git_enabled": False,
        }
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
        assert book["vault_stem"] == "sample"
        assert book["chapter_count"] == 2
        assert (cfg.books_dir / "sample.epub").is_file()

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
        assert not (cfg.books_dir / "sample.epub").exists()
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
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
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

        # Add vault/phonemes.json -> immediately takes effect without restarting app
        cfg.global_phonemes_path.parent.mkdir(parents=True, exist_ok=True)
        cfg.global_phonemes_path.write_text(
            json.dumps({"Fyodor": "Fyoh-dor", "Mitya": "Meet-ya"}),
            encoding="utf-8",
        )
        resp2 = client.get(f"/api/books/{book_id}/chapters/0/chunks/0/audio")
        assert resp2.status_code == 200
        assert engine.calls[-1][0] == "Fyoh-dor visited Meet-ya in Moscow."

        # Add sidecar book override -> overrides global + supports Misaki inline syntax
        book_json = cfg.books_dir / "pron.json"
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
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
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
        voices_payload = voices_resp.json()
        voice_ids = {item["id"] for item in voices_payload}
        for preset in CURATED_BLEND_VOICES:
            assert preset.id in voice_ids
        categories = {item.get("category") for item in voices_payload}
        assert {
            "storytelling",
            "classic",
            "late_night",
            "documentary",
            "special",
            "base",
        }.issubset(categories)
        for item in voices_payload:
            assert isinstance(item.get("category"), str) and item["category"]
            assert isinstance(item.get("description"), str) and item["description"]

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
        assert "Target override file: vault/books/crime.json" in body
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
        assert put_resp.json()["vault_stem"] == "crime"
        assert put_resp.json()["count"] == 2
        assert "_note" not in put_resp.json()["overrides"]
        saved_file = cfg.books_dir / "crime.json"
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
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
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


def test_open_vault_endpoint_seeds_without_clobbering_and_invokes_opener(
    tmp_path: Path,
) -> None:
    opened_paths: list[Path] = []
    client, _engine, cfg = _make_test_app(
        tmp_path,
        folder_opener=lambda path: opened_paths.append(path),
    )

    with client:
        assert not cfg.vault_dir.exists()

        first_resp = client.post("/api/system/open-vault")
        assert first_resp.status_code == 200
        expected_path = cfg.vault_dir.resolve()
        assert first_resp.json() == {"path": str(expected_path)}
        assert opened_paths == [expected_path]

        assert cfg.vault_dir.is_dir()
        assert cfg.books_dir.is_dir()
        assert json.loads(cfg.settings_path.read_text(encoding="utf-8")) == {
            "target_chars": 350,
            "max_chars": 450,
            "custom_voices": {},
        }
        assert json.loads(cfg.global_phonemes_path.read_text(encoding="utf-8")) == {}

        # Existing edited files must never be overwritten on subsequent calls
        custom_settings = {
            "target_chars": 240,
            "max_chars": 360,
            "custom_voices": {"Reader Mix": "af_heart:0.5+af_bella:0.5"},
        }
        custom_global = {"Fyodor": "Fyo-dor"}
        cfg.settings_path.write_text(json.dumps(custom_settings), encoding="utf-8")
        cfg.global_phonemes_path.write_text(json.dumps(custom_global), encoding="utf-8")

        second_resp = client.post("/api/system/open-vault")
        assert second_resp.status_code == 200
        assert opened_paths == [expected_path, expected_path]
        assert json.loads(cfg.settings_path.read_text(encoding="utf-8")) == custom_settings
        assert json.loads(cfg.global_phonemes_path.read_text(encoding="utf-8")) == custom_global

    # Opener failure returns clean 500 error
    def _failing_opener(_path: Path) -> None:
        raise OSError("desktop file manager unavailable")

    fail_client, _e2, _c2 = _make_test_app(
        tmp_path / "fail_open",
        folder_opener=_failing_opener,
    )
    with fail_client:
        err_resp = fail_client.post("/api/system/open-vault")
        assert err_resp.status_code == 500
        assert "Failed to open vault folder" in err_resp.json()["detail"]

    assert list(tmp_path.rglob("*.wav")) == []



def test_health_vault_git_enabled_live_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/git" if cmd == "git" else None)
    client, _engine, cfg = _make_test_app(tmp_path)

    with client:
        assert client.get("/api/health").json()["vault_git_enabled"] is False

        (cfg.vault_dir / ".git").mkdir(parents=True)
        assert client.get("/api/health").json()["vault_git_enabled"] is True

        monkeypatch.setattr(shutil, "which", lambda _cmd: None)
        assert client.get("/api/health").json()["vault_git_enabled"] is False


def test_sync_vault_endpoint_scenarios_and_concurrency_lock(tmp_path: Path) -> None:
    recorded_calls: list[tuple[list[str], dict[str, str], float]] = []
    mode = {"scenario": "dirty_push"}

    def _mock_git_runner(
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        recorded_calls.append((list(args), dict(env), timeout))
        subcmd = list(args[3:])
        scenario = mode["scenario"]

        if scenario == "dirty_push":
            if subcmd == ["status", "--porcelain"]:
                return subprocess.CompletedProcess(args, 0, stdout=" M settings.json\n", stderr="")
            if subcmd == ["add", "-A"]:
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
            if subcmd[:2] == ["commit", "-m"]:
                return subprocess.CompletedProcess(args, 0, stdout="[main 111] Sync\n", stderr="")
            if subcmd == ["push"]:
                return subprocess.CompletedProcess(
                    args,
                    0,
                    stdout="",
                    stderr="To origin\n   111..222  main -> main\n",
                )

        if scenario == "clean_up_to_date":
            if subcmd == ["status", "--porcelain"]:
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
            if subcmd == ["push"]:
                return subprocess.CompletedProcess(
                    args,
                    0,
                    stdout="",
                    stderr="Everything up-to-date\n",
                )

        if scenario == "remote_ahead":
            if subcmd == ["status", "--porcelain"]:
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
            if subcmd == ["push"]:
                return subprocess.CompletedProcess(
                    args,
                    1,
                    stdout="",
                    stderr="! [rejected] main -> main (non-fast-forward)\n",
                )

        if scenario == "auth_error":
            if subcmd == ["status", "--porcelain"]:
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
            if subcmd == ["push"]:
                return subprocess.CompletedProcess(
                    args,
                    128,
                    stdout="",
                    stderr="fatal: Authentication failed for remote\n",
                )

        if scenario == "timeout":
            if subcmd == ["status", "--porcelain"]:
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
            if subcmd == ["push"]:
                raise subprocess.TimeoutExpired(cmd=list(args), timeout=timeout)

        raise AssertionError(f"Unexpected command {args} in scenario {scenario!r}")

    client, _engine, cfg = _make_test_app(tmp_path, git_runner=_mock_git_runner)

    with client:
        # Missing .git -> 400 without running git
        missing_resp = client.post("/api/system/sync-vault")
        assert missing_resp.status_code == 400
        assert missing_resp.json()["detail"] == "Vault folder is not a Git repository"
        assert recorded_calls == []

        (cfg.vault_dir / ".git").mkdir(parents=True)

        # Dirty repo commits and pushes -> 200 pushed
        dirty_resp = client.post("/api/system/sync-vault")
        assert dirty_resp.status_code == 200
        assert dirty_resp.json() == {
            "status": "pushed",
            "message": "Backed up vault to GitHub",
        }
        assert [c[0][3:5] for c in recorded_calls] == [
            ["status", "--porcelain"],
            ["add", "-A"],
            ["commit", "-m"],
            ["push"],
        ]
        for args, env, timeout in recorded_calls:
            assert env["GIT_TERMINAL_PROMPT"] == "0"
            assert timeout == 20.0
            assert "pull" not in args
            assert "rebase" not in args

        # Clean repo -> 200 up_to_date
        recorded_calls.clear()
        mode["scenario"] = "clean_up_to_date"
        clean_resp = client.post("/api/system/sync-vault")
        assert clean_resp.status_code == 200
        assert clean_resp.json() == {
            "status": "up_to_date",
            "message": "Vault already up to date",
        }
        assert [c[0][3:] for c in recorded_calls] == [["status", "--porcelain"], ["push"]]

        # Remote ahead -> 409 without pull/rebase
        recorded_calls.clear()
        mode["scenario"] = "remote_ahead"
        ahead_resp = client.post("/api/system/sync-vault")
        assert ahead_resp.status_code == 409
        assert ahead_resp.json()["detail"] == "Remote is ahead — pull manually in vault/"
        flat_tokens = [token for call in recorded_calls for token in call[0]]
        assert "pull" not in flat_tokens
        assert "rebase" not in flat_tokens

        # Auth / remote failure -> 502
        mode["scenario"] = "auth_error"
        auth_resp = client.post("/api/system/sync-vault")
        assert auth_resp.status_code == 502
        assert "Authentication failed" in auth_resp.json()["detail"]

        # Timeout -> 504
        mode["scenario"] = "timeout"
        timeout_resp = client.post("/api/system/sync-vault")
        assert timeout_resp.status_code == 504
        assert "timed out" in timeout_resp.json()["detail"].lower()

    # Concurrent lock rejects second request with 409 while first sync is running
    conc_cfg = AppConfig(
        data_dir=tmp_path / "conc_data",
        vault_dir=tmp_path / "conc_vault",
    )
    (conc_cfg.vault_dir / ".git").mkdir(parents=True)
    started = threading.Event()
    release = threading.Event()

    def _blocking_git_runner(
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        if list(args[3:]) == ["status", "--porcelain"]:
            started.set()
            assert release.wait(timeout=5.0)
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if list(args[3:]) == ["push"]:
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="Everything up-to-date\n")
        raise AssertionError(f"Unexpected git command: {args}")

    conc_app = create_app(
        conc_cfg,
        engine=FakeTTSEngine(ready=True),
        git_runner=_blocking_git_runner,
        static_dir=tmp_path / "empty_web",
    )

    async def _exercise_lock() -> tuple[httpx.Response, httpx.Response]:
        transport = httpx.ASGITransport(app=conc_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as async_client:
            first_task = asyncio.create_task(async_client.post("/api/system/sync-vault"))
            assert await asyncio.to_thread(started.wait, 2.0)
            second_resp = await async_client.post("/api/system/sync-vault")
            release.set()
            first_resp = await first_task
            return first_resp, second_resp

    first_resp, second_resp = asyncio.run(_exercise_lock())
    assert second_resp.status_code == 409
    assert second_resp.json()["detail"] == "Vault sync is already in progress"
    assert first_resp.status_code == 200
    assert first_resp.json() == {
        "status": "up_to_date",
        "message": "Vault already up to date",
    }

    assert list(tmp_path.rglob("*.wav")) == []



def test_upload_disambiguates_stem_preserves_sidecar_on_delete_and_reattaches(
    tmp_path: Path,
) -> None:
    client, engine, cfg = _make_test_app(tmp_path)

    def _make_novel_bytes(title: str, body: str) -> bytes:
        book = epub.EpubBook()
        book.set_identifier(f"id-{title}-{body}")
        book.set_title(title)
        book.set_language("en")
        ch = epub.EpubHtml(title="One", file_name="ch0.xhtml", lang="en")
        ch.content = (
            '<html xmlns="http://www.w3.org/1999/xhtml">'
            f"<body><p>{body}</p></body>"
            "</html>"
        )
        book.add_item(ch)
        book.add_item(epub.EpubNcx())
        book.spine = [ch]
        buf = io.BytesIO()
        epub.write_epub(buf, book, options={"raise_exceptions": True})
        return buf.getvalue()

    novel_v1 = _make_novel_bytes("Novel One", "Fyodor met Mitya.")
    novel_v2 = _make_novel_bytes("Novel Two", "Different text.")

    cfg.books_dir.mkdir(parents=True, exist_ok=True)
    sidecar_json = cfg.books_dir / "My Novel.json"
    sidecar_payload = {"Fyodor": "[Fyodor](/fjˈoʊdɔɹ/)"}
    sidecar_json.write_text(json.dumps(sidecar_payload), encoding="utf-8")
    cfg.global_phonemes_path.write_text(json.dumps({"Mitya": "Meet-ya"}), encoding="utf-8")

    with client:
        up1 = client.post(
            "/api/books",
            files={"file": ("My Novel.epub", novel_v1, "application/epub+zip")},
        )
        assert up1.status_code == 201
        b1 = up1.json()["book"]
        assert b1["vault_stem"] == "My Novel"
        assert (cfg.books_dir / "My Novel.epub").is_file()
        assert json.loads(sidecar_json.read_text(encoding="utf-8")) == sidecar_payload

        # Pre-existing sidecar JSON + global phonemes apply automatically
        assert client.get(f"/api/books/{b1['id']}/chapters/0/chunks/0/audio").status_code == 200
        assert engine.calls[-1][0] == "[Fyodor](/fjˈoʊdɔɹ/) met Meet-ya."

        # Uploading a different book with the same filename disambiguates stem
        up2 = client.post(
            "/api/books",
            files={"file": ("My Novel.epub", novel_v2, "application/epub+zip")},
        )
        assert up2.status_code == 201
        b2 = up2.json()["book"]
        assert b2["vault_stem"] == "My Novel (2)"
        assert (cfg.books_dir / "My Novel (2).epub").is_file()

        # Deleting first book removes EPUB and SQLite row while preserving sidecar & phonemes
        assert client.delete(f"/api/books/{b1['id']}").status_code == 204
        assert not (cfg.books_dir / "My Novel.epub").exists()
        assert sidecar_json.is_file()
        assert json.loads(sidecar_json.read_text(encoding="utf-8")) == sidecar_payload
        assert cfg.global_phonemes_path.is_file()

        # Re-uploading re-attaches the preserved sidecar JSON automatically
        reup = client.post(
            "/api/books",
            files={"file": ("My Novel.epub", novel_v1, "application/epub+zip")},
        )
        assert reup.status_code == 201
        b1_re = reup.json()["book"]
        assert b1_re["vault_stem"] == "My Novel"
        assert client.get(f"/api/books/{b1_re['id']}/chapters/0/chunks/0/audio").status_code == 200
        assert engine.calls[-1][0] == "[Fyodor](/fjˈoʊdɔɹ/) met Meet-ya."


def test_startup_scan_and_scan_vault_endpoint_idempotent(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
    cfg.books_dir.mkdir(parents=True, exist_ok=True)
    (cfg.books_dir / "Shelf Book.epub").write_bytes(_build_sample_epub_bytes(title="Shelf Book"))
    (cfg.books_dir / ".ignored.epub").write_bytes(_build_sample_epub_bytes(title="Ignored"))
    (cfg.books_dir / "broken.epub").write_bytes(b"corrupt")

    app = create_app(
        cfg,
        engine=FakeTTSEngine(ready=True),
        static_dir=tmp_path / "empty_web",
    )

    with TestClient(app) as client:
        # Startup lifespan scan already imported Shelf Book
        listed = client.get("/api/books").json()
        assert len(listed) == 1
        assert listed[0]["vault_stem"] == "Shelf Book"
        assert listed[0]["title"] == "Shelf Book"

        # Explicit scan is idempotent
        scan1 = client.post("/api/system/scan-vault")
        assert scan1.status_code == 200
        assert scan1.json() == {"imported": 0, "total": 1}

        # Dropping a new EPUB into vault/books/ is picked up on scan
        (cfg.books_dir / "Second Shelf.epub").write_bytes(
            _build_sample_epub_bytes(title="Second Shelf")
        )
        scan2 = client.post("/api/system/scan-vault")
        assert scan2.status_code == 200
        assert scan2.json() == {"imported": 1, "total": 2}

        listed2 = client.get("/api/books").json()
        second_book = next(item for item in listed2 if item["vault_stem"] == "Second Shelf")

        # Deleting removes EPUB so subsequent scans do not re-import it
        assert client.delete(f"/api/books/{second_book['id']}").status_code == 204
        assert not (cfg.books_dir / "Second Shelf.epub").exists()
        scan3 = client.post("/api/system/scan-vault")
        assert scan3.status_code == 200
        assert scan3.json() == {"imported": 0, "total": 1}


def test_chapter_chunk_cache_reuses_chunks_and_invalidates_on_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import midnight_radio.main as main_module
    from midnight_radio.chunker import chunk_chapter as real_chunk_chapter

    chunk_calls: list[tuple[int, int]] = []

    def _spy_chunk_chapter(paragraphs, *, config=None):  # type: ignore[no-untyped-def]
        assert config is not None
        chunk_calls.append((config.target_chars, config.max_chars))
        return real_chunk_chapter(paragraphs, config=config)

    monkeypatch.setattr(main_module, "chunk_chapter", _spy_chunk_chapter)

    client, engine, _cfg = _make_test_app(tmp_path)
    epub_bytes = _build_sample_epub_bytes()

    with client:
        created = client.post(
            "/api/books",
            files={"file": ("cache-test.epub", epub_bytes, "application/epub+zip")},
        )
        assert created.status_code == 201
        book_id = created.json()["book"]["id"]

        ch_resp = client.get(f"/api/books/{book_id}/chapters/0")
        assert ch_resp.status_code == 200
        chunks = ch_resp.json()
        playable_seqs = [c["seq"] for c in chunks if c["playable"]]
        assert len(playable_seqs) >= 2
        assert chunk_calls == [(350, 450)]

        # Multiple audio requests for the same chapter & config reuse cached chunks
        for seq in playable_seqs[:2]:
            audio_resp = client.get(f"/api/books/{book_id}/chapters/0/chunks/{seq}/audio")
            assert audio_resp.status_code == 200
        assert chunk_calls == [(350, 450)]

        # Distinct chunker overrides compute and cache under a separate key
        override_resp = client.get(
            f"/api/books/{book_id}/chapters/0",
            params={"target_chars": 40, "max_chars": 60},
        )
        assert override_resp.status_code == 200
        assert chunk_calls == [(350, 450), (40, 60)]

        # Pronunciation edits still apply on cached chunks without re-chunking
        put_pron = client.put(
            f"/api/books/{book_id}/pronunciations",
            json={"First": "Furst"},
        )
        assert put_pron.status_code == 200
        updated_audio = client.get(
            f"/api/books/{book_id}/chapters/0/chunks/{playable_seqs[1]}/audio"
        )
        assert updated_audio.status_code == 200
        assert "Furst" in engine.calls[-1][0]
        assert chunk_calls == [(350, 450), (40, 60)]

        # Deleting the book invalidates cached chunks so subsequent reads return 404
        assert client.delete(f"/api/books/{book_id}").status_code == 204
        assert client.get(f"/api/books/{book_id}/chapters/0").status_code == 404
        assert (
            client.get(
                f"/api/books/{book_id}/chapters/0/chunks/{playable_seqs[0]}/audio"
            ).status_code
            == 404
        )


def test_duplicate_upload_skips_reparse_via_sha256_precheck(tmp_path: Path) -> None:
    from midnight_radio.models import ParsedBook
    from midnight_radio.parsers import EpubParser

    class _CountingParser:
        def __init__(self) -> None:
            self._inner = EpubParser()
            self.parse_calls = 0

        def parse(self, path: Path) -> ParsedBook:
            self.parse_calls += 1
            return self._inner.parse(path)

    counting_parser = _CountingParser()
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
    app = create_app(
        cfg,
        parser=counting_parser,
        engine=FakeTTSEngine(ready=True),
        static_dir=tmp_path / "empty_web",
    )
    epub_bytes = _build_sample_epub_bytes(title="Precheck Book")

    with TestClient(app) as client:
        first = client.post(
            "/api/books",
            files={"file": ("first.epub", epub_bytes, "application/epub+zip")},
        )
        assert first.status_code == 201
        assert first.json()["already_exists"] is False
        assert counting_parser.parse_calls == 1

        dup = client.post(
            "/api/books",
            files={"file": ("second-name.epub", epub_bytes, "application/epub+zip")},
        )
        assert dup.status_code == 200
        assert dup.json()["already_exists"] is True
        assert dup.json()["book"]["id"] == first.json()["book"]["id"]
        assert counting_parser.parse_calls == 1

        bad = client.post(
            "/api/books",
            files={"file": ("corrupt.epub", b"not-a-zip", "application/epub+zip")},
        )
        assert bad.status_code == 400
        assert counting_parser.parse_calls == 2


def test_voice_sample_endpoint_static_hit_live_fallback_and_validation(tmp_path: Path) -> None:
    # 1. Static file hit works even when model weights are missing and skips TTS engine
    web_dir = tmp_path / "web"
    samples_dir = web_dir / "samples"
    samples_dir.mkdir(parents=True)
    fake_mp3 = b"ID3-STATIC-MP3-PAYLOAD"
    (samples_dir / f"{voice_sample_slug('af_heart')}.mp3").write_bytes(fake_mp3)

    unready_client, unready_engine, _cfg = _make_test_app(
        tmp_path / "unready",
        ready=False,
        static_dir=web_dir,
    )
    with unready_client:
        static_resp = unready_client.get("/api/voices/sample", params={"voice": "af_heart"})
        assert static_resp.status_code == 200
        assert static_resp.headers["content-type"].startswith("audio/mpeg")
        assert static_resp.headers["cache-control"] == "public, max-age=86400"
        assert static_resp.content == fake_mp3
        assert unready_engine.calls == []

        # Missing static file falls back to live synthesis, returning 503 when model is absent
        missing_model_resp = unready_client.get(
            "/api/voices/sample",
            params={"voice": "af_alloy"},
        )
        assert missing_model_resp.status_code == 503

        # Missing/blank/unknown voice returns 400
        assert unready_client.get("/api/voices/sample").status_code == 400
        assert unready_client.get("/api/voices/sample", params={"voice": "   "}).status_code == 400
        assert (
            unready_client.get("/api/voices/sample", params={"voice": "zz_unknown"}).status_code
            == 400
        )

    # 2. Missing static file falls back to in-memory synthesis + LRU cache with zero disk WAVs
    live_client, live_engine, _cfg2 = _make_test_app(tmp_path / "live", ready=True)
    with live_client:
        first = live_client.get("/api/voices/sample", params={"voice": "af_heart"})
        assert first.status_code == 200
        assert first.headers["content-type"].startswith("audio/wav")
        assert first.headers["cache-control"] == "no-store"
        assert first.headers["x-sample-rate"] == "24000"
        assert live_engine.calls == [(VOICE_SAMPLE_TEXT, "af_heart", VOICE_SAMPLE_SPEED)]

        second = live_client.get("/api/voices/sample", params={"voice": "af_heart"})
        assert second.status_code == 200
        assert second.content == first.content
        assert len(live_engine.calls) == 1

    assert list(tmp_path.rglob("*.wav")) == []
