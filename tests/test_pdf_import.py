"""Offline FastAPI integration tests for async PDF ingestion, FIFO queue, and cleanup."""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from midnight_radio.config import AppConfig
from midnight_radio.main import create_app
from midnight_radio.parsers.pdf import PdfConversionMode
from midnight_radio.parsers.pdf_models import INDRA_REQUIRED_FILES, PdfModelManager
from midnight_radio.pdf_import import PdfImportService, ProgressCallback
from midnight_radio.tts import CURATED_ENGLISH_VOICES, ModelStatus, VoiceInfo, pcm_to_wav_bytes


class _FakeTTSEngine:
    """Fast offline in-memory TTSEngine for PDF import integration tests."""

    def model_status(self) -> ModelStatus:
        return "ready"

    def download_models(self, *, force: bool = False) -> tuple[str, str]:
        return ("fake.onnx", "fake.bin")

    def list_voices(self) -> list[VoiceInfo]:
        return list(CURATED_ENGLISH_VOICES[:2])

    def synthesize(self, text: str, voice: str, speed: float) -> tuple[bytes, int]:
        pcm = np.linspace(-0.25, 0.25, num=120, dtype=np.float32)
        return pcm_to_wav_bytes(pcm, 24_000), 24_000


def _build_minimal_pdf(
    page_texts: list[str],
    *,
    title: str,
    author: str,
    toc: list[tuple[str, int]],
) -> bytes:
    objects: list[bytes] = []

    def add_obj(body: str | bytes) -> int:
        raw = body.encode("latin-1") if isinstance(body, str) else body
        objects.append(raw)
        return len(objects)

    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")
    font_id = add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids: list[int] = []
    for raw_text in page_texts:
        lines = [line for line in raw_text.splitlines() if line] or [""]
        cmds = ["BT", "/F1 11 Tf", "72 720 Td", "14 TL"]
        for line in lines:
            esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            cmds.append(f"({esc}) Tj T*")
        cmds.append("ET")
        stream_bytes = "\n".join(cmds).encode("latin-1")
        content_id = add_obj(
            b"<< /Length "
            + str(len(stream_bytes)).encode("ascii")
            + b" >>\nstream\n"
            + stream_bytes
            + b"\nendstream"
        )
        page_ids.append(
            add_obj(
                f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
            )
        )

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Count {len(page_ids)} /Kids [{kids}] >>"
    ).encode("ascii")

    outlines_id = len(objects) + 1
    objects.append(b"")
    outline_ids: list[int] = []
    for idx, (entry_title, page_idx) in enumerate(toc):
        item_id = len(objects) + 1
        outline_ids.append(item_id)
        prev_p = f"/Prev {item_id - 1} 0 R " if idx > 0 else ""
        next_p = f"/Next {item_id + 1} 0 R " if idx + 1 < len(toc) else ""
        esc_t = entry_title.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        objects.append(
            (
                f"<< /Title ({esc_t}) /Parent {outlines_id} 0 R {prev_p}{next_p}"
                f"/Dest [{page_ids[page_idx]} 0 R /XYZ 0 792 0] >>"
            ).encode("latin-1")
        )
    objects[outlines_id - 1] = (
        f"<< /Type /Outlines /First {outline_ids[0]} 0 R "
        f"/Last {outline_ids[-1]} 0 R /Count {len(outline_ids)} >>"
    ).encode("ascii")
    objects[catalog_id - 1] = (
        f"<< /Type /Catalog /Pages {pages_id} 0 R /Outlines {outlines_id} 0 R >>"
    ).encode("ascii")
    info_id = add_obj(f"<< /Title ({title}) /Author ({author}) >>")

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R /Info {info_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)


def _populate_fake_indra_models(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in INDRA_REQUIRED_FILES:
        (target_dir / name).write_bytes(b"onnx-stub")


def _sample_pdf_bytes(*, marker_text: str = "Chapter One") -> bytes:
    long_line = (
        f"{marker_text} narrative prose from a digital PDF document "
        "used for offline Midnight Radio tests."
    )
    return _build_minimal_pdf(
        [
            "",
            long_line * 2,
            f"Second page of {marker_text}. " + long_line,
        ],
        title=f"Title {marker_text}",
        author="PDF Author",
        toc=[("Opening", 1), ("Closing", 2)],
    )


def _poll_until(client: TestClient, predicate: Any, *, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_payload: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get("/api/imports")
        assert resp.status_code == 200
        last_payload = resp.json()
        if predicate(last_payload):
            return last_payload
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for import state; last={last_payload}")


def test_pdf_upload_async_converts_writes_vault_epub_and_cleans_temps(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
    cfg.ensure_dirs()

    # Seed orphaned temp artifacts to verify startup sweep.
    stale_pdf = cfg.temp_dir / "import-stale.pdf"
    stale_json = cfg.temp_dir / "import-stale.json"
    stale_pdf.write_bytes(b"stale")
    stale_json.write_text("{}", encoding="utf-8")

    model_manager = PdfModelManager(
        cfg.pdf_models_dir,
        downloader=_populate_fake_indra_models,
    )
    runner_modes: list[str] = []

    async def fake_worker_runner(
        pdf_path: Path,
        output_json_path: Path,
        mode: PdfConversionMode,
        models_dir: Path,
        on_progress: ProgressCallback,
        cancel_event: asyncio.Event,
    ) -> dict[str, Any]:
        runner_modes.append(mode)
        assert pdf_path.is_file()
        assert models_dir == cfg.pdf_models_dir
        on_progress(
            {
                "type": "progress",
                "stage": "converting",
                "message": "Analyzing layout (2 / 3 pages)…",
                "current_page": 2,
                "total_pages": 3,
                "progress": 0.65,
            }
        )
        return {
            "children": [
                {
                    "id": "/page/1/Page/1",
                    "block_type": "Page",
                    "bbox": [0.0, 0.0, 612.0, 792.0],
                    "children": [
                        {
                            "id": "/page/1/SectionHeader/1",
                            "block_type": "SectionHeader",
                            "html": "<h2>Opening</h2>",
                            "bbox": [72.0, 140.0, 300.0, 170.0],
                        },
                        {
                            "id": "/page/1/Text/2",
                            "block_type": "Text",
                            "html": "<p>First spoken PDF paragraph.</p>",
                            "bbox": [72.0, 200.0, 500.0, 240.0],
                        },
                    ],
                },
                {
                    "id": "/page/2/Page/1",
                    "block_type": "Page",
                    "bbox": [0.0, 0.0, 612.0, 792.0],
                    "children": [
                        {
                            "id": "/page/2/SectionHeader/1",
                            "block_type": "SectionHeader",
                            "html": "<h2>Closing</h2>",
                            "bbox": [72.0, 140.0, 300.0, 170.0],
                        },
                        {
                            "id": "/page/2/Text/2",
                            "block_type": "Text",
                            "html": "<p>Second chapter PDF paragraph.</p>",
                            "bbox": [72.0, 200.0, 500.0, 240.0],
                        },
                    ],
                },
            ]
        }

    app = create_app(
        cfg,
        engine=_FakeTTSEngine(),
        pdf_model_manager=model_manager,
    )
    app.state.pdf_import_service._worker_runner = fake_worker_runner  # type: ignore[attr-defined]

    pdf_bytes = _sample_pdf_bytes(marker_text="Weber")

    with TestClient(app) as client:
        # Stale temp artifacts should have been swept during startup lifespan.
        assert not stale_pdf.exists()
        assert not stale_json.exists()

        # Invalid/empty PDFs are rejected synchronously without leaving temp files.
        empty_resp = client.post(
            "/api/books",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        assert empty_resp.status_code == 400

        bad_pdf_resp = client.post(
            "/api/books",
            files={"file": ("fake.pdf", b"NOT-A-PDF", "application/pdf")},
        )
        assert bad_pdf_resp.status_code == 400
        assert list(cfg.temp_dir.glob("*")) == []

        # Valid PDF upload queues async job -> 202 Accepted.
        upload_resp = client.post(
            "/api/books",
            files={"file": ("politics.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_resp.status_code == 202
        upload_payload = upload_resp.json()
        assert upload_payload["already_exists"] is False
        assert upload_payload["already_queued"] is False
        job_id = upload_payload["job"]["id"]

        done_state = _poll_until(
            client,
            lambda payload: (
                payload["active_count"] == 0
                and len(payload["jobs"]) == 1
                and payload["jobs"][0]["status"] == "completed"
            ),
        )
        job_info = done_state["jobs"][0]
        assert job_info["id"] == job_id
        book = job_info["book"]
        assert book["title"] == "Title Weber"
        assert book["vault_stem"] == "politics"
        assert book["chapter_count"] == 2
        assert book["file_hash"] == hashlib.sha256(pdf_bytes).hexdigest()
        assert runner_modes == ["no_ocr"]
        assert model_manager.model_status() == "ready"

        # Clean EPUB written to vault/books/ and temporary PDF deleted.
        epub_path = cfg.books_dir / "politics.epub"
        assert epub_path.is_file()
        assert list(cfg.temp_dir.glob("*")) == []
        assert list(cfg.books_dir.glob("*.pdf")) == []

        # Book chapters & TTS audio stream directly through existing endpoints.
        chunks = client.get(f"/api/books/{book['id']}/chapters/0").json()
        playable_seq = next(c["seq"] for c in chunks if c["playable"])
        audio_resp = client.get(
            f"/api/books/{book['id']}/chapters/0/chunks/{playable_seq}/audio"
        )
        assert audio_resp.status_code == 200
        assert audio_resp.headers["content-type"] == "audio/wav"

        # Re-uploading identical PDF resolves instantly via SHA-256 -> 200 already_exists.
        dup_resp = client.post(
            "/api/books",
            files={"file": ("politics-copy.pdf", pdf_bytes, "application/pdf")},
        )
        assert dup_resp.status_code == 200
        assert dup_resp.json()["already_exists"] is True
        assert dup_resp.json()["book"]["id"] == book["id"]

        # Dismiss completed card -> 204
        dismiss_resp = client.delete(f"/api/imports/{job_id}")
        assert dismiss_resp.status_code == 204
        assert client.get("/api/imports").json()["jobs"] == []


def test_pdf_import_fifo_duplicate_queue_and_cancellation(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
    model_manager = PdfModelManager(
        cfg.pdf_models_dir,
        downloader=_populate_fake_indra_models,
    )
    _populate_fake_indra_models(cfg.pdf_models_dir)

    started = threading.Event()
    cancelled_seen = threading.Event()

    async def blocking_runner(
        pdf_path: Path,
        output_json_path: Path,
        mode: PdfConversionMode,
        models_dir: Path,
        on_progress: ProgressCallback,
        cancel_event: asyncio.Event,
    ) -> dict[str, Any]:
        started.set()
        await cancel_event.wait()
        cancelled_seen.set()
        raise asyncio.CancelledError("Cancelled by test")

    app = create_app(
        cfg,
        engine=_FakeTTSEngine(),
        pdf_model_manager=model_manager,
    )
    service: PdfImportService = app.state.pdf_import_service
    service._worker_runner = blocking_runner  # type: ignore[assignment]

    pdf1 = _sample_pdf_bytes(marker_text="BookOne")
    pdf2 = _sample_pdf_bytes(marker_text="BookTwo")

    with TestClient(app) as client:
        r1 = client.post(
            "/api/books",
            files={"file": ("one.pdf", pdf1, "application/pdf")},
        )
        assert r1.status_code == 202
        job1_id = r1.json()["job"]["id"]
        assert started.wait(timeout=2.0)

        # Uploading identical PDF while job 1 is running returns same job idempotently.
        r1_dup = client.post(
            "/api/books",
            files={"file": ("one-again.pdf", pdf1, "application/pdf")},
        )
        assert r1_dup.status_code == 202
        assert r1_dup.json()["already_queued"] is True
        assert r1_dup.json()["job"]["id"] == job1_id

        # Second distinct PDF queues behind job 1.
        r2 = client.post(
            "/api/books",
            files={"file": ("two.pdf", pdf2, "application/pdf")},
        )
        assert r2.status_code == 202
        job2_id = r2.json()["job"]["id"]

        # Cancel queued job 2 first -> immediately cancelled and its temp PDF deleted.
        c2 = client.delete(f"/api/imports/{job2_id}")
        assert c2.status_code == 200
        assert c2.json()["job"]["status"] == "cancelled"

        # Cancel running job 1 -> signals cancel_event and stops worker.
        c1 = client.delete(f"/api/imports/{job1_id}")
        assert c1.status_code == 200
        assert c1.json()["job"]["status"] == "cancelled"
        assert cancelled_seen.wait(timeout=2.0)

        _poll_until(client, lambda payload: payload["active_count"] == 0)
        assert list(cfg.books_dir.glob("*")) == []
        assert list(cfg.temp_dir.glob("*")) == []
        assert client.delete("/api/imports/nonexistent").status_code == 404


def test_pdf_model_download_endpoint_and_worker_failure_cleanup(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
    dl_started = threading.Event()
    dl_gate = threading.Event()

    def gated_download(target_dir: Path) -> None:
        dl_started.set()
        dl_gate.wait(timeout=3.0)
        _populate_fake_indra_models(target_dir)

    model_manager = PdfModelManager(cfg.pdf_models_dir, downloader=gated_download)

    async def failing_runner(
        pdf_path: Path,
        output_json_path: Path,
        mode: PdfConversionMode,
        models_dir: Path,
        on_progress: ProgressCallback,
        cancel_event: asyncio.Event,
    ) -> dict[str, Any]:
        raise RuntimeError("Simulated Marker crash")

    app = create_app(
        cfg,
        engine=_FakeTTSEngine(),
        pdf_model_manager=model_manager,
    )
    app.state.pdf_import_service._worker_runner = failing_runner  # type: ignore[attr-defined]

    with TestClient(app) as client:
        # /api/health contract remains untouched; PDF model readiness lives on /api/imports.
        assert client.get("/api/health").json() == {
            "status": "ready",
            "error": None,
            "vault_git_enabled": False,
        }
        imports_init = client.get("/api/imports").json()
        assert imports_init["pdf_model"] == {"status": "missing_model", "error": None}

        dl1 = client.post("/api/imports/models/download")
        assert dl1.status_code == 202
        assert dl1.json() == {"status": "loading", "started": True, "error": None}
        assert dl_started.wait(timeout=2.0)

        dl2 = client.post("/api/imports/models/download")
        assert dl2.status_code == 202
        assert dl2.json() == {"status": "loading", "started": False, "error": None}

        dl_gate.set()
        _poll_until(
            client,
            lambda payload: payload["pdf_model"]["status"] == "ready",
        )
        assert client.post("/api/imports/models/download").status_code == 200

        # Failing conversion marks job failed and still cleans up temp PDF.
        resp = client.post(
            "/api/books",
            files={"file": ("broken.pdf", _sample_pdf_bytes(), "application/pdf")},
        )
        assert resp.status_code == 202
        failed_state = _poll_until(
            client,
            lambda payload: (
                payload["active_count"] == 0
                and len(payload["jobs"]) == 1
                and payload["jobs"][0]["status"] == "failed"
            ),
        )
        assert "Simulated Marker crash" in failed_state["jobs"][0]["error"]
        assert list(cfg.temp_dir.glob("*")) == []
        assert list(cfg.books_dir.glob("*")) == []
