"""Download and readiness lifecycle management for Indra ONNX PDF layout models."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from midnight_radio.tts.base import ModelStatus

INDRA_HF_REPO = "datalab-to/indra-ocr"
INDRA_HF_REVISION = "v1.2.0"

# Marker's IndraRecognitionPredictor defaults to math=True, which checks all 9 files.
INDRA_REQUIRED_FILES: tuple[str, ...] = (
    "det.onnx",
    "rec.onnx",
    "order.onnx",
    "meta.json",
    "mathcls.onnx",
    "math_enc.onnx",
    "math_dec_init.onnx",
    "math_dec_step_kv.onnx",
    "math_meta.json",
)


def _default_snapshot_download(models_dir: Path) -> None:
    from huggingface_hub import snapshot_download
    from indra_ocr.models import download_patterns

    allow_patterns, ignore_patterns = download_patterns(math=True)
    snapshot_download(
        INDRA_HF_REPO,
        revision=INDRA_HF_REVISION,
        local_dir=str(models_dir),
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
    )


class PdfModelManager:
    """Manages local Indra ONNX model presence and background download lifecycle."""

    def __init__(
        self,
        models_dir: Path,
        *,
        downloader: Callable[[Path], None] | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self._downloader = downloader or _default_snapshot_download
        self._sync_lock = threading.Lock()
        self._state_lock = asyncio.Lock()
        self._download_task: asyncio.Task[None] | None = None
        self._download_error: str | None = None

    def has_models(self) -> bool:
        """Return True when every required Indra ONNX and metadata file exists and is non-empty."""
        for filename in INDRA_REQUIRED_FILES:
            candidate = self.models_dir / filename
            try:
                if not candidate.is_file() or candidate.stat().st_size <= 0:
                    return False
            except OSError:
                return False
        return True

    def model_status(self) -> ModelStatus:
        """Report PDF layout model readiness (``ready``, ``missing_model``, or ``loading``)."""
        if self._download_task is not None and not self._download_task.done():
            return "loading"
        return "ready" if self.has_models() else "missing_model"

    def health_info(self) -> dict[str, Any]:
        """Return structured readiness status and any last recorded download error."""
        status = self.model_status()
        return {
            "status": status,
            "error": None if status == "ready" else self._download_error,
        }

    def download_models(self) -> Path:
        """Synchronously ensure Indra ONNX models exist under ``self.models_dir``."""
        with self._sync_lock:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            if self.has_models():
                return self.models_dir
            self._downloader(self.models_dir)
            missing = [
                name
                for name in INDRA_REQUIRED_FILES
                if not (self.models_dir / name).is_file()
                or (self.models_dir / name).stat().st_size <= 0
            ]
            if missing:
                raise RuntimeError(
                    "PDF layout model download incomplete; missing: "
                    + ", ".join(missing)
                )
            return self.models_dir

    async def _run_download(self) -> None:
        current = asyncio.current_task()
        try:
            await asyncio.to_thread(self.download_models)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._download_error = str(exc)
        else:
            self._download_error = None
        finally:
            if self._download_task is current:
                self._download_task = None

    async def start_download(self) -> dict[str, Any]:
        """Start or join background download without blocking the FastAPI event loop."""
        async with self._state_lock:
            status = self.model_status()
            if status == "ready":
                self._download_error = None
                return {"status": "ready", "started": False, "error": None}
            if self._download_task is not None and not self._download_task.done():
                return {"status": "loading", "started": False, "error": None}
            self._download_error = None
            self._download_task = asyncio.create_task(self._run_download())
            return {"status": "loading", "started": True, "error": None}

    async def ensure_downloaded(self) -> Path:
        """Ensure PDF layout models are present on disk, awaiting download if needed."""
        async with self._state_lock:
            if self.has_models():
                self._download_error = None
                return self.models_dir
            task = self._download_task
            if task is None or task.done():
                self._download_error = None
                task = asyncio.create_task(self._run_download())
                self._download_task = task

        await task
        if self._download_error is not None:
            raise RuntimeError(self._download_error)
        if not self.has_models():
            raise RuntimeError("PDF layout model download did not produce required files")
        return self.models_dir

    async def shutdown(self) -> None:
        """Cancel any active background download during server shutdown."""
        task = self._download_task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
