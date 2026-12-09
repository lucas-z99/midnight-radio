"""Async FIFO PDF conversion queue running Marker at low OS priority."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import subprocess
import sys
import threading
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from midnight_radio.config import AppConfig, sanitize_vault_stem
from midnight_radio.models import BookRecord
from midnight_radio.parsers.base import BookParseError
from midnight_radio.parsers.epub_writer import write_parsed_book_epub
from midnight_radio.parsers.pdf import (
    PdfConversionMode,
    build_parsed_book_from_marker_json,
    extract_worker_error,
    inspect_pdf,
    resolve_worker_python,
)
from midnight_radio.parsers.pdf_models import PdfModelManager
from midnight_radio.storage import LibraryStore

logger = logging.getLogger(__name__)

PdfImportStatus = Literal[
    "queued",
    "downloading_model",
    "running",
    "saving",
    "completed",
    "failed",
    "cancelled",
]

_ACTIVE_IMPORT_STATUSES: frozenset[str] = frozenset(
    {"queued", "downloading_model", "running", "saving"}
)

ProgressCallback = Callable[[dict[str, Any]], None]
AsyncWorkerRunner = Callable[
    [Path, Path, PdfConversionMode, Path, ProgressCallback, asyncio.Event],
    Awaitable[dict[str, Any]],
]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _book_record_to_dict(book: BookRecord) -> dict[str, Any]:
    return {
        "id": book.id,
        "title": book.title,
        "author": book.author,
        "file_hash": book.file_hash,
        "vault_stem": book.vault_stem,
        "chapter_count": book.chapter_count,
        "created_at": book.created_at,
    }


@dataclass
class PdfImportJob:
    """Mutable state for a queued, running, or finished PDF conversion job."""

    id: str
    filename: str
    title_hint: str
    file_hash: str
    status: PdfImportStatus = "queued"
    stage: str = "Queued for conversion…"
    progress: float | None = None
    page_count: int | None = None
    current_page: int | None = None
    book: dict[str, Any] | None = None
    error: str | None = None
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize job metadata for API JSON responses."""
        return {
            "id": self.id,
            "filename": self.filename,
            "title_hint": self.title_hint,
            "file_hash": self.file_hash,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "page_count": self.page_count,
            "current_page": self.current_page,
            "book": dict(self.book) if self.book is not None else None,
            "error": self.error,
            "created_at": self.created_at,
        }


async def _terminate_subprocess(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=1.5)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(ProcessLookupError):
            await proc.wait()


async def default_pdf_worker_runner(
    pdf_path: Path,
    output_json_path: Path,
    mode: PdfConversionMode,
    models_dir: Path,
    on_progress: ProgressCallback,
    cancel_event: asyncio.Event,
) -> dict[str, Any]:
    """Run ``midnight_radio.parsers.pdf_worker`` at below-normal OS priority."""
    cmd = [
        resolve_worker_python(),
        "-m",
        "midnight_radio.parsers.pdf_worker",
        "--input",
        str(pdf_path),
        "--output",
        str(output_json_path),
        "--models-dir",
        str(models_dir),
        "--mode",
        mode,
    ]
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        )

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **kwargs,
    )

    stdout_lines: list[str] = []
    stderr_lines: list[str] = []

    async def _read_stdout() -> None:
        if proc.stdout is None:
            return
        while raw_line := await proc.stdout.readline():
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            stdout_lines.append(line)
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("type") == "progress":
                on_progress(event)

    async def _read_stderr() -> None:
        if proc.stderr is None:
            return
        while raw_line := await proc.stderr.readline():
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line:
                stderr_lines.append(line)

    stdout_task = asyncio.create_task(_read_stdout())
    stderr_task = asyncio.create_task(_read_stderr())
    wait_task = asyncio.create_task(proc.wait())
    cancel_task = asyncio.create_task(cancel_event.wait())

    try:
        done, _pending = await asyncio.wait(
            {wait_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel_task in done and not wait_task.done():
            await _terminate_subprocess(proc)
            raise asyncio.CancelledError("PDF conversion cancelled")
    except asyncio.CancelledError:
        await _terminate_subprocess(proc)
        raise
    finally:
        if not cancel_task.done():
            cancel_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cancel_task
        await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
        if not wait_task.done():
            wait_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await wait_task

    returncode = proc.returncode if proc.returncode is not None else -1
    if returncode != 0:
        detail = extract_worker_error(
            "\n".join(stdout_lines),
            "\n".join(stderr_lines),
            returncode,
        )
        raise BookParseError(f"PDF conversion failed: {detail}")

    if not output_json_path.is_file():
        raise BookParseError("PDF conversion completed without producing JSON output")

    try:
        payload = json.loads(output_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BookParseError(f"Failed to read Marker JSON output: {exc}") from exc
    if not isinstance(payload, dict):
        raise BookParseError("Marker JSON output must be an object")
    return payload


class PdfImportService:
    """Single-worker FIFO coordinator for converting PDFs into vault EPUBs."""

    def __init__(
        self,
        config: AppConfig,
        store_getter: Callable[[], LibraryStore],
        model_manager: PdfModelManager,
        *,
        worker_runner: AsyncWorkerRunner | None = None,
    ) -> None:
        self.config = config
        self._store_getter = store_getter
        self.model_manager = model_manager
        self._worker_runner = worker_runner or default_pdf_worker_runner

        self._lock = threading.Lock()
        self._jobs: dict[str, PdfImportJob] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._temp_paths: dict[str, tuple[Path, Path]] = {}
        self._queue: asyncio.Queue[str | None] | None = None
        self._worker_task: asyncio.Task[None] | None = None

    def _ensure_worker_locked(self) -> asyncio.Queue[str | None]:
        if self._queue is None:
            self._queue = asyncio.Queue()
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop())
        return self._queue

    def _unlink_job_temps(self, job_id: str) -> None:
        with self._lock:
            paths = self._temp_paths.pop(job_id, None)
        if paths is None:
            return
        for path in paths:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)

    def cleanup_stale_temp_files(self) -> int:
        """Remove orphaned temporary PDF/JSON artifacts from ``config.temp_dir``."""
        temp_dir = self.config.temp_dir
        if not temp_dir.is_dir():
            return 0
        removed = 0
        for pattern in ("import-*.pdf", "import-*.json", "*.tmp"):
            for candidate in temp_dir.glob(pattern):
                if not candidate.is_file():
                    continue
                try:
                    candidate.unlink(missing_ok=True)
                    removed += 1
                except OSError as exc:
                    logger.warning("Failed to remove stale temp file %s: %s", candidate, exc)
        return removed

    def active_job_count(self) -> int:
        """Return the number of queued or in-progress PDF conversion jobs."""
        with self._lock:
            return sum(
                1 for job in self._jobs.values() if job.status in _ACTIVE_IMPORT_STATUSES
            )

    def list_jobs(self) -> list[dict[str, Any]]:
        """Return serialized job snapshots ordered newest-first."""
        with self._lock:
            return [job.to_dict() for job in reversed(list(self._jobs.values()))]

    def enqueue(
        self,
        temp_pdf_path: Path,
        *,
        filename: str,
        file_hash: str,
    ) -> tuple[PdfImportJob, bool]:
        """Queue a PDF conversion job or return the active duplicate job."""
        clean_name = Path(filename).name if filename else "document.pdf"
        raw_stem = Path(clean_name).stem.strip()
        title_hint = raw_stem or "Untitled PDF"

        with self._lock:
            for existing in self._jobs.values():
                if (
                    existing.file_hash == file_hash
                    and existing.status in _ACTIVE_IMPORT_STATUSES
                ):
                    with contextlib.suppress(OSError):
                        temp_pdf_path.unlink(missing_ok=True)
                    return existing, True

            job_id = uuid.uuid4().hex
            job = PdfImportJob(
                id=job_id,
                filename=clean_name,
                title_hint=title_hint,
                file_hash=file_hash,
                status="queued",
                stage="Queued for conversion…",
                created_at=_utc_now_iso(),
            )
            temp_json_path = self.config.temp_dir / f"import-{job_id}.json"
            self._jobs[job_id] = job
            self._cancel_events[job_id] = asyncio.Event()
            self._temp_paths[job_id] = (Path(temp_pdf_path), temp_json_path)
            queue = self._ensure_worker_locked()

        queue.put_nowait(job_id)
        return job, False

    def cancel_or_dismiss(self, job_id: str) -> tuple[dict[str, Any] | None, bool]:
        """Cancel an active job or dismiss a finished job card.

        Returns ``(job_dict_or_none, was_dismissed)``.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None, False

            if job.status in _ACTIVE_IMPORT_STATUSES:
                was_queued = job.status == "queued"
                job.status = "cancelled"
                job.stage = "Cancelling…" if not was_queued else "Cancelled"
                cancel_event = self._cancel_events.get(job_id)
                if cancel_event is not None:
                    cancel_event.set()
                snapshot = job.to_dict()
                if was_queued:
                    paths = self._temp_paths.pop(job_id, None)
                    if paths is not None:
                        for path in paths:
                            with contextlib.suppress(OSError):
                                path.unlink(missing_ok=True)
                return snapshot, False

            snapshot = job.to_dict()
            del self._jobs[job_id]
            self._cancel_events.pop(job_id, None)
            paths = self._temp_paths.pop(job_id, None)

        if paths is not None:
            for path in paths:
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)
        return snapshot, True

    async def _worker_loop(self) -> None:
        assert self._queue is not None
        while True:
            job_id = await self._queue.get()
            try:
                if job_id is None:
                    return
                await self._process_job(job_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unexpected error in PDF import worker for job %s", job_id)
            finally:
                self._queue.task_done()

    async def _await_model_download(self, cancel_event: asyncio.Event) -> None:
        dl_task = asyncio.create_task(self.model_manager.ensure_downloaded())
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            done, _pending = await asyncio.wait(
                {dl_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done and not dl_task.done():
                raise asyncio.CancelledError("PDF conversion cancelled during model download")
            await dl_task
        finally:
            if not cancel_task.done():
                cancel_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await cancel_task

    async def _process_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            cancel_event = self._cancel_events.get(job_id)
            paths = self._temp_paths.get(job_id)
        if job is None or cancel_event is None or paths is None:
            self._unlink_job_temps(job_id)
            return

        temp_pdf_path, temp_json_path = paths
        try:
            if cancel_event.is_set():
                raise asyncio.CancelledError("PDF conversion cancelled before start")

            info = await asyncio.to_thread(inspect_pdf, temp_pdf_path)
            if cancel_event.is_set():
                raise asyncio.CancelledError("PDF conversion cancelled")

            with self._lock:
                job.page_count = info.page_count
                if info.title:
                    job.title_hint = info.title

            if self.model_manager.model_status() != "ready":
                with self._lock:
                    job.status = "downloading_model"
                    job.stage = "Downloading PDF layout model…"
                    job.progress = 0.02
                await self._await_model_download(cancel_event)

            if cancel_event.is_set():
                raise asyncio.CancelledError("PDF conversion cancelled")

            with self._lock:
                job.status = "running"
                job.stage = f"Converting {info.page_count} pages…"
                job.progress = 0.08

            def _on_progress(event: dict[str, Any]) -> None:
                with self._lock:
                    if cancel_event.is_set() or job.status not in _ACTIVE_IMPORT_STATUSES:
                        return
                    message = str(event.get("message") or "").strip()
                    if message:
                        job.stage = message
                    raw_prog = event.get("progress")
                    if isinstance(raw_prog, (int, float)):
                        job.progress = max(0.0, min(0.95, float(raw_prog)))
                    cur_page = event.get("current_page")
                    if isinstance(cur_page, int) and cur_page >= 0:
                        job.current_page = cur_page
                    tot_pages = event.get("total_pages")
                    if isinstance(tot_pages, int) and tot_pages > 0 and job.page_count is None:
                        job.page_count = tot_pages

            marker_doc = await self._worker_runner(
                temp_pdf_path,
                temp_json_path,
                info.recommended_mode,
                self.model_manager.models_dir,
                _on_progress,
                cancel_event,
            )

            if cancel_event.is_set():
                raise asyncio.CancelledError("PDF conversion cancelled")

            with self._lock:
                job.status = "saving"
                job.stage = "Building clean EPUB…"
                job.progress = 0.94

            def _finalize_save() -> BookRecord:
                parsed = build_parsed_book_from_marker_json(
                    marker_doc,
                    info=info,
                    file_hash=job.file_hash,
                    fallback_title=Path(job.filename).stem or "Untitled",
                )
                library = self._store_getter()
                existing = library.get_book_by_hash(parsed.file_hash)
                if existing is not None:
                    return existing

                raw_stem = Path(job.filename).stem
                cleaned_stem = (
                    sanitize_vault_stem(raw_stem, fallback="")
                    if raw_stem.strip()
                    else ""
                )
                desired_stem = cleaned_stem or parsed.title
                vault_stem = library.resolve_unique_vault_stem(
                    desired_stem,
                    existing_epub_dir=self.config.books_dir,
                )
                dest_epub = self.config.books_dir / f"{vault_stem}.epub"
                write_parsed_book_epub(
                    parsed,
                    dest_epub,
                    source_hash=job.file_hash,
                )
                try:
                    save_result = library.save_book(
                        parsed,
                        epub_path=dest_epub,
                        book_id=uuid.uuid4().hex,
                        vault_stem=vault_stem,
                    )
                except Exception:
                    dest_epub.unlink(missing_ok=True)
                    raise
                if save_result.already_exists:
                    dest_epub.unlink(missing_ok=True)
                return save_result.book

            saved_book = await asyncio.to_thread(_finalize_save)
            with self._lock:
                job.status = "completed"
                job.stage = "Completed"
                job.progress = 1.0
                job.current_page = info.page_count
                job.book = _book_record_to_dict(saved_book)
                job.error = None
        except asyncio.CancelledError:
            with self._lock:
                job.status = "cancelled"
                job.stage = "Cancelled"
                job.error = None
            if not cancel_event.is_set():
                raise
        except Exception as exc:
            with self._lock:
                if cancel_event.is_set():
                    job.status = "cancelled"
                    job.stage = "Cancelled"
                    job.error = None
                else:
                    job.status = "failed"
                    job.stage = "Failed"
                    job.error = str(exc) or "PDF conversion failed"
        finally:
            self._unlink_job_temps(job_id)

    async def shutdown(self) -> None:
        """Cancel active conversion jobs, terminate worker, and remove temp files."""
        with self._lock:
            for job in self._jobs.values():
                if job.status in _ACTIVE_IMPORT_STATUSES:
                    job.status = "cancelled"
                    job.stage = "Cancelled"
            for event in self._cancel_events.values():
                event.set()
            remaining_ids = list(self._temp_paths.keys())
            queue = self._queue
            task = self._worker_task

        if queue is not None and task is not None and not task.done():
            queue.put_nowait(None)

        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
            except TimeoutError:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            except asyncio.CancelledError:
                pass

        for job_id in remaining_ids:
            self._unlink_job_temps(job_id)
        self.cleanup_stale_temp_files()
