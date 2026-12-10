"""FastAPI application factory and HTTP API endpoints for Midnight Radio."""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import subprocess
import sys
import threading
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from midnight_radio.chunker import (
    DEFAULT_CAP_LIMIT,
    DEFAULT_OOV_LIMIT,
    ChunkerConfig,
    LexiconLookup,
    PronunciationStore,
    build_misaki_lexicon_lookup,
    build_pronunciation_prompt,
    chunk_chapter,
    is_playable,
    sanitize_filename_stem,
    scan_chapters_pronunciations,
)
from midnight_radio.config import (
    MAX_SPEED,
    MIN_SPEED,
    AppConfig,
    UserSettingsStore,
    sanitize_vault_stem,
    seed_vault_files,
)
from midnight_radio.models import BookRecord, ChapterSummary, Chunk, ReadingState
from midnight_radio.parsers import BookParseError, BookParser, EpubParser, PdfModelManager
from midnight_radio.pdf_import import PdfImportService
from midnight_radio.storage import BookNotFoundError, LibraryStore
from midnight_radio.tts import (
    VOICE_SAMPLE_SPEED,
    VOICE_SAMPLE_TEXT,
    InvalidSpeechTextError,
    InvalidSpeedError,
    InvalidVoiceError,
    KokoroEngine,
    ModelNotReadyError,
    SynthesisCancelledError,
    TTSEngine,
    TTSService,
    VoiceValidatingEngine,
    find_voice_sample_file,
    is_british_voice,
    validate_speed,
    validate_voice_spec,
)
from midnight_radio.vault_sync import (
    GitCommandRunner,
    VaultSyncError,
    is_vault_git_enabled,
    run_git_command,
    scan_vault_books,
    sync_vault_repo,
)

_PLACEHOLDER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Midnight Radio</title>
</head>
<body>
  <main>
    <h1>Midnight Radio</h1>
    <p>TTS API server is running. Web UI assets will live in <code>/static</code>.</p>
  </main>
</body>
</html>
"""

_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024
_CHAPTER_CHUNK_CACHE_SIZE = 16

_ChapterChunkCacheKey = tuple[int, str, int, int, int]


@dataclass(frozen=True)
class _CachedChapterChunks:
    vault_stem: str
    chunks: tuple[Chunk, ...]


class _ChapterChunkCache:
    """Thread-safe bounded LRU cache for derived chapter chunks."""

    def __init__(self, max_entries: int = _CHAPTER_CHUNK_CACHE_SIZE) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be > 0")
        self._max_entries = max_entries
        self._entries: OrderedDict[_ChapterChunkCacheKey, _CachedChapterChunks] = OrderedDict()
        self._generation = 0
        self._lock = threading.Lock()

    def generation(self) -> int:
        with self._lock:
            return self._generation

    def get(self, key: _ChapterChunkCacheKey) -> _CachedChapterChunks | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            return entry

    def put(
        self,
        key: _ChapterChunkCacheKey,
        value: _CachedChapterChunks,
        *,
        expected_generation: int | None = None,
    ) -> None:
        with self._lock:
            if expected_generation is not None and self._generation != expected_generation:
                return
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def invalidate_book(self, book_id: str) -> None:
        with self._lock:
            self._generation += 1
            stale_keys = [key for key in self._entries if key[1] == book_id]
            for key in stale_keys:
                del self._entries[key]

    def clear(self) -> None:
        with self._lock:
            self._generation += 1
            self._entries.clear()


class _OptionalStaticFiles(StaticFiles):
    """StaticFiles mount that serves 404 cleanly if the web directory does not exist yet."""

    async def check_config(self) -> None:
        return

    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


class ProgressUpdateRequest(BaseModel):
    """Request payload for saving offset-stable reading progress."""

    chapter_index: int = Field(ge=0)
    paragraph_index: int = Field(ge=0)
    char_offset: int = Field(ge=0)
    voice: str = Field(min_length=1)
    speed: float = Field(ge=MIN_SPEED, le=MAX_SPEED)

    @field_validator("voice")
    @classmethod
    def _validate_voice(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("voice must not be empty")
        return cleaned

    @field_validator("speed")
    @classmethod
    def _validate_speed(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("speed must be a finite number")
        return float(value)


def _book_to_dict(book: BookRecord) -> dict[str, Any]:
    return {
        "id": book.id,
        "title": book.title,
        "author": book.author,
        "file_hash": book.file_hash,
        "vault_stem": book.vault_stem,
        "chapter_count": book.chapter_count,
        "created_at": book.created_at,
    }


def _chapter_summary_to_dict(summary: ChapterSummary) -> dict[str, Any]:
    return {
        "chapter_index": summary.chapter_index,
        "title": summary.title,
        "paragraph_count": summary.paragraph_count,
    }


def _reading_state_to_dict(state: ReadingState) -> dict[str, Any]:
    return {
        "book_id": state.book_id,
        "chapter_index": state.chapter_index,
        "paragraph_index": state.paragraph_index,
        "char_offset": state.char_offset,
        "voice": state.voice,
        "speed": state.speed,
        "updated_at": state.updated_at,
    }


def _get_store(app: FastAPI) -> LibraryStore:
    existing = getattr(app.state, "store", None)
    if existing is not None:
        return existing
    cfg: AppConfig = app.state.config
    cfg.ensure_dirs()
    created = LibraryStore(cfg.db_path)
    app.state.store = created
    return created


def _open_folder_in_os(path: Path) -> None:
    resolved = path.resolve()
    if sys.platform == "win32":
        os.startfile(str(resolved))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.run(["open", str(resolved)], check=True)
    else:
        subprocess.run(["xdg-open", str(resolved)], check=True)


def create_app(
    config: AppConfig | None = None,
    *,
    store: LibraryStore | None = None,
    parser: BookParser | None = None,
    engine: TTSEngine | None = None,
    tts_service: TTSService | None = None,
    pdf_model_manager: PdfModelManager | None = None,
    pdf_import_service: PdfImportService | None = None,
    pronunciation_store: PronunciationStore | None = None,
    user_settings_store: UserSettingsStore | None = None,
    folder_opener: Callable[[Path], None] | None = None,
    git_runner: GitCommandRunner | None = None,
    lexicon_lookup_factory: Callable[[bool], LexiconLookup] | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    """Construct and wire the FastAPI application without eager disk writes on import."""
    resolved_config = config or AppConfig.from_env()
    resolved_parser: BookParser = parser or EpubParser()
    if tts_service is not None:
        resolved_tts_service = tts_service
    else:
        resolved_engine = engine or KokoroEngine(models_dir=resolved_config.models_dir)
        resolved_tts_service = TTSService(
            resolved_engine,
            cache_size=resolved_config.audio_cache_size,
        )
    resolved_pronunciations = pronunciation_store or PronunciationStore(
        global_path=resolved_config.global_phonemes_path,
        books_dir=resolved_config.books_dir,
    )
    resolved_user_settings = user_settings_store or UserSettingsStore(
        resolved_config.settings_path
    )
    resolved_folder_opener = folder_opener or _open_folder_in_os
    resolved_git_runner: GitCommandRunner = git_runner or run_git_command
    vault_sync_lock = asyncio.Lock()
    vault_scan_lock = asyncio.Lock()
    resolved_lexicon_factory: Callable[[bool], LexiconLookup] = (
        lexicon_lookup_factory
        if lexicon_lookup_factory is not None
        else (lambda british: build_misaki_lexicon_lookup(british=british))
    )
    lexicon_cache: dict[bool, LexiconLookup] = {}
    lexicon_lock = threading.Lock()

    def _get_lexicon_lookup(british: bool) -> LexiconLookup:
        cached = lexicon_cache.get(british)
        if cached is not None:
            return cached
        with lexicon_lock:
            cached = lexicon_cache.get(british)
            if cached is None:
                cached = resolved_lexicon_factory(british)
                lexicon_cache[british] = cached
            return cached

    resolved_static_dir = static_dir or (Path(__file__).resolve().parent / "web")
    chapter_chunk_cache = _ChapterChunkCache(max_entries=_CHAPTER_CHUNK_CACHE_SIZE)
    resolved_pdf_model_manager = pdf_model_manager or PdfModelManager(
        resolved_config.pdf_models_dir
    )
    resolved_pdf_import_service = pdf_import_service or PdfImportService(
        resolved_config,
        store_getter=lambda: _get_store(app),
        model_manager=resolved_pdf_model_manager,
    )

    def _resolve_chunker_config(
        *,
        target_chars: int | None = None,
        max_chars: int | None = None,
    ) -> ChunkerConfig:
        return resolved_user_settings.resolve_chunker_config(
            resolved_config.chunker_config,
            target_chars=target_chars,
            max_chars=max_chars,
        )

    async def _get_cached_chapter_chunks(
        library: LibraryStore,
        book_id: str,
        chapter_index: int,
        chunker_cfg: ChunkerConfig,
    ) -> _CachedChapterChunks:
        cache_key: _ChapterChunkCacheKey = (
            id(library),
            book_id,
            chapter_index,
            chunker_cfg.target_chars,
            chunker_cfg.max_chars,
        )
        cached = chapter_chunk_cache.get(cache_key)
        if cached is not None:
            return cached

        gen = chapter_chunk_cache.generation()

        def _load_and_chunk() -> _CachedChapterChunks:
            book = library.get_book(book_id)
            if book is None:
                raise HTTPException(status_code=404, detail="Book not found")
            chapter = library.get_chapter(book_id, chapter_index)
            if chapter is None:
                raise HTTPException(status_code=404, detail="Chapter not found")
            computed = tuple(chunk_chapter(chapter.paragraphs, config=chunker_cfg))
            return _CachedChapterChunks(vault_stem=book.vault_stem, chunks=computed)

        entry = await asyncio.to_thread(_load_and_chunk)
        chapter_chunk_cache.put(cache_key, entry, expected_generation=gen)
        return entry

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        resolved_config.ensure_dirs()
        resolved_pdf_import_service.cleanup_stale_temp_files()
        library = _get_store(application)
        if resolved_config.books_dir.is_dir():
            await asyncio.to_thread(
                scan_vault_books,
                resolved_config.books_dir,
                store=library,
                parser=resolved_parser,
            )
        try:
            yield
        finally:
            await resolved_pdf_import_service.shutdown()
            await resolved_pdf_model_manager.shutdown()
            await resolved_tts_service.shutdown()

    app = FastAPI(title="Midnight Radio", version="0.1.0", lifespan=lifespan)
    app.state.config = resolved_config
    app.state.store = store
    app.state.parser = resolved_parser
    app.state.tts_service = resolved_tts_service
    app.state.pdf_model_manager = resolved_pdf_model_manager
    app.state.pdf_import_service = resolved_pdf_import_service
    app.state.pronunciation_store = resolved_pronunciations
    app.state.user_settings_store = resolved_user_settings
    app.state.folder_opener = resolved_folder_opener
    app.state.git_runner = resolved_git_runner
    app.state.lexicon_lookup_factory = resolved_lexicon_factory
    app.state.static_dir = resolved_static_dir
    app.state.chapter_chunk_cache = chapter_chunk_cache

    app.mount(
        "/static",
        _OptionalStaticFiles(directory=str(resolved_static_dir), check_dir=False),
        name="static",
    )

    @app.get("/", response_model=None)
    async def get_root() -> Response:
        index_path = resolved_static_dir / "index.html"
        if index_path.is_file():
            return FileResponse(index_path, headers={"Cache-Control": "no-cache"})
        return HTMLResponse(_PLACEHOLDER_HTML, headers={"Cache-Control": "no-cache"})

    @app.get("/api/health")
    async def get_health() -> dict[str, Any]:
        return {
            **resolved_tts_service.health_info(),
            "vault_git_enabled": is_vault_git_enabled(resolved_config.vault_dir),
        }

    @app.post("/api/models/download")
    async def post_models_download() -> JSONResponse:
        result = await resolved_tts_service.start_model_download()
        status_code = 200 if result["status"] == "ready" else 202
        return JSONResponse(content=result, status_code=status_code)

    @app.post("/api/system/open-vault")
    async def post_open_vault() -> dict[str, str]:
        try:
            resolved_path = seed_vault_files(resolved_config)
            await asyncio.to_thread(resolved_folder_opener, resolved_path)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to open vault folder: {exc}",
            ) from exc
        return {"path": str(resolved_path)}

    @app.post("/api/system/scan-vault")
    async def post_scan_vault() -> dict[str, int]:
        library = _get_store(app)
        async with vault_scan_lock:
            result = await asyncio.to_thread(
                scan_vault_books,
                resolved_config.books_dir,
                store=library,
                parser=resolved_parser,
            )
        return result.to_dict()

    @app.post("/api/system/sync-vault")
    async def post_sync_vault() -> dict[str, str]:
        if vault_sync_lock.locked():
            raise HTTPException(
                status_code=409,
                detail="Vault sync is already in progress",
            )
        async with vault_sync_lock:
            try:
                result = await asyncio.to_thread(
                    sync_vault_repo,
                    resolved_config.vault_dir,
                    git_runner=resolved_git_runner,
                )
            except VaultSyncError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        return result.to_dict()

    @app.get("/api/voices")
    async def get_voices() -> list[dict[str, str]]:
        voices = [voice.to_dict() for voice in resolved_tts_service.list_voices()]
        seen_ids = {voice["id"] for voice in voices}
        for custom in resolved_user_settings.list_custom_voices():
            item = custom.to_dict()
            if item["id"] not in seen_ids:
                voices.append(item)
                seen_ids.add(item["id"])
        return voices

    @app.get("/api/voices/sample", response_model=None)
    async def get_voice_sample(
        request: Request,
        voice: str | None = None,
    ) -> Response:
        cleaned_voice = (voice or "").strip()
        if not cleaned_voice:
            raise HTTPException(status_code=400, detail="voice must not be empty")

        if isinstance(resolved_tts_service.engine, VoiceValidatingEngine):
            try:
                resolved_tts_service.engine.validate_voice(cleaned_voice)
            except InvalidVoiceError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            voices = resolved_tts_service.list_voices()
            if voices and cleaned_voice not in {item.id for item in voices}:
                raise HTTPException(status_code=400, detail=f"Unsupported voice ID: {voice!r}")

        sample_hit = find_voice_sample_file(resolved_static_dir / "samples", cleaned_voice)
        if sample_hit is not None:
            sample_path, media_type = sample_hit
            return FileResponse(
                sample_path,
                media_type=media_type,
                headers={"Cache-Control": "public, max-age=86400"},
            )

        try:
            wav_bytes, sample_rate = await resolved_tts_service.synthesize(
                VOICE_SAMPLE_TEXT,
                cleaned_voice,
                VOICE_SAMPLE_SPEED,
                is_cancelled=request.is_disconnected,
            )
        except SynthesisCancelledError:
            return Response(status_code=499)
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (InvalidVoiceError, InvalidSpeedError, InvalidSpeechTextError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "Cache-Control": "no-store",
                "X-Sample-Rate": str(sample_rate),
            },
        )

    @app.get("/api/books")
    async def get_books() -> list[dict[str, Any]]:
        library = _get_store(app)
        return [
            {
                **_book_to_dict(entry.book),
                "reading_state": (
                    _reading_state_to_dict(entry.reading_state)
                    if entry.reading_state is not None
                    else None
                ),
            }
            for entry in library.list_books()
        ]

    @app.get("/api/imports")
    async def get_imports() -> dict[str, Any]:
        return {
            "jobs": resolved_pdf_import_service.list_jobs(),
            "active_count": resolved_pdf_import_service.active_job_count(),
            "pdf_model": resolved_pdf_model_manager.health_info(),
        }

    @app.post("/api/imports/models/download")
    async def post_imports_models_download() -> JSONResponse:
        result = await resolved_pdf_model_manager.start_download()
        status_code = 200 if result["status"] == "ready" else 202
        return JSONResponse(content=result, status_code=status_code)

    @app.delete("/api/imports/{job_id}")
    async def delete_import_job(job_id: str) -> Response:
        job_dict, dismissed = resolved_pdf_import_service.cancel_or_dismiss(job_id)
        if job_dict is None:
            raise HTTPException(status_code=404, detail="Import job not found")
        if dismissed:
            return Response(status_code=204)
        return JSONResponse(status_code=200, content={"job": job_dict})

    @app.post("/api/books")
    async def post_book(file: UploadFile = File(...)) -> JSONResponse:  # noqa: B008
        suffix = Path(file.filename).suffix.lower() if file.filename else ".epub"
        if suffix not in {".epub", ".pdf"}:
            await file.close()
            raise HTTPException(
                status_code=400,
                detail="Uploaded file must have a .epub or .pdf extension",
            )

        library = _get_store(app)

        if suffix == ".pdf":
            resolved_config.temp_dir.mkdir(parents=True, exist_ok=True)
            tmp_pdf = resolved_config.temp_dir / f"import-{uuid.uuid4().hex}.pdf"
            head_bytes = bytearray()
            total_bytes = 0
            hasher = hashlib.sha256()
            try:
                with tmp_pdf.open("wb") as out_file:
                    while chunk := await file.read(_UPLOAD_READ_CHUNK_BYTES):
                        if len(head_bytes) < 1024:
                            need = 1024 - len(head_bytes)
                            head_bytes.extend(chunk[:need])
                        total_bytes += len(chunk)
                        hasher.update(chunk)
                        out_file.write(chunk)
                    out_file.flush()
            except Exception:
                tmp_pdf.unlink(missing_ok=True)
                raise
            finally:
                await file.close()

            if total_bytes == 0:
                tmp_pdf.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail="Uploaded PDF file is empty")
            if b"%PDF-" not in bytes(head_bytes):
                tmp_pdf.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF")

            upload_hash = hasher.hexdigest()
            try:
                existing_by_upload_hash = await asyncio.to_thread(
                    library.get_book_by_hash,
                    upload_hash,
                )
            except Exception:
                tmp_pdf.unlink(missing_ok=True)
                raise

            if existing_by_upload_hash is not None:
                tmp_pdf.unlink(missing_ok=True)
                return JSONResponse(
                    status_code=200,
                    content={
                        "book": _book_to_dict(existing_by_upload_hash),
                        "already_exists": True,
                    },
                )

            job, already_queued = resolved_pdf_import_service.enqueue(
                tmp_pdf,
                filename=file.filename or "document.pdf",
                file_hash=upload_hash,
            )
            return JSONResponse(
                status_code=202,
                content={
                    "job": job.to_dict(),
                    "already_exists": False,
                    "already_queued": already_queued,
                },
            )

        resolved_config.books_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = resolved_config.books_dir / f".upload-{uuid.uuid4().hex}.epub.tmp"

        try:
            total_bytes = 0
            hasher = hashlib.sha256()
            with tmp_path.open("wb") as out_file:
                while chunk := await file.read(_UPLOAD_READ_CHUNK_BYTES):
                    total_bytes += len(chunk)
                    hasher.update(chunk)
                    out_file.write(chunk)
                out_file.flush()
        finally:
            await file.close()

        if total_bytes == 0:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded EPUB file is empty")

        upload_hash = hasher.hexdigest()
        try:
            existing_by_upload_hash = await asyncio.to_thread(
                library.get_book_by_hash,
                upload_hash,
            )
            if existing_by_upload_hash is not None:
                tmp_path.unlink(missing_ok=True)
                return JSONResponse(
                    status_code=200,
                    content={
                        "book": _book_to_dict(existing_by_upload_hash),
                        "already_exists": True,
                    },
                )
            parsed = await asyncio.to_thread(resolved_parser.parse, tmp_path)
        except BookParseError as exc:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        existing = library.get_book_by_hash(parsed.file_hash)
        if existing is not None:
            tmp_path.unlink(missing_ok=True)
            return JSONResponse(
                status_code=200,
                content={"book": _book_to_dict(existing), "already_exists": True},
            )

        raw_filename_stem = Path(file.filename).stem if file.filename else ""
        cleaned_filename_stem = (
            sanitize_vault_stem(raw_filename_stem, fallback="")
            if raw_filename_stem.strip()
            else ""
        )
        desired_stem = cleaned_filename_stem or parsed.title
        vault_stem = library.resolve_unique_vault_stem(
            desired_stem,
            existing_epub_dir=resolved_config.books_dir,
        )
        book_id = uuid.uuid4().hex
        dest_path = resolved_config.books_dir / f"{vault_stem}.epub"
        try:
            os.replace(tmp_path, dest_path)
            save_result = library.save_book(
                parsed,
                epub_path=dest_path,
                book_id=book_id,
                vault_stem=vault_stem,
            )
        except Exception:
            tmp_path.unlink(missing_ok=True)
            dest_path.unlink(missing_ok=True)
            raise

        if save_result.already_exists:
            dest_path.unlink(missing_ok=True)
            return JSONResponse(
                status_code=200,
                content={"book": _book_to_dict(save_result.book), "already_exists": True},
            )

        return JSONResponse(
            status_code=201,
            content={"book": _book_to_dict(save_result.book), "already_exists": False},
        )

    @app.delete("/api/books/{book_id}", status_code=204)
    async def delete_book(book_id: str) -> Response:
        library = _get_store(app)
        deleted = library.delete_book(book_id, delete_file=True)
        chapter_chunk_cache.invalidate_book(book_id)
        if deleted is None:
            raise HTTPException(status_code=404, detail="Book not found")
        if deleted.vault_stem:
            clean_stem = sanitize_vault_stem(deleted.vault_stem)
            (resolved_config.books_dir / f"{clean_stem}.epub").unlink(missing_ok=True)
        return Response(status_code=204)

    @app.get("/api/books/{book_id}")
    async def get_book_detail(book_id: str) -> dict[str, Any]:
        library = _get_store(app)
        book = library.get_book(book_id)
        if book is None:
            raise HTTPException(status_code=404, detail="Book not found")
        chapters = library.list_chapters(book_id)
        reading_state = library.get_reading_state(book_id)
        return {
            "book": _book_to_dict(book),
            "chapters": [_chapter_summary_to_dict(ch) for ch in chapters],
            "reading_state": (
                _reading_state_to_dict(reading_state) if reading_state is not None else None
            ),
            "chunker_config": _resolve_chunker_config().to_dict(),
        }

    @app.get("/api/books/{book_id}/chapters/{chapter_index}")
    async def get_chapter_chunks(
        book_id: str,
        chapter_index: int,
        target_chars: int | None = None,
        max_chars: int | None = None,
    ) -> list[dict[str, Any]]:
        try:
            chunker_cfg = _resolve_chunker_config(
                target_chars=target_chars,
                max_chars=max_chars,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        library = _get_store(app)
        entry = await _get_cached_chapter_chunks(
            library,
            book_id,
            chapter_index,
            chunker_cfg,
        )
        return [chunk.to_api_dict() for chunk in entry.chunks]

    @app.put("/api/books/{book_id}/progress")
    async def put_book_progress(
        book_id: str,
        payload: ProgressUpdateRequest,
    ) -> dict[str, Any]:
        library = _get_store(app)
        book = library.get_book(book_id)
        if book is None:
            raise HTTPException(status_code=404, detail="Book not found")
        if book.chapter_count > 0 and payload.chapter_index >= book.chapter_count:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"chapter_index {payload.chapter_index} out of range "
                    f"for book with {book.chapter_count} chapter(s)"
                ),
            )

        try:
            state = library.upsert_reading_state(
                book_id,
                chapter_index=payload.chapter_index,
                paragraph_index=payload.paragraph_index,
                char_offset=payload.char_offset,
                voice=payload.voice,
                speed=payload.speed,
            )
        except BookNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return _reading_state_to_dict(state)

    @app.get("/api/books/{book_id}/pronunciation-prompt")
    async def get_pronunciation_prompt(
        book_id: str,
        oov_limit: Annotated[int, Query(ge=1, le=1000)] = DEFAULT_OOV_LIMIT,
        cap_limit: Annotated[int, Query(ge=0, le=1000)] = DEFAULT_CAP_LIMIT,
        voice: str | None = None,
    ) -> Response:
        if voice is not None:
            try:
                validate_voice_spec(voice)
            except InvalidVoiceError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        library = _get_store(app)
        book = library.get_book(book_id)
        if book is None:
            raise HTTPException(status_code=404, detail="Book not found")

        if voice is not None:
            british = is_british_voice(voice)
        else:
            reading_state = library.get_reading_state(book_id)
            if reading_state is not None:
                try:
                    british = is_british_voice(reading_state.voice)
                except InvalidVoiceError:
                    british = is_british_voice(resolved_config.default_voice)
            else:
                british = is_british_voice(resolved_config.default_voice)

        def _generate_prompt() -> str:
            chapters = library.get_chapters(book_id)
            lookup = _get_lexicon_lookup(british)
            report = scan_chapters_pronunciations(
                chapters,
                book_title=book.title,
                book_author=book.author,
                book_id=book.id,
                vault_stem=book.vault_stem,
                oov_limit=oov_limit,
                cap_limit=cap_limit,
                british=british,
                lexicon_lookup=lookup,
            )
            return build_pronunciation_prompt(report, vault_stem=book.vault_stem)

        prompt_text = await asyncio.to_thread(_generate_prompt)
        filename = f"{sanitize_filename_stem(book.title)}_pronunciation_prompt.txt"
        return Response(
            content=prompt_text.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )

    @app.put("/api/books/{book_id}/pronunciations")
    async def put_book_pronunciations(
        book_id: str,
        request: Request,
    ) -> dict[str, Any]:
        library = _get_store(app)
        book = library.get_book(book_id)
        if book is None:
            raise HTTPException(status_code=404, detail="Book not found")

        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Request body must be valid JSON") from exc

        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=400,
                detail="Pronunciation overrides must be a JSON object",
            )

        try:
            saved = resolved_pronunciations.save_book_overrides(
                book.vault_stem,
                payload,
                book_title=book.title,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "book_id": book_id,
            "vault_stem": book.vault_stem,
            "count": len(saved),
            "overrides": saved,
        }

    @app.get("/api/books/{book_id}/chapters/{chapter_index}/chunks/{seq}/audio")
    async def get_chunk_audio(
        request: Request,
        book_id: str,
        chapter_index: int,
        seq: int,
        voice: str | None = None,
        speed: float | None = None,
        target_chars: int | None = None,
        max_chars: int | None = None,
    ) -> Response:
        try:
            chunker_cfg = _resolve_chunker_config(
                target_chars=target_chars,
                max_chars=max_chars,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved_voice = (voice if voice is not None else resolved_config.default_voice).strip()
        if not resolved_voice:
            raise HTTPException(status_code=400, detail="voice must not be empty")

        raw_speed = resolved_config.default_speed if speed is None else speed
        try:
            resolved_speed = validate_speed(raw_speed)
        except InvalidSpeedError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        library = _get_store(app)
        entry = await _get_cached_chapter_chunks(
            library,
            book_id,
            chapter_index,
            chunker_cfg,
        )
        chunks = entry.chunks
        if seq < 0 or seq >= len(chunks):
            raise HTTPException(status_code=404, detail="Chunk not found")

        chunk = chunks[seq]
        if not chunk.playable or not chunk.tts_text:
            raise HTTPException(status_code=400, detail="Non-playable chunk cannot be synthesized")

        speech_text = resolved_pronunciations.apply(
            chunk.tts_text,
            vault_stem=entry.vault_stem,
        )
        if not is_playable(speech_text):
            speech_text = chunk.tts_text

        try:
            wav_bytes, sample_rate = await resolved_tts_service.synthesize(
                speech_text,
                resolved_voice,
                resolved_speed,
                is_cancelled=request.is_disconnected,
            )
        except SynthesisCancelledError:
            return Response(status_code=499)
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (InvalidVoiceError, InvalidSpeedError, InvalidSpeechTextError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "Cache-Control": "no-store",
                "X-Sample-Rate": str(sample_rate),
            },
        )

    return app


app = create_app()
