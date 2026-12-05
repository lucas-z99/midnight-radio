# AGENTS.md

Local offline **EPUB TTS Book Reader** powered by **Kokoro-82M (`kokoro-onnx`)**, built with **Python (FastAPI)** and a zero-build **Vanilla HTML/CSS/ES Modules** web UI.

Read [DESIGN.md](./DESIGN.md) for component specs, API contracts, and the phased roadmap before implementing a phase.

## Commands

All Python tooling runs through `uv` (Python 3.12):

```powershell
uv sync
uv run uvicorn midnight_radio.main:app --reload
uv run pytest
uv run ruff check src tests
```

## Layout

- `src/midnight_radio/parsers/` — `BookParser` implementations (`epub.py` now; PDF later).
- `src/midnight_radio/chunker/` — Runtime `ChunkerConfig`, speech normalizer, packed chunker, and `bench.py`.
- `src/midnight_radio/tts/` — `TTSEngine` protocol, `kokoro.py` adapter, and in-memory LRU `service.py`.
- `src/midnight_radio/storage/` — SQLite persistence (cleaned paragraphs + offset-based bookmarks).
- `src/midnight_radio/web/` — Static HTML/CSS/ES Modules served directly by FastAPI.
- `tests/` — Offline unit and FastAPI integration tests.
- `data/` — Runtime storage (`library.db`, `books/`, `models/`). Keep gitignored.

## Non-Negotiable Rules

1. **No audio on disk**: Keep synthesized audio strictly in bounded in-memory caches (server LRU + revoked browser `Blob` URLs).
2. **Swappable seams**: Keep `BookParser` and `TTSEngine` cleanly decoupled so PDF and other engines plug in later.
3. **Dynamic chunking**: Store cleaned paragraphs, not frozen chunks; compute chunks on demand via injected `ChunkerConfig`, never cross paragraph boundaries, and never send non-playable divider chunks to Kokoro.
4. **Zero-build frontend**: Vanilla HTML/CSS/ES modules only — do not add Node, npm, Vite, or React.
5. **CPU-first, English-first v1**: Default to `onnxruntime` CPU execution and Windows-friendly Python dependencies (no manual `espeak-ng` install).
6. **Offline-safe tests & tight scope**: Always mock `TTSEngine` in `pytest` (never download weights or run real ONNX inference in automated tests), prioritize unit tests on pure parsing/chunking/LRU logic, and only build what belongs to the current phase in `DESIGN.md`.
