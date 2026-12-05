# Midnight Radio — Design Document

A local, offline-first **EPUB TTS Book Reader** powered by **Kokoro-82M** (ONNX), served as a single-process **FastAPI + Vanilla Web UI** application.

---

## 1. Goals & Scope

### v1 Goals
- Import local `.epub` files into a persistent personal library.
- Extract clean, chapter-structured readable text (deferring PDF to v2 behind a shared parser interface).
- Stream natural English speech locally on CPU via **Kokoro-82M (`kokoro-onnx`)** with zero audio files written to disk.
- Provide a distraction-free late-night web reader with **chunk-level highlighting**, **click-to-jump**, **voice & speed controls**, **keyboard shortcuts**, and a **sleep timer**.
- Persist library entries and per-book reading position/preferences across sessions.

### Non-Goals (v1)
- PDF ingestion (planned for v2 via the same `BookParser` protocol).
- Disk caching or offline audiobook export (M4B/MP3).
- Word-level ("karaoke") timestamp sync.
- Multi-language G2P pipelines (English-first in v1; `en-us` / `en-gb`).
- Multi-user auth, cloud sync, or external frontend build tooling (no Node/npm).
- Theme/typography customization panel (ships with a single low-glare dark "midnight" theme in v1).

---

## 2. Key Architectural Trade-offs

| Area | Decision | Rationale |
|---|---|---|
| **Stack** | Python (FastAPI) + Vanilla HTML/CSS/ES Modules | Best local TTS/EPUB ecosystem; single command to run; zero JS build step. |
| **TTS Engine** | `kokoro-onnx` (Kokoro-82M) behind a `TTSEngine` protocol | Fast CPU inference (faster than real-time), ~300 MB footprint, natural English cadence, faithful word-for-word output, Apache 2.0. Swappable later. |
| **Compute & Env** | CPU-first `onnxruntime`, managed with `uv` | Zero Windows CUDA friction out of the box; execution provider stays configurable for optional GPU acceleration later. |
| **Audio Caching** | In-memory only (bounded LRU + lookahead prefetch) | Zero disk bloat; prefetching `N+1` / `N+2` keeps playback gapless while a small recent window keeps short rewinds instant. |
| **Chunking ("Parser")** | Runtime `ChunkerConfig(target_chars, max_chars)` applied on demand to stored paragraphs (never crossing paragraphs) | Balances prosody, latency, and highlight comfort while staying safely below Kokoro's ~510 phoneme-token ceiling; configurable at runtime (env/config/query) and testable without re-importing books. |
| **Text Sync** | Chunk-level highlight + click-to-jump | Exact 1:1 correspondence between synthesized audio chunks and highlighted DOM spans; avoids fragile phoneme-to-word alignment. |
| **Persistence** | SQLite (`data/library.db`) + stored `.epub` files (`data/books/`) | Lightweight, zero-service local persistence for books, extracted structure/metadata, and resume state. |

---

## 3. System Architecture

```text
Browser (Vanilla HTML/CSS/ES Modules)
  │  • Library & EPUB upload
  │  • Reader view (chunk spans, active highlight, auto-scroll)
  │  • Audio player + lookahead queue + sleep timer + shortcuts
  │
  ▼  HTTP / REST (same origin)
FastAPI Server (single process via uv/uvicorn)
  ├── BookParser (EPUBParser now; PDFParser later)
  │     └── Unpack EPUB -> Spine/TOC -> Clean Chapters & Paragraphs
  ├── TextChunker
  │     └── Normalize -> Sentence Split -> Pack(ChunkerConfig) [on demand]
  ├── TTSService
  │     ├── TTSEngine protocol (KokoroEngine | FakeEngine for tests)
  │     └── In-memory LRU AudioCache + single-worker synthesis queue
  └── LibraryStore (SQLite)
        └── Books, Cleaned Chapters/Paragraphs, Reading Progress & Preferences
```

---

## 4. Core Components

### 4.1 Book Ingestion (`parsers/`)
Define a `BookParser` protocol so PDF or other formats plug into the exact same pipeline later:

```python
class BookParser(Protocol):
    def parse(self, path: Path) -> ParsedBook: ...
```

**EPUB Pipeline (`EpubParser`)**:
1. Open archive via `ebooklib` and walk the **spine** in reading order (falling back to TOC order only for labels).
2. Map TOC titles to spine items so chapters get human-readable titles (`Chapter 1`, etc.); skip empty/nav-only documents (`nav`, `toc`, cover-only image pages).
3. Parse each XHTML document with `BeautifulSoup` (`lxml`):
   - Drop `<script>`, `<style>`, `<nav>`, page-number spans (`epub:type="pagebreak"`), and superscript footnote markers (`<sup>` links) from spoken text.
   - Extract leaf-block elements (`h1`–`h6`, `p`, `blockquote`, `li`) top-down in document order as `Paragraph(index, kind, text)`: when a `blockquote` or `li` contains child block elements (e.g., `<blockquote><p>...</p></blockquote>`, `<li><p>...</p></li>`), emit only the leaf children inheriting the parent's `kind` rather than double-extracting both parent and child.
   - If a spine XHTML document yields zero standard block tags (`h1`–`h6`, `p`, `blockquote`, `li`), fall back to extracting non-empty text blocks from `<div>`/`<body>` (splitting on `<br>` breaks) so older EPUBs do not appear empty.
4. Extract cover metadata (title, author, optional cover thumbnail bytes) and compute a content hash to avoid duplicate imports.

### 4.2 Text Normalization & Packed Chunking (`chunker/`)
This is the bridge between clean book text and Kokoro's synthesis sweet spot.

- **Dual representation & playability per chunk**:
  - `display_text`: clean text rendered in the reader UI.
  - `tts_text`: speech-normalized text sent to Kokoro (e.g., normalizing smart quotes and em-dashes `—` → `, `, collapsing whitespace, handling heading cues).
  - `playable`: boolean (`True` iff `tts_text` contains at least one alphanumeric character after normalization). Punctuation-only scene breaks (`* * *`, `***`, `—`, `• • •`, `❦`) are preserved with `playable = False` and `tts_text = ""` so they render as visual dividers in the reader without ever being sent to Kokoro.

**Runtime Chunker Configuration (`chunker/config.py`)**:
Chunk lengths are **runtime configuration**, never frozen into the database or hardcoded in the packer:
- `ChunkerConfig(target_chars: int, max_chars: int)` dataclass injected into `chunk_chapter(paragraphs, config)` so unit tests, CLI benchmarks, and live API requests can override sizes cleanly.
- Defaults (`DEFAULT_TARGET_CHUNK_CHARS = 350`, `DEFAULT_MAX_CHUNK_CHARS = 450`) can be overridden at runtime via environment variables (`MIDNIGHT_TARGET_CHUNK_CHARS`, `MIDNIGHT_MAX_CHUNK_CHARS`) or per-request query params for A/B testing.
- `target_chars` is a tunable UX/prosody preference (pacing, latency, highlight size); `max_chars` is a defensive split ceiling meant to keep chunks below Kokoro's actual **~510 phoneme-token** limit.

**Packed Chunking Rules**:
1. **Never cross paragraph boundaries** — headings and paragraphs remain visually and rhythmically distinct.
2. **Sentence segmentation**: split each paragraph into sentences using abbreviation-aware rules (preserving `Mr.`, `Mrs.`, `Ms.`, `Dr.`, `Prof.`, `St.`, `U.S.`, `e.g.`, `i.e.`, decimals, ellipses `...`, and closing quotes `."` / `?"` / `!"`).
3. **Packing**: accumulate consecutive sentences within the same paragraph until adding the next sentence would exceed `config.target_chars`.
   - Always emit at least one sentence per chunk unless a single sentence exceeds `config.max_chars`.
4. **Hard cap splitting (`config.max_chars`)**: if a single sentence exceeds `config.max_chars`, split recursively at the nearest clause boundary (`;`, `:`, `—`, `,`) near the midpoint, with whitespace split as a final fallback.
5. **Offset-stable addressing & bookmark resolution**: every chunk carries `(seq, paragraph_index, char_start, char_end)` relative to its paragraph. Bookmarks persist `(chapter_index, paragraph_index, char_offset)` so changing `ChunkerConfig` at runtime still resumes without re-importing the book. On chapter load, select the chunk in `paragraph_index` satisfying `char_start <= char_offset < char_end` (falling back to the first chunk in or after `paragraph_index`); if that chunk has `playable == False`, advance to the next `playable` chunk in the chapter (or the last `playable` chunk if none remain).

**Empirical Tuning (`chunker/bench.py`)**:
Include a lightweight CLI utility (`uv run python -m midnight_radio.chunker.bench <book.epub>`) to test candidate `(target_chars, max_chars)` pairs against real chapters — reporting chunk count, length distribution, actual Kokoro phoneme lengths (flagging anything near 510), synthesis latency, and optional temp WAV samples for side-by-side listening.

### 4.3 TTS Engine & In-Memory Streaming (`tts/`)

**Engine Protocol**:
```python
class TTSEngine(Protocol):
    def list_voices(self) -> list[VoiceInfo]: ...
    def synthesize(self, text: str, voice: str, speed: float) -> tuple[bytes, int]:
        """Return (wav_bytes, sample_rate)."""
```

**Kokoro Implementation (`KokoroEngine`)**:
- Pin **Python 3.12** (`requires-python = ">=3.12,<3.13"`) and declare the `en_core_web_sm` spaCy wheel direct URL in `pyproject.toml` so `uv sync` installs Windows wheels (`kokoro-onnx`, `onnxruntime`, `misaki[en]`, `espeakng-loader`) cleanly without `misaki` invoking `spacy download` (which shells out to `pip` and fails inside `uv` virtualenvs).
- Uses `kokoro-onnx` with lazy initialization on first synthesis request (keeps server startup instant and shows clear status when model files are missing or downloading).
- **Explicit model download lifecycle**: pull `kokoro-v1.0.onnx` and `voices-v1.0.bin` from `thewh1teagle/kokoro-onnx`'s **`model-files-v1.1`** GitHub release (embedded vocab metadata + fixed float `speed` handling) into a configurable `MODEL_DIR` (default `data/models/`, gitignored). Expose both a CLI helper (`uv run python -m midnight_radio.tts.kokoro --download`) and a `POST /api/models/download` endpoint (triggered from a UI banner when `GET /api/health` returns `missing_model`; never auto-download inside `GET .../audio`). Guard downloads behind an in-process lock, writing to `*.tmp` files and committing via atomic `os.replace` so concurrent requests or interruptions never leave corrupted weights on disk.
- **English G2P (`misaki[en]`)**: before instantiating `espeak.EspeakFallback`, call `EspeakWrapper.set_library(espeakng_loader.get_library_path())` and `EspeakWrapper.set_data_path(espeakng_loader.get_data_path())` (ignoring `AttributeError` if `set_data_path` is unsupported) so Windows uses the bundled `espeakng-loader` wheel instead of looking for a system `espeak-ng` DLL. Phonemize English text with `misaki.en.G2P` + `EspeakFallback` for OOV fiction names, lazily caching both US (`british=False` for `af_*`/`am_*`) and UK (`british=True` for `bf_*`/`bm_*`) instances so British voices get matching UK phonemes. Pass phonemes to `kokoro.create(phonemes, voice, speed, is_phonemes=True)`, which also lets `chunker/bench.py` measure exact Kokoro phoneme lengths.
- **510-phoneme defensive safety split**: in `KokoroEngine.synthesize`, if G2P produces `len(phonemes) > 510` (e.g. number-, date-, or acronym-heavy text), split at pause punctuation/whitespace into sub-segments `<= 510` phonemes, synthesize each segment, and concatenate the PCM samples into a single WAV so Kokoro never silently truncates or errors.
- **Voice catalog & guardrails**: `list_voices()` serves a curated static English voice catalog (`af_*`, `am_*`, `bf_*`, `bm_*`) so `GET /api/voices` succeeds even when `health == missing_model` (filtering against loaded voices once initialized). Supports native `speed` (`0.75`–`2.0`) and rejects empty/non-alphanumeric `tts_text` defensively so divider chunks are never synthesized.

**In-Memory Synthesis & Prefetch Strategy**:
- **No synthesized audio on disk.**
- Server holds a bounded in-memory **LRU cache** keyed by `(tts_text_hash, voice, speed)` (e.g., max **32 chunks** ≈ ~15–25 MB RAM for 24 kHz mono WAV). Keying by normalized text hash avoids stale cache hits whenever `ChunkerConfig` changes at runtime.
- Synthesis runs in a dedicated worker thread (`asyncio.to_thread` behind an `asyncio.Lock`) so FastAPI stays responsive to UI/progress/cancel requests while ONNX runs.
- **Backend disconnect guard**: the audio endpoint passes `request.is_disconnected` as an optional `is_cancelled` async predicate into `TTSService`. Right after acquiring the synthesis lock (and before invoking Kokoro), `TTSService` checks `is_cancelled()` and bails out immediately if the client already aborted the request — preventing cancelled prefetches (e.g. `i+2`) from blocking a fresh seek (e.g. `i+50`).
- **Client-driven lookahead**:
  - When playing chunk `i`, the frontend fetches `i` (if not already buffered), then prefetches `i + 1` and `i + 2` via `AbortController`-managed requests into in-memory `Blob` URLs (revoking old `Blob` URLs once evicted).
  - On **seek / click-to-jump / chapter change / voice or speed change**, the frontend immediately aborts in-flight prefetch requests, clears stale lookahead buffers, and requests the new target chunk first so latency stays low.

### 4.4 Persistence (`storage/`)
SQLite database at `data/library.db` (plus uploaded EPUBs saved in `data/books/{book_id}.epub`). Every SQLite connection sets `PRAGMA journal_mode=WAL;` and `PRAGMA foreign_keys=ON;` so reads never collide with debounced progress writes and book deletions cascade cleanly:

- **`books`**: `id` (PK), `title`, `author`, `file_hash` (unique), `epub_path`, `chapter_count`, `created_at`
- **`chapters`**: `book_id` (`REFERENCES books(id) ON DELETE CASCADE`), `chapter_index`, `title`, `paragraphs_json` *(cleaned paragraphs extracted by `BookParser`; never frozen chunks)*, `PRIMARY KEY (book_id, chapter_index)`
- **`reading_state`**: `book_id` (PK, `REFERENCES books(id) ON DELETE CASCADE`), `chapter_index`, `paragraph_index`, `char_offset`, `voice`, `speed`, `updated_at`

Storing cleaned paragraphs in SQLite (and computing packed chunks on demand in <1 ms via the active `ChunkerConfig`) lets us tune or A/B test chunk sizes at runtime without re-importing books or invalidating bookmarks.

---

## 5. HTTP API Surface

| Method & Path | Purpose |
|---|---|
| `GET /` | Serve the web app (`index.html`) and static assets (`/static/*`). |
| `GET /api/health` | Server & Kokoro model readiness status (`ready` / `missing_model` / `loading`). |
| `POST /api/models/download` | Start or join the background download of `kokoro-v1.0.onnx` + `voices-v1.0.bin` from `model-files-v1.1`; returns current status so the UI polls `GET /api/health` until `ready`. |
| `GET /api/voices` | List available English voices (id, display name, accent, gender) from the curated catalog even before model weights are downloaded. |
| `GET /api/books` | List library books with current reading progress. |
| `POST /api/books` | Upload an `.epub` (`multipart/form-data`), parse cleaned chapters/paragraphs, and store. Returns `201 Created` (`{ book, already_exists: false }`) for new imports, or idempotent `200 OK` (`{ book, already_exists: true }`) when `file_hash` already exists. |
| `DELETE /api/books/{book_id}` | Cascade-delete book record, chapters, and `reading_state`, and unlink `data/books/{book_id}.epub` (ignoring `FileNotFoundError`). |
| `GET /api/books/{book_id}` | Book metadata, TOC (`chapters` list with titles & paragraph counts), saved `reading_state`, and active `chunker_config`. |
| `GET /api/books/{book_id}/chapters/{chapter_index}?target_chars=...&max_chars=...` | Dynamically chunk chapter paragraphs with runtime `ChunkerConfig` (optional query overrides) and return `[{ seq, paragraph_index, char_start, char_end, kind, playable, display_text }]`. |
| `PUT /api/books/{book_id}/progress` | Save `{ chapter_index, paragraph_index, char_offset, voice, speed }` (debounced from client on chunk advance / pause). |
| `GET /api/books/{book_id}/chapters/{chapter_index}/chunks/{seq}/audio?voice=...&speed=...&target_chars=...&max_chars=...` | Resolve chunk under the same runtime `ChunkerConfig`, synthesize (or serve from in-memory LRU), and return `audio/wav` (returns `400` if the chunk is non-playable). |

---

## 6. Web UI & UX Design

### Layout
- **Library Drawer / Home View**: Drag-and-drop or file picker to import `.epub`, list of books with last-read chapter/progress indicator, delete button.
- **Reader View**:
  - **Left collapsible sidebar**: Chapter TOC with active chapter indicator.
  - **Center reading column**: Optimal line length (~65–72ch), comfortable late-night dark palette (warm off-white text on deep charcoal/midnight surface). Playable chunks render as clickable `<span data-seq="...">` elements inside their paragraph/heading; non-playable scene dividers (`playable: false`, e.g. `* * *`) render visually and are skipped cleanly during playback. The active chunk gets a soft highlight and smoothly scrolls into view (`scrollIntoView({ block: "center", behavior: "smooth" })`) only when needed.
  - **Bottom playback bar**:
    - Play / Pause, Previous Chunk, Next Chunk, Previous / Next Chapter
    - Chunk progress indicator (`Chunk 14 / 82` + subtle loading spinner only when waiting on synthesis)
    - Voice dropdown & Speed selector (`0.75x`, `0.9x`, `1.0x`, `1.15x`, `1.25x`, `1.5x`, `1.75x`, `2.0x`) — update the UI indicator immediately, debounce speed changes by **~250 ms** before aborting stale prefetches and re-synthesizing so rapid `[` / `]` taps only trigger one Kokoro pass.
    - Sleep timer menu (`Off`, `15 min`, `30 min`, `45 min`, `60 min`, `End of chapter`) with live countdown badge

### Keyboard Shortcuts
Disabled automatically when focus is inside an input/select element:
- `Space` — Play / Pause
- `ArrowLeft` / `ArrowRight` — Previous / Next chunk
- `Shift + ArrowLeft` / `Shift + ArrowRight` — Previous / Next chapter
- `[` / `]` — Decrease / Increase playback speed
- `Escape` — Close open drawer/menu

### Sleep Timer Behavior
- **Timed presets (15–60 min)**: ticks down while playing; when remaining time hits `0`, finishes the currently playing chunk gracefully, pauses, and saves progress.
- **End of chapter**: stops cleanly after the last chunk of the current chapter instead of auto-advancing.

---

## 7. Project Layout

```text
midnight-radio/
├── AGENTS.md
├── DESIGN.md
├── pyproject.toml
├── data/                     # gitignored runtime data
│   ├── books/                # imported .epub files
│   ├── models/               # kokoro-v1.0.onnx & voices-v1.0.bin
│   └── library.db            # SQLite DB
├── src/
│   └── midnight_radio/
│       ├── __init__.py
│       ├── main.py           # FastAPI app factory & entry point
│       ├── config.py         # Paths, chunk limits, cache sizes, default voice
│       ├── models.py         # Domain dataclasses / Pydantic schemas
│       ├── parsers/
│       │   ├── base.py       # BookParser protocol
│       │   └── epub.py       # EPUB parser (ebooklib + BeautifulSoup)
│       ├── chunker/
│       │   ├── config.py     # Runtime ChunkerConfig dataclass + env/default settings
│       │   ├── normalize.py  # TTS text normalization
│       │   ├── packer.py     # Sentence splitting & packed chunker (pure, config-injected)
│       │   └── bench.py      # CLI tool to test chunk sizes, phoneme counts & audio samples
│       ├── tts/
│       │   ├── base.py       # TTSEngine protocol + VoiceInfo
│       │   ├── kokoro.py     # kokoro-onnx adapter + model downloader
│       │   └── service.py    # Thread-safe worker + in-memory LRU cache
│       ├── storage/
│       │   └── sqlite.py     # SQLite library & reading_state repository
│       └── web/              # Static Vanilla HTML/CSS/ES Modules
│           ├── index.html
│           ├── styles.css
│           └── js/
│               ├── app.js
│               ├── api.js
│               ├── player.js     # Lookahead prefetch queue, audio playback, sleep timer
│               └── reader.js     # Chapter rendering, highlight, click-to-jump, shortcuts
└── tests/
    ├── test_epub_parser.py
    ├── test_chunker.py
    ├── test_tts_service.py
    └── test_api.py
```

---

## 8. Phased Implementation Plan

1. **Phase 1 — Foundation & Ingestion**
   - Initialize `uv` project (`pyproject.toml`), config, domain models, and SQLite `LibraryStore`.
   - Implement `EpubParser` + unit tests using a small fixture EPUB generated in tests.
2. **Phase 2 — Normalizer & Packed Chunker**
   - Implement runtime `ChunkerConfig` (defaults + env overrides), speech normalization, abbreviation-aware sentence splitting, and offset-tracking packed chunker.
   - Add `chunker/bench.py` for empirical chunk-size / phoneme-length testing and thorough unit tests across multiple `ChunkerConfig` sizes (abbreviations, dialogue, headings, paragraph boundaries, marathon sentences).
3. **Phase 3 — TTS Service & API**
   - Implement `TTSEngine` protocol, `KokoroEngine` (+ model download helper), and in-memory LRU `TTSService`.
   - Build FastAPI endpoints and API integration tests using a fast `FakeTTSEngine` (no model download needed for tests).
4. **Phase 4 — Web Reader GUI**
   - Build library import/list, TOC sidebar, highlighted chunk reader with click-to-jump, and lookahead audio player (`AbortController` + `Blob` URL cleanup).
   - Wire voice/speed controls, keyboard shortcuts, sleep timer, and debounced progress saving.
5. **Phase 5 — Verification & Polish**
   - End-to-end test with a real EPUB and Kokoro ONNX weights; verify smooth chunk transitions, seeking, chapter auto-advance, and restart persistence.

---

## 9. Future Roadmap (v2+)
- **PDF support**: `PdfParser` implementing `BookParser` (e.g. `pymupdf` with header/footer stripping and paragraph reflow).
- **Additional TTS backends**: Piper, Qwen3-TTS, or cloud APIs behind `TTSEngine`.
- **Multilingual support**: language detection + language-specific phonemizers (`misaki`).
- **Reader customization**: Light / Sepia / Midnight themes, font family, size, and line-height controls.
- **Optional audio export**: chapter-to-MP3/M4B export when explicitly requested by the user.
