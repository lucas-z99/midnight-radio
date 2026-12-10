import { ApiError, fetchChunkAudioBlob } from "./api.js";

export const SPEED_PRESETS = Object.freeze([
  0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0,
]);
export const MIN_SPEED = 0.8;
export const MAX_SPEED = 2.0;
export const SPEED_DEBOUNCE_MS = 250;
export const LOOKAHEAD_COUNT = 2;

export function clampSpeed(speed) {
  const num = Number(speed);
  if (!Number.isFinite(num)) return 1.0;
  const clamped = Math.min(MAX_SPEED, Math.max(MIN_SPEED, num));
  return Math.round(clamped * 100) / 100;
}

export function formatSpeed(speed) {
  const num = clampSpeed(speed);
  return `${Number.isInteger(num) ? `${num}.0` : String(num)}x`;
}

export function formatCountdown(totalSeconds) {
  const sec = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${mins}:${String(rem).padStart(2, "0")}`;
}

export function findFirstPlayableSeq(chunks) {
  for (const chunk of chunks) {
    if (chunk.playable) return chunk.seq;
  }
  return null;
}

export function findLastPlayableSeq(chunks) {
  for (let i = chunks.length - 1; i >= 0; i -= 1) {
    if (chunks[i].playable) return chunks[i].seq;
  }
  return null;
}

export function findNextPlayableSeq(chunks, afterSeq) {
  for (const chunk of chunks) {
    if (chunk.seq > afterSeq && chunk.playable) return chunk.seq;
  }
  return null;
}

export function findPrevPlayableSeq(chunks, beforeSeq) {
  for (let i = chunks.length - 1; i >= 0; i -= 1) {
    if (chunks[i].seq < beforeSeq && chunks[i].playable) return chunks[i].seq;
  }
  return null;
}

/**
 * Return up to `count` upcoming playable chunk seqs after `currentSeq`.
 * Non-playable divider chunks are always skipped.
 */
export function getLookaheadPlayableSeqs(chunks, currentSeq, count = LOOKAHEAD_COUNT) {
  const result = [];
  if (currentSeq === null || currentSeq === undefined) return result;
  for (const chunk of chunks) {
    if (chunk.seq > currentSeq && chunk.playable) {
      result.push(chunk.seq);
      if (result.length >= count) break;
    }
  }
  return result;
}

export function getPlayablePosition(chunks, seq) {
  let total = 0;
  let current = 0;
  for (const chunk of chunks) {
    if (!chunk.playable) continue;
    total += 1;
    if (chunk.seq === seq) {
      current = total;
    }
  }
  return { current, total };
}

/**
 * Resolve an offset-stable bookmark `(paragraphIndex, charOffset)` to a playable chunk,
 * matching the server-side chunker contract in `chunker/packer.py`.
 */
export function resolveBookmarkChunk(chunks, paragraphIndex, charOffset) {
  if (!Array.isArray(chunks) || chunks.length === 0) return null;

  const pIdx = Math.max(0, Math.floor(Number(paragraphIndex) || 0));
  const cOff = Math.max(0, Math.floor(Number(charOffset) || 0));

  const paraIndices = [];
  for (let i = 0; i < chunks.length; i += 1) {
    if (chunks[i].paragraph_index === pIdx) {
      paraIndices.push(i);
    }
  }

  let targetIdx = null;
  if (paraIndices.length > 0) {
    for (const idx of paraIndices) {
      const chunk = chunks[idx];
      if (chunk.char_start <= cOff && cOff < chunk.char_end) {
        targetIdx = idx;
        break;
      }
    }
    if (targetIdx === null) {
      const firstStart = chunks[paraIndices[0]].char_start;
      const lastEnd = chunks[paraIndices[paraIndices.length - 1]].char_end;
      if (firstStart <= cOff && cOff < lastEnd) {
        for (const idx of paraIndices) {
          if (chunks[idx].char_start >= cOff) {
            targetIdx = idx;
            break;
          }
        }
      }
    }
  }

  if (targetIdx === null) {
    for (let i = 0; i < chunks.length; i += 1) {
      if (chunks[i].paragraph_index >= pIdx) {
        targetIdx = i;
        break;
      }
    }
  }

  if (targetIdx === null) {
    targetIdx = chunks.length - 1;
  }

  if (chunks[targetIdx].playable) {
    return chunks[targetIdx];
  }

  for (let i = targetIdx + 1; i < chunks.length; i += 1) {
    if (chunks[i].playable) return chunks[i];
  }
  for (let i = targetIdx - 1; i >= 0; i -= 1) {
    if (chunks[i].playable) return chunks[i];
  }
  return null;
}

/**
 * Lookahead audio player with AbortController cancellation, bounded Blob URL cache
 * (`URL.revokeObjectURL` cleanup), 250ms speed debounce, sleep timer, and MediaSession API.
 */
export class AudioPlayer {
  constructor({
    onStateChange = () => {},
    onChunkChange = () => {},
    onChapterBoundary = () => {},
    onProgressCommit = () => {},
    onModelNotReady = () => {},
    onSleepTriggered = () => {},
    onError = () => {},
  } = {}) {
    this._onStateChange = onStateChange;
    this._onChunkChange = onChunkChange;
    this._onChapterBoundary = onChapterBoundary;
    this._onProgressCommit = onProgressCommit;
    this._onModelNotReady = onModelNotReady;
    this._onSleepTriggered = onSleepTriggered;
    this._onError = onError;

    this._audio = new Audio();
    this._audio.preload = "auto";

    this.bookId = null;
    this.bookTitle = "";
    this.bookAuthor = "";
    this.chapterIndex = 0;
    this.chapterTitle = "";
    this.chunks = [];
    this.chunkerOverrides = {};

    this.voice = "af_heart";
    this.speed = 1.0;
    this.pendingSpeed = 1.0;

    this.activeSeq = null;
    this.isPlaying = false;
    this.isBuffering = false;
    this._wasPaused = false;

    this.sleepMode = "off"; // "off" | "timed" | "end_of_chapter"
    this.sleepRemainingSec = 0;
    this.sleepPendingStop = false;

    this._epoch = 0;
    this._activeObjectUrl = null;
    this._ignoreAudioPause = false;
    this._blobCache = new Map(); // key -> { url, seq }
    this._inFlight = new Map(); // key -> { controller, promise, seq }
    this._speedDebounceTimer = null;
    this._sleepInterval = null;

    this._bindAudioEvents();
    this._setupMediaSession();
  }

  get playbackState() {
    if (this.isPlaying && this.isBuffering) return "loading";
    if (this.isPlaying) return "playing";
    if (this._wasPaused && this.bookId && this.activeSeq !== null) return "paused";
    return "idle";
  }

  _bindAudioEvents() {
    this._audio.addEventListener("ended", () => {
      this._handleChunkEnded();
    });

    this._audio.addEventListener("playing", () => {
      this._ignoreAudioPause = false;
    });

    this._audio.addEventListener("pause", () => {
      if (this._ignoreAudioPause) {
        this._ignoreAudioPause = false;
        return;
      }
      if (
        !this.isPlaying ||
        this.isBuffering ||
        !this._activeObjectUrl ||
        this._audio.ended ||
        !this._audio.paused
      ) {
        return;
      }
      this.pause({ commitProgress: true });
    });

    this._audio.addEventListener("error", () => {
      if (!this._activeObjectUrl || !this._audio.getAttribute("src")) {
        return;
      }
      this.isPlaying = false;
      this.isBuffering = false;
      this._wasPaused = Boolean(this.bookId && this.activeSeq !== null);
      this._updateMediaSessionPlaybackState();
      this._emitState();
      this._onError("Audio playback failed for the current chunk.");
    });
  }

  _setupMediaSession() {
    if (typeof navigator === "undefined" || !("mediaSession" in navigator)) {
      return;
    }
    const ms = navigator.mediaSession;
    const trySetHandler = (action, handler) => {
      try {
        ms.setActionHandler(action, handler);
      } catch {
        // Ignore unsupported MediaSession actions on specific browsers/OSes.
      }
    };

    trySetHandler("play", () => {
      if (!this.isPlaying) {
        this.play();
      }
    });
    trySetHandler("pause", () => {
      if (this.isPlaying) {
        this.pause();
      }
    });
    trySetHandler("stop", () => {
      this.pause();
    });
    trySetHandler("previoustrack", () => {
      this.prevChunk();
    });
    trySetHandler("nexttrack", () => {
      this.nextChunk();
    });
  }

  _updateMediaSessionMetadata() {
    if (typeof navigator === "undefined" || !("mediaSession" in navigator)) {
      return;
    }
    if (!this.bookId || typeof MediaMetadata === "undefined") {
      navigator.mediaSession.metadata = null;
      return;
    }
    const pos = getPlayablePosition(this.chunks, this.activeSeq);
    const titleBase = this.chapterTitle || `Chapter ${this.chapterIndex + 1}`;
    const title = pos.total > 0 && pos.current > 0 ? `${titleBase} (${pos.current}/${pos.total})` : titleBase;
    try {
      navigator.mediaSession.metadata = new MediaMetadata({
        title,
        artist: this.bookAuthor || "Midnight Radio",
        album: this.bookTitle || "Midnight Radio",
      });
    } catch {
      // Ignore MediaMetadata errors in restricted contexts.
    }
  }

  _updateMediaSessionPlaybackState() {
    if (typeof navigator === "undefined" || !("mediaSession" in navigator)) {
      return;
    }
    try {
      if (!this.bookId) {
        navigator.mediaSession.playbackState = "none";
      } else {
        navigator.mediaSession.playbackState = this.isPlaying ? "playing" : "paused";
      }
    } catch {
      // Ignore unsupported playbackState updates.
    }
  }

  _makeCacheKey(seq, { voice = this.voice, speed = this.speed } = {}) {
    const normalizedSpeed = clampSpeed(speed);
    return `${this.bookId}:${this.chapterIndex}:${seq}:${voice}:${normalizedSpeed}`;
  }

  _detachAudio() {
    if (!this._audio.paused) {
      this._ignoreAudioPause = true;
    }
    this._audio.pause();
    this._activeObjectUrl = null;
    this._audio.removeAttribute("src");
    this._audio.load();
  }

  _revokeKey(key) {
    const entry = this._blobCache.get(key);
    if (!entry) return;
    this._blobCache.delete(key);
    if (entry.url && entry.url !== this._activeObjectUrl) {
      URL.revokeObjectURL(entry.url);
    }
  }

  _abortInFlight({ keepKey = null, epoch = this._epoch } = {}) {
    for (const [key, item] of Array.from(this._inFlight.entries())) {
      if (key === keepKey) {
        item.epoch = epoch;
        continue;
      }
      this._inFlight.delete(key);
      item.controller.abort();
    }
  }

  _clearAllBuffers() {
    this._abortInFlight();
    this._detachAudio();
    for (const entry of this._blobCache.values()) {
      if (entry.url) {
        URL.revokeObjectURL(entry.url);
      }
    }
    this._blobCache.clear();
  }

  _pruneCacheWindow(centerSeq) {
    if (centerSeq === null || centerSeq === undefined) return;
    const keepSeqs = new Set([centerSeq]);

    const next1 = findNextPlayableSeq(this.chunks, centerSeq);
    if (next1 !== null) {
      keepSeqs.add(next1);
      const next2 = findNextPlayableSeq(this.chunks, next1);
      if (next2 !== null) keepSeqs.add(next2);
    }

    const prev1 = findPrevPlayableSeq(this.chunks, centerSeq);
    if (prev1 !== null) {
      keepSeqs.add(prev1);
      const prev2 = findPrevPlayableSeq(this.chunks, prev1);
      if (prev2 !== null) keepSeqs.add(prev2);
    }

    const keepKeys = new Set();
    for (const seq of keepSeqs) {
      keepKeys.add(this._makeCacheKey(seq));
    }

    for (const key of Array.from(this._blobCache.keys())) {
      if (!keepKeys.has(key)) {
        this._revokeKey(key);
      }
    }
  }

  _emitState() {
    this._onStateChange(this.getSnapshot());
  }

  getSnapshot() {
    const activeChunk = this.getActiveChunk();
    const position = getPlayablePosition(this.chunks, this.activeSeq);
    return {
      bookId: this.bookId,
      chapterIndex: this.chapterIndex,
      activeSeq: this.activeSeq,
      activeChunk,
      position,
      voice: this.voice,
      speed: this.speed,
      pendingSpeed: this.pendingSpeed,
      isPlaying: this.isPlaying,
      isBuffering: this.isBuffering,
      playbackState: this.playbackState,
      sleepMode: this.sleepMode,
      sleepRemainingSec: this.sleepRemainingSec,
      sleepPendingStop: this.sleepPendingStop,
    };
  }

  getActiveChunk() {
    if (this.activeSeq === null || this.activeSeq === undefined) return null;
    return this.chunks[this.activeSeq] || null;
  }

  getBookmarkCoordinates() {
    const chunk = this.getActiveChunk();
    if (!chunk) {
      return {
        chapter_index: this.chapterIndex,
        paragraph_index: 0,
        char_offset: 0,
        voice: this.voice,
        speed: this.pendingSpeed,
      };
    }
    return {
      chapter_index: this.chapterIndex,
      paragraph_index: chunk.paragraph_index,
      char_offset: chunk.char_start,
      voice: this.voice,
      speed: this.pendingSpeed,
    };
  }

  /**
   * Bind a newly loaded chapter and resolve its starting playable chunk.
   */
  loadChapter({
    book,
    chapterIndex,
    chapterTitle,
    chunks,
    voice,
    speed,
    bookmark = null,
    startSeq = null,
    autoplay = false,
    chunkerOverrides = {},
  }) {
    this._clearSpeedDebounce();
    this._epoch += 1;
    const epoch = this._epoch;

    this._clearAllBuffers();
    this.isPlaying = false;
    this.isBuffering = false;

    this.bookId = book.id;
    this.bookTitle = book.title;
    this.bookAuthor = book.author;
    this.chapterIndex = chapterIndex;
    this.chapterTitle = chapterTitle || `Chapter ${chapterIndex + 1}`;
    this.chunks = Array.isArray(chunks) ? chunks : [];
    this.chunkerOverrides = chunkerOverrides || {};

    if (voice) {
      this.voice = voice;
    }
    if (speed !== undefined && speed !== null) {
      const normalized = clampSpeed(speed);
      this.speed = normalized;
      this.pendingSpeed = normalized;
    }

    let resolvedSeq = null;
    if (startSeq !== null && startSeq !== undefined) {
      const candidate = this.chunks[startSeq];
      if (candidate && candidate.playable) {
        resolvedSeq = candidate.seq;
      } else {
        resolvedSeq =
          findNextPlayableSeq(this.chunks, startSeq) ??
          findPrevPlayableSeq(this.chunks, startSeq);
      }
    } else if (bookmark) {
      const resolved = resolveBookmarkChunk(
        this.chunks,
        bookmark.paragraph_index,
        bookmark.char_offset,
      );
      resolvedSeq = resolved ? resolved.seq : null;
    } else {
      resolvedSeq = findFirstPlayableSeq(this.chunks);
    }

    const willPlay = Boolean(autoplay && resolvedSeq !== null);
    const targetKey = resolvedSeq !== null ? this._makeCacheKey(resolvedSeq) : null;

    this.activeSeq = resolvedSeq;
    this._wasPaused = false;
    this.isPlaying = willPlay;
    this.isBuffering = Boolean(willPlay && targetKey && !this._blobCache.has(targetKey));
    this._updateMediaSessionMetadata();
    this._updateMediaSessionPlaybackState();
    this._emitState();
    this._onChunkChange(this.getActiveChunk(), { instantScroll: true, forceScroll: true });

    if (willPlay) {
      void this._playSeq(this.activeSeq, epoch);
    }
  }

  play() {
    if (!this.bookId || this.activeSeq === null) return;
    if (this._speedDebounceTimer !== null) {
      this._commitPendingSpeed({ replay: false });
    }
    if (this.isPlaying) return;

    this._epoch += 1;
    const epoch = this._epoch;
    this._abortInFlight();
    const key = this._makeCacheKey(this.activeSeq);
    this._wasPaused = false;
    this.isPlaying = true;
    this.isBuffering = !this._blobCache.has(key);
    this._updateMediaSessionPlaybackState();
    this._emitState();
    void this._playSeq(this.activeSeq, epoch);
  }

  pause({ commitProgress = true } = {}) {
    const wasPlaying = this.isPlaying;
    this._epoch += 1;
    this._ignoreAudioPause = false;
    this.isPlaying = false;
    this.isBuffering = false;
    this._wasPaused = Boolean(this.bookId && this.activeSeq !== null);
    this._abortInFlight();
    this._audio.pause();
    this._updateMediaSessionPlaybackState();
    this._emitState();
    if (commitProgress && wasPlaying) {
      this._onProgressCommit({ immediate: true });
    }
  }

  togglePlayPause() {
    if (this.isPlaying) {
      this.pause();
    } else {
      this.play();
    }
  }

  /**
   * Jump directly to a chunk (e.g. click-to-jump or prev/next chunk).
   * Immediately cancels stale lookahead prefetches via AbortController.
   */
  selectChunk(seq, { autoplay = this.isPlaying, instantScroll = false } = {}) {
    if (!this.chunks.length) return;
    const target = this.chunks[seq];
    let resolvedSeq = null;
    if (target && target.playable) {
      resolvedSeq = target.seq;
    } else {
      resolvedSeq = findNextPlayableSeq(this.chunks, seq) ?? findPrevPlayableSeq(this.chunks, seq);
    }
    if (resolvedSeq === null) return;

    if (this._speedDebounceTimer !== null) {
      this._commitPendingSpeed({ replay: false });
    }

    this._epoch += 1;
    const epoch = this._epoch;
    const targetKey = this._makeCacheKey(resolvedSeq);

    // Cancel stale N+1/N+2 prefetches immediately on seek.
    this._abortInFlight({ keepKey: autoplay ? targetKey : null, epoch });
    this._detachAudio();
    this._pruneCacheWindow(resolvedSeq);

    this.activeSeq = resolvedSeq;
    if (autoplay) {
      this._wasPaused = false;
    }
    this.isPlaying = Boolean(autoplay);
    this.isBuffering = Boolean(autoplay && !this._blobCache.has(targetKey));

    this._updateMediaSessionMetadata();
    this._updateMediaSessionPlaybackState();
    this._emitState();
    this._onChunkChange(this.getActiveChunk(), { instantScroll, forceScroll: true });

    if (autoplay) {
      this._playSeq(resolvedSeq, epoch);
    } else {
      this._onProgressCommit({ immediate: true });
    }
  }

  prevChunk() {
    if (this.activeSeq === null) return;
    const prevSeq = findPrevPlayableSeq(this.chunks, this.activeSeq);
    if (prevSeq !== null) {
      this.selectChunk(prevSeq, { autoplay: this.isPlaying });
      if (this.isPlaying) {
        this._onProgressCommit({ immediate: false });
      }
      return;
    }
    this._onChapterBoundary("prev", { autoplay: this.isPlaying });
  }

  nextChunk() {
    if (this.activeSeq === null) return;
    const nextSeq = findNextPlayableSeq(this.chunks, this.activeSeq);
    if (nextSeq !== null) {
      this.selectChunk(nextSeq, { autoplay: this.isPlaying });
      if (this.isPlaying) {
        this._onProgressCommit({ immediate: false });
      }
      return;
    }
    this._onChapterBoundary("next", { autoplay: this.isPlaying });
  }

  setVoice(voice) {
    const cleaned = String(voice || "").trim();
    if (!cleaned || cleaned === this.voice) return;

    const shouldReplay = this.isPlaying && this.activeSeq !== null;
    this.voice = cleaned;
    this._epoch += 1;
    const epoch = this._epoch;

    this._clearAllBuffers();
    this.isBuffering = shouldReplay;
    this._emitState();
    this._onProgressCommit({ immediate: true });

    if (shouldReplay) {
      this._playSeq(this.activeSeq, epoch);
    }
  }

  /**
   * Update speed immediately in UI while debouncing prefetch/synthesis by 250ms.
   */
  setSpeed(rawSpeed) {
    const next = clampSpeed(rawSpeed);
    if (next === this.pendingSpeed && this._speedDebounceTimer === null && next === this.speed) {
      return;
    }
    this.pendingSpeed = next;
    this._emitState();

    this._clearSpeedDebounce();
    this._speedDebounceTimer = window.setTimeout(() => {
      this._speedDebounceTimer = null;
      this._commitPendingSpeed({ replay: true });
    }, SPEED_DEBOUNCE_MS);
  }

  stepSpeed(delta) {
    const current = this.pendingSpeed;
    const eps = 0.001;
    let next = current;

    if (delta > 0) {
      next = SPEED_PRESETS[SPEED_PRESETS.length - 1];
      for (const preset of SPEED_PRESETS) {
        if (preset > current + eps) {
          next = preset;
          break;
        }
      }
    } else if (delta < 0) {
      next = SPEED_PRESETS[0];
      for (let i = SPEED_PRESETS.length - 1; i >= 0; i -= 1) {
        if (SPEED_PRESETS[i] < current - eps) {
          next = SPEED_PRESETS[i];
          break;
        }
      }
    }
    this.setSpeed(next);
  }

  _clearSpeedDebounce() {
    if (this._speedDebounceTimer !== null) {
      window.clearTimeout(this._speedDebounceTimer);
      this._speedDebounceTimer = null;
    }
  }

  _commitPendingSpeed({ replay = true } = {}) {
    this._clearSpeedDebounce();
    if (this.pendingSpeed === this.speed) {
      return;
    }
    this.speed = this.pendingSpeed;
    const shouldReplay = replay && this.isPlaying && this.activeSeq !== null;
    this._epoch += 1;
    const epoch = this._epoch;

    this._clearAllBuffers();
    this.isBuffering = shouldReplay;
    this._emitState();
    this._onProgressCommit({ immediate: true });

    if (shouldReplay) {
      this._playSeq(this.activeSeq, epoch);
    }
  }

  setSleepTimer(mode, minutes = 0) {
    this._clearSleepInterval();
    this.sleepPendingStop = false;

    if (mode === "timed" && minutes > 0) {
      this.sleepMode = "timed";
      this.sleepRemainingSec = Math.round(minutes * 60);
      this._sleepInterval = window.setInterval(() => {
        this._tickSleepTimer();
      }, 1000);
    } else if (mode === "end_of_chapter") {
      this.sleepMode = "end_of_chapter";
      this.sleepRemainingSec = 0;
    } else {
      this.sleepMode = "off";
      this.sleepRemainingSec = 0;
    }
    this._emitState();
  }

  _clearSleepInterval() {
    if (this._sleepInterval !== null) {
      window.clearInterval(this._sleepInterval);
      this._sleepInterval = null;
    }
  }

  _tickSleepTimer() {
    if (this.sleepMode !== "timed") {
      this._clearSleepInterval();
      return;
    }
    if (!this.isPlaying || this.isBuffering || this.sleepPendingStop) {
      return;
    }
    this.sleepRemainingSec = Math.max(0, this.sleepRemainingSec - 1);
    if (this.sleepRemainingSec <= 0) {
      this.sleepPendingStop = true;
      this._clearSleepInterval();
    }
    this._emitState();
  }

  async _fetchChunkUrl(seq, epoch, { voice = this.voice, speed = this.speed } = {}) {
    const key = this._makeCacheKey(seq, { voice, speed });
    const cached = this._blobCache.get(key);
    if (cached) {
      return cached.url;
    }

    const existing = this._inFlight.get(key);
    if (existing) {
      existing.epoch = epoch;
      return existing.promise;
    }

    const controller = new AbortController();
    const requestParams = {
      voice,
      speed,
      ...this.chunkerOverrides,
    };
    const item = { controller, promise: null, seq, epoch };

    const promise = (async () => {
      try {
        const blob = await fetchChunkAudioBlob(
          this.bookId,
          this.chapterIndex,
          seq,
          requestParams,
          controller.signal,
        );
        if (controller.signal.aborted || item.epoch !== this._epoch) {
          const err = new DOMException("Aborted", "AbortError");
          throw err;
        }
        const url = URL.createObjectURL(blob);
        if (item.epoch !== this._epoch || controller.signal.aborted) {
          URL.revokeObjectURL(url);
          throw new DOMException("Aborted", "AbortError");
        }
        this._blobCache.set(key, { url, seq });
        return url;
      } finally {
        const active = this._inFlight.get(key);
        if (active && active.controller === controller) {
          this._inFlight.delete(key);
        }
      }
    })();

    item.promise = promise;
    this._inFlight.set(key, item);
    return promise;
  }

  async _playSeq(seq, epoch) {
    if (!this.bookId || epoch !== this._epoch || !this.isPlaying) return;

    const key = this._makeCacheKey(seq);
    this.isBuffering = !this._blobCache.has(key);
    this._emitState();

    try {
      const url = await this._fetchChunkUrl(seq, epoch);
      if (epoch !== this._epoch || !this.isPlaying) {
        return;
      }

      this._detachAudio();
      this._activeObjectUrl = url;
      this._audio.src = url;

      await this._audio.play();
      if (epoch !== this._epoch || !this.isPlaying) {
        this._detachAudio();
        return;
      }

      this.isBuffering = false;
      this._pruneCacheWindow(seq);
      this._updateMediaSessionMetadata();
      this._updateMediaSessionPlaybackState();
      this._emitState();

      void this._prefetchLookahead(seq, epoch);
    } catch (err) {
      if (err && err.name === "AbortError") {
        return;
      }
      if (epoch !== this._epoch) {
        return;
      }

      this.isPlaying = false;
      this.isBuffering = false;
      this._wasPaused = Boolean(this.bookId && this.activeSeq !== null);
      this._detachAudio();
      this._updateMediaSessionPlaybackState();
      this._emitState();

      if (err instanceof ApiError && err.status === 503) {
        this._onModelNotReady(err.detail);
        return;
      }
      if (err && err.name === "NotAllowedError") {
        this._onError("Browser blocked autoplay. Press Play or Space to start audio.");
        return;
      }
      this._onError(err?.message || "Unable to play audio chunk.");
    }
  }

  async _prefetchLookahead(currentSeq, epoch) {
    const targets = getLookaheadPlayableSeqs(this.chunks, currentSeq, LOOKAHEAD_COUNT);
    for (const seq of targets) {
      if (!this.isPlaying || epoch !== this._epoch) return;
      try {
        await this._fetchChunkUrl(seq, epoch);
      } catch (err) {
        if (err && err.name === "AbortError") return;
        // Lookahead failures stay quiet; foreground playback handles visible errors.
        return;
      }
    }
  }

  async _prefetchFromSeq(startSeq, epoch) {
    const targets = [
      startSeq,
      ...getLookaheadPlayableSeqs(this.chunks, startSeq, LOOKAHEAD_COUNT),
    ];
    for (const seq of targets) {
      if (epoch !== this._epoch) return;
      try {
        await this._fetchChunkUrl(seq, epoch);
      } catch (err) {
        if (err && err.name === "AbortError") return;
        // Background prefetch failures stay quiet; foreground playback handles visible errors.
        return;
      }
    }
  }

  /**
   * Clear cached audio blobs (e.g. after updating pronunciation overrides)
   * and re-synthesize or re-prefetch from the active chunk.
   */
  refreshAudio() {
    const wasPlaying = this.isPlaying;
    this._epoch += 1;
    const epoch = this._epoch;
    this._clearAllBuffers();

    if (!this.bookId || this.activeSeq === null) {
      this.isPlaying = false;
      this.isBuffering = false;
      this._updateMediaSessionPlaybackState();
      this._emitState();
      return;
    }

    if (wasPlaying) {
      this.isBuffering = true;
      this._emitState();
      void this._playSeq(this.activeSeq, epoch);
    } else {
      this.isBuffering = false;
      this._emitState();
      void this._prefetchFromSeq(this.activeSeq, epoch);
    }
  }

  _handleChunkEnded() {
    if (!this.isPlaying) return;

    if (this.sleepPendingStop) {
      const nextAfterSleep = findNextPlayableSeq(this.chunks, this.activeSeq);
      this._epoch += 1;
      this._detachAudio();
      this.isPlaying = false;
      this.isBuffering = false;
      this._wasPaused = Boolean(this.bookId && this.activeSeq !== null);
      if (nextAfterSleep !== null) {
        this.activeSeq = nextAfterSleep;
        this._pruneCacheWindow(nextAfterSleep);
        this._onChunkChange(this.getActiveChunk(), { instantScroll: false, forceScroll: false });
      }
      this.setSleepTimer("off");
      this._updateMediaSessionMetadata();
      this._updateMediaSessionPlaybackState();
      this._emitState();
      this._onProgressCommit({ immediate: true });
      this._onSleepTriggered("timed");
      return;
    }

    const nextSeq = findNextPlayableSeq(this.chunks, this.activeSeq);
    if (nextSeq !== null) {
      const epoch = this._epoch;
      const nextKey = this._makeCacheKey(nextSeq);
      this.activeSeq = nextSeq;
      this.isBuffering = !this._blobCache.has(nextKey);
      this._updateMediaSessionMetadata();
      this._emitState();
      this._onChunkChange(this.getActiveChunk(), { instantScroll: false, forceScroll: false });
      this._onProgressCommit({ immediate: false });
      void this._playSeq(nextSeq, epoch);
      return;
    }

    if (this.sleepMode === "end_of_chapter") {
      this._epoch += 1;
      this._detachAudio();
      this.isPlaying = false;
      this.isBuffering = false;
      this._wasPaused = Boolean(this.bookId && this.activeSeq !== null);
      this.setSleepTimer("off");
      this._updateMediaSessionPlaybackState();
      this._emitState();
      this._onProgressCommit({ immediate: true });
      this._onSleepTriggered("end_of_chapter");
      return;
    }

    this._onChapterBoundary("next", { autoplay: true });
  }

  stopAndCleanup() {
    this._clearSpeedDebounce();
    this._clearSleepInterval();
    this._epoch += 1;
    this.isPlaying = false;
    this.isBuffering = false;
    this._wasPaused = false;
    this._ignoreAudioPause = false;
    this.sleepMode = "off";
    this.sleepRemainingSec = 0;
    this.sleepPendingStop = false;
    this._clearAllBuffers();
    this.bookId = null;
    this.bookTitle = "";
    this.bookAuthor = "";
    this.chunks = [];
    this.activeSeq = null;
    this._updateMediaSessionMetadata();
    this._updateMediaSessionPlaybackState();
    this._emitState();
  }
}
