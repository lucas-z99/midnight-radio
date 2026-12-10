import {
  ApiError,
  cancelOrDismissImport,
  deleteBook,
  downloadPronunciationPrompt,
  fetchBookDetail,
  fetchBooks,
  fetchChapterChunks,
  fetchHealth,
  fetchImports,
  fetchVoiceSampleBlob,
  fetchVoices,
  getChunkerOverrides,
  openVaultFolder,
  saveProgress,
  startModelDownload,
  startPdfModelDownload,
  syncVaultToGitHub,
  uploadBook,
  uploadBookPronunciations,
} from "./api.js";
import {
  AudioPlayer,
  findFirstPlayableSeq,
  findLastPlayableSeq,
  formatCountdown,
  formatSpeed,
} from "./player.js";
import { ReaderView, bindKeyboardShortcuts } from "./reader.js";

const HEALTH_POLL_MS = 1500;
const IMPORT_POLL_MS = 1200;
const PROGRESS_SAVE_DEBOUNCE_MS = 700;
const MOBILE_BREAKPOINT_PX = 900;
const READER_FONT_KEY = "midnightRadio.readerFontFamily";
const READER_SIZE_KEY = "midnightRadio.readerFontSize";
const DEFAULT_READER_FONT = "serif";
const DEFAULT_READER_SIZE = 18;
const MIN_READER_SIZE = 14;
const MAX_READER_SIZE = 28;
const READER_SIZE_STEP = 1;
const READER_FONT_STACKS = Object.freeze({
  serif: "var(--font-serif)",
  sans: "var(--font-sans)",
  mono: "var(--font-mono)",
});

function isMobileViewport() {
  return window.innerWidth <= MOBILE_BREAKPOINT_PX;
}

function blurPointerButton(event) {
  if (event && event.detail > 0 && event.currentTarget instanceof HTMLElement) {
    event.currentTarget.blur();
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const els = {
    body: document.body,
    brandHomeBtn: document.getElementById("brand-home-btn"),
    tocToggleBtn: document.getElementById("toc-toggle-btn"),
    tocCloseBtn: document.getElementById("toc-close-btn"),
    tocSidebar: document.getElementById("toc-sidebar"),
    tocList: document.getElementById("toc-list"),
    headerBookTitle: document.getElementById("header-book-title"),
    headerChapterTitle: document.getElementById("header-chapter-title"),

    libraryToggleBtn: document.getElementById("library-toggle-btn"),
    libraryImportBadge: document.getElementById("library-import-badge"),
    libraryCloseBtn: document.getElementById("library-close-btn"),
    toolsMenuBtn: document.getElementById("tools-menu-btn"),
    toolsMenu: document.getElementById("tools-menu"),
    fontPills: Array.from(document.querySelectorAll(".font-pill[data-reader-font]")),
    fontSizeDecBtn: document.getElementById("font-size-dec-btn"),
    fontSizeResetBtn: document.getElementById("font-size-reset-btn"),
    fontSizeIncBtn: document.getElementById("font-size-inc-btn"),
    downloadPromptBtn: document.getElementById("download-prompt-btn"),
    importPronunciationsBtn: document.getElementById("import-pronunciations-btn"),
    pronunciationsFileInput: document.getElementById("pronunciations-file-input"),
    openVaultBtn: document.getElementById("open-vault-btn"),
    syncVaultBtn: document.getElementById("sync-vault-btn"),
    syncVaultLabel: document.getElementById("sync-vault-label"),
    overlayBackdrop: document.getElementById("overlay-backdrop"),
    epubDropzone: document.getElementById("epub-dropzone"),
    epubFileInput: document.getElementById("epub-file-input"),
    uploadStatus: document.getElementById("upload-status"),
    libraryCount: document.getElementById("library-count"),
    libraryEmpty: document.getElementById("library-empty"),
    bookList: document.getElementById("book-list"),

    modelBanner: document.getElementById("model-banner"),
    modelBannerSpinner: document.getElementById("model-banner-spinner"),
    modelBannerTitle: document.getElementById("model-banner-title"),
    modelBannerText: document.getElementById("model-banner-text"),
    modelBannerError: document.getElementById("model-banner-error"),
    modelDownloadBtn: document.getElementById("model-download-btn"),

    readerWorkspace: document.getElementById("reader-workspace"),
    readerScroller: document.getElementById("reader-scroller"),
    readerContent: document.getElementById("reader-content"),
    jumpToPlayingBtn: document.getElementById("jump-to-playing-btn"),

    playerBar: document.getElementById("player-bar"),
    prevChapterBtn: document.getElementById("prev-chapter-btn"),
    prevChunkBtn: document.getElementById("prev-chunk-btn"),
    playPauseBtn: document.getElementById("play-pause-btn"),
    iconPlay: document.getElementById("icon-play"),
    iconPause: document.getElementById("icon-pause"),
    nextChunkBtn: document.getElementById("next-chunk-btn"),
    nextChapterBtn: document.getElementById("next-chapter-btn"),
    chunkProgressLabel: document.getElementById("chunk-progress-label"),
    playbackSpinner: document.getElementById("playback-spinner"),
    playbackStatusText: document.getElementById("playback-status-text"),

    voiceBtn: document.getElementById("voice-btn"),
    voiceMenu: document.getElementById("voice-menu"),
    voiceFilterBar: document.getElementById("voice-filter-bar"),
    voiceFilterPills: Array.from(document.querySelectorAll(".voice-filter-pill[data-voice-filter]")),
    voiceList: document.getElementById("voice-list"),
    speedDecBtn: document.getElementById("speed-dec-btn"),
    speedSelect: document.getElementById("speed-select"),
    speedIncBtn: document.getElementById("speed-inc-btn"),

    sleepBtn: document.getElementById("sleep-btn"),
    sleepBadge: document.getElementById("sleep-badge"),
    sleepMenu: document.getElementById("sleep-menu"),
    sleepOptions: Array.from(document.querySelectorAll(".sleep-option")),
    toastRegion: document.getElementById("toast-region"),
  };

  const state = {
    mode: "library", // "library" | "reader"
    health: { status: "ready", error: null, vaultGitEnabled: false },
    pdfModel: { status: "ready", error: null },
    voices: [],
    books: [],
    importJobs: [],
    currentBook: null,
    chapters: [],
    currentChapterIndex: 0,
    chunkerOverrides: getChunkerOverrides(),
    loadToken: 0,
    libraryDrawerOpen: false,
    tocCollapsedDesktop: false,
    tocDrawerOpenMobile: false,
    voiceMenuOpen: false,
    voiceFilter: "all",
    previewVoiceId: null,
    previewStatus: "idle", // "idle" | "loading" | "playing"
    previewToken: 0,
    previewAbortController: null,
    previewBlobCache: new Map(),
    sleepMenuOpen: false,
    toolsMenuOpen: false,
    isDownloadingPrompt: false,
    isImportingPronunciations: false,
    isOpeningVault: false,
    isSyncingVault: false,
    readerFont: DEFAULT_READER_FONT,
    readerFontSize: DEFAULT_READER_SIZE,
    confirmDeleteBookId: null,
    healthPollTimer: null,
    importPollTimer: null,
    progressSaveTimer: null,
    seenCompletedJobIds: new Set(),
    seenFailedJobIds: new Set(),
  };

  function showToast(message, { isError = false, durationMs = 3600 } = {}) {
    const toast = document.createElement("div");
    toast.className = isError ? "toast is-error" : "toast";
    toast.textContent = message;
    els.toastRegion.appendChild(toast);
    window.setTimeout(() => {
      toast.remove();
    }, durationMs);
  }

  function hasOpenOverlay() {
    if (state.voiceMenuOpen || state.sleepMenuOpen || state.toolsMenuOpen) return true;
    if (state.mode === "reader" && state.libraryDrawerOpen) return true;
    if (state.mode === "reader" && isMobileViewport() && state.tocDrawerOpenMobile) return true;
    return false;
  }

  function syncOverlayUI() {
    const inReader = state.mode === "reader";
    els.body.dataset.mode = state.mode;
    els.readerWorkspace.hidden = !inReader;
    els.playerBar.hidden = !inReader;

    const showLibraryDrawer = inReader && state.libraryDrawerOpen;
    els.body.classList.toggle("library-drawer-open", showLibraryDrawer);
    els.libraryToggleBtn.setAttribute("aria-expanded", String(showLibraryDrawer));

    const mobile = isMobileViewport();
    const tocCollapsed = mobile ? !state.tocDrawerOpenMobile : state.tocCollapsedDesktop;
    els.tocSidebar.classList.toggle("is-collapsed", tocCollapsed);
    els.tocToggleBtn.setAttribute("aria-expanded", String(!tocCollapsed));

    const showBackdrop =
      inReader && (state.libraryDrawerOpen || (mobile && state.tocDrawerOpenMobile));
    els.overlayBackdrop.hidden = !showBackdrop;

    els.voiceMenu.hidden = !state.voiceMenuOpen;
    els.voiceBtn.setAttribute("aria-expanded", String(state.voiceMenuOpen));
    els.voiceBtn.classList.toggle("is-active", state.voiceMenuOpen);
    if (!state.voiceMenuOpen && state.previewStatus !== "idle") {
      stopVoicePreview();
    }

    els.sleepMenu.hidden = !state.sleepMenuOpen;
    els.sleepBtn.setAttribute("aria-expanded", String(state.sleepMenuOpen));

    const showToolsMenu = state.toolsMenuOpen;
    els.toolsMenu.hidden = !showToolsMenu;
    els.toolsMenuBtn.setAttribute("aria-expanded", String(showToolsMenu));
    els.toolsMenuBtn.classList.toggle("is-active", showToolsMenu);
  }

  function normalizeReaderFont(value) {
    return value && Object.prototype.hasOwnProperty.call(READER_FONT_STACKS, value)
      ? value
      : DEFAULT_READER_FONT;
  }

  function clampReaderFontSize(value) {
    const num = Number.parseInt(String(value ?? ""), 10);
    if (!Number.isFinite(num)) return DEFAULT_READER_SIZE;
    return Math.min(MAX_READER_SIZE, Math.max(MIN_READER_SIZE, num));
  }

  function loadTypographyPrefs() {
    try {
      state.readerFont = normalizeReaderFont(window.localStorage.getItem(READER_FONT_KEY));
      state.readerFontSize = clampReaderFontSize(window.localStorage.getItem(READER_SIZE_KEY));
    } catch {
      state.readerFont = DEFAULT_READER_FONT;
      state.readerFontSize = DEFAULT_READER_SIZE;
    }
  }

  function applyTypography({ persist = false } = {}) {
    const font = normalizeReaderFont(state.readerFont);
    const size = clampReaderFontSize(state.readerFontSize);
    state.readerFont = font;
    state.readerFontSize = size;

    document.documentElement.dataset.readerFont = font;
    document.documentElement.style.setProperty("--reader-font-family", READER_FONT_STACKS[font]);
    document.documentElement.style.setProperty("--reader-font-size", `${size}px`);

    for (const pill of els.fontPills) {
      const isSelected = pill.dataset.readerFont === font;
      pill.classList.toggle("is-active", isSelected);
      pill.setAttribute("aria-pressed", String(isSelected));
    }

    if (els.fontSizeResetBtn) {
      els.fontSizeResetBtn.textContent = `${size}px`;
      const isModified = size !== DEFAULT_READER_SIZE;
      els.fontSizeResetBtn.classList.toggle("is-modified", isModified);
      els.fontSizeResetBtn.setAttribute(
        "aria-label",
        isModified
          ? `Font size ${size}px (click to reset to ${DEFAULT_READER_SIZE}px)`
          : `Font size ${size}px (default)`,
      );
    }
    if (els.fontSizeDecBtn) {
      els.fontSizeDecBtn.disabled = size <= MIN_READER_SIZE;
    }
    if (els.fontSizeIncBtn) {
      els.fontSizeIncBtn.disabled = size >= MAX_READER_SIZE;
    }

    if (persist) {
      try {
        window.localStorage.setItem(READER_FONT_KEY, font);
        window.localStorage.setItem(READER_SIZE_KEY, String(size));
      } catch {
        // Ignore storage errors when localStorage is unavailable.
      }
    }
  }

  function setReaderFont(family) {
    state.readerFont = normalizeReaderFont(family);
    applyTypography({ persist: true });
  }

  function stepReaderFontSize(delta) {
    state.readerFontSize = clampReaderFontSize(state.readerFontSize + delta);
    applyTypography({ persist: true });
  }

  function resetReaderFontSize() {
    state.readerFontSize = DEFAULT_READER_SIZE;
    applyTypography({ persist: true });
  }

  function closeAllOverlays() {
    state.voiceMenuOpen = false;
    state.sleepMenuOpen = false;
    state.toolsMenuOpen = false;
    state.libraryDrawerOpen = false;
    state.tocDrawerOpenMobile = false;
    syncOverlayUI();
  }

  function renderVaultSyncControl() {
    if (!els.syncVaultBtn) return;
    els.syncVaultBtn.hidden = !state.health.vaultGitEnabled;
  }

  function renderHealthBanner() {
    const kokoroStatus = state.health.status;
    const kokoroError = state.health.error;
    const pdfStatus = state.pdfModel.status;
    const pdfError = state.pdfModel.error;

    if (kokoroStatus === "ready" && pdfStatus === "ready") {
      els.modelBanner.hidden = true;
      els.modelBannerSpinner.hidden = true;
      els.modelBannerError.hidden = true;
      els.modelBannerError.textContent = "";
      stopHealthPolling();
      return;
    }

    const kokoroLoading = kokoroStatus === "loading";
    const pdfLoading = pdfStatus === "loading";
    const kokoroMissing = kokoroStatus === "missing_model";
    const pdfMissing = pdfStatus === "missing_model";

    els.modelBanner.hidden = false;
    if (kokoroLoading || pdfLoading) {
      els.modelBannerSpinner.hidden = false;
      if (kokoroLoading && pdfLoading) {
        els.modelBannerTitle.textContent = "Downloading voice & PDF models…";
        els.modelBannerText.textContent =
          "Pulling Kokoro voice weights and Indra ONNX PDF layout models into data/models/.";
      } else if (kokoroLoading) {
        els.modelBannerTitle.textContent = "Downloading Kokoro voice model…";
        els.modelBannerText.textContent =
          "Pulling kokoro-v1.0.onnx and voices-v1.0.bin into data/models/.";
      } else {
        els.modelBannerTitle.textContent = "Downloading PDF layout model…";
        els.modelBannerText.textContent =
          "Pulling Indra ONNX layout models into data/models/indra/.";
      }
      els.modelBannerError.hidden = true;
      els.modelBannerError.textContent = "";
      els.modelDownloadBtn.disabled = true;
      els.modelDownloadBtn.textContent = "Downloading…";
      startHealthPolling();
      return;
    }

    stopHealthPolling();
    els.modelBannerSpinner.hidden = true;
    const combinedError = [kokoroError, pdfError].filter(Boolean).join(" | ");

    if (kokoroMissing && pdfMissing) {
      els.modelBannerTitle.textContent = "Voice & PDF models are not downloaded yet.";
      els.modelBannerText.textContent =
        "Download the local Kokoro voice model (~300 MB) and PDF layout model (~120 MB) for offline reading.";
      els.modelDownloadBtn.textContent = combinedError ? "Retry Download" : "Download Models";
    } else if (kokoroMissing) {
      els.modelBannerTitle.textContent = "Kokoro voice model weights are missing.";
      els.modelBannerText.textContent =
        "Download the local ONNX voice model (~300 MB) to enable offline playback.";
      els.modelDownloadBtn.textContent = combinedError ? "Retry Download" : "Download Model";
    } else {
      els.modelBannerTitle.textContent = "PDF layout model weights are not downloaded yet.";
      els.modelBannerText.textContent =
        "Download the local Indra ONNX layout model (~120 MB) to convert PDF books offline.";
      els.modelDownloadBtn.textContent = combinedError ? "Retry Download" : "Download PDF Model";
    }

    els.modelDownloadBtn.disabled = false;
    if (combinedError) {
      els.modelBannerError.hidden = false;
      els.modelBannerError.textContent = `Last error: ${combinedError}`;
    } else {
      els.modelBannerError.hidden = true;
      els.modelBannerError.textContent = "";
    }
  }

  function startHealthPolling() {
    if (state.healthPollTimer !== null) return;
    state.healthPollTimer = window.setInterval(() => {
      void refreshHealth({ announceReady: true });
      if (state.pdfModel.status !== "ready") {
        void refreshImports({ announceReady: true });
      }
    }, HEALTH_POLL_MS);
  }

  function stopHealthPolling() {
    if (state.healthPollTimer !== null) {
      window.clearInterval(state.healthPollTimer);
      state.healthPollTimer = null;
    }
  }

  async function refreshHealth({ announceReady = false } = {}) {
    const prevStatus = state.health.status;
    try {
      const next = await fetchHealth();
      state.health = {
        status: next.status || "missing_model",
        error: next.error || null,
        vaultGitEnabled: Boolean(next.vault_git_enabled),
      };
      renderHealthBanner();
      renderVaultSyncControl();
      if (announceReady && prevStatus !== "ready" && state.health.status === "ready") {
        showToast("Kokoro voice model downloaded and ready.");
        await refreshVoices();
      }
    } catch {
      // Keep current state if transient poll fails.
    }
  }

  async function triggerModelDownload() {
    els.modelDownloadBtn.disabled = true;
    try {
      const needKokoro = state.health.status !== "ready";
      const needPdf = state.pdfModel.status !== "ready";
      const tasks = [];
      if (needKokoro) {
        tasks.push(
          startModelDownload().then((result) => {
            state.health = {
              status: result.status || "loading",
              error: result.error || null,
              vaultGitEnabled: state.health.vaultGitEnabled,
            };
          }),
        );
      }
      if (needPdf) {
        tasks.push(
          startPdfModelDownload().then((result) => {
            state.pdfModel = {
              status: result.status || "loading",
              error: result.error || null,
            };
          }),
        );
      }
      await Promise.all(tasks);
      renderHealthBanner();
      if (needKokoro && state.health.status === "ready") {
        showToast("Kokoro voice model is ready.");
        await refreshVoices();
      }
      if (needPdf && state.pdfModel.status === "ready") {
        showToast("PDF layout model is ready.");
      }
    } catch (err) {
      showToast(err?.detail || err?.message || "Could not start model download.", {
        isError: true,
      });
      await Promise.all([refreshHealth(), refreshImports()]);
    }
  }

  const VOICE_CATEGORY_GROUPS = Object.freeze([
    { key: "storytelling", label: "Storytelling & Fiction" },
    { key: "classic", label: "Classic & Literary" },
    { key: "late_night", label: "Late Night & Calm" },
    { key: "documentary", label: "Documentary & Non-Fiction" },
    { key: "special", label: "Special" },
  ]);

  function formatVoiceDisplayName(voice) {
    const raw = String(voice?.name || voice?.id || "");
    const stripped = raw.replace(/\s*\((?:US|UK)\s+(?:Female|Male)\)$/i, "").trim();
    return stripped || raw;
  }

  function formatVoiceMeta(voice) {
    if (!voice || typeof voice !== "object") return "";
    const parts = [];
    if (voice.accent === "en-gb") {
      parts.push("UK");
    } else if (voice.accent === "en-us") {
      parts.push("US");
    }
    if (voice.gender === "female") {
      parts.push("F");
    } else if (voice.gender === "male") {
      parts.push("M");
    }
    return parts.join(" · ");
  }

  const PREVIEW_PLAY_SVG =
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4" /></svg>';
  const PREVIEW_STOP_SVG =
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2" /></svg>';
  const PREVIEW_MAX_CACHE_ENTRIES = 64;

  const previewAudio = new Audio();
  previewAudio.preload = "auto";
  previewAudio.addEventListener("ended", () => {
    state.previewVoiceId = null;
    state.previewStatus = "idle";
    syncVoicePreviewButtons();
  });
  previewAudio.addEventListener("error", () => {
    if (!previewAudio.getAttribute("src") || state.previewStatus === "idle") {
      return;
    }
    stopVoicePreview();
    showToast("Could not play voice sample.", { isError: true });
  });

  function renderPreviewButtonIcon(button, status) {
    if (status === "playing") {
      button.innerHTML = PREVIEW_STOP_SVG;
    } else if (status === "loading") {
      const spinner = document.createElement("span");
      spinner.className = "spinner spinner-sm";
      spinner.setAttribute("aria-hidden", "true");
      button.replaceChildren(spinner);
    } else {
      button.innerHTML = PREVIEW_PLAY_SVG;
    }
  }

  function applyPreviewButtonState(button, voiceId) {
    const status = voiceId && voiceId === state.previewVoiceId ? state.previewStatus : "idle";
    const isPlaying = status === "playing";
    const isLoading = status === "loading";
    button.classList.toggle("is-playing", isPlaying);
    button.classList.toggle("is-loading", isLoading);
    button.setAttribute("aria-pressed", String(isPlaying || isLoading));
    button.title = isPlaying
      ? "Stop sample"
      : isLoading
        ? "Loading sample…"
        : "Listen to a sample";
    if (button.dataset.previewState !== status) {
      button.dataset.previewState = status;
      renderPreviewButtonIcon(button, status);
    }
  }

  function syncVoicePreviewButtons() {
    const buttons = els.voiceList.querySelectorAll(".voice-preview-btn");
    for (const button of buttons) {
      applyPreviewButtonState(button, button.dataset.previewVoiceId);
    }
  }

  function stopVoicePreview() {
    state.previewToken += 1;
    if (state.previewAbortController) {
      state.previewAbortController.abort();
      state.previewAbortController = null;
    }
    const hadActivity =
      state.previewStatus !== "idle" ||
      state.previewVoiceId !== null ||
      Boolean(previewAudio.getAttribute("src"));
    state.previewVoiceId = null;
    state.previewStatus = "idle";
    if (hadActivity) {
      previewAudio.pause();
      previewAudio.removeAttribute("src");
      previewAudio.load();
    }
    syncVoicePreviewButtons();
  }

  function revokePreviewBlobCache() {
    for (const url of state.previewBlobCache.values()) {
      URL.revokeObjectURL(url);
    }
    state.previewBlobCache.clear();
  }

  async function toggleVoicePreview(voiceId) {
    if (!voiceId) return;
    if (
      (state.previewStatus === "playing" || state.previewStatus === "loading") &&
      state.previewVoiceId === voiceId
    ) {
      stopVoicePreview();
      return;
    }

    stopVoicePreview();
    if (player.isPlaying) {
      player.pause({ commitProgress: true });
    }

    const token = ++state.previewToken;
    state.previewVoiceId = voiceId;
    state.previewStatus = "loading";
    syncVoicePreviewButtons();

    try {
      let url = state.previewBlobCache.get(voiceId);
      if (!url) {
        const controller = new AbortController();
        state.previewAbortController = controller;
        const blob = await fetchVoiceSampleBlob(voiceId, controller.signal);
        if (token !== state.previewToken || controller.signal.aborted) {
          return;
        }
        state.previewAbortController = null;
        url = URL.createObjectURL(blob);
        if (state.previewBlobCache.size >= PREVIEW_MAX_CACHE_ENTRIES) {
          const oldest = state.previewBlobCache.entries().next().value;
          if (oldest) {
            const [oldestKey, oldestUrl] = oldest;
            state.previewBlobCache.delete(oldestKey);
            URL.revokeObjectURL(oldestUrl);
          }
        }
        state.previewBlobCache.set(voiceId, url);
      }

      if (token !== state.previewToken) {
        return;
      }

      previewAudio.src = url;
      state.previewStatus = "playing";
      syncVoicePreviewButtons();
      await previewAudio.play();
    } catch (err) {
      if (err?.name === "AbortError" || token !== state.previewToken) {
        return;
      }
      stopVoicePreview();
      if (err instanceof ApiError && err.status === 503) {
        void refreshHealth();
        showToast("Voice model is missing. Download the model to preview custom voices.", {
          isError: true,
        });
        return;
      }
      if (err?.name === "NotAllowedError") {
        showToast("Browser blocked audio playback. Try clicking Play again.", { isError: true });
        return;
      }
      showToast(err?.detail || err?.message || "Could not load voice sample.", {
        isError: true,
      });
    }
  }

  function createVoiceRow(voiceOrId, isSelected) {
    const isObj = voiceOrId && typeof voiceOrId === "object";
    const voiceId = isObj ? voiceOrId.id : String(voiceOrId);
    const label = isObj ? formatVoiceDisplayName(voiceOrId) : voiceId;
    const meta = isObj ? formatVoiceMeta(voiceOrId) : "";
    const description = isObj && typeof voiceOrId.description === "string"
      ? voiceOrId.description.trim()
      : "";

    const row = document.createElement("div");
    row.className = isSelected ? "voice-row is-active" : "voice-row";
    row.dataset.voiceId = voiceId;

    const button = document.createElement("button");
    button.type = "button";
    button.className = isSelected ? "voice-option is-active" : "voice-option";
    button.setAttribute("role", "menuitemradio");
    button.setAttribute("aria-checked", String(isSelected));
    button.dataset.voiceId = voiceId;

    const copyEl = document.createElement("span");
    copyEl.className = "voice-option-copy";

    const topEl = document.createElement("span");
    topEl.className = "voice-option-top";

    const textSpan = document.createElement("span");
    textSpan.className = "voice-option-label";
    textSpan.textContent = label;
    topEl.appendChild(textSpan);

    if (meta) {
      const metaSpan = document.createElement("span");
      metaSpan.className = "voice-option-meta";
      metaSpan.textContent = meta;
      topEl.appendChild(metaSpan);
    }

    copyEl.appendChild(topEl);

    if (description) {
      const descSpan = document.createElement("span");
      descSpan.className = "voice-option-desc";
      descSpan.textContent = description;
      copyEl.appendChild(descSpan);
    }

    const checkSpan = document.createElement("span");
    checkSpan.className = "voice-option-check";
    checkSpan.setAttribute("aria-hidden", "true");
    checkSpan.textContent = "✓";

    button.append(copyEl, checkSpan);

    const previewBtn = document.createElement("button");
    previewBtn.type = "button";
    previewBtn.className = "voice-preview-btn";
    previewBtn.dataset.previewVoiceId = voiceId;
    previewBtn.setAttribute("aria-label", `Listen to a sample of ${label}`);
    applyPreviewButtonState(previewBtn, voiceId);

    row.append(button, previewBtn);
    return row;
  }

  function updateVoiceButtonTitle(voiceId, speedValue) {
    const match = state.voices.find((v) => v.id === voiceId);
    const voiceLabel = match ? match.name : voiceId || "Default";
    const speedLabel = formatSpeed(speedValue ?? player.pendingSpeed ?? 1.0);
    els.voiceBtn.title = `Voice: ${voiceLabel} · ${speedLabel}`;
  }

  function syncVoiceFilterPills() {
    for (const pill of els.voiceFilterPills) {
      const isSelected = pill.dataset.voiceFilter === state.voiceFilter;
      pill.classList.toggle("is-active", isSelected);
      pill.setAttribute("aria-pressed", String(isSelected));
    }
  }

  function appendVoiceGroup(fragment, label, voices, currentVoice) {
    if (!voices.length) return false;
    const heading = document.createElement("div");
    heading.className = "voice-group-heading";
    heading.textContent = label;
    fragment.appendChild(heading);

    let matched = false;
    for (const voice of voices) {
      const isSelected = voice.id === currentVoice;
      if (isSelected) matched = true;
      fragment.appendChild(createVoiceRow(voice, isSelected));
    }
    return matched;
  }

  function renderVoicesSelect(selectedVoice) {
    const current = selectedVoice || player.voice;
    const fragment = document.createDocumentFragment();
    const hasCategories = state.voices.some((v) => Boolean(v.category));

    if (els.voiceFilterBar) {
      els.voiceFilterBar.hidden = !hasCategories;
    }
    syncVoiceFilterPills();

    let matched = false;
    if (hasCategories) {
      const filter = state.voiceFilter || "all";
      if (filter === "all") {
        const customVoices = state.voices.filter((v) => !v.category);
        if (appendVoiceGroup(fragment, "Custom Voices", customVoices, current)) {
          matched = true;
        }
        for (const group of VOICE_CATEGORY_GROUPS) {
          const matching = state.voices.filter((v) => v.category === group.key);
          if (appendVoiceGroup(fragment, group.label, matching, current)) {
            matched = true;
          }
        }
        const baseUs = state.voices.filter((v) => v.category === "base" && v.accent === "en-us");
        const baseUk = state.voices.filter((v) => v.category === "base" && v.accent === "en-gb");
        if (appendVoiceGroup(fragment, "Base · US English", baseUs, current)) {
          matched = true;
        }
        if (appendVoiceGroup(fragment, "Base · UK English", baseUk, current)) {
          matched = true;
        }
      } else if (filter === "base") {
        const baseUs = state.voices.filter((v) => v.category === "base" && v.accent === "en-us");
        const baseUk = state.voices.filter((v) => v.category === "base" && v.accent === "en-gb");
        if (appendVoiceGroup(fragment, "Base · US English", baseUs, current)) {
          matched = true;
        }
        if (appendVoiceGroup(fragment, "Base · UK English", baseUk, current)) {
          matched = true;
        }
      } else {
        const group = VOICE_CATEGORY_GROUPS.find((item) => item.key === filter);
        const matching = state.voices.filter((v) => v.category === filter);
        if (appendVoiceGroup(fragment, group ? group.label : filter, matching, current)) {
          matched = true;
        }
      }
    } else {
      const groups = [
        { label: "US English", accent: "en-us" },
        { label: "UK English", accent: "en-gb" },
      ];
      for (const group of groups) {
        const matching = state.voices.filter((v) => v.accent === group.accent);
        if (appendVoiceGroup(fragment, group.label, matching, current)) {
          matched = true;
        }
      }
    }

    const currentKnown = state.voices.some((v) => v.id === current);
    if (!matched && current && !currentKnown && (!hasCategories || state.voiceFilter === "all")) {
      fragment.appendChild(createVoiceRow(current, true));
    } else if (fragment.childElementCount === 0) {
      const emptyEl = document.createElement("div");
      emptyEl.className = "voice-empty";
      emptyEl.textContent = "No voices in this style.";
      fragment.appendChild(emptyEl);
    }

    els.voiceList.replaceChildren(fragment);
    updateVoiceButtonTitle(current, player.pendingSpeed);
  }

  function syncVoiceSelection(selectedVoice, speedValue) {
    const current = selectedVoice || player.voice;
    const options = els.voiceList.querySelectorAll(".voice-option");
    let matched = false;
    for (const option of options) {
      const isSelected = option.dataset.voiceId === current;
      if (isSelected) matched = true;
      option.classList.toggle("is-active", isSelected);
      option.setAttribute("aria-checked", String(isSelected));
      const row = option.closest(".voice-row");
      if (row) {
        row.classList.toggle("is-active", isSelected);
      }
    }
    if (!matched && current && !state.voices.some((v) => v.id === current)) {
      renderVoicesSelect(current);
    }
    updateVoiceButtonTitle(current, speedValue);
  }

  async function refreshVoices() {
    try {
      const voices = await fetchVoices();
      if (Array.isArray(voices)) {
        state.voices = voices;
        renderVoicesSelect(player.voice);
      }
    } catch {
      // Leave current catalog intact if refresh fails.
    }
  }

  function formatBookProgress(entry) {
    const chCount = Number(entry.chapter_count) || 0;
    if (entry.reading_state) {
      const chNum = Math.min(chCount || 1, (entry.reading_state.chapter_index || 0) + 1);
      return `Resume at Chapter ${chNum} of ${chCount || 1}`;
    }
    return "Not started";
  }

  function isActiveImportStatus(status) {
    return (
      status === "queued" ||
      status === "downloading_model" ||
      status === "running" ||
      status === "saving"
    );
  }

  function hasActiveImports() {
    return state.importJobs.some((job) => isActiveImportStatus(job.status));
  }

  function upsertImportJob(job) {
    if (!job || !job.id) return;
    const idx = state.importJobs.findIndex((item) => item.id === job.id);
    if (idx >= 0) {
      state.importJobs[idx] = job;
    } else {
      state.importJobs.unshift(job);
    }
  }

  function syncImportBadge() {
    if (!els.libraryImportBadge) return;
    const activeCount = state.importJobs.filter((job) => isActiveImportStatus(job.status)).length;
    if (activeCount > 0) {
      els.libraryImportBadge.hidden = false;
      els.libraryImportBadge.textContent = String(activeCount);
      els.libraryToggleBtn.title = `Library (${activeCount} PDF converting)`;
    } else {
      els.libraryImportBadge.hidden = true;
      els.libraryImportBadge.textContent = "";
      els.libraryToggleBtn.title = "";
    }
  }

  function startImportPolling() {
    if (state.importPollTimer !== null) return;
    state.importPollTimer = window.setInterval(() => {
      void refreshImports({ announceReady: true });
    }, IMPORT_POLL_MS);
  }

  function stopImportPolling() {
    if (state.importPollTimer !== null) {
      window.clearInterval(state.importPollTimer);
      state.importPollTimer = null;
    }
  }

  async function handleCancelOrDismissImport(jobId) {
    try {
      const res = await cancelOrDismissImport(jobId);
      if (res && res.job && res.job.status === "cancelled") {
        state.importJobs = state.importJobs.filter((item) => item.id !== jobId);
        void cancelOrDismissImport(jobId).catch(() => {});
        showToast("PDF import cancelled.");
      } else {
        state.importJobs = state.importJobs.filter((item) => item.id !== jobId);
      }
      syncImportBadge();
      renderBooks();
    } catch (err) {
      if (err?.status === 404) {
        state.importJobs = state.importJobs.filter((item) => item.id !== jobId);
        syncImportBadge();
        renderBooks();
        return;
      }
      showToast(err?.detail || "Could not cancel PDF import.", { isError: true });
    }
  }

  async function refreshImports({ announceReady = false } = {}) {
    const prevPdfStatus = state.pdfModel.status;
    try {
      const payload = await fetchImports();
      const jobs = Array.isArray(payload?.jobs) ? payload.jobs : [];
      state.importJobs = jobs;

      if (payload?.pdf_model) {
        state.pdfModel = {
          status: payload.pdf_model.status || "missing_model",
          error: payload.pdf_model.error || null,
        };
        renderHealthBanner();
        if (announceReady && prevPdfStatus !== "ready" && state.pdfModel.status === "ready") {
          showToast("PDF layout model downloaded and ready.");
        }
      }

      let hasNewCompletion = false;
      for (const job of jobs) {
        if (job.status === "completed") {
          if (!state.seenCompletedJobIds.has(job.id)) {
            state.seenCompletedJobIds.add(job.id);
            hasNewCompletion = true;
            showToast(`Imported "${job.book?.title || job.title_hint}".`);
          }
          void cancelOrDismissImport(job.id).catch(() => {});
        } else if (job.status === "failed") {
          if (!state.seenFailedJobIds.has(job.id)) {
            state.seenFailedJobIds.add(job.id);
            showToast(job.error || `Failed to convert "${job.title_hint}".`, {
              isError: true,
            });
          }
        } else if (job.status === "cancelled") {
          void cancelOrDismissImport(job.id).catch(() => {});
        }
      }

      if (hasNewCompletion) {
        await refreshBooks();
      } else {
        renderBooks();
      }
      syncImportBadge();

      const activeCount = Number(payload?.active_count ?? 0);
      if (activeCount > 0 || state.pdfModel.status === "loading") {
        startImportPolling();
      } else {
        stopImportPolling();
      }
    } catch {
      // Keep current state if transient poll fails.
    }
  }

  function renderImportCard(job) {
    const isFailed = job.status === "failed";
    const isActive = isActiveImportStatus(job.status);

    const li = document.createElement("li");
    li.className = isFailed
      ? "book-card is-importing is-import-error"
      : "book-card is-importing";
    li.dataset.importJobId = job.id;

    const mainEl = document.createElement("div");
    mainEl.className = "book-card-main";

    const titleRow = document.createElement("div");
    titleRow.className = "book-card-title-row";

    const titleEl = document.createElement("span");
    titleEl.className = "book-card-title";
    titleEl.textContent = job.title_hint || job.filename || "Untitled PDF";

    const badgeEl = document.createElement("span");
    badgeEl.className = "book-format-badge";
    badgeEl.textContent = "PDF";

    titleRow.appendChild(titleEl);
    titleRow.appendChild(badgeEl);
    mainEl.appendChild(titleRow);

    const stageEl = document.createElement("div");
    stageEl.className = isFailed ? "import-stage-row is-error" : "import-stage-row";
    stageEl.textContent = isFailed
      ? job.error || "Conversion failed."
      : job.stage || "Converting…";
    mainEl.appendChild(stageEl);

    if (isActive) {
      const track = document.createElement("div");
      track.className = "import-progress-track";
      const fill = document.createElement("div");
      if (typeof job.progress === "number" && Number.isFinite(job.progress)) {
        const pct = Math.max(4, Math.min(100, Math.round(job.progress * 100)));
        fill.className = "import-progress-fill";
        fill.style.width = `${pct}%`;
      } else {
        fill.className = "import-progress-fill is-indeterminate";
      }
      track.appendChild(fill);
      mainEl.appendChild(track);
    }

    const actionsEl = document.createElement("div");
    actionsEl.className = "book-card-actions";
    const actionBtn = document.createElement("button");
    actionBtn.type = "button";
    actionBtn.className = "btn btn-secondary btn-sm";
    actionBtn.textContent = isActive ? "Cancel" : "Dismiss";
    actionBtn.addEventListener("click", () => {
      void handleCancelOrDismissImport(job.id);
    });
    actionsEl.appendChild(actionBtn);

    li.appendChild(mainEl);
    li.appendChild(actionsEl);
    return li;
  }

  function renderBooks() {
    const count = state.books.length;
    const visibleJobs = state.importJobs.filter(
      (job) => job.status !== "completed" && job.status !== "cancelled",
    );

    els.libraryCount.textContent = count === 1 ? "1 book" : `${count} books`;
    els.libraryEmpty.hidden = count > 0 || visibleJobs.length > 0;

    const fragment = document.createDocumentFragment();
    for (const job of visibleJobs) {
      fragment.appendChild(renderImportCard(job));
    }
    for (const entry of state.books) {
      const li = document.createElement("li");
      li.className = "book-card";
      li.dataset.bookId = entry.id;
      if (state.currentBook && state.currentBook.id === entry.id) {
        li.classList.add("is-current");
      }

      const mainBtn = document.createElement("button");
      mainBtn.type = "button";
      mainBtn.className = "book-card-main";
      mainBtn.addEventListener("click", () => {
        void openBook(entry.id);
      });

      const titleEl = document.createElement("div");
      titleEl.className = "book-card-title";
      titleEl.textContent = entry.title || "Untitled EPUB";
      mainBtn.appendChild(titleEl);

      const authorEl = document.createElement("div");
      authorEl.className = "book-card-author";
      const chCount = Number(entry.chapter_count) || 0;
      const chWord = chCount === 1 ? "chapter" : "chapters";
      authorEl.textContent = `${entry.author || "Unknown Author"} · ${chCount} ${chWord}`;
      mainBtn.appendChild(authorEl);

      const progressEl = document.createElement("div");
      progressEl.className = "book-card-progress";
      progressEl.textContent = formatBookProgress(entry);
      mainBtn.appendChild(progressEl);

      const actionsEl = document.createElement("div");
      actionsEl.className = "book-card-actions";

      if (state.confirmDeleteBookId === entry.id) {
        const confirmBtn = document.createElement("button");
        confirmBtn.type = "button";
        confirmBtn.className = "btn btn-danger btn-sm";
        confirmBtn.textContent = "Confirm";
        confirmBtn.addEventListener("click", () => {
          void handleDeleteBook(entry.id);
        });

        const cancelBtn = document.createElement("button");
        cancelBtn.type = "button";
        cancelBtn.className = "btn btn-secondary btn-sm";
        cancelBtn.textContent = "Cancel";
        cancelBtn.addEventListener("click", () => {
          state.confirmDeleteBookId = null;
          renderBooks();
        });

        actionsEl.appendChild(confirmBtn);
        actionsEl.appendChild(cancelBtn);
      } else {
        const openBtn = document.createElement("button");
        openBtn.type = "button";
        openBtn.className = "btn btn-secondary btn-sm";
        openBtn.dataset.role = "open-book";
        openBtn.textContent = entry.reading_state ? "Continue" : "Read";
        openBtn.addEventListener("click", () => {
          void openBook(entry.id);
        });

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "icon-btn";
        delBtn.title = `Delete ${entry.title}`;
        delBtn.setAttribute("aria-label", `Delete ${entry.title}`);
        delBtn.innerHTML =
          '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>';
        delBtn.addEventListener("click", () => {
          state.confirmDeleteBookId = entry.id;
          renderBooks();
        });

        actionsEl.appendChild(openBtn);
        actionsEl.appendChild(delBtn);
      }

      li.appendChild(mainBtn);
      li.appendChild(actionsEl);
      fragment.appendChild(li);
    }

    els.bookList.replaceChildren(fragment);
  }

  async function refreshBooks() {
    try {
      const books = await fetchBooks();
      state.books = Array.isArray(books) ? books : [];
      renderBooks();
    } catch (err) {
      showToast(err?.detail || "Failed to load book library.", { isError: true });
    }
  }

  async function handleDeleteBook(bookId) {
    state.confirmDeleteBookId = null;
    try {
      await deleteBook(bookId);
      if (state.currentBook && state.currentBook.id === bookId) {
        closeBookToLibrary();
      }
      await refreshBooks();
      showToast("Book removed from library.");
    } catch (err) {
      showToast(err?.detail || "Could not delete book.", { isError: true });
    }
  }

  async function handleUploadFiles(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (!files.length) return;

    const validFiles = files.filter((file) => {
      const lower = file.name.toLowerCase();
      return lower.endsWith(".epub") || lower.endsWith(".pdf");
    });
    if (!validFiles.length) {
      showToast("Please select a valid .epub or .pdf file.", { isError: true });
      return;
    }

    els.epubDropzone.classList.add("is-uploading");
    let lastImportedId = null;
    let instantCount = 0;
    let queuedPdf = false;

    try {
      for (let i = 0; i < validFiles.length; i += 1) {
        const file = validFiles[i];
        els.uploadStatus.textContent =
          validFiles.length > 1
            ? `Importing ${i + 1} of ${validFiles.length}: ${file.name}…`
            : `Importing ${file.name}…`;
        const res = await uploadBook(file);
        if (res.job) {
          queuedPdf = true;
          upsertImportJob(res.job);
          syncImportBadge();
          renderBooks();
          startImportPolling();
          if (res.already_queued) {
            showToast(`"${res.job.title_hint}" is already converting.`);
          } else {
            showToast(`Converting "${res.job.title_hint}" in the background…`);
          }
        } else if (res.book) {
          instantCount += 1;
          lastImportedId = res.book.id || lastImportedId;
          if (res.already_exists) {
            showToast(`"${res.book.title}" is already in your library.`);
          } else {
            showToast(`Imported "${res.book.title}".`);
          }
        }
      }
      if (instantCount > 0) {
        await refreshBooks();
      }
      if (validFiles.length === 1 && !queuedPdf && lastImportedId) {
        await openBook(lastImportedId);
      }
    } catch (err) {
      showToast(err?.detail || err?.message || "Failed to import book.", { isError: true });
    } finally {
      els.epubDropzone.classList.remove("is-uploading");
      els.uploadStatus.textContent = "";
      els.epubFileInput.value = "";
    }
  }

  function renderToc() {
    const fragment = document.createDocumentFragment();
    let activeBtn = null;

    for (const ch of state.chapters) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "toc-item";
      if (ch.chapter_index === state.currentChapterIndex) {
        btn.classList.add("is-active");
        btn.setAttribute("aria-current", "true");
        activeBtn = btn;
      }

      const idxSpan = document.createElement("span");
      idxSpan.className = "toc-item-index";
      idxSpan.textContent = String(ch.chapter_index + 1);

      const titleSpan = document.createElement("span");
      titleSpan.className = "toc-item-title";
      titleSpan.textContent = ch.title || `Chapter ${ch.chapter_index + 1}`;

      btn.appendChild(idxSpan);
      btn.appendChild(titleSpan);
      btn.addEventListener("click", (event) => {
        blurPointerButton(event);
        if (isMobileViewport()) {
          state.tocDrawerOpenMobile = false;
          syncOverlayUI();
        }
        if (ch.chapter_index !== state.currentChapterIndex) {
          void loadChapter(ch.chapter_index, {
            autoplay: player.isPlaying,
            seekEdgeOnEmpty: 1,
          });
        }
      });
      fragment.appendChild(btn);
    }

    els.tocList.replaceChildren(fragment);
    if (activeBtn) {
      activeBtn.scrollIntoView({ block: "nearest" });
    }
  }

  function syncSpeedSelect(speedValue) {
    const num = Number(speedValue);
    let matched = false;
    for (const option of els.speedSelect.options) {
      if (Math.abs(Number(option.value) - num) < 0.001) {
        els.speedSelect.value = option.value;
        matched = true;
        break;
      }
    }
    if (!matched) {
      let customOption = els.speedSelect.querySelector('option[data-custom="true"]');
      if (!customOption) {
        customOption = document.createElement("option");
        customOption.dataset.custom = "true";
        els.speedSelect.appendChild(customOption);
      }
      customOption.value = String(num);
      customOption.textContent = formatSpeed(num);
      els.speedSelect.value = customOption.value;
    }
  }

  function renderPlayerState(snapshot) {
    const hasPlayable = snapshot.activeSeq !== null && snapshot.position.total > 0;
    const playbackState =
      snapshot.playbackState ||
      (snapshot.isPlaying ? (snapshot.isBuffering ? "loading" : "playing") : "idle");
    const isActive = playbackState === "playing" || playbackState === "loading";

    els.playPauseBtn.disabled = !hasPlayable;
    els.playPauseBtn.dataset.state = playbackState;
    els.playPauseBtn.classList.toggle("is-playing", isActive);
    els.playPauseBtn.setAttribute("aria-label", isActive ? "Pause" : "Play");
    els.playPauseBtn.setAttribute("aria-pressed", String(isActive));
    els.iconPlay.toggleAttribute("hidden", isActive);
    els.iconPause.toggleAttribute("hidden", !isActive);

    const totalChapters = state.chapters.length;
    els.prevChapterBtn.disabled = state.currentChapterIndex <= 0;
    els.nextChapterBtn.disabled = state.currentChapterIndex >= totalChapters - 1;
    els.prevChunkBtn.disabled = !hasPlayable;
    els.nextChunkBtn.disabled = !hasPlayable;

    if (snapshot.position.total > 0) {
      els.chunkProgressLabel.textContent = `Chunk ${snapshot.position.current} / ${snapshot.position.total}`;
    } else {
      els.chunkProgressLabel.textContent = "No audio chunks";
    }

    els.playbackSpinner.hidden = !snapshot.isBuffering;
    if (snapshot.isBuffering) {
      els.playbackStatusText.textContent = "Synthesizing…";
    } else if (snapshot.sleepPendingStop) {
      els.playbackStatusText.textContent = "Stopping after chunk…";
    } else {
      els.playbackStatusText.textContent = "";
    }

    syncVoiceSelection(snapshot.voice, snapshot.pendingSpeed);
    syncSpeedSelect(snapshot.pendingSpeed);

    const sleepActive = snapshot.sleepMode !== "off";
    els.sleepBtn.classList.toggle("is-active", sleepActive);
    if (snapshot.sleepMode === "timed") {
      els.sleepBadge.textContent = snapshot.sleepPendingStop
        ? "Finishing"
        : formatCountdown(snapshot.sleepRemainingSec);
    } else if (snapshot.sleepMode === "end_of_chapter") {
      els.sleepBadge.textContent = "Chapter end";
    } else {
      els.sleepBadge.textContent = "Sleep";
    }

    for (const option of els.sleepOptions) {
      const mode = option.dataset.sleepMode;
      let isCurrent = mode === snapshot.sleepMode;
      if (mode === "timed") {
        const mins = Number(option.dataset.minutes || 0);
        isCurrent =
          snapshot.sleepMode === "timed" &&
          Math.ceil(snapshot.sleepRemainingSec / 60) <= mins &&
          mins > 0 &&
          option.dataset.selectedMinutes === "true";
      }
      if (snapshot.sleepMode !== "timed") {
        delete option.dataset.selectedMinutes;
      }
      option.classList.toggle("is-active", isCurrent);
      option.setAttribute("aria-checked", String(isCurrent));
    }
  }

  function clearProgressTimer() {
    if (state.progressSaveTimer !== null) {
      window.clearTimeout(state.progressSaveTimer);
      state.progressSaveTimer = null;
    }
  }

  function updateLocalBookReadingState(bookId, payload) {
    const entry = state.books.find((item) => item.id === bookId);
    if (!entry) return;

    const prevHadState = Boolean(entry.reading_state);
    const prevChapterIndex = entry.reading_state ? entry.reading_state.chapter_index : null;
    entry.reading_state = {
      book_id: bookId,
      ...payload,
      updated_at: new Date().toISOString(),
    };

    if (prevHadState && prevChapterIndex === entry.reading_state.chapter_index) {
      return;
    }

    const card = Array.from(els.bookList.children).find(
      (el) => el.dataset?.bookId === bookId,
    );
    if (!card) {
      renderBooks();
      return;
    }

    const progressEl = card.querySelector(".book-card-progress");
    if (progressEl) {
      progressEl.textContent = formatBookProgress(entry);
    }
    const openBtn = card.querySelector('button[data-role="open-book"]');
    if (openBtn) {
      openBtn.textContent = entry.reading_state ? "Continue" : "Read";
    }
  }

  function flushProgressSave({ keepalive = false } = {}) {
    clearProgressTimer();
    if (!state.currentBook || player.bookId !== state.currentBook.id) return;
    if (player.activeSeq === null) return;

    const bookId = state.currentBook.id;
    const payload = player.getBookmarkCoordinates();
    updateLocalBookReadingState(bookId, payload);

    void saveProgress(bookId, payload, { keepalive }).catch(() => {
      // Keep reading uninterrupted on transient save errors.
    });
  }

  function scheduleProgressSave() {
    clearProgressTimer();
    state.progressSaveTimer = window.setTimeout(() => {
      state.progressSaveTimer = null;
      flushProgressSave();
    }, PROGRESS_SAVE_DEBOUNCE_MS);
  }

  const reader = new ReaderView({
    scrollerEl: els.readerScroller,
    contentEl: els.readerContent,
    jumpBtnEl: els.jumpToPlayingBtn,
    onChunkClick: (seq) => {
      player.selectChunk(seq, { autoplay: true });
    },
    onChapterNav: (direction) => {
      if (direction === "prev") {
        goPrevChapter({ autoplay: player.isPlaying });
      } else {
        goNextChapter({ autoplay: player.isPlaying });
      }
    },
  });

  const player = new AudioPlayer({
    onStateChange: (snapshot) => {
      if (snapshot.isPlaying && state.previewStatus !== "idle") {
        stopVoicePreview();
      }
      renderPlayerState(snapshot);
    },
    onChunkChange: (chunk, scrollOpts) => {
      reader.setActiveChunk(chunk ? chunk.seq : null, scrollOpts);
    },
    onChapterBoundary: (direction, { autoplay }) => {
      if (direction === "next") {
        if (state.currentChapterIndex + 1 < state.chapters.length) {
          void loadChapter(state.currentChapterIndex + 1, {
            autoplay,
            seekEdgeOnEmpty: 1,
          });
        } else {
          player.pause({ commitProgress: true });
          if (autoplay) {
            showToast("Reached the end of the book.");
          }
        }
      } else if (direction === "prev") {
        if (state.currentChapterIndex - 1 >= 0) {
          void loadChapter(state.currentChapterIndex - 1, {
            autoplay,
            startAtEnd: true,
            seekEdgeOnEmpty: -1,
          });
        }
      }
    },
    onProgressCommit: ({ immediate }) => {
      if (immediate) {
        flushProgressSave();
      } else {
        scheduleProgressSave();
      }
    },
    onModelNotReady: () => {
      void refreshHealth();
      showToast("Voice model is missing. Click Download Model in the banner above.", {
        isError: true,
      });
    },
    onSleepTriggered: (reason) => {
      const label =
        reason === "end_of_chapter" ? "Sleep timer paused at end of chapter." : "Sleep timer paused playback.";
      showToast(label);
    },
    onError: (msg) => {
      showToast(msg, { isError: true });
    },
  });

  async function loadChapter(
    chapterIndex,
    {
      bookmark = null,
      startSeq = null,
      startAtEnd = false,
      autoplay = false,
      seekEdgeOnEmpty = 0,
      commitProgress = true,
    } = {},
  ) {
    if (!state.currentBook || !state.chapters.length) return;
    const bounded = Math.max(0, Math.min(state.chapters.length - 1, chapterIndex));
    const token = ++state.loadToken;
    const book = state.currentBook;

    try {
      let targetIndex = bounded;
      let chunks = await fetchChapterChunks(book.id, targetIndex, state.chunkerOverrides);
      if (token !== state.loadToken) return;

      if (seekEdgeOnEmpty !== 0 && findFirstPlayableSeq(chunks) === null) {
        const step = seekEdgeOnEmpty > 0 ? 1 : -1;
        while (
          targetIndex + step >= 0 &&
          targetIndex + step < state.chapters.length
        ) {
          targetIndex += step;
          chunks = await fetchChapterChunks(book.id, targetIndex, state.chunkerOverrides);
          if (token !== state.loadToken) return;
          if (findFirstPlayableSeq(chunks) !== null) break;
        }
      }

      state.currentChapterIndex = targetIndex;
      const chapterSummary = state.chapters[targetIndex];
      els.headerBookTitle.textContent = book.title;
      els.headerChapterTitle.textContent =
        chapterSummary?.title || `Chapter ${targetIndex + 1}`;

      const resolvedStartSeq = startAtEnd
        ? findLastPlayableSeq(chunks)
        : startSeq;
      const shouldAutoplay = Boolean(autoplay && player.isPlaying);

      reader.renderChapter({
        chapter: chapterSummary,
        chapterIndex: targetIndex,
        totalChapters: state.chapters.length,
        chunks,
      });
      renderToc();

      player.loadChapter({
        book,
        chapterIndex: targetIndex,
        chapterTitle: chapterSummary?.title || `Chapter ${targetIndex + 1}`,
        chunks,
        voice: player.voice,
        speed: player.pendingSpeed,
        bookmark,
        startSeq: resolvedStartSeq,
        autoplay: shouldAutoplay,
        chunkerOverrides: state.chunkerOverrides,
      });

      if (commitProgress && !bookmark) {
        flushProgressSave();
      }
    } catch (err) {
      if (token !== state.loadToken) return;
      if (autoplay) {
        player.pause({ commitProgress: false });
      }
      showToast(err?.detail || "Failed to load chapter.", { isError: true });
    }
  }

  async function openBook(bookId, { updateHash = true } = {}) {
    if (!bookId) return;
    flushProgressSave();

    const token = ++state.loadToken;
    try {
      const detail = await fetchBookDetail(bookId);
      if (token !== state.loadToken) return;

      state.currentBook = detail.book;
      state.chapters = Array.isArray(detail.chapters) ? detail.chapters : [];
      state.mode = "reader";
      state.libraryDrawerOpen = false;
      state.tocDrawerOpenMobile = false;
      state.voiceMenuOpen = false;
      state.sleepMenuOpen = false;
      state.toolsMenuOpen = false;
      state.confirmDeleteBookId = null;

      if (updateHash) {
        const nextHash = `#/book/${encodeURIComponent(bookId)}`;
        if (window.location.hash !== nextHash) {
          window.location.hash = nextHash;
        }
      }

      const saved = detail.reading_state;
      const defaultVoice =
        saved?.voice ||
        state.voices[0]?.id ||
        "af_heart";
      const defaultSpeed = saved?.speed ?? 1.0;

      player.voice = defaultVoice;
      player.speed = defaultSpeed;
      player.pendingSpeed = defaultSpeed;
      renderVoicesSelect(defaultVoice);

      syncOverlayUI();
      renderBooks();

      if (!state.chapters.length) {
        els.headerBookTitle.textContent = detail.book.title;
        els.headerChapterTitle.textContent = "Empty book";
        reader.renderChapter({
          chapter: { title: "No Chapters" },
          chapterIndex: 0,
          totalChapters: 0,
          chunks: [],
        });
        renderToc();
        player.loadChapter({
          book: detail.book,
          chapterIndex: 0,
          chapterTitle: "Empty book",
          chunks: [],
          voice: defaultVoice,
          speed: defaultSpeed,
          autoplay: false,
        });
        return;
      }

      const initialChapter = Math.max(
        0,
        Math.min(state.chapters.length - 1, saved?.chapter_index ?? 0),
      );

      await loadChapter(initialChapter, {
        bookmark: saved,
        autoplay: false,
        commitProgress: false,
      });
    } catch (err) {
      if (token !== state.loadToken) return;
      showToast(err?.detail || "Could not open book.", { isError: true });
      if (state.mode !== "reader") {
        window.location.hash = "";
      }
    }
  }

  function closeBookToLibrary({ updateHash = true } = {}) {
    flushProgressSave();
    state.loadToken += 1;
    player.stopAndCleanup();
    state.currentBook = null;
    state.chapters = [];
    state.currentChapterIndex = 0;
    state.mode = "library";
    closeAllOverlays();
    renderBooks();
    if (updateHash && window.location.hash) {
      window.location.hash = "";
    }
  }

  function goPrevChapter({ autoplay = player.isPlaying } = {}) {
    if (state.currentChapterIndex <= 0) return;
    void loadChapter(state.currentChapterIndex - 1, {
      autoplay,
      seekEdgeOnEmpty: -1,
    });
  }

  function goNextChapter({ autoplay = player.isPlaying } = {}) {
    if (state.currentChapterIndex >= state.chapters.length - 1) return;
    void loadChapter(state.currentChapterIndex + 1, {
      autoplay,
      seekEdgeOnEmpty: 1,
    });
  }

  async function handleDownloadPronunciationPrompt() {
    if (!state.currentBook || state.isDownloadingPrompt) return;
    const bookId = state.currentBook.id;
    state.isDownloadingPrompt = true;
    els.downloadPromptBtn.disabled = true;
    showToast("Scanning book for tricky words…", { durationMs: 2200 });

    try {
      const { blob, filename } = await downloadPronunciationPrompt(bookId, {
        voice: player.voice,
      });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      link.hidden = true;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => {
        URL.revokeObjectURL(url);
      }, 1000);
      showToast(`Downloaded ${filename}`);
    } catch (err) {
      showToast(
        err?.detail || err?.message || "Failed to generate pronunciation prompt.",
        { isError: true },
      );
    } finally {
      state.isDownloadingPrompt = false;
      els.downloadPromptBtn.disabled = false;
    }
  }

  async function handleImportPronunciationsFile(fileList) {
    const file = fileList?.[0];
    els.pronunciationsFileInput.value = "";
    if (!file || !state.currentBook || state.isImportingPronunciations) return;

    const bookId = state.currentBook.id;
    state.isImportingPronunciations = true;
    els.importPronunciationsBtn.disabled = true;

    try {
      const rawText = await file.text();
      let parsed;
      try {
        parsed = JSON.parse(rawText);
      } catch {
        throw new Error("Selected file is not valid JSON.");
      }
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("Pronunciation file must contain a JSON object.");
      }

      const result = await uploadBookPronunciations(bookId, parsed);
      if (state.currentBook?.id === bookId) {
        player.refreshAudio();
      }
      const count = Number(result?.count ?? 0);
      const word = count === 1 ? "override" : "overrides";
      showToast(`Applied ${count} pronunciation ${word}.`);
    } catch (err) {
      showToast(
        err?.detail || err?.message || "Failed to import pronunciation overrides.",
        { isError: true },
      );
    } finally {
      state.isImportingPronunciations = false;
      els.importPronunciationsBtn.disabled = false;
    }
  }

  async function handleOpenVaultFolder() {
    if (state.isOpeningVault) return;
    state.isOpeningVault = true;
    els.openVaultBtn.disabled = true;
    try {
      const result = await openVaultFolder();
      const openedPath = result?.path || "vault";
      showToast(`Opened vault folder: ${openedPath}`);
    } catch (err) {
      showToast(err?.detail || err?.message || "Could not open vault folder.", {
        isError: true,
      });
    } finally {
      state.isOpeningVault = false;
      els.openVaultBtn.disabled = false;
    }
  }

  async function handleSyncVault() {
    if (state.isSyncingVault || !state.health.vaultGitEnabled) return;
    state.isSyncingVault = true;
    if (els.syncVaultBtn) {
      els.syncVaultBtn.disabled = true;
      els.syncVaultBtn.setAttribute("aria-busy", "true");
    }
    if (els.syncVaultLabel) {
      els.syncVaultLabel.textContent = "Syncing…";
    }
    try {
      const result = await syncVaultToGitHub();
      showToast(result?.message || "Backed up vault to GitHub");
      state.toolsMenuOpen = false;
      syncOverlayUI();
    } catch (err) {
      showToast(err?.detail || err?.message || "Failed to sync vault to GitHub.", {
        isError: true,
      });
      if (err?.status === 400) {
        void refreshHealth();
      }
    } finally {
      state.isSyncingVault = false;
      if (els.syncVaultBtn) {
        els.syncVaultBtn.disabled = false;
        els.syncVaultBtn.removeAttribute("aria-busy");
      }
      if (els.syncVaultLabel) {
        els.syncVaultLabel.textContent = "Sync vault to GitHub";
      }
    }
  }

  function bindUIEvents() {
    els.brandHomeBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      if (state.mode === "reader") {
        closeBookToLibrary();
      }
    });

    els.libraryToggleBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      if (state.mode !== "reader") return;
      state.libraryDrawerOpen = !state.libraryDrawerOpen;
      state.tocDrawerOpenMobile = false;
      state.voiceMenuOpen = false;
      state.sleepMenuOpen = false;
      state.toolsMenuOpen = false;
      syncOverlayUI();
    });

    els.libraryCloseBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      state.libraryDrawerOpen = false;
      syncOverlayUI();
    });

    els.toolsMenuBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      e.stopPropagation();
      state.toolsMenuOpen = !state.toolsMenuOpen;
      state.voiceMenuOpen = false;
      state.sleepMenuOpen = false;
      state.libraryDrawerOpen = false;
      state.tocDrawerOpenMobile = false;
      syncOverlayUI();
      if (state.toolsMenuOpen) {
        void refreshHealth();
      }
    });

    for (const pill of els.fontPills) {
      pill.addEventListener("click", (e) => {
        blurPointerButton(e);
        setReaderFont(pill.dataset.readerFont);
      });
    }

    els.fontSizeDecBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      stepReaderFontSize(-READER_SIZE_STEP);
    });

    els.fontSizeResetBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      resetReaderFontSize();
    });

    els.fontSizeIncBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      stepReaderFontSize(READER_SIZE_STEP);
    });

    els.openVaultBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      state.toolsMenuOpen = false;
      syncOverlayUI();
      void handleOpenVaultFolder();
    });

    if (els.syncVaultBtn) {
      els.syncVaultBtn.addEventListener("click", (e) => {
        blurPointerButton(e);
        void handleSyncVault();
      });
    }

    els.downloadPromptBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      state.toolsMenuOpen = false;
      syncOverlayUI();
      void handleDownloadPronunciationPrompt();
    });

    els.importPronunciationsBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      state.toolsMenuOpen = false;
      syncOverlayUI();
      if (!state.currentBook || state.isImportingPronunciations) return;
      els.pronunciationsFileInput.click();
    });

    els.pronunciationsFileInput.addEventListener("change", (e) => {
      void handleImportPronunciationsFile(e.target.files);
    });

    els.tocToggleBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      if (isMobileViewport()) {
        state.tocDrawerOpenMobile = !state.tocDrawerOpenMobile;
        state.libraryDrawerOpen = false;
      } else {
        state.tocCollapsedDesktop = !state.tocCollapsedDesktop;
      }
      state.voiceMenuOpen = false;
      state.sleepMenuOpen = false;
      state.toolsMenuOpen = false;
      syncOverlayUI();
    });

    els.tocCloseBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      state.tocDrawerOpenMobile = false;
      syncOverlayUI();
    });

    els.overlayBackdrop.addEventListener("click", () => {
      closeAllOverlays();
    });

    els.modelDownloadBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      void triggerModelDownload();
    });

    // Dropzone & file picker
    els.epubDropzone.addEventListener("click", () => {
      els.epubFileInput.click();
    });
    els.epubDropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.epubFileInput.click();
      }
    });
    els.epubFileInput.addEventListener("change", (e) => {
      void handleUploadFiles(e.target.files);
    });
    els.epubDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.epubDropzone.classList.add("is-dragover");
    });
    els.epubDropzone.addEventListener("dragleave", () => {
      els.epubDropzone.classList.remove("is-dragover");
    });
    els.epubDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      els.epubDropzone.classList.remove("is-dragover");
      if (e.dataTransfer?.files) {
        void handleUploadFiles(e.dataTransfer.files);
      }
    });

    // Transport buttons (blur on pointer click so Space keeps working as Play/Pause)
    els.playPauseBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      player.togglePlayPause();
    });
    els.prevChunkBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      player.prevChunk();
    });
    els.nextChunkBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      player.nextChunk();
    });
    els.prevChapterBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      goPrevChapter();
    });
    els.nextChapterBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      goNextChapter();
    });

    // Voice & Speed popout menu
    els.voiceBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      e.stopPropagation();
      state.voiceMenuOpen = !state.voiceMenuOpen;
      state.sleepMenuOpen = false;
      state.toolsMenuOpen = false;
      syncOverlayUI();
      if (state.voiceMenuOpen) {
        const activeOption = els.voiceList.querySelector(".voice-option.is-active");
        activeOption?.scrollIntoView({ block: "nearest" });
      }
    });
    for (const pill of els.voiceFilterPills) {
      pill.addEventListener("click", (e) => {
        blurPointerButton(e);
        e.stopPropagation();
        const nextFilter = pill.dataset.voiceFilter || "all";
        if (nextFilter === state.voiceFilter) return;
        state.voiceFilter = nextFilter;
        renderVoicesSelect(player.voice);
        els.voiceList.scrollTop = 0;
      });
    }
    els.voiceList.addEventListener("click", (e) => {
      const target = e.target;
      const previewBtn = target instanceof Element ? target.closest(".voice-preview-btn") : null;
      if (previewBtn) {
        blurPointerButton(e);
        e.stopPropagation();
        const voiceId = previewBtn.dataset.previewVoiceId;
        if (voiceId) {
          void toggleVoicePreview(voiceId);
        }
        return;
      }

      const option = target instanceof Element ? target.closest(".voice-option") : null;
      if (!option) return;
      blurPointerButton(e);
      e.stopPropagation();
      const voiceId = option.dataset.voiceId;
      if (voiceId) {
        if (player.isPlaying) {
          stopVoicePreview();
        }
        player.setVoice(voiceId);
      }
    });
    els.speedSelect.addEventListener("change", (e) => {
      player.setSpeed(Number(e.target.value));
      e.target.blur();
    });
    els.speedDecBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      player.stepSpeed(-1);
    });
    els.speedIncBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      player.stepSpeed(1);
    });

    // Sleep timer menu
    els.sleepBtn.addEventListener("click", (e) => {
      blurPointerButton(e);
      e.stopPropagation();
      state.sleepMenuOpen = !state.sleepMenuOpen;
      state.voiceMenuOpen = false;
      state.toolsMenuOpen = false;
      syncOverlayUI();
    });
    for (const option of els.sleepOptions) {
      option.addEventListener("click", (e) => {
        blurPointerButton(e);
        const mode = option.dataset.sleepMode || "off";
        const minutes = Number(option.dataset.minutes || 0);
        for (const opt of els.sleepOptions) {
          delete opt.dataset.selectedMinutes;
        }
        if (mode === "timed") {
          option.dataset.selectedMinutes = "true";
        }
        player.setSleepTimer(mode, minutes);
        state.sleepMenuOpen = false;
        syncOverlayUI();
      });
    }
    document.addEventListener("click", (e) => {
      const target = e.target;
      let changed = false;
      if (
        state.voiceMenuOpen &&
        target instanceof Node &&
        !els.voiceMenu.contains(target) &&
        !els.voiceBtn.contains(target)
      ) {
        state.voiceMenuOpen = false;
        changed = true;
      }
      if (
        state.sleepMenuOpen &&
        target instanceof Node &&
        !els.sleepMenu.contains(target) &&
        !els.sleepBtn.contains(target)
      ) {
        state.sleepMenuOpen = false;
        changed = true;
      }
      if (
        state.toolsMenuOpen &&
        target instanceof Node &&
        !els.toolsMenu.contains(target) &&
        !els.toolsMenuBtn.contains(target)
      ) {
        state.toolsMenuOpen = false;
        changed = true;
      }
      if (changed) {
        syncOverlayUI();
      }
    });

    window.addEventListener("resize", () => {
      syncOverlayUI();
    });

    window.addEventListener("hashchange", () => {
      const match = /^#\/book\/([^/]+)$/.exec(window.location.hash);
      if (match) {
        const targetId = decodeURIComponent(match[1]);
        if (!state.currentBook || state.currentBook.id !== targetId) {
          void openBook(targetId, { updateHash: false });
        }
      } else if (state.mode === "reader") {
        closeBookToLibrary({ updateHash: false });
      }
    });

    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") {
        flushProgressSave({ keepalive: true });
      }
    });

    window.addEventListener("beforeunload", (e) => {
      if (hasActiveImports()) {
        e.preventDefault();
        e.returnValue = "";
      }
    });

    window.addEventListener("pagehide", () => {
      flushProgressSave({ keepalive: true });
      stopVoicePreview();
      revokePreviewBlobCache();
      player.stopAndCleanup();
    });

    bindKeyboardShortcuts({
      canHandleReaderShortcuts: () => state.mode === "reader" && Boolean(state.currentBook),
      hasOpenOverlay,
      onTogglePlay: () => player.togglePlayPause(),
      onPrevChunk: () => player.prevChunk(),
      onNextChunk: () => player.nextChunk(),
      onPrevChapter: () => goPrevChapter(),
      onNextChapter: () => goNextChapter(),
      onDecreaseSpeed: () => player.stepSpeed(-1),
      onIncreaseSpeed: () => player.stepSpeed(1),
      onEscape: () => closeAllOverlays(),
    });
  }

  async function init() {
    loadTypographyPrefs();
    applyTypography({ persist: false });
    bindUIEvents();
    renderPlayerState(player.getSnapshot());
    syncOverlayUI();

    await Promise.all([
      refreshHealth(),
      refreshVoices(),
      refreshBooks(),
      refreshImports(),
    ]);

    const hashMatch = /^#\/book\/([^/]+)$/.exec(window.location.hash);
    if (hashMatch) {
      const targetId = decodeURIComponent(hashMatch[1]);
      if (state.books.some((item) => item.id === targetId)) {
        await openBook(targetId, { updateHash: false });
      } else {
        window.location.hash = "";
      }
    }
  }

  void init();
});
