/**
 * HTTP API client for Midnight Radio FastAPI endpoints.
 */

export class ApiError extends Error {
  /**
   * @param {number} status
   * @param {string} detail
   */
  constructor(status, detail) {
    super(detail || `Request failed (${status})`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail || `Request failed (${status})`;
  }
}

/**
 * Parse JSON error detail safely from a failed HTTP response.
 * @param {Response} response
 * @returns {Promise<string>}
 */
export async function parseErrorDetail(response) {
  const fallback = response.statusText || `HTTP ${response.status}`;
  try {
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      const data = await response.json();
      if (data && typeof data.detail === "string" && data.detail.trim()) {
        return data.detail.trim();
      }
      if (data && typeof data.error === "string" && data.error.trim()) {
        return data.error.trim();
      }
    } else {
      const text = (await response.text()).trim();
      if (text) return text;
    }
  } catch {
    // Ignore parse failures and fall back to status text.
  }
  return fallback;
}

/**
 * Read optional positive integer chunker query overrides from location.search.
 * Ensures chapter chunk fetching and chunk audio requests use the exact same config.
 * @returns {{ target_chars?: number, max_chars?: number }}
 */
export function getChunkerOverrides() {
  const params = new URLSearchParams(window.location.search);
  const overrides = {};

  const rawTarget = params.get("target_chars");
  const rawMax = params.get("max_chars");
  const target = rawTarget ? Number.parseInt(rawTarget, 10) : NaN;
  const max = rawMax ? Number.parseInt(rawMax, 10) : NaN;

  if (Number.isInteger(target) && target > 0) {
    overrides.target_chars = target;
  }
  if (Number.isInteger(max) && max > 0) {
    overrides.max_chars = max;
  }
  return overrides;
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, {
    cache: "no-store",
    ...options,
  });
  if (!response.ok) {
    throw new ApiError(response.status, await parseErrorDetail(response));
  }
  if (response.status === 204) {
    return null;
  }
  return response.json();
}

export function fetchHealth() {
  return requestJson("/api/health");
}

export function startModelDownload() {
  return requestJson("/api/models/download", { method: "POST" });
}

export function fetchVoices() {
  return requestJson("/api/voices");
}

/**
 * Build audio sample preview URL for a voice ID.
 * @param {string} voiceId
 */
export function buildVoiceSampleUrl(voiceId) {
  const query = new URLSearchParams();
  query.set("voice", voiceId);
  return `/api/voices/sample?${query.toString()}`;
}

/**
 * Fetch synthesized or bundled sample audio for a voice as a Blob.
 * Allows standard HTTP caching for bundled static samples.
 * @param {string} voiceId
 * @param {AbortSignal} [signal]
 * @returns {Promise<Blob>}
 */
export async function fetchVoiceSampleBlob(voiceId, signal) {
  const response = await fetch(buildVoiceSampleUrl(voiceId), { signal });
  if (!response.ok) {
    throw new ApiError(response.status, await parseErrorDetail(response));
  }
  return response.blob();
}

export function fetchBooks() {
  return requestJson("/api/books");
}

/**
 * Fetch active/finished PDF import jobs and PDF model readiness.
 * @returns {Promise<{ jobs: Array<object>, active_count: number, pdf_model: { status: string, error: string | null } }>}
 */
export function fetchImports() {
  return requestJson("/api/imports");
}

export function startPdfModelDownload() {
  return requestJson("/api/imports/models/download", { method: "POST" });
}

export function cancelOrDismissImport(jobId) {
  return requestJson(`/api/imports/${encodeURIComponent(jobId)}`, {
    method: "DELETE",
  });
}

/**
 * Upload an .epub or .pdf file to the library.
 * @param {File} file
 */
export function uploadBook(file) {
  const formData = new FormData();
  formData.append("file", file, file.name);
  return requestJson("/api/books", {
    method: "POST",
    body: formData,
  });
}

export function deleteBook(bookId) {
  return requestJson(`/api/books/${encodeURIComponent(bookId)}`, {
    method: "DELETE",
  });
}

export function fetchBookDetail(bookId) {
  return requestJson(`/api/books/${encodeURIComponent(bookId)}`);
}

/**
 * Fetch dynamically chunked paragraphs for a chapter.
 * @param {string} bookId
 * @param {number} chapterIndex
 * @param {{ target_chars?: number, max_chars?: number }} [overrides]
 */
export function fetchChapterChunks(bookId, chapterIndex, overrides = {}) {
  const query = new URLSearchParams();
  if (overrides.target_chars) {
    query.set("target_chars", String(overrides.target_chars));
  }
  if (overrides.max_chars) {
    query.set("max_chars", String(overrides.max_chars));
  }
  const qs = query.toString();
  const path = `/api/books/${encodeURIComponent(bookId)}/chapters/${chapterIndex}`;
  return requestJson(qs ? `${path}?${qs}` : path);
}

/**
 * Persist reading progress and voice/speed preferences.
 * @param {string} bookId
 * @param {{ chapter_index: number, paragraph_index: number, char_offset: number, voice: string, speed: number }} payload
 * @param {{ keepalive?: boolean }} [options]
 */
export function saveProgress(bookId, payload, { keepalive = false } = {}) {
  return requestJson(`/api/books/${encodeURIComponent(bookId)}/progress`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    keepalive,
  });
}

/**
 * Build audio URL for a playable chunk.
 * @param {string} bookId
 * @param {number} chapterIndex
 * @param {number} seq
 * @param {{ voice: string, speed: number, target_chars?: number, max_chars?: number }} params
 */
export function buildChunkAudioUrl(bookId, chapterIndex, seq, params) {
  const query = new URLSearchParams();
  query.set("voice", params.voice);
  query.set("speed", String(params.speed));
  if (params.target_chars) {
    query.set("target_chars", String(params.target_chars));
  }
  if (params.max_chars) {
    query.set("max_chars", String(params.max_chars));
  }
  return `/api/books/${encodeURIComponent(bookId)}/chapters/${chapterIndex}/chunks/${seq}/audio?${query.toString()}`;
}

/**
 * Fetch synthesized WAV audio for a chunk as a Blob.
 * Throws ApiError (including status 503 when model is missing) or AbortError when cancelled.
 * @param {string} bookId
 * @param {number} chapterIndex
 * @param {number} seq
 * @param {{ voice: string, speed: number, target_chars?: number, max_chars?: number }} params
 * @param {AbortSignal} [signal]
 * @returns {Promise<Blob>}
 */
export async function fetchChunkAudioBlob(bookId, chapterIndex, seq, params, signal) {
  const url = buildChunkAudioUrl(bookId, chapterIndex, seq, params);
  const response = await fetch(url, {
    signal,
    cache: "no-store",
  });
  if (!response.ok) {
    throw new ApiError(response.status, await parseErrorDetail(response));
  }
  return response.blob();
}

function extractDownloadFilename(response, fallback = "pronunciation_prompt.txt") {
  const disposition = response.headers.get("content-disposition") || "";
  const utf8Match = /filename\*=UTF-8''([^;]+)/i.exec(disposition);
  if (utf8Match) {
    try {
      return decodeURIComponent(utf8Match[1].trim());
    } catch {
      // Fall through to quoted filename match.
    }
  }
  const plainMatch = /filename="?([^";]+)"?/i.exec(disposition);
  if (plainMatch && plainMatch[1].trim()) {
    return plainMatch[1].trim();
  }
  return fallback;
}

/**
 * Scan the book and download a plain-text OOV + proper-noun pronunciation prompt.
 * @param {string} bookId
 * @param {{ oovLimit?: number, capLimit?: number, voice?: string }} [options]
 * @returns {Promise<{ blob: Blob, filename: string }>}
 */
export async function downloadPronunciationPrompt(
  bookId,
  { oovLimit, capLimit, voice } = {},
) {
  const query = new URLSearchParams();
  if (oovLimit !== undefined && oovLimit !== null) {
    query.set("oov_limit", String(oovLimit));
  }
  if (capLimit !== undefined && capLimit !== null) {
    query.set("cap_limit", String(capLimit));
  }
  if (voice) {
    query.set("voice", voice);
  }
  const qs = query.toString();
  const path = `/api/books/${encodeURIComponent(bookId)}/pronunciation-prompt`;
  const response = await fetch(qs ? `${path}?${qs}` : path, {
    cache: "no-store",
  });
  if (!response.ok) {
    throw new ApiError(response.status, await parseErrorDetail(response));
  }
  const blob = await response.blob();
  const filename = extractDownloadFilename(response, "pronunciation_prompt.txt");
  return { blob, filename };
}

/**
 * Save per-book pronunciation overrides as JSON.
 * @param {string} bookId
 * @param {Record<string, string>} overrides
 */
export function uploadBookPronunciations(bookId, overrides) {
  return requestJson(`/api/books/${encodeURIComponent(bookId)}/pronunciations`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(overrides),
  });
}

/**
 * Seed missing vault files and open the user-editable vault directory in the OS file manager.
 * @returns {Promise<{ path: string }>}
 */
export function openVaultFolder() {
  return requestJson("/api/system/open-vault", {
    method: "POST",
  });
}

/**
 * Commit and push changes in the optional vault/ Git repository.
 * @returns {Promise<{ status: "pushed" | "up_to_date", message: string }>}
 */
export function syncVaultToGitHub() {
  return requestJson("/api/system/sync-vault", {
    method: "POST",
  });
}
