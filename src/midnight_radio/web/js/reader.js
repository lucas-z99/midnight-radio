const HEADING_TAGS = new Set(["h1", "h2", "h3", "h4", "h5", "h6"]);
const SCROLL_KEYS = new Set(["PageUp", "PageDown", "Home", "End", "ArrowUp", "ArrowDown"]);
const INTERACTIVE_TAGS = new Set(["INPUT", "TEXTAREA", "SELECT"]);

/**
 * Check whether keyboard focus/target is inside a form field or editable control.
 */
export function isTextInputTarget(target) {
  const active = document.activeElement;
  for (const node of [target, active]) {
    if (!node || !(node instanceof Element)) continue;
    if (INTERACTIVE_TAGS.has(node.tagName)) return true;
    if (node instanceof HTMLElement && node.isContentEditable) return true;
  }
  return false;
}

/**
 * Bind global reader keyboard shortcuts cleanly without firing inside form fields.
 */
export function bindKeyboardShortcuts({
  canHandleReaderShortcuts = () => false,
  hasOpenOverlay = () => false,
  onTogglePlay = () => {},
  onPrevChunk = () => {},
  onNextChunk = () => {},
  onPrevChapter = () => {},
  onNextChapter = () => {},
  onDecreaseSpeed = () => {},
  onIncreaseSpeed = () => {},
  onEscape = () => {},
}) {
  const onKeyDown = (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;

    if (event.key === "Escape") {
      if (hasOpenOverlay()) {
        event.preventDefault();
        onEscape();
      }
      return;
    }

    if (isTextInputTarget(event.target)) return;
    if (!canHandleReaderShortcuts() || hasOpenOverlay()) return;

    if (event.code === "Space" || event.key === " ") {
      const active = document.activeElement;
      if (
        active instanceof HTMLElement &&
        (active.tagName === "BUTTON" || active.tagName === "A")
      ) {
        return;
      }
      event.preventDefault();
      onTogglePlay();
      return;
    }

    if (event.key === "ArrowLeft") {
      event.preventDefault();
      if (event.shiftKey) {
        onPrevChapter();
      } else {
        onPrevChunk();
      }
      return;
    }

    if (event.key === "ArrowRight") {
      event.preventDefault();
      if (event.shiftKey) {
        onNextChapter();
      } else {
        onNextChunk();
      }
      return;
    }

    if (event.key === "[") {
      event.preventDefault();
      onDecreaseSpeed();
      return;
    }

    if (event.key === "]") {
      event.preventDefault();
      onIncreaseSpeed();
    }
  };

  document.addEventListener("keydown", onKeyDown);
  return () => document.removeEventListener("keydown", onKeyDown);
}

/**
 * Renders chapter chunks safely via textContent, manages active chunk highlight,
 * click-to-jump, and smart auto-scroll with floating "Jump to playing" recovery.
 */
export class ReaderView {
  constructor({
    scrollerEl,
    contentEl,
    jumpBtnEl,
    onChunkClick = () => {},
    onChapterNav = () => {},
  }) {
    this.scrollerEl = scrollerEl;
    this.contentEl = contentEl;
    this.jumpBtnEl = jumpBtnEl;
    this._onChunkClick = onChunkClick;
    this._onChapterNav = onChapterNav;

    this._chunkElements = new Map();
    this._activeSeq = null;
    this.autoScrollPaused = false;

    this._programmaticUntil = 0;
    this._recentUserInputUntil = 0;
    this._pointerDownOnScroller = false;
    this._scrollRaf = null;
    this._scrollEndHandler = null;

    this._bindEvents();
  }

  _bindEvents() {
    this.contentEl.addEventListener("click", (event) => {
      const target = event.target;
      if (!(target instanceof Element)) return;
      const chunkEl = target.closest(".chunk-playable[data-seq]");
      if (!chunkEl) return;
      const seq = Number.parseInt(chunkEl.getAttribute("data-seq") || "", 10);
      if (!Number.isInteger(seq)) return;

      this.reengageAutoScroll({ scrollToCurrent: false });
      if (event.detail > 0 && chunkEl instanceof HTMLElement) {
        chunkEl.blur();
      }
      this._onChunkClick(seq);
    });

    this.contentEl.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      const target = event.target;
      if (!(target instanceof Element)) return;
      const chunkEl = target.closest(".chunk-playable[data-seq]");
      if (!chunkEl) return;
      const seq = Number.parseInt(chunkEl.getAttribute("data-seq") || "", 10);
      if (!Number.isInteger(seq)) return;
      event.preventDefault();
      this.reengageAutoScroll({ scrollToCurrent: false });
      this._onChunkClick(seq);
    });

    const markManualIntent = () => {
      this._recentUserInputUntil = Date.now() + 1000;
      this._programmaticUntil = 0;
    };

    this.scrollerEl.addEventListener("wheel", markManualIntent, { passive: true });
    this.scrollerEl.addEventListener("touchstart", markManualIntent, { passive: true });
    this.scrollerEl.addEventListener("touchmove", markManualIntent, { passive: true });
    this.scrollerEl.addEventListener("pointerdown", (event) => {
      if (event.target === this.scrollerEl) {
        this._pointerDownOnScroller = true;
        markManualIntent();
      }
    });
    window.addEventListener("pointerup", () => {
      this._pointerDownOnScroller = false;
    });
    window.addEventListener("pointercancel", () => {
      this._pointerDownOnScroller = false;
    });
    window.addEventListener("keydown", (event) => {
      if (SCROLL_KEYS.has(event.key) && !isTextInputTarget(event.target)) {
        markManualIntent();
      }
    });

    this.scrollerEl.addEventListener(
      "scroll",
      () => {
        if (this._scrollRaf !== null) return;
        this._scrollRaf = window.requestAnimationFrame(() => {
          this._scrollRaf = null;
          this._handleScrollFrame();
        });
      },
      { passive: true },
    );

    this.jumpBtnEl.addEventListener("click", (event) => {
      if (event.detail > 0) {
        this.jumpBtnEl.blur();
      }
      this.reengageAutoScroll({ scrollToCurrent: true });
    });
  }

  _handleScrollFrame() {
    if (this._activeSeq === null) return;
    if (this.scrollerEl.scrollHeight <= this.scrollerEl.clientHeight + 4) {
      return;
    }

    const now = Date.now();
    const isUserScroll =
      this._pointerDownOnScroller ||
      now < this._recentUserInputUntil ||
      now >= this._programmaticUntil;

    if (!isUserScroll) return;

    const activeEl = this._chunkElements.get(this._activeSeq);
    if (!activeEl) return;

    const sRect = this.scrollerEl.getBoundingClientRect();
    const cRect = activeEl.getBoundingClientRect();
    const scrollerCenter = sRect.top + sRect.height / 2;
    const chunkCenter = cRect.top + cRect.height / 2;
    const distanceFromCenter = Math.abs(chunkCenter - scrollerCenter);

    const outOfViewport = cRect.bottom < sRect.top + 24 || cRect.top > sRect.bottom - 24;
    const scrolledFarAway = distanceFromCenter > Math.max(120, sRect.height * 0.36);

    if ((outOfViewport || scrolledFarAway) && !this.autoScrollPaused) {
      this.autoScrollPaused = true;
      this.jumpBtnEl.hidden = false;
    }
  }

  renderChapter({ chapter, chapterIndex, totalChapters, chunks }) {
    this._chunkElements.clear();
    this._activeSeq = null;
    this.autoScrollPaused = false;
    this._programmaticUntil = 0;
    this._recentUserInputUntil = 0;
    this.jumpBtnEl.hidden = true;

    const fragment = document.createDocumentFragment();

    const eyebrow = document.createElement("div");
    eyebrow.className = "chapter-eyebrow";
    const label = chapter?.title ? ` — ${chapter.title}` : "";
    eyebrow.textContent = `Chapter ${chapterIndex + 1} of ${totalChapters}${label}`;
    fragment.appendChild(eyebrow);

    if (!Array.isArray(chunks) || chunks.length === 0) {
      const empty = document.createElement("p");
      empty.className = "reader-empty";
      empty.textContent = "This chapter has no readable text.";
      fragment.appendChild(empty);
    } else {
      const groups = this._groupParagraphChunks(chunks);
      let activeListEl = null;

      for (const group of groups) {
        if (group.chunks.length === 1 && !group.chunks[0].playable) {
          activeListEl = null;
          const divider = document.createElement("div");
          divider.className = "reader-divider";
          divider.setAttribute("role", "separator");
          divider.setAttribute("data-seq", String(group.chunks[0].seq));
          divider.textContent = group.chunks[0].display_text;
          fragment.appendChild(divider);
          continue;
        }

        const blockEl = this._createParagraphElement(group);
        if (group.kind === "li") {
          if (!activeListEl) {
            activeListEl = document.createElement("ul");
            activeListEl.className = "reader-list";
            fragment.appendChild(activeListEl);
          }
          activeListEl.appendChild(blockEl);
        } else {
          activeListEl = null;
          fragment.appendChild(blockEl);
        }
      }
    }

    const footer = document.createElement("div");
    footer.className = "chapter-footer";

    const prevBtn = document.createElement("button");
    prevBtn.type = "button";
    prevBtn.className = "btn btn-secondary";
    prevBtn.textContent = "← Previous Chapter";
    prevBtn.disabled = chapterIndex <= 0;
    prevBtn.addEventListener("click", (e) => {
      if (e.detail > 0) prevBtn.blur();
      this._onChapterNav("prev");
    });

    const nextBtn = document.createElement("button");
    nextBtn.type = "button";
    nextBtn.className = "btn btn-secondary";
    nextBtn.textContent = "Next Chapter →";
    nextBtn.disabled = chapterIndex >= totalChapters - 1;
    nextBtn.addEventListener("click", (e) => {
      if (e.detail > 0) nextBtn.blur();
      this._onChapterNav("next");
    });

    footer.appendChild(prevBtn);
    footer.appendChild(nextBtn);
    fragment.appendChild(footer);

    this.contentEl.replaceChildren(fragment);
    this.scrollerEl.scrollTop = 0;
  }

  _groupParagraphChunks(chunks) {
    const groups = [];
    let current = null;
    for (const chunk of chunks) {
      if (!current || current.paragraphIndex !== chunk.paragraph_index) {
        current = {
          paragraphIndex: chunk.paragraph_index,
          kind: chunk.kind,
          chunks: [chunk],
        };
        groups.push(current);
      } else {
        current.chunks.push(chunk);
      }
    }
    return groups;
  }

  _createParagraphElement(group) {
    let tag = "p";
    let className = "reader-block reader-p";

    if (HEADING_TAGS.has(group.kind)) {
      tag = group.kind;
      className = "reader-block reader-heading";
    } else if (group.kind === "blockquote") {
      tag = "blockquote";
      className = "reader-block reader-quote";
    } else if (group.kind === "li") {
      tag = "li";
      className = "";
    }

    const blockEl = document.createElement(tag);
    if (className) {
      blockEl.className = className;
    }

    let prevChunk = null;
    for (const chunk of group.chunks) {
      if (prevChunk && chunk.char_start > prevChunk.char_end) {
        blockEl.appendChild(document.createTextNode(" "));
      }

      const span = document.createElement("span");
      span.setAttribute("data-seq", String(chunk.seq));
      span.textContent = chunk.display_text;

      if (chunk.playable) {
        span.className = "chunk chunk-playable";
        span.setAttribute("role", "button");
        span.tabIndex = 0;
        this._chunkElements.set(chunk.seq, span);
      } else {
        span.className = "chunk chunk-divider";
      }

      blockEl.appendChild(span);
      prevChunk = chunk;
    }

    return blockEl;
  }

  setActiveChunk(seq, { instantScroll = false, forceScroll = false } = {}) {
    if (this._activeSeq !== null) {
      const prevEl = this._chunkElements.get(this._activeSeq);
      if (prevEl) {
        prevEl.classList.remove("is-active");
        prevEl.removeAttribute("aria-current");
      }
    }

    this._activeSeq = seq ?? null;
    if (this._activeSeq === null) {
      this.jumpBtnEl.hidden = true;
      return;
    }

    const activeEl = this._chunkElements.get(this._activeSeq);
    if (!activeEl) return;

    activeEl.classList.add("is-active");
    activeEl.setAttribute("aria-current", "true");

    if (forceScroll) {
      this.autoScrollPaused = false;
      this.jumpBtnEl.hidden = true;
    }

    if (!this.autoScrollPaused) {
      this._scrollToElementIfNeeded(activeEl, { instant: instantScroll, force: forceScroll });
    }
  }

  reengageAutoScroll({ scrollToCurrent = true } = {}) {
    this.autoScrollPaused = false;
    this.jumpBtnEl.hidden = true;
    if (scrollToCurrent && this._activeSeq !== null) {
      const activeEl = this._chunkElements.get(this._activeSeq);
      if (activeEl) {
        this._scrollToElementIfNeeded(activeEl, { instant: false, force: true });
      }
    }
  }

  _scrollToElementIfNeeded(element, { instant = false, force = false } = {}) {
    const sRect = this.scrollerEl.getBoundingClientRect();
    const cRect = element.getBoundingClientRect();
    const comfortTop = sRect.top + sRect.height * 0.16;
    const comfortBottom = sRect.bottom - sRect.height * 0.22;

    const alreadyComfortable =
      cRect.top >= comfortTop && cRect.bottom <= comfortBottom;

    if (!force && !instant && alreadyComfortable) {
      return;
    }

    this._programmaticUntil = Date.now() + (instant ? 120 : 850);
    if (this._scrollEndHandler) {
      this.scrollerEl.removeEventListener("scrollend", this._scrollEndHandler);
    }
    this._scrollEndHandler = () => {
      this._programmaticUntil = 0;
      this._scrollEndHandler = null;
    };
    this.scrollerEl.addEventListener("scrollend", this._scrollEndHandler, { once: true });

    const prefersReducedMotion =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    element.scrollIntoView({
      block: "center",
      behavior: instant || prefersReducedMotion ? "auto" : "smooth",
    });
  }
}
