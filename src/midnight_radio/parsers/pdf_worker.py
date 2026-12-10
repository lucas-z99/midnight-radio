"""Low-priority subprocess runner executing Marker PDF-to-JSON conversion."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, overload

_PROGRESS_MIN_INTERVAL_SEC = 0.25
_MAX_PDFTEXT_WORKERS = 4


def resolve_pdftext_workers(cpu_count: int | None = None) -> int:
    """Choose a bounded pdftext worker count that leaves CPU headroom for TTS."""
    cores = os.cpu_count() if cpu_count is None else cpu_count
    return min(_MAX_PDFTEXT_WORKERS, max(1, (cores or 2) // 2))


def _emit_event(stream: Any, payload: dict[str, Any]) -> None:
    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stream.flush()


def _install_tqdm_progress_bridge(event_stream: Any) -> None:
    """Redirect tqdm progress bars into throttled JSON progress events."""
    import tqdm
    import tqdm.auto as tqdm_auto

    base_tqdm = tqdm.tqdm
    devnull_handle = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115

    class _JsonProgressTqdm(base_tqdm):  # type: ignore[misc,valid-type]
        _last_emit_ts: float = 0.0

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["file"] = devnull_handle
            kwargs.pop("disable", None)
            super().__init__(*args, disable=False, **kwargs)

        def update(self, n: float = 1) -> bool | None:
            res = super().update(n)
            self._maybe_emit()
            return res

        def close(self) -> None:
            self._maybe_emit(force=True)
            super().close()

        def _maybe_emit(self, *, force: bool = False) -> None:
            total = getattr(self, "total", None)
            current = getattr(self, "n", 0)
            if not total or total <= 0:
                return
            now = time.monotonic()
            if not force and (now - self._last_emit_ts) < _PROGRESS_MIN_INTERVAL_SEC:
                return
            self._last_emit_ts = now
            cur_int = int(min(total, max(0, round(current))))
            tot_int = int(total)
            frac = min(1.0, max(0.0, float(current) / float(total)))
            desc = str(getattr(self, "desc", "") or "").strip()
            if desc:
                message = f"{desc} ({cur_int} / {tot_int})…"
            else:
                message = f"Analyzing layout ({cur_int} / {tot_int} pages)…"
            _emit_event(
                event_stream,
                {
                    "type": "progress",
                    "stage": "converting",
                    "message": message,
                    "current_page": cur_int,
                    "total_pages": tot_int,
                    "progress": round(0.12 + 0.78 * frac, 4),
                },
            )

    tqdm.tqdm = _JsonProgressTqdm  # type: ignore[misc]
    tqdm_auto.tqdm = _JsonProgressTqdm  # type: ignore[misc]


class _ProgressSequence(Sequence[Any]):
    """Read-only Sequence wrapper invoking ``on_step(idx, total)`` during iteration."""

    def __init__(
        self,
        items: Sequence[Any],
        on_step: Callable[[int, int], None],
    ) -> None:
        self._items = items
        self._on_step = on_step

    def __len__(self) -> int:
        return len(self._items)

    @overload
    def __getitem__(self, index: int) -> Any: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[Any]: ...

    def __getitem__(self, index: int | slice) -> Any:
        return self._items[index]

    def __iter__(self) -> Iterator[Any]:
        total = len(self._items)
        for idx, item in enumerate(self._items, start=1):
            self._on_step(idx, total)
            yield item


def _attach_indra_progress(models: dict[str, Any], event_stream: Any) -> None:
    """Wrap Indra predictors in ``models`` to emit throttled per-page JSON progress."""
    from marker.ocr.indra import IndraRecognitionPredictor

    last_emit = [0.0]

    def _emit_step(current_page: int, total_pages: int) -> None:
        if total_pages <= 0:
            return
        now = time.monotonic()
        if current_page < total_pages and (now - last_emit[0]) < _PROGRESS_MIN_INTERVAL_SEC:
            return
        last_emit[0] = now
        frac = min(1.0, max(0.0, float(current_page) / float(total_pages)))
        _emit_event(
            event_stream,
            {
                "type": "progress",
                "stage": "converting",
                "message": f"Analyzing layout ({current_page} / {total_pages} pages)…",
                "current_page": current_page,
                "total_pages": total_pages,
                "progress": round(0.12 + 0.78 * frac, 4),
            },
        )

    seen_ids: set[int] = set()
    for candidate in models.values():
        if not isinstance(candidate, IndraRecognitionPredictor):
            continue
        obj_id = id(candidate)
        if obj_id in seen_ids:
            continue
        seen_ids.add(obj_id)

        orig_detect = candidate.detect_layout
        orig_convert = candidate.convert_pdf_pages

        def _wrapped_detect(
            pages: Sequence[Any],
            *args: Any,
            _orig: Any = orig_detect,
            **kwargs: Any,
        ) -> Any:
            wrapped = _ProgressSequence(pages, _emit_step) if isinstance(pages, Sequence) else pages
            return _orig(wrapped, *args, **kwargs)

        def _wrapped_convert(
            filepath: str,
            page_ids: Sequence[int],
            *args: Any,
            _orig: Any = orig_convert,
            **kwargs: Any,
        ) -> Any:
            wrapped = (
                _ProgressSequence(page_ids, _emit_step)
                if isinstance(page_ids, Sequence)
                else page_ids
            )
            return _orig(filepath, wrapped, *args, **kwargs)

        candidate.detect_layout = _wrapped_detect  # type: ignore[method-assign]
        candidate.convert_pdf_pages = _wrapped_convert  # type: ignore[method-assign]


def run_worker(
    *,
    input_path: Path,
    output_path: Path,
    models_dir: Path,
    mode: str,
    event_stream: Any | None = None,
) -> None:
    """Convert ``input_path`` to Marker JSON at ``output_path`` offline."""
    stream = event_stream if event_stream is not None else sys.stdout
    os.environ["INDRA_OCR_MODEL_DIR"] = str(models_dir.resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["GRPC_VERBOSITY"] = "ERROR"
    os.environ["GLOG_minloglevel"] = "2"

    # Keep third-party stdout chatter from breaking JSON-lines progress parsing.
    sys.stdout = sys.stderr

    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s [%(name)s] %(message)s",
        force=True,
    )

    _install_tqdm_progress_bridge(stream)
    _emit_event(
        stream,
        {
            "type": "progress",
            "stage": "loading_models",
            "message": "Loading PDF layout engine…",
            "progress": 0.08,
        },
    )

    from marker.config.parser import ConfigParser
    from marker.models import create_model_dict
    from marker.output import text_from_rendered

    models = create_model_dict(load_indra=True, no_server=True)
    _attach_indra_progress(models, stream)
    pdftext_workers = resolve_pdftext_workers()
    config_parser = ConfigParser(
        {
            "mode": mode,
            "keep_headers_footers": True,
            "disable_image_extraction": True,
            "disable_multiprocessing": pdftext_workers <= 1,
            "pdftext_workers": pdftext_workers,
            "output_format": "json",
            "disable_tqdm": False,
        }
    )
    config_dict = config_parser.generate_config_dict()
    converter_cls = config_parser.get_converter_cls()
    converter = converter_cls(
        config=config_dict,
        artifact_dict=models,
        processor_list=config_parser.get_processors(),
        renderer=config_parser.get_renderer(),
        llm_service=config_parser.get_llm_service(),
    )

    _emit_event(
        stream,
        {
            "type": "progress",
            "stage": "converting",
            "message": "Extracting PDF layout…",
            "progress": 0.12,
        },
    )
    rendered = converter(str(input_path))
    json_text, _, _ = text_from_rendered(rendered)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(json_text, encoding="utf-8")
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    _emit_event(stream, {"type": "done"})


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Midnight Radio PDF-to-JSON Marker worker")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("no_ocr", "fast"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for spawning the PDF Marker worker subprocess."""
    real_stdout = sys.stdout
    args = _parse_args(argv)
    try:
        run_worker(
            input_path=args.input,
            output_path=args.output,
            models_dir=args.models_dir,
            mode=args.mode,
            event_stream=real_stdout,
        )
    except Exception as exc:
        _emit_event(real_stdout, {"type": "error", "detail": str(exc)})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
