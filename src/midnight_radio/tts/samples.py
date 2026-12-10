"""Voice preview sample metadata, static lookup, and batch sample generator."""

from __future__ import annotations

import argparse
import io
import os
import re
import sys
import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from midnight_radio.tts.base import TTSEngine, VoiceInfo
from midnight_radio.tts.kokoro import CURATED_ENGLISH_VOICES, KokoroEngine

VOICE_SAMPLE_TEXT = (
    "At midnight, the empire was quiet, though every harbor lamp still burned. "
    '"Listen closely," he whispered, "the stars never keep a secret."'
)
VOICE_SAMPLE_SPEED = 1.0
DEFAULT_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "web" / "samples"

_WHITESPACE_RE = re.compile(r"\s+")
_NON_SLUG_RE = re.compile(r"[^a-z0-9_-]")


def voice_sample_slug(voice_id: str) -> str:
    """Convert a base or blended voice ID into a safe lowercase filename stem."""
    cleaned = _WHITESPACE_RE.sub(" ", voice_id).strip().lower()
    if not cleaned:
        raise ValueError("Voice ID must not be empty")
    slug = (
        cleaned.replace("+", "__")
        .replace(":", "-")
        .replace(".", "p")
        .replace("|", "_split_")
        .replace("@", "_at_")
        .replace("~", "_fx_")
    )
    return _NON_SLUG_RE.sub("_", slug)


def find_voice_sample_file(samples_dir: Path, voice_id: str) -> tuple[Path, str] | None:
    """Locate a non-empty bundled sample file (``.mp3`` preferred, then ``.wav``)."""
    try:
        slug = voice_sample_slug(voice_id)
    except ValueError:
        return None

    for ext, media_type in (("mp3", "audio/mpeg"), ("wav", "audio/wav")):
        candidate = samples_dir / f"{slug}.{ext}"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate, media_type
    return None


def wav_bytes_to_mp3_bytes(wav_bytes: bytes, *, bitrate_kbps: int = 64) -> bytes:
    """Encode in-memory PCM WAV bytes into MP3 bytes using ``lameenc``."""
    try:
        import lameenc  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "lameenc is required to encode MP3 samples; "
            "run with `uv run --with lameenc python -m midnight_radio.tts.samples`"
        ) from exc

    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sampwidth = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV input, got sample width {sampwidth}")

    encoder = lameenc.Encoder()
    encoder.set_bit_rate(bitrate_kbps)
    encoder.set_in_sample_rate(sample_rate)
    encoder.set_channels(channels)
    encoder.set_quality(2)
    return bytes(encoder.encode(frames) + encoder.flush())


def generate_voice_samples(
    output_dir: Path = DEFAULT_SAMPLES_DIR,
    *,
    engine: TTSEngine | None = None,
    voices: Sequence[VoiceInfo] | None = None,
    fmt: Literal["mp3", "wav"] = "mp3",
    force: bool = False,
    progress_callback: Callable[[int, int, VoiceInfo, Path, bool], None] | None = None,
) -> list[Path]:
    """Synthesize and atomically write voice preview samples for curated voices."""
    if fmt not in ("mp3", "wav"):
        raise ValueError(f"Unsupported sample format {fmt!r}; expected 'mp3' or 'wav'")

    resolved_engine: TTSEngine = engine if engine is not None else KokoroEngine()
    target_voices = list(voices) if voices is not None else list(CURATED_ENGLISH_VOICES)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(target_voices)
    written: list[Path] = []
    for idx, voice in enumerate(target_voices, start=1):
        slug = voice_sample_slug(voice.id)
        dest = output_dir / f"{slug}.{fmt}"
        if not force and dest.is_file() and dest.stat().st_size > 0:
            if progress_callback is not None:
                progress_callback(idx, total, voice, dest, True)
            written.append(dest)
            continue

        wav_bytes, _sample_rate = resolved_engine.synthesize(
            VOICE_SAMPLE_TEXT,
            voice.id,
            VOICE_SAMPLE_SPEED,
        )
        payload = wav_bytes_to_mp3_bytes(wav_bytes) if fmt == "mp3" else wav_bytes

        tmp_path = output_dir / f".{slug}.{fmt}.tmp"
        try:
            with tmp_path.open("wb") as handle:
                handle.write(payload)
                handle.flush()
            os.replace(tmp_path, dest)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        if progress_callback is not None:
            progress_callback(idx, total, voice, dest, False)
        written.append(dest)

    return written


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="midnight_radio.tts.samples",
        description="Generate bundled voice preview samples for Midnight Radio.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SAMPLES_DIR,
        help=f"Output directory for generated samples (default: {DEFAULT_SAMPLES_DIR})",
    )
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=("mp3", "wav"),
        default="mp3",
        help="Output audio format (default: mp3)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate sample files even if they already exist",
    )
    parser.add_argument(
        "--voice",
        action="append",
        dest="voices",
        default=None,
        help="Optional voice ID filter (repeatable); defaults to all curated voices",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Override Kokoro model directory (defaults to MIDNIGHT_MODEL_DIR or data/models)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for generating bundled voice sample files."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    voices_by_id = {v.id: v for v in CURATED_ENGLISH_VOICES}
    if args.voices:
        selected: list[VoiceInfo] = []
        seen: set[str] = set()
        for raw_voice in args.voices:
            cleaned = raw_voice.strip()
            match = voices_by_id.get(cleaned)
            if match is None:
                print(f"Unknown curated voice ID: {raw_voice!r}", file=sys.stderr)
                return 1
            if cleaned not in seen:
                selected.append(match)
                seen.add(cleaned)
    else:
        selected = list(CURATED_ENGLISH_VOICES)

    engine = KokoroEngine(models_dir=args.model_dir)

    def _report(idx: int, total: int, voice: VoiceInfo, dest: Path, skipped: bool) -> None:
        if skipped:
            print(f"[{idx}/{total}] {voice.id} -> skipped (exists)", flush=True)
        else:
            kb = dest.stat().st_size / 1024.0
            print(f"[{idx}/{total}] {voice.id} -> {dest.name} ({kb:.1f} KB)", flush=True)

    try:
        generate_voice_samples(
            args.output_dir,
            engine=engine,
            voices=selected,
            fmt=args.fmt,
            force=args.force,
            progress_callback=_report,
        )
    except Exception as exc:
        print(f"Sample generation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
