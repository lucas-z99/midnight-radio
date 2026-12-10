"""Kokoro-82M ONNX engine adapter, English G2P setup, safety splitter, and model downloader."""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import threading
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from midnight_radio.chunker.normalize import is_playable
from midnight_radio.config import DEFAULT_VOICE, AppConfig
from midnight_radio.tts.base import (
    InvalidSpeechTextError,
    InvalidVoiceError,
    ModelNotReadyError,
    ModelStatus,
    VoiceAccent,
    VoiceInfo,
    pcm_to_wav_bytes,
    validate_speed,
)
from midnight_radio.tts.effects import (
    SUPPORTED_VOICE_EFFECTS,
    VoiceEffect,
    apply_voice_effect,
)

MODEL_FILENAME = "kokoro-v1.0.onnx"
VOICES_FILENAME = "voices-v1.0.bin"
MODEL_RELEASE_BASE_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
)
MODEL_URL = f"{MODEL_RELEASE_BASE_URL}/{MODEL_FILENAME}"
VOICES_URL = f"{MODEL_RELEASE_BASE_URL}/{VOICES_FILENAME}"
MODEL_FILES: tuple[tuple[str, str], ...] = (
    (MODEL_FILENAME, MODEL_URL),
    (VOICES_FILENAME, VOICES_URL),
)

KOKORO_MAX_PHONEMES = 510
KOKORO_SAMPLE_RATE = 24_000

CURATED_BASE_ENGLISH_VOICES: tuple[VoiceInfo, ...] = (
    # American English (Female)
    VoiceInfo(
        id="af_heart",
        name="Heart (US Female)",
        accent="en-us",
        gender="female",
        category="base",
        description="Warm, balanced flagship",
    ),
    VoiceInfo(
        id="af_alloy",
        name="Alloy (US Female)",
        accent="en-us",
        gender="female",
        category="base",
        description="Neutral, matte clarity",
    ),
    VoiceInfo(
        id="af_aoede",
        name="Aoede (US Female)",
        accent="en-us",
        gender="female",
        category="base",
        description="Rich, expressive storytelling",
    ),
    VoiceInfo(
        id="af_bella",
        name="Bella (US Female)",
        accent="en-us",
        gender="female",
        category="base",
        description="Smooth, warm narration",
    ),
    VoiceInfo(
        id="af_jessica",
        name="Jessica (US Female)",
        accent="en-us",
        gender="female",
        category="base",
        description="Crisp, modern clarity",
    ),
    VoiceInfo(
        id="af_kore",
        name="Kore (US Female)",
        accent="en-us",
        gender="female",
        category="base",
        description="Focused, articulate tone",
    ),
    VoiceInfo(
        id="af_nicole",
        name="Nicole (US Female)",
        accent="en-us",
        gender="female",
        category="base",
        description="Soft, breathy late-night",
    ),
    VoiceInfo(
        id="af_nova",
        name="Nova (US Female)",
        accent="en-us",
        gender="female",
        category="base",
        description="Clean, poised modern",
    ),
    VoiceInfo(
        id="af_river",
        name="River (US Female)",
        accent="en-us",
        gender="female",
        category="base",
        description="Calm, cool detachment",
    ),
    VoiceInfo(
        id="af_sarah",
        name="Sarah (US Female)",
        accent="en-us",
        gender="female",
        category="base",
        description="Clear, expressive prose",
    ),
    VoiceInfo(
        id="af_sky",
        name="Sky (US Female)",
        accent="en-us",
        gender="female",
        category="base",
        description="Light, airy brightness",
    ),
    # American English (Male)
    VoiceInfo(
        id="am_adam",
        name="Adam (US Male)",
        accent="en-us",
        gender="male",
        category="base",
        description="Steady, formal narration",
    ),
    VoiceInfo(
        id="am_echo",
        name="Echo (US Male)",
        accent="en-us",
        gender="male",
        category="base",
        description="Deep, broadcast warmth",
    ),
    VoiceInfo(
        id="am_eric",
        name="Eric (US Male)",
        accent="en-us",
        gender="male",
        category="base",
        description="Sharp, journalistic clarity",
    ),
    VoiceInfo(
        id="am_fenrir",
        name="Fenrir (US Male)",
        accent="en-us",
        gender="male",
        category="base",
        description="Vivid, dramatic presence",
    ),
    VoiceInfo(
        id="am_liam",
        name="Liam (US Male)",
        accent="en-us",
        gender="male",
        category="base",
        description="Conversational, lively",
    ),
    VoiceInfo(
        id="am_michael",
        name="Michael (US Male)",
        accent="en-us",
        gender="male",
        category="base",
        description="Unhurried, warm audiobook",
    ),
    VoiceInfo(
        id="am_onyx",
        name="Onyx (US Male)",
        accent="en-us",
        gender="male",
        category="base",
        description="Dark, deep bass-baritone",
    ),
    VoiceInfo(
        id="am_puck",
        name="Puck (US Male)",
        accent="en-us",
        gender="male",
        category="base",
        description="Nimble, spirited character",
    ),
    VoiceInfo(
        id="am_santa",
        name="Santa (US Male)",
        accent="en-us",
        gender="male",
        category="base",
        description="Gravelly, fireside elder",
    ),
    # British English (Female)
    VoiceInfo(
        id="bf_alice",
        name="Alice (UK Female)",
        accent="en-gb",
        gender="female",
        category="base",
        description="Poised, refined RP",
    ),
    VoiceInfo(
        id="bf_emma",
        name="Emma (UK Female)",
        accent="en-gb",
        gender="female",
        category="base",
        description="Crisp, classic British",
    ),
    VoiceInfo(
        id="bf_isabella",
        name="Isabella (UK Female)",
        accent="en-gb",
        gender="female",
        category="base",
        description="Lyrical, warm British",
    ),
    VoiceInfo(
        id="bf_lily",
        name="Lily (UK Female)",
        accent="en-gb",
        gender="female",
        category="base",
        description="Expressive British storyteller",
    ),
    # British English (Male)
    VoiceInfo(
        id="bm_daniel",
        name="Daniel (UK Male)",
        accent="en-gb",
        gender="male",
        category="base",
        description="Clear British documentary",
    ),
    VoiceInfo(
        id="bm_fable",
        name="Fable (UK Male)",
        accent="en-gb",
        gender="male",
        category="base",
        description="Theatrical British storyteller",
    ),
    VoiceInfo(
        id="bm_george",
        name="George (UK Male)",
        accent="en-gb",
        gender="male",
        category="base",
        description="Distinguished British classic",
    ),
    VoiceInfo(
        id="bm_lewis",
        name="Lewis (UK Male)",
        accent="en-gb",
        gender="male",
        category="base",
        description="Deep, steady British",
    ),
)

CURATED_BLEND_VOICES: tuple[VoiceInfo, ...] = (
    # Storytelling & Fiction
    VoiceInfo(
        id="af_heart:0.6+af_bella:0.4",
        name="Warm US Narrator",
        accent="en-us",
        gender="female",
        category="storytelling",
        description="Warm, natural fiction & memoirs",
    ),
    VoiceInfo(
        id="am_michael:0.55+am_fenrir:0.45",
        name="Fireside Storyteller",
        accent="en-us",
        gender="male",
        category="storytelling",
        description="Rich, engaging US male fiction",
    ),
    VoiceInfo(
        id="bf_isabella:0.55+bf_lily:0.45",
        name="Fantasy & Folklore",
        accent="en-gb",
        gender="female",
        category="storytelling",
        description="Lyrical, expressive UK storytelling",
    ),
    VoiceInfo(
        id="af_bella:0.55+af_aoede:0.45",
        name="Modern Novel",
        accent="en-us",
        gender="female",
        category="storytelling",
        description="Vibrant, warm contemporary fiction",
    ),
    VoiceInfo(
        id="am_fenrir:0.42+bm_fable:0.38+am_santa:0.2@en-gb",
        name="Fireside Raconteur",
        accent="en-gb",
        gender="male",
        category="storytelling",
        description="Weathered, old-world UK fireside tales",
    ),
    VoiceInfo(
        id="af_bella:0.65+jf_gongitsune:0.35|jf_tebukuro:0.5+af_heart:0.5@en-us",
        name="Folkloric Fable",
        accent="en-us",
        gender="female",
        category="storytelling",
        description="Lilting storybook cadence with Japanese folklore flair",
    ),
    # Classic & Literary
    VoiceInfo(
        id="bm_george:0.6+bm_fable:0.4",
        name="Warm UK Literary",
        accent="en-gb",
        gender="male",
        category="classic",
        description="Distinguished British literary prose",
    ),
    VoiceInfo(
        id="bf_emma:0.6+bf_isabella:0.4",
        name="Classic UK Narrator",
        accent="en-gb",
        gender="female",
        category="classic",
        description="Refined RP for classics & period fiction",
    ),
    VoiceInfo(
        id="bm_george:0.55+bm_lewis:0.3+am_santa:0.15",
        name="Old-World Chronicler",
        accent="en-gb",
        gender="male",
        category="classic",
        description="Seasoned, stately epics & 19th-c. classics",
    ),
    VoiceInfo(
        id="bf_emma:0.55+ff_siwis:0.45@en-gb",
        name="Parisian Salon",
        accent="en-gb",
        gender="female",
        category="classic",
        description="Velvety Anglo-French narrator for European classics",
    ),
    # Late Night & Calm
    VoiceInfo(
        id="af_heart:0.55+af_nicole:0.45",
        name="Midnight Whisper",
        accent="en-us",
        gender="female",
        category="late_night",
        description="Soft, intimate late-night calm",
    ),
    VoiceInfo(
        id="bf_emma:0.65+af_nicole:0.35",
        name="Quiet Hearth",
        accent="en-gb",
        gender="female",
        category="late_night",
        description="Gentle, unhurried British bedtime",
    ),
    VoiceInfo(
        id="af_sarah:0.5+af_nicole:0.3+af_aoede:0.2",
        name="Warm Dusk",
        accent="en-us",
        gender="female",
        category="late_night",
        description="Cozy, mellow slow-evening reading",
    ),
    VoiceInfo(
        id="af_nicole:0.72+af_heart:0.28|bm_fable:0.55+af_heart:0.45@en-us",
        name="Midnight Velvet",
        accent="en-us",
        gender="female",
        category="late_night",
        description="Whisper-soft headphone timbre with storybook phrasing",
    ),
    VoiceInfo(
        id="af_nicole:0.45+jm_kumo:0.35+af_sky:0.2@en-us",
        name="Neon Nocturne",
        accent="en-us",
        gender="female",
        category="late_night",
        description="Dreamy, soft cross-gender nocturne with Japanese warmth",
    ),
    # Documentary & Non-Fiction
    VoiceInfo(
        id="bm_george:0.55+bm_daniel:0.45",
        name="BBC Documentary",
        accent="en-gb",
        gender="male",
        category="documentary",
        description="Authoritative British history & science",
    ),
    VoiceInfo(
        id="bf_emma:0.55+bf_alice:0.45",
        name="British Essayist",
        accent="en-gb",
        gender="female",
        category="documentary",
        description="Poised, clear biography & non-fiction",
    ),
    VoiceInfo(
        id="af_heart:0.5+af_sarah:0.3+af_kore:0.2",
        name="Lucid Non-Fiction",
        accent="en-us",
        gender="female",
        category="documentary",
        description="Crisp, articulate essays & deep dives",
    ),
    VoiceInfo(
        id="am_michael:0.55+am_eric:0.45",
        name="Studio Broadcast",
        accent="en-us",
        gender="male",
        category="documentary",
        description="Clear, steady journalism & tech",
    ),
    VoiceInfo(
        id="bm_lewis:0.5+hm_omega:0.3+zm_yunyang:0.2@en-gb",
        name="World-Service Correspondent",
        accent="en-gb",
        gender="male",
        category="documentary",
        description="Poised international broadcast — UK, Hindi & Mandarin blend",
    ),
    VoiceInfo(
        id="am_onyx:0.55+am_michael:0.45@en-gb",
        name="Mid-Atlantic 1950s Broadcaster",
        accent="en-gb",
        gender="male",
        category="documentary",
        description="Golden-age transatlantic radio chronicle & history",
    ),
    # Special
    VoiceInfo(
        id="bm_george:0.5+am_onyx:0.5@en-gb~tube_radio",
        name="2 AM Tube Radio",
        accent="en-gb",
        gender="male",
        category="special",
        description="Warm late-night broadcast through a vintage tabletop radio",
    ),
    VoiceInfo(
        id="bf_lily:0.52+bm_daniel:0.48@en-gb~scifi_intercom",
        name="Deep-Space Intercom",
        accent="en-gb",
        gender="female",
        category="special",
        description="Androgynous ship AI over a crisp starship comm channel",
    ),
)

CURATED_ENGLISH_VOICES: tuple[VoiceInfo, ...] = (
    CURATED_BASE_ENGLISH_VOICES + CURATED_BLEND_VOICES
)

KOKORO_EXTENDED_VOICE_IDS: frozenset[str] = frozenset(
    {
        "ef_dora",
        "em_alex",
        "em_santa",
        "ff_siwis",
        "hf_alpha",
        "hf_beta",
        "hm_omega",
        "hm_psi",
        "if_sara",
        "im_nicola",
        "jf_alpha",
        "jf_gongitsune",
        "jf_nezumi",
        "jf_tebukuro",
        "jm_kumo",
        "pf_dora",
        "pm_alex",
        "pm_santa",
        "zf_xiaobei",
        "zf_xiaoni",
        "zf_xiaoxiao",
        "zf_xiaoyi",
        "zm_yunjian",
        "zm_yunxi",
        "zm_yunxia",
        "zm_yunyang",
    }
)

CURATED_BASE_VOICES_BY_ID: dict[str, VoiceInfo] = {
    voice.id: voice for voice in CURATED_BASE_ENGLISH_VOICES
}
ALLOWED_KOKORO_COMPONENT_VOICES: frozenset[str] = (
    frozenset(CURATED_BASE_VOICES_BY_ID) | KOKORO_EXTENDED_VOICE_IDS
)
CURATED_VOICES_BY_ID: dict[str, VoiceInfo] = {
    voice.id: voice for voice in CURATED_ENGLISH_VOICES
}

_SENTENCE_PAUSE_RE = re.compile(r"[.!?…]+[\"'\)\]\u201d\u2019]*(?=\s+)")
_CLAUSE_PAUSE_RE = re.compile(r"[;:,\u2014\u2013]+[\"'\)\]\u201d\u2019]*(?=\s+)")
_WHITESPACE_RUN_RE = re.compile(r"\s+")
_COLLAPSE_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ParsedVoiceSpec:
    """Parsed Kokoro voice spec with optional split prosody, accent override, and FX."""

    timbre: tuple[tuple[str, float], ...]
    prosody: tuple[tuple[str, float], ...] | None = None
    accent_override: VoiceAccent | None = None
    effect: VoiceEffect | None = None

    @property
    def component_ids(self) -> tuple[str, ...]:
        """Return unique base voice IDs across timbre and prosody in declaration order."""
        seen: dict[str, None] = {}
        for voice_id, _weight in self.timbre:
            seen[voice_id] = None
        if self.prosody is not None:
            for voice_id, _weight in self.prosody:
                seen[voice_id] = None
        return tuple(seen.keys())


def _parse_layer_spec(spec: str, *, full_voice: str) -> tuple[tuple[str, float], ...]:
    cleaned = spec.strip()
    if not cleaned:
        raise InvalidVoiceError("Voice ID must not be empty")

    if "+" not in cleaned and ":" not in cleaned:
        if any(ch.isspace() for ch in cleaned):
            raise InvalidVoiceError(f"Invalid voice ID: {full_voice!r}")
        return ((cleaned, 1.0),)

    raw_parts = cleaned.split("+")
    if len(raw_parts) < 2:
        raise InvalidVoiceError(
            "Voice blend spec must combine at least two weighted voices with '+', "
            f"got {full_voice!r}"
        )

    weights: dict[str, float] = {}
    for raw_part in raw_parts:
        part = raw_part.strip()
        if not part:
            raise InvalidVoiceError(f"Empty component in voice blend spec: {full_voice!r}")
        if part.count(":") != 1:
            raise InvalidVoiceError(
                f"Blend component must use 'voice:weight' format, got {part!r} in {full_voice!r}"
            )
        raw_id, raw_weight = part.split(":", 1)
        voice_id = raw_id.strip()
        weight_str = raw_weight.strip()
        if not voice_id or any(ch.isspace() for ch in voice_id):
            raise InvalidVoiceError(
                f"Invalid component voice ID {raw_id!r} in blend spec {full_voice!r}"
            )
        try:
            weight = float(weight_str)
        except ValueError as exc:
            raise InvalidVoiceError(
                f"Invalid weight {raw_weight!r} for voice {voice_id!r} in blend spec {full_voice!r}"
            ) from exc
        if not math.isfinite(weight) or weight <= 0.0:
            raise InvalidVoiceError(
                f"Blend weight for {voice_id!r} must be a positive finite number, "
                f"got {raw_weight!r}"
            )
        weights[voice_id] = weights.get(voice_id, 0.0) + weight

    total = sum(weights.values())
    if not math.isfinite(total) or total <= 0.0:
        raise InvalidVoiceError(f"Total blend weight must be positive, got {full_voice!r}")

    return tuple((vid, weight / total) for vid, weight in weights.items())


def parse_full_voice_spec(voice: str) -> ParsedVoiceSpec:
    """Parse ``<style_part>[@<en-us|en-gb>][~<effect>]`` including ``timbre|prosody``."""
    cleaned = voice.strip()
    if not cleaned:
        raise InvalidVoiceError("Voice ID must not be empty")

    effect: VoiceEffect | None = None
    head = cleaned
    if "~" in cleaned:
        if cleaned.count("~") > 1:
            raise InvalidVoiceError(
                f"Voice spec must include at most one '~effect' suffix, got {voice!r}"
            )
        head, raw_effect = cleaned.split("~", 1)
        effect_clean = raw_effect.strip().lower()
        if not effect_clean or effect_clean not in SUPPORTED_VOICE_EFFECTS:
            raise InvalidVoiceError(
                f"Unsupported voice effect {raw_effect.strip()!r} in {voice!r}"
            )
        effect = "tube_radio" if effect_clean == "tube_radio" else "scifi_intercom"

    head = head.strip()
    if not head:
        raise InvalidVoiceError(f"Voice spec is missing voice ID before '~': {voice!r}")

    accent_override: VoiceAccent | None = None
    style_part = head
    if "@" in head:
        if head.count("@") > 1:
            raise InvalidVoiceError(
                f"Voice spec must include at most one '@accent' suffix, got {voice!r}"
            )
        style_part, raw_accent = head.split("@", 1)
        accent_clean = raw_accent.strip().lower()
        if accent_clean not in ("en-us", "en-gb"):
            raise InvalidVoiceError(
                f"Unsupported accent override {raw_accent.strip()!r} in {voice!r}; "
                "expected 'en-us' or 'en-gb'"
            )
        accent_override = "en-gb" if accent_clean == "en-gb" else "en-us"

    style_part = style_part.strip()
    if not style_part:
        raise InvalidVoiceError(f"Voice spec is missing voice ID before '@': {voice!r}")

    if "|" not in style_part:
        return ParsedVoiceSpec(
            timbre=_parse_layer_spec(style_part, full_voice=voice),
            prosody=None,
            accent_override=accent_override,
            effect=effect,
        )

    split_parts = style_part.split("|")
    if len(split_parts) != 2:
        raise InvalidVoiceError(
            f"Split voice spec must use 'timbre|prosody' format, got {voice!r}"
        )
    timbre_raw, prosody_raw = split_parts[0].strip(), split_parts[1].strip()
    if not timbre_raw or not prosody_raw:
        raise InvalidVoiceError(
            f"Split voice spec must specify both timbre and prosody sides, got {voice!r}"
        )

    return ParsedVoiceSpec(
        timbre=_parse_layer_spec(timbre_raw, full_voice=voice),
        prosody=_parse_layer_spec(prosody_raw, full_voice=voice),
        accent_override=accent_override,
        effect=effect,
    )


def parse_voice_spec(voice: str) -> tuple[tuple[str, float], ...]:
    """Parse a single voice ID or weighted blend spec (``voiceA:0.6+voiceB:0.4``)."""
    return parse_full_voice_spec(voice).timbre


def validate_voice_spec(
    voice: str,
    *,
    allowed_voices: Collection[str] | None = None,
) -> tuple[tuple[str, float], ...]:
    """Parse and validate every component of a single, blended, or split voice spec."""
    spec = parse_full_voice_spec(voice)
    allowed = ALLOWED_KOKORO_COMPONENT_VOICES if allowed_voices is None else allowed_voices
    is_composite = (
        spec.prosody is not None
        or spec.accent_override is not None
        or spec.effect is not None
        or len(spec.timbre) > 1
        or "+" in voice
        or ":" in voice
        or "|" in voice
        or "@" in voice
        or "~" in voice
    )
    for component_id in spec.component_ids:
        if component_id not in allowed:
            if is_composite:
                raise InvalidVoiceError(
                    f"Unsupported voice ID {component_id!r} in blend spec {voice!r}"
                )
            raise InvalidVoiceError(f"Unsupported voice ID: {voice!r}")
    return spec.timbre


def _is_british_base_voice(voice_id: str) -> bool:
    cleaned = voice_id.strip()
    info = CURATED_BASE_VOICES_BY_ID.get(cleaned)
    if info is not None:
        return info.accent == "en-gb"
    return cleaned.lower().startswith(("bf_", "bm_"))


def is_british_voice(voice: str) -> bool:
    """Return True when the voice ID, accent override, or dominant timbre is UK English."""
    cleaned = voice.strip()
    info = CURATED_VOICES_BY_ID.get(cleaned)
    if info is not None:
        return info.accent == "en-gb"
    if any(ch in cleaned for ch in ("|", "+", ":", "@", "~")):
        spec = parse_full_voice_spec(cleaned)
        if spec.accent_override is not None:
            return spec.accent_override == "en-gb"
        dominant_id, _weight = max(spec.timbre, key=lambda item: item[1])
        return _is_british_base_voice(dominant_id)
    return _is_british_base_voice(cleaned)


def configure_espeak_wrapper() -> None:
    """Point phonemizer's EspeakWrapper at the bundled espeakng-loader binaries."""
    import espeakng_loader
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    try:
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    except AttributeError:
        # Older/custom wrapper implementations may omit set_data_path.
        pass


def _find_split_halves(
    text: str,
    pattern: re.Pattern[str],
    *,
    use_end: bool,
    prefer_window: bool,
) -> tuple[str, str] | None:
    length = len(text)
    mid = length // 2
    win_start = length // 4
    win_end = (length * 3) // 4

    candidates: list[tuple[int, str, str]] = []
    for match in pattern.finditer(text):
        pos = match.end() if use_end else match.start()
        if pos <= 0 or pos >= length:
            continue
        left = text[:pos].strip()
        right = text[pos:].strip()
        if not left or not right:
            continue
        if len(left) >= length or len(right) >= length:
            continue
        candidates.append((pos, left, right))

    if not candidates:
        return None

    if prefer_window:
        in_window = [item for item in candidates if win_start <= item[0] <= win_end]
        pool = in_window if in_window else candidates
    else:
        pool = candidates

    _pos, best_left, best_right = min(pool, key=lambda item: (abs(item[0] - mid), item[0]))
    return best_left, best_right


def _split_phoneme_recursive(text: str, max_phonemes: int) -> list[str]:
    if len(text) <= max_phonemes:
        return [text] if text else []

    halves = (
        _find_split_halves(text, _SENTENCE_PAUSE_RE, use_end=True, prefer_window=True)
        or _find_split_halves(text, _CLAUSE_PAUSE_RE, use_end=True, prefer_window=True)
        or _find_split_halves(text, _WHITESPACE_RUN_RE, use_end=False, prefer_window=False)
    )
    if halves is None:
        mid = len(text) // 2
        left = text[:mid].strip()
        right = text[mid:].strip()
        if not left or not right:
            left = text[:mid]
            right = text[mid:]
        halves = (left, right)

    left_text, right_text = halves
    return [
        *_split_phoneme_recursive(left_text, max_phonemes),
        *_split_phoneme_recursive(right_text, max_phonemes),
    ]


def split_phoneme_segments(
    phonemes: str,
    max_phonemes: int = KOKORO_MAX_PHONEMES,
) -> list[str]:
    """Defensively split a phoneme string into segments of at most ``max_phonemes`` chars."""
    if isinstance(max_phonemes, bool) or max_phonemes < 1:
        raise ValueError(f"max_phonemes must be >= 1, got {max_phonemes!r}")

    cleaned = _COLLAPSE_WS_RE.sub(" ", phonemes).strip()
    if not cleaned:
        return []
    return _split_phoneme_recursive(cleaned, max_phonemes)


class KokoroEngine:
    """Lazy-loading Kokoro-82M ONNX synthesis backend with misaki[en] G2P."""

    def __init__(
        self,
        models_dir: Path | None = None,
        *,
        kokoro_factory: Callable[[Path, Path], Any] | None = None,
        g2p_factory: Callable[[bool], Any] | None = None,
        http_client_factory: Callable[[], httpx.Client] | None = None,
    ) -> None:
        self.models_dir = (
            Path(models_dir) if models_dir is not None else AppConfig.from_env().models_dir
        )
        self._kokoro_factory = kokoro_factory
        self._g2p_factory = g2p_factory
        self._http_client_factory = http_client_factory

        self._kokoro: Any | None = None
        self._g2p_instances: dict[bool, Any] = {}
        self._load_lock = threading.Lock()
        self._g2p_lock = threading.Lock()
        self._download_lock = threading.Lock()
        self._downloading = False
        self._initializing = False
        self._last_download_error: str | None = None

    @property
    def model_path(self) -> Path:
        """Expected path to ``kokoro-v1.0.onnx``."""
        return self.models_dir / MODEL_FILENAME

    @property
    def voices_path(self) -> Path:
        """Expected path to ``voices-v1.0.bin``."""
        return self.models_dir / VOICES_FILENAME

    @property
    def last_download_error(self) -> str | None:
        """Most recent model download failure message, if any."""
        return self._last_download_error

    def models_present(self) -> bool:
        """Return True iff both model and voices files exist and are non-empty."""
        return (
            self.model_path.is_file()
            and self.model_path.stat().st_size > 0
            and self.voices_path.is_file()
            and self.voices_path.stat().st_size > 0
        )

    def model_status(self) -> ModelStatus:
        """Report model readiness without auto-downloading or loading weights."""
        if self._downloading or self._initializing:
            return "loading"
        if self.models_present():
            return "ready"
        return "missing_model"

    def list_voices(self) -> list[VoiceInfo]:
        """Return curated English voices and blend presets available for loaded weights."""
        if self._kokoro is None:
            return list(CURATED_ENGLISH_VOICES)
        loaded_voices = set(self._kokoro.get_voices())
        available: list[VoiceInfo] = []
        for voice in CURATED_ENGLISH_VOICES:
            component_ids = parse_full_voice_spec(voice.id).component_ids
            if all(component_id in loaded_voices for component_id in component_ids):
                available.append(voice)
        return available

    def validate_voice(self, voice: str) -> tuple[tuple[str, float], ...]:
        """Validate a single voice ID, blend, split timbre|prosody, accent, or FX spec."""
        components = validate_voice_spec(voice, allowed_voices=ALLOWED_KOKORO_COMPONENT_VOICES)
        if self._kokoro is not None:
            loaded_ids = set(self._kokoro.get_voices())
            for component_id in parse_full_voice_spec(voice).component_ids:
                if component_id not in loaded_ids:
                    raise InvalidVoiceError(
                        f"Voice {component_id!r} is not present in {self.voices_path}"
                    )
        return components

    def _get_g2p(self, british: bool) -> Any:
        cached = self._g2p_instances.get(british)
        if cached is not None:
            return cached

        with self._g2p_lock:
            cached = self._g2p_instances.get(british)
            if cached is not None:
                return cached
            if self._g2p_factory is not None:
                g2p = self._g2p_factory(british)
            else:
                configure_espeak_wrapper()
                from misaki import en, espeak

                fallback = espeak.EspeakFallback(british=british)
                g2p = en.G2P(trf=False, british=british, fallback=fallback)
            self._g2p_instances[british] = g2p
            return g2p

    def phonemize(
        self,
        text: str,
        *,
        voice: str = DEFAULT_VOICE,
        british: bool | None = None,
    ) -> str:
        """Convert normalized English text into a Kokoro phoneme string."""
        if not is_playable(text):
            raise InvalidSpeechTextError(
                "Speech text must contain at least one alphanumeric character"
            )

        use_british = is_british_voice(voice) if british is None else british
        g2p = self._get_g2p(use_british)
        raw = g2p(text)
        phonemes = raw[0] if isinstance(raw, tuple) else raw
        return _COLLAPSE_WS_RE.sub(" ", str(phonemes or "")).strip()

    def _ensure_loaded(self) -> Any:
        if self._kokoro is not None:
            return self._kokoro

        with self._load_lock:
            if self._kokoro is not None:
                return self._kokoro
            if not self.models_present():
                raise ModelNotReadyError(
                    f"Kokoro model files not found in {self.models_dir}. "
                    "Run `uv run python -m midnight_radio.tts.kokoro --download` "
                    "or POST /api/models/download first."
                )

            self._initializing = True
            try:
                if self._kokoro_factory is not None:
                    kokoro = self._kokoro_factory(self.model_path, self.voices_path)
                else:
                    configure_espeak_wrapper()
                    from kokoro_onnx import Kokoro

                    kokoro = Kokoro(str(self.model_path), str(self.voices_path))
                self._kokoro = kokoro
                return kokoro
            finally:
                self._initializing = False

    def _blend_style_components(
        self,
        kokoro: Any,
        components: Sequence[tuple[str, float]],
    ) -> np.ndarray:
        blended: np.ndarray | None = None
        for component_id, weight in components:
            style = np.asarray(kokoro.get_voice_style(component_id), dtype=np.float32)
            weighted = style * np.float32(weight)
            blended = weighted if blended is None else (blended + weighted)
        assert blended is not None
        return blended.astype(np.float32, copy=False)

    def _resolve_voice_arg(
        self,
        kokoro: Any,
        spec: ParsedVoiceSpec,
    ) -> str | np.ndarray:
        if spec.prosody is None:
            if len(spec.timbre) == 1:
                return spec.timbre[0][0]
            return self._blend_style_components(kokoro, spec.timbre)

        timbre_style = self._blend_style_components(kokoro, spec.timbre)
        prosody_style = self._blend_style_components(kokoro, spec.prosody)
        if (
            timbre_style.shape != prosody_style.shape
            or timbre_style.ndim < 1
            or timbre_style.shape[-1] < 2
            or timbre_style.shape[-1] % 2 != 0
        ):
            raise ValueError(
                "Split voice styles must have matching shapes with an even final dimension, "
                f"got {timbre_style.shape} and {prosody_style.shape}"
            )
        half = timbre_style.shape[-1] // 2
        return np.concatenate(
            [timbre_style[..., :half], prosody_style[..., half:]],
            axis=-1,
        ).astype(np.float32, copy=False)

    def synthesize(self, text: str, voice: str, speed: float) -> tuple[bytes, int]:
        """Synthesize normalized text into in-memory WAV bytes and sample rate."""
        if not is_playable(text):
            raise InvalidSpeechTextError(
                "Speech text must contain at least one alphanumeric character"
            )
        validated_speed = validate_speed(speed)
        self.validate_voice(voice)
        spec = parse_full_voice_spec(voice)

        kokoro = self._ensure_loaded()
        loaded_ids = set(kokoro.get_voices())
        for component_id in spec.component_ids:
            if component_id not in loaded_ids:
                raise InvalidVoiceError(
                    f"Voice {component_id!r} is not present in {self.voices_path}"
                )

        voice_arg = self._resolve_voice_arg(kokoro, spec)
        phonemes = self.phonemize(text, voice=voice.strip())
        segments = split_phoneme_segments(phonemes, max_phonemes=KOKORO_MAX_PHONEMES)
        if not segments:
            raise InvalidSpeechTextError("Speech text produced no synthesizable phonemes")

        pcm_parts: list[np.ndarray] = []
        sample_rate = KOKORO_SAMPLE_RATE
        for idx, segment in enumerate(segments):
            samples, seg_sr = kokoro.create(
                segment,
                voice=voice_arg,
                speed=validated_speed,
                is_phonemes=True,
            )
            seg_rate = int(seg_sr)
            if idx == 0:
                sample_rate = seg_rate
            elif seg_rate != sample_rate:
                raise RuntimeError(
                    f"Inconsistent Kokoro segment sample rate: {seg_rate} != {sample_rate}"
                )
            pcm_parts.append(np.asarray(samples, dtype=np.float32).reshape(-1))

        combined_pcm = pcm_parts[0] if len(pcm_parts) == 1 else np.concatenate(pcm_parts)
        if spec.effect is not None:
            combined_pcm = apply_voice_effect(combined_pcm, sample_rate, spec.effect)
        return pcm_to_wav_bytes(combined_pcm, sample_rate), sample_rate

    def download_models(
        self,
        *,
        force: bool = False,
        timeout: float = 60.0,
        progress_callback: Callable[[str, int, int | None], None] | None = None,
    ) -> tuple[Path, Path]:
        """Download model weights atomically via ``*.tmp`` + ``os.replace`` under a lock."""
        with self._download_lock:
            if not force and self.models_present():
                return (self.model_path, self.voices_path)

            self.models_dir.mkdir(parents=True, exist_ok=True)
            self._downloading = True
            self._last_download_error = None
            try:
                client = (
                    self._http_client_factory()
                    if self._http_client_factory is not None
                    else httpx.Client(
                        follow_redirects=True,
                        timeout=httpx.Timeout(timeout, connect=15.0),
                    )
                )
                with client:
                    for filename, url in MODEL_FILES:
                        dest = self.models_dir / filename
                        if not force and dest.is_file() and dest.stat().st_size > 0:
                            continue
                        self._download_single_file(
                            client,
                            filename=filename,
                            url=url,
                            dest=dest,
                            progress_callback=progress_callback,
                        )
                return (self.model_path, self.voices_path)
            except Exception as exc:
                self._last_download_error = str(exc)
                raise
            finally:
                self._downloading = False

    def _download_single_file(
        self,
        client: httpx.Client,
        *,
        filename: str,
        url: str,
        dest: Path,
        progress_callback: Callable[[str, int, int | None], None] | None,
    ) -> None:
        tmp_path = self.models_dir / f"{filename}.tmp"
        try:
            bytes_written = 0
            expected_size: int | None = None
            with client.stream("GET", url) as response:
                response.raise_for_status()
                raw_len = response.headers.get("content-length")
                if raw_len is not None and raw_len.strip().isdigit():
                    expected_size = int(raw_len.strip())

                with tmp_path.open("wb") as handle:
                    for chunk in response.iter_bytes(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        bytes_written += len(chunk)
                        if progress_callback is not None:
                            progress_callback(filename, bytes_written, expected_size)
                    handle.flush()

            if bytes_written <= 0:
                raise RuntimeError(f"Downloaded empty response for {filename}")
            if expected_size is not None and bytes_written != expected_size:
                raise RuntimeError(
                    f"Incomplete download for {filename}: "
                    f"expected {expected_size} bytes, received {bytes_written}"
                )
            os.replace(tmp_path, dest)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="midnight_radio.tts.kokoro",
        description="Manage Kokoro-82M ONNX model weights for Midnight Radio.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download kokoro-v1.0.onnx and voices-v1.0.bin from model-files-v1.1",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download model weights even if already present",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print current model readiness and target directory",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Override target model directory (defaults to MIDNIGHT_MODEL_DIR or data/models)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI helper for checking or downloading Kokoro model weights."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    engine = KokoroEngine(models_dir=args.model_dir)

    if args.download:
        last_reported: dict[str, int] = {}

        def _report(name: str, received: int, total: int | None) -> None:
            mb = received / (1024 * 1024)
            prev_mb = last_reported.get(name, -1)
            cur_bucket = int(mb // 25)
            if cur_bucket != prev_mb or (total is not None and received >= total):
                last_reported[name] = cur_bucket
                if total:
                    pct = (received / total) * 100.0
                    total_mb = total / (1024 * 1024)
                    print(
                        f"Downloading {name}: {mb:.1f}/{total_mb:.1f} MiB ({pct:.0f}%)",
                        flush=True,
                    )
                else:
                    print(f"Downloading {name}: {mb:.1f} MiB", flush=True)

        print(f"Target model directory: {engine.models_dir}", flush=True)
        try:
            model_path, voices_path = engine.download_models(
                force=args.force,
                progress_callback=_report,
            )
        except Exception as exc:
            print(f"Model download failed: {exc}", file=sys.stderr)
            return 1
        print(f"Ready: {model_path} and {voices_path}")
        return 0

    if args.status:
        print(f"status={engine.model_status()} models_dir={engine.models_dir}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
