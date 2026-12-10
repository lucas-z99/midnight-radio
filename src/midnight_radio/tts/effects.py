"""Pure-NumPy in-memory audio post-processing effects for Special voice presets."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from midnight_radio.tts.base import InvalidVoiceError

VoiceEffect = Literal["tube_radio", "scifi_intercom"]
SUPPORTED_VOICE_EFFECTS: frozenset[str] = frozenset({"tube_radio", "scifi_intercom"})


def _rms(samples: NDArray[np.float32]) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples, dtype=np.float64)))


def _scale_rms(samples: NDArray[np.float32], target_rms: float) -> NDArray[np.float32]:
    current = _rms(samples)
    if current <= 1e-6:
        return samples.astype(np.float32, copy=False)
    return (samples * np.float32(target_rms / current)).astype(np.float32, copy=False)


def _soft_limit(samples: NDArray[np.float32], max_peak: float = 0.90) -> NDArray[np.float32]:
    if samples.size == 0:
        return samples.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(samples)))
    if peak <= max_peak:
        return samples.astype(np.float32, copy=False)
    limit = np.float32(max_peak)
    return (limit * np.tanh(samples / limit)).astype(np.float32, copy=False)


def _apply_zero_phase_fft(
    samples: NDArray[np.float32],
    sample_rate: int,
    response_builder: Callable[[NDArray[np.float64]], NDArray[np.float64]],
) -> NDArray[np.float32]:
    if samples.size < 2 or sample_rate <= 0:
        return samples.astype(np.float32, copy=False)
    pad = min(2048, samples.size - 1)
    padded = np.pad(samples.astype(np.float64), pad, mode="reflect")
    freqs = np.fft.rfftfreq(padded.size, d=1.0 / float(sample_rate))
    spec = np.fft.rfft(padded)
    response = response_builder(freqs)
    filtered = np.fft.irfft(spec * response, n=padded.size)
    return filtered[pad : pad + samples.size].astype(np.float32, copy=False)


def _butterworth_lowpass_zero_phase(
    samples: NDArray[np.float32],
    sample_rate: int,
    high_hz: float,
    *,
    order: int = 2,
) -> NDArray[np.float32]:
    def _response(freqs: NDArray[np.float64]) -> NDArray[np.float64]:
        ratio_lp = np.minimum(freqs / float(high_hz), 1e6)
        return 1.0 / (1.0 + ratio_lp ** (2 * order))

    return _apply_zero_phase_fft(samples, sample_rate, _response)


def _butterworth_bandpass_zero_phase(
    samples: NDArray[np.float32],
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    *,
    order: int = 3,
) -> NDArray[np.float32]:
    def _response(freqs: NDArray[np.float64]) -> NDArray[np.float64]:
        hp = np.zeros_like(freqs)
        nz = freqs > 0.0
        ratio_hp = np.minimum(float(low_hz) / freqs[nz], 1e6)
        hp[nz] = 1.0 / (1.0 + ratio_hp ** (2 * order))
        ratio_lp = np.minimum(freqs / float(high_hz), 1e6)
        lp = 1.0 / (1.0 + ratio_lp ** (2 * order))
        return hp * lp

    return _apply_zero_phase_fft(samples, sample_rate, _response)


def _add_delayed_reflection(
    samples: NDArray[np.float32],
    sample_rate: int,
    delays_and_gains: tuple[tuple[float, float], ...],
) -> NDArray[np.float32]:
    if samples.size == 0 or sample_rate <= 0:
        return samples
    out = samples.copy()
    for delay_s, gain in delays_and_gains:
        delay_samples = int(delay_s * sample_rate)
        if 0 < delay_samples < out.size:
            out[delay_samples:] += np.float32(gain) * samples[:-delay_samples]
    return out


def apply_tube_radio_effect(pcm: NDArray[Any], sample_rate: int) -> NDArray[np.float32]:
    """Apply warm vintage tabletop tube-radio EQ, soft saturation, and subtle noise floor."""
    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    in_rms = _rms(x)
    if x.size == 0 or in_rms <= 1e-6:
        return np.zeros_like(x, dtype=np.float32)

    target_rms = min(max(in_rms, 0.08), 0.11)
    filtered = _butterworth_bandpass_zero_phase(x, sample_rate, 200.0, 4200.0, order=3)
    warm_mid = _butterworth_bandpass_zero_phase(filtered, sample_rate, 220.0, 500.0, order=2)
    shaped = (filtered + np.float32(0.28) * warm_mid).astype(np.float32, copy=False)

    drive = _scale_rms(shaped, 0.14)
    sat = (np.tanh(drive * np.float32(1.45)) / np.float32(np.tanh(1.45))).astype(
        np.float32, copy=False
    )
    cabinet = _add_delayed_reflection(sat, sample_rate, ((0.016, 0.07),))
    leveled = _scale_rms(cabinet, target_rms)

    rng = np.random.default_rng(42)
    raw_noise = rng.standard_normal(leveled.size).astype(np.float32)
    warm_noise = _butterworth_lowpass_zero_phase(raw_noise, sample_rate, 1200.0, order=2)
    warm_noise = _scale_rms(warm_noise, 0.0022 * (target_rms / 0.10))

    fade_samples = int(0.015 * sample_rate)
    if fade_samples > 0 and warm_noise.size > 2 * fade_samples:
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        warm_noise[:fade_samples] *= ramp
        warm_noise[-fade_samples:] *= ramp[::-1]

    combined = _scale_rms((leveled + warm_noise).astype(np.float32, copy=False), target_rms)
    return _soft_limit(combined, max_peak=0.90)


def apply_scifi_intercom_effect(pcm: NDArray[Any], sample_rate: int) -> NDArray[np.float32]:
    """Apply tight starship intercom bandpass, vocal compression, and bulkhead slapback."""
    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    in_rms = _rms(x)
    if x.size == 0 or in_rms <= 1e-6:
        return np.zeros_like(x, dtype=np.float32)

    target_rms = min(max(in_rms, 0.08), 0.11)
    filtered = _butterworth_bandpass_zero_phase(x, sample_rate, 350.0, 3500.0, order=4)
    drive = _scale_rms(filtered, 0.12)
    compressed = np.tanh(drive * np.float32(2.1)).astype(np.float32, copy=False)
    slapback = _add_delayed_reflection(
        compressed,
        sample_rate,
        ((0.013, 0.11), (0.029, 0.05)),
    )
    leveled = _scale_rms(slapback, target_rms)
    return _soft_limit(leveled, max_peak=0.90)


_EFFECT_PROCESSORS: dict[str, Callable[[NDArray[Any], int], NDArray[np.float32]]] = {
    "tube_radio": apply_tube_radio_effect,
    "scifi_intercom": apply_scifi_intercom_effect,
}


def apply_voice_effect(
    pcm: NDArray[Any],
    sample_rate: int,
    effect: str,
) -> NDArray[np.float32]:
    """Apply a named in-memory voice post-processing effect."""
    cleaned = effect.strip().lower()
    processor = _EFFECT_PROCESSORS.get(cleaned)
    if processor is None:
        raise InvalidVoiceError(f"Unsupported voice effect: {effect!r}")
    return processor(pcm, sample_rate)
