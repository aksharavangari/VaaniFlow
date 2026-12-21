"""English-only audio post-processing for VaaniFlow.

These helpers are intentionally separate from the shared ONNX runtime so that
Telugu and Hindi audio paths remain byte-for-byte unchanged.  They operate on
the float32 mono waveform produced by the English vocoder and address the two
measurable problems of the English 5M model output:

* low perceived loudness (the raw waveform peaks well below full scale), and
* leading/trailing silence that adds dead air without carrying speech.

No processing is applied to unvoiced consonants or inter-word pauses beyond a
small edge trim, so natural speech rhythm is preserved.
"""

from __future__ import annotations

import math

import numpy as np

# Target active-speech loudness for spoken-word audio (-20 dBFS full scale).
DEFAULT_TARGET_RMS = 0.10
# Hard ceiling after limiting; leaves headroom before PCM16 full scale.
DEFAULT_PEAK_CEILING = 0.95
# Never multiply the signal by more than this, to avoid pumping up noise.
DEFAULT_MAX_GAIN = 8.0


def active_frame_rms(
    audio: np.ndarray, sample_rate: int, frame_ms: int = 20
) -> np.ndarray:
    """Return per-frame RMS for a 20 ms sliding analysis window."""

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Active-frame analysis expects mono audio.")
    if sample_rate < 1 or frame_ms < 1:
        raise ValueError("sample_rate and frame_ms must be positive.")

    frame_length = max(1, int(sample_rate * frame_ms / 1000.0))
    if audio.size < frame_length:
        return np.array([float(np.sqrt(np.mean(audio**2)))], dtype=np.float32)

    count = 1 + (audio.size - frame_length) // frame_length
    frames = np.lib.stride_tricks.as_strided(
        audio,
        shape=(count, frame_length),
        strides=(audio.strides[0] * frame_length, audio.strides[0]),
    )
    return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)).astype(np.float32)


def speech_rms(audio: np.ndarray, sample_rate: int) -> float:
    """Estimate RMS over speech-bearing frames only (ignores silence/pauses)."""

    frame_rms = active_frame_rms(audio, sample_rate)
    if frame_rms.size == 0:
        return 0.0
    peak = float(np.max(frame_rms))
    if peak <= 1e-9:
        return 0.0
    active = frame_rms[frame_rms >= 0.10 * peak]
    return float(np.sqrt(np.mean(active.astype(np.float64) ** 2)))


def soft_limit(audio: np.ndarray, ceiling: float = DEFAULT_PEAK_CEILING) -> np.ndarray:
    """Apply a transparent soft saturator with unity gain below 60 % of ceiling.

    Samples below ``0.6 * ceiling`` are left untouched; louder samples are
    smoothly compressed toward ``ceiling`` with a tanh knee, which avoids the
    abrupt clipping of a hard limiter.
    """

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Soft limiting expects mono audio.")
    if not np.isfinite(audio).all():
        raise ValueError("Refusing to soft-limit non-finite audio.")
    if ceiling <= 0.0:
        raise ValueError("ceiling must be positive.")

    threshold = 0.60 * ceiling
    magnitude = np.abs(audio)
    excess = np.maximum(magnitude - threshold, 0.0)
    range_ = max(ceiling - threshold, 1e-9)
    compressed = threshold + range_ * np.tanh(excess / range_)
    limited = np.where(magnitude <= threshold, magnitude, compressed)
    return (np.sign(audio) * limited).astype(np.float32)


def normalize_loudness(
    audio: np.ndarray,
    sample_rate: int,
    *,
    target_rms: float = DEFAULT_TARGET_RMS,
    ceiling: float = DEFAULT_PEAK_CEILING,
    max_gain: float = DEFAULT_MAX_GAIN,
) -> np.ndarray:
    """Boost quiet English speech toward ``target_rms`` without clipping.

    Gain is measured on speech-bearing frames only, so inter-word pauses are
    not amplified into audible noise.  A tanh soft limiter with a 0.95 ceiling
    protects against clipping after the gain change.
    """

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Loudness normalization expects mono audio.")
    if not np.isfinite(audio).all():
        raise ValueError("Refusing to normalize non-finite audio.")
    if audio.size == 0:
        return audio.copy()
    if target_rms <= 0.0 or max_gain <= 0.0:
        raise ValueError("target_rms and max_gain must be positive.")

    current = speech_rms(audio, sample_rate)
    gain = 1.0
    if current > 1e-9:
        gain = float(np.clip(target_rms / current, 1.0, max_gain))

    boosted = audio * np.float32(gain)
    return soft_limit(boosted, ceiling)


def trim_edge_silence(
    audio: np.ndarray,
    sample_rate: int,
    *,
    pad_ms: int = 20,
    fade_ms: int = 5,
    threshold_ratio: float = 0.02,
) -> np.ndarray:
    """Trim near-silent leading/trailing samples while keeping short fades.

    Only the edges are touched.  Internal pauses between words and sentences
    are fully preserved, so the natural rhythm of the utterance is unchanged.
    """

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Edge trimming expects mono audio.")
    if audio.size == 0 or sample_rate < 1:
        return audio.copy()

    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-9:
        return audio.copy()

    threshold = peak * max(threshold_ratio, 0.0)
    active = np.flatnonzero(np.abs(audio) > threshold)
    if active.size == 0:
        return audio.copy()

    pad = max(0, int(sample_rate * pad_ms / 1000.0))
    start = max(0, int(active[0]) - pad)
    end = min(audio.size, int(active[-1]) + pad + 1)
    trimmed = audio[start:end].copy()

    fade = min(int(sample_rate * fade_ms / 1000.0), max(0, trimmed.size // 4))
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        trimmed[:fade] *= ramp
        trimmed[-fade:] *= ramp[::-1]
    return trimmed


def highpass_dc(audio: np.ndarray, sample_rate: int, cutoff_hz: float = 70.0) -> np.ndarray:
    """Remove DC offset and sub-bass rumble with a gentle one-pole filter."""

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0:
        return audio.copy()
    if sample_rate < 1 or cutoff_hz <= 0:
        raise ValueError("sample_rate and cutoff_hz must be positive.")

    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / sample_rate
    alpha = rc / (rc + dt)

    result = np.empty_like(audio)
    previous_x = np.float32(0.0)
    previous_y = np.float32(0.0)
    for index, sample in enumerate(audio):
        value = alpha * (previous_y + sample - previous_x)
        result[index] = value
        previous_x = sample
        previous_y = value
    return result


def repair_click_artifacts(
    audio: np.ndarray,
    *,
    jump_threshold: float = 0.18,
    min_opposite: float = 0.12,
    max_passes: int = 3,
) -> np.ndarray:
    """Repair localized vocoder click/crackle artifacts conservatively.

    Only isolated zig-zag spike samples are modified: a sample is replaced by
    linear interpolation of its immediate neighbors when both adjacent deltas are
    opposite-signed and large (a sharp up-then-down or down-then-up artifact).
    This avoids broad filtering and leaves normal speech transients, which are
    typically one-sided, untouched.
    """

    repaired = np.asarray(audio, dtype=np.float32)
    if repaired.ndim != 1:
        raise ValueError("Click repair expects mono audio.")
    if not np.isfinite(repaired).all():
        raise ValueError("Refusing to repair non-finite audio.")
    if repaired.size < 3:
        return repaired.copy()
    if jump_threshold <= 0.0 or min_opposite <= 0.0:
        raise ValueError("thresholds must be positive.")
    if max_passes < 1:
        raise ValueError("max_passes must be positive.")

    repaired = repaired.copy()
    for _ in range(max_passes):
        prev = repaired[:-2]
        cur = repaired[1:-1]
        nxt = repaired[2:]
        d0 = cur - prev
        d1 = nxt - cur
        zigzag = (d0 * d1) < 0.0
        large = (np.abs(d0) >= min_opposite) & (np.abs(d1) >= min_opposite)
        strong = (np.abs(d0) >= jump_threshold) | (np.abs(d1) >= jump_threshold)
        mask = zigzag & large & strong
        if not np.any(mask):
            break
        idx = np.flatnonzero(mask) + 1
        repaired[idx] = 0.5 * (repaired[idx - 1] + repaired[idx + 1])
    return repaired


def count_click_artifacts(
    audio: np.ndarray,
    *,
    jump_threshold: float = 0.18,
    min_opposite: float = 0.12,
) -> int:
    """Count isolated zig-zag spike samples detected by ``repair_click_artifacts``."""

    repaired = np.asarray(audio, dtype=np.float32)
    if repaired.ndim != 1 or repaired.size < 3:
        return 0
    prev = repaired[:-2]
    cur = repaired[1:-1]
    nxt = repaired[2:]
    d0 = cur - prev
    d1 = nxt - cur
    zigzag = (d0 * d1) < 0.0
    large = (np.abs(d0) >= min_opposite) & (np.abs(d1) >= min_opposite)
    strong = (np.abs(d0) >= jump_threshold) | (np.abs(d1) >= jump_threshold)
    return int(np.count_nonzero(zigzag & large & strong))


def polish_english_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply the full English-only polish chain in the recommended order."""

    cleaned = highpass_dc(audio, sample_rate)
    trimmed = trim_edge_silence(cleaned, sample_rate)
    return normalize_loudness(trimmed, sample_rate)
