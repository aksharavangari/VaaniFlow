"""Tests for English-only loudness and silence cleanup."""

from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from app.english_audio import (
    DEFAULT_PEAK_CEILING,
    DEFAULT_TARGET_RMS,
    count_click_artifacts,
    highpass_dc,
    normalize_loudness,
    polish_english_audio,
    repair_click_artifacts,
    soft_limit,
    speech_rms,
    trim_edge_silence,
)
from app.onnx_engine import (
    ENGLISH_MODEL_ID,
    VAANIFLOW_POLICY,
    VAANIX_ENGLISH_POLICY,
    VachikOnnxEngine,
)
from app.english_g2p import english_text_to_ids

SAMPLE_RATE = 16000


def _tone(amplitude: float = 0.05, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * 200 * t)).astype(np.float32)


class TestSoftLimit(unittest.TestCase):
    def test_quiet_signal_is_unchanged(self) -> None:
        audio = _tone(0.05)
        result = soft_limit(audio)
        np.testing.assert_allclose(result, audio, atol=1e-7)
        self.assertLessEqual(float(np.max(np.abs(result))), DEFAULT_PEAK_CEILING)

    def test_loud_signal_is_limited_without_clipping(self) -> None:
        audio = _tone(2.0)
        result = soft_limit(audio)
        peak = float(np.max(np.abs(result)))
        self.assertLessEqual(peak, DEFAULT_PEAK_CEILING)
        self.assertGreater(peak, 0.5)
        self.assertFalse(np.any(np.abs(result) >= 0.999))

    def test_rejects_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            soft_limit(np.array([0.0, np.nan], dtype=np.float32))


class TestLoudness(unittest.TestCase):
    def test_boosts_quiet_speech_toward_target(self) -> None:
        quiet = _tone(0.02)
        before = speech_rms(quiet, SAMPLE_RATE)
        result = normalize_loudness(quiet, SAMPLE_RATE)
        after = speech_rms(result, SAMPLE_RATE)
        self.assertLess(before, DEFAULT_TARGET_RMS * 0.5)
        self.assertAlmostEqual(after, DEFAULT_TARGET_RMS, delta=0.005)
        self.assertLessEqual(float(np.max(np.abs(result))), DEFAULT_PEAK_CEILING)

    def test_does_not_amplify_loud_speech(self) -> None:
        loud = _tone(0.8)
        result = normalize_loudness(loud, SAMPLE_RATE)
        self.assertLessEqual(float(np.max(np.abs(result))), DEFAULT_PEAK_CEILING)
        self.assertLessEqual(float(np.max(np.abs(result))), 0.9)

    def test_rejects_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            normalize_loudness(np.array([0.0, np.inf], dtype=np.float32), SAMPLE_RATE)


class TestEdgeTrimming(unittest.TestCase):
    def test_trims_leading_and_trailing_silence(self) -> None:
        speech = _tone(0.1, 1.0)
        padded = np.concatenate(
            [np.zeros(4000, dtype=np.float32), speech, np.zeros(4000, dtype=np.float32)]
        )
        result = trim_edge_silence(padded, SAMPLE_RATE)
        self.assertLess(len(result), len(padded) - 6000)
        self.assertGreater(len(result), 15000)

    def test_preserves_internal_pauses(self) -> None:
        first = _tone(0.1, 0.3)
        second = _tone(0.1, 0.3)
        gap = np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
        audio = np.concatenate([first, gap, second])
        result = trim_edge_silence(audio, SAMPLE_RATE)
        active = np.flatnonzero(np.abs(result) > 0.001)
        # A long internal silent gap must still be present between the two tones.
        self.assertGreater(active[-1] - active[0], 0.7 * SAMPLE_RATE)


class TestFiltering(unittest.TestCase):
    def test_removes_dc_offset(self) -> None:
        audio = (_tone(0.1) + 0.3).astype(np.float32)
        result = highpass_dc(audio, SAMPLE_RATE)
        self.assertLess(abs(float(np.mean(result))), 0.02)


class TestPolishChain(unittest.TestCase):
    def test_polish_is_finite_and_unclipped(self) -> None:
        result = polish_english_audio(_tone(0.02), SAMPLE_RATE)
        self.assertTrue(np.isfinite(result).all())
        self.assertLessEqual(float(np.max(np.abs(result))), DEFAULT_PEAK_CEILING)
        self.assertFalse(np.any(np.abs(result) >= 0.999))

    def test_custom_polish_is_disabled_in_active_policies(self) -> None:
        # The official inference path is already loudness-matched; the
        # experimental loudness/trim/compress chain must not alter it.
        self.assertFalse(VAANIX_ENGLISH_POLICY.english_polish)
        self.assertFalse(VAANIFLOW_POLICY.english_polish)
        # Conservative English-only de-click is enabled; Telugu/Hindi remain off.
        self.assertTrue(VAANIX_ENGLISH_POLICY.english_declick)
        self.assertFalse(VAANIFLOW_POLICY.english_declick)


class TestClickArtifactRepair(unittest.TestCase):
    def test_repairs_isolated_zigzag_spike(self) -> None:
        audio = np.array([0.0, 0.05, 0.08, -0.12, 0.09, 0.02, 0.0], dtype=np.float32)
        repaired = repair_click_artifacts(audio)
        # The -0.12 spike is a zig-zag outlier; it should be interpolated.
        self.assertLess(abs(float(repaired[3])), 0.12)
        self.assertAlmostEqual(float(repaired[3]), 0.085, delta=0.01)
        # Surrounding samples remain unchanged.
        np.testing.assert_allclose(repaired[[0, 1, 2, 4, 5, 6]], audio[[0, 1, 2, 4, 5, 6]])

    def test_preserves_clean_tone(self) -> None:
        audio = _tone(0.2, 0.5)
        repaired = repair_click_artifacts(audio)
        np.testing.assert_allclose(repaired, audio, atol=1e-7)
        self.assertEqual(0, count_click_artifacts(audio))

    def test_preserves_one_sided_transient(self) -> None:
        # A steep but one-sided onset (no alternating return) is legitimate speech.
        audio = np.array([-0.28, -0.25, -0.12, 0.08, 0.22, 0.27], dtype=np.float32)
        repaired = repair_click_artifacts(audio)
        np.testing.assert_allclose(repaired, audio, atol=1e-7)

    def test_repairs_burst_cluster(self) -> None:
        # Alternating crackle burst like the observed English artifact.
        audio = np.array(
            [0.03, 0.08, -0.12, 0.10, -0.13, 0.08, -0.11, 0.07, 0.02],
            dtype=np.float32,
        )
        repaired = repair_click_artifacts(audio)
        self.assertLess(count_click_artifacts(repaired), count_click_artifacts(audio))
        # No sample should become non-finite or clipped by repair.
        self.assertTrue(np.isfinite(repaired).all())
        self.assertLessEqual(float(np.max(np.abs(repaired))), 1.0)

    def test_rejects_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            repair_click_artifacts(np.array([0.0, np.nan, 0.1], dtype=np.float32))


@unittest.skipUnless(
    Path(
        "/home/akshara_vangari/.cache/huggingface/hub/"
        "models--viswamaicoe--vachik-spanda-english-5M"
    ).exists(),
    "Official English ONNX model files are not cached",
)
class TestEnglishPolishIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = VachikOnnxEngine(
            repo_id=ENGLISH_MODEL_ID,
            text_to_token_ids=lambda text, table: [
                int(i) for i in english_text_to_ids(text)[0]
            ],
            chunk_frames=1,
        )

    def test_active_synthesis_uses_only_conservative_declick(self) -> None:
        text = "Hello, how are you?"
        final = self.engine.synthesize(text)
        raw = self.engine.features_to_audio(
            self.engine.decode_features(self.engine.encode(text))
        )
        # No loudness normalization / trim / compression: length and RMS profile
        # stay aligned with the official raw waveform.
        self.assertEqual(len(final), len(raw))
        self.assertAlmostEqual(
            speech_rms(final, SAMPLE_RATE), speech_rms(raw, SAMPLE_RATE), delta=1e-4
        )
        # Any difference must be limited to conservative zig-zag artifact repair.
        diff_idx = np.flatnonzero(np.abs(final - raw) > 1e-7)
        self.assertEqual(count_click_artifacts(raw), diff_idx.size)
        np.testing.assert_allclose(final, repair_click_artifacts(raw), atol=1e-7, rtol=0.0)
        self.assertGreater(speech_rms(final, SAMPLE_RATE), 0.05)
        self.assertLessEqual(float(np.max(np.abs(final))), 1.0)

    def test_declick_repairs_artifact_and_preserves_clean_samples(self) -> None:
        # "Welcome to VaaniFlow." contains confirmed zig-zag vocoder artifacts.
        noisy_text = "Welcome to VaaniFlow."
        clean_text = "Good morning."

        noisy_raw = self.engine.features_to_audio(
            self.engine.decode_features(self.engine.encode(noisy_text))
        )
        noisy_final = self.engine.synthesize(noisy_text)
        self.assertGreater(count_click_artifacts(noisy_raw), 0)
        self.assertLess(
            count_click_artifacts(noisy_final), count_click_artifacts(noisy_raw)
        )
        self.assertEqual(len(noisy_final), len(noisy_raw))
        self.assertTrue(np.isfinite(noisy_final).all())
        self.assertLessEqual(float(np.max(np.abs(noisy_final))), 1.0)
        self.assertAlmostEqual(
            speech_rms(noisy_final, SAMPLE_RATE),
            speech_rms(noisy_raw, SAMPLE_RATE),
            delta=5e-4,
        )

        clean_raw = self.engine.features_to_audio(
            self.engine.decode_features(self.engine.encode(clean_text))
        )
        clean_final = self.engine.synthesize(clean_text)
        self.assertEqual(0, count_click_artifacts(clean_raw))
        np.testing.assert_allclose(clean_final, clean_raw, atol=1e-7, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
