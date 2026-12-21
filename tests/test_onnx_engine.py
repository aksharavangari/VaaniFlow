"""Tests for the direct ONNX Vachik Spanda inference engine.

These tests use the official, read-only model files from the Hugging Face cache
created in Phase 1.  They never download or modify anything.
"""

from __future__ import annotations

import math
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from app.onnx_engine import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    FEAT_SHARPEN_NONE,
    FEAT_SHARPEN_ONE_PLUS,
    ModelConfig,
    OnnxEngineError,
    VachikOnnxEngine,
    _periods,
    apply_feat_sharpen,
    deemphasis,
    phoneme_phase_features,
    write_wav,
)
from app.hindi_g2p import text_to_hindi_token_ids as _hindi_text_to_token_ids
from app.telugu_g2p import text_to_token_ids

TARGET_TEXT = "మీ రీఫండ్ ఐదు పని దినాలలో మీ ఖాతాలో జమ అవుతుంది."


def _engine_or_skip() -> VachikOnnxEngine:
    try:
        return VachikOnnxEngine()
    except Exception as exc:  # pragma: no cover - depends on Phase 1 cache
        raise unittest.SkipTest(
            f"Official model files are not available: {exc}"
        ) from exc


class TestModelConfig(unittest.TestCase):
    def test_parses_official_config(self) -> None:
        engine = _engine_or_skip()
        cfg = engine.config
        self.assertEqual("vachik-spanda", cfg.model_type)
        self.assertEqual("te", cfg.language)
        self.assertEqual(16000, cfg.sample_rate)
        self.assertEqual(256, cfg.width)
        self.assertEqual(8, cfg.heads)
        self.assertEqual(2, cfg.kv_heads)
        self.assertEqual(32, cfg.head_dim)
        self.assertEqual(20, cfg.feature_dim)
        self.assertEqual(3, cfg.decoder_layers)
        self.assertEqual((200, 3000), (cfg.max_token_frames, cfg.max_utterance_frames))
        self.assertEqual(("synth_te_ccF",), cfg.voices)
        self.assertEqual(20, cfg.feat_sharpen.shape[0])
        self.assertEqual(0.0, float(cfg.feat_sharpen[0]))
        self.assertEqual(0.0, float(cfg.feat_sharpen[18]))
        self.assertEqual(0.0, float(cfg.feat_sharpen[19]))

    def test_rejects_other_model_type(self) -> None:
        with self.assertRaises(OnnxEngineError):
            ModelConfig.from_dict(
                {
                    "model_type": "something-else",
                    "sample_rate": 16000,
                    "architecture": {},
                }
            )


class TestDspHelpers(unittest.TestCase):
    def test_phase_features_shape_and_bounds(self) -> None:
        durations = np.array([1, 0, 3, 2], dtype=np.int64)
        phase = phoneme_phase_features(durations, 200)
        self.assertEqual((6, 4), phase.shape)
        self.assertTrue(np.isfinite(phase).all())
        # First signal is in [-1, 1]; sine/cosine are bounded.
        self.assertGreaterEqual(float(phase[:, 0].min()), -1.0)
        self.assertLessEqual(float(phase[:, 0].max()), 1.0)
        self.assertGreaterEqual(float(phase[:, 1].min()), -1.0 - 1e-6)
        self.assertLessEqual(float(phase[:, 1].max()), 1.0 + 1e-6)
        # Fourth signal encodes the token duration.
        expected = math.log1p(3) / math.log1p(200)
        self.assertAlmostEqual(float(phase[1, 3]), expected, places=6)

    def test_phase_features_reject_bad_input(self) -> None:
        with self.assertRaises(OnnxEngineError):
            phoneme_phase_features(np.array([1.5], dtype=np.float32), 200)
        with self.assertRaises(OnnxEngineError):
            phoneme_phase_features(np.array([-1], dtype=np.int64), 200)
        with self.assertRaises(OnnxEngineError):
            phoneme_phase_features(np.array([1], dtype=np.int64), 0)

    def test_period_formula(self) -> None:
        features = np.zeros((1, 20), dtype=np.float32)
        features[0, 18] = -1.5  # 2 ** 0 == 1 -> 256 samples
        self.assertEqual(255, int(_periods(features)[0]))  # clipped to 255
        features[0, 18] = 0.0  # 2 ** 1.5 -> ~90.5 samples
        expected = int(np.rint(256.0 / 2.0**1.5))
        self.assertEqual(expected, int(_periods(features)[0]))
        features[0, 18] = 10.0  # very high pitch -> clipped to 32
        self.assertEqual(32, int(_periods(features)[0]))

    def test_deemphasis_carries_state(self) -> None:
        audio = np.array([0.5, 0.0, 0.0], dtype=np.float32)
        out, state = deemphasis(audio)
        self.assertAlmostEqual(0.5, float(out[0]), places=6)
        self.assertAlmostEqual(0.5 * 0.85, float(out[1]), places=6)
        self.assertAlmostEqual(0.5 * 0.85**2, float(out[2]), places=6)
        self.assertAlmostEqual(0.5 * 0.85**2, state, places=6)

    def test_write_wav_round_trip(self) -> None:
        audio = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_wav(Path(tmp) / "out.wav", audio)
            with wave.open(str(path), "rb") as wav:
                self.assertEqual(1, wav.getnchannels())
                self.assertEqual(2, wav.getsampwidth())
                self.assertEqual(16000, wav.getframerate())
                self.assertEqual(1600, wav.getnframes())
                decoded = (
                    np.frombuffer(wav.readframes(1600), dtype="<i2").astype(np.float32)
                    / 32767.0
                )
        self.assertLess(float(np.max(np.abs(decoded - audio))), 1.0 / 32000.0)

    def test_write_wav_rejects_non_finite(self) -> None:
        with self.assertRaises(OnnxEngineError):
            write_wav("/tmp/opencode/never.wav", np.array([0.0, np.nan], np.float32))

    def test_feat_sharpen_modes(self) -> None:
        features = np.ones((2, 20), dtype=np.float32)
        sharpen = np.zeros(20, dtype=np.float32)
        sharpen[1] = 0.5
        none = apply_feat_sharpen(features, sharpen, mode=FEAT_SHARPEN_NONE)
        np.testing.assert_array_equal(features, none)
        plus = apply_feat_sharpen(features, sharpen, mode=FEAT_SHARPEN_ONE_PLUS)
        self.assertAlmostEqual(1.0, float(plus[0, 0]), places=6)
        self.assertAlmostEqual(1.5, float(plus[0, 1]), places=6)
        with self.assertRaises(OnnxEngineError):
            apply_feat_sharpen(features, sharpen, mode="unknown")


class TestEngineInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = _engine_or_skip()
        cls.prepared = cls.engine.encode(TARGET_TEXT)
        cls.features = cls.engine.decode_features(cls.prepared)

    def test_graph_signatures_loaded(self) -> None:
        self.assertEqual(
            ("tokens", "voice", "lengths"),
            tuple(item.name for item in self.engine.sessions["encoder"].get_inputs()),
        )
        self.assertEqual(4, self.engine.subframes_per_frame)
        self.assertEqual(160, self.engine.samples_per_frame)

    def test_encode_matches_independent_g2p(self) -> None:
        expected = tuple(text_to_token_ids(TARGET_TEXT, self.engine.phone_table))
        self.assertEqual(expected, self.prepared.token_ids)
        self.assertEqual(len(expected), self.prepared.tokens.shape[1])
        self.assertEqual(1, self.prepared.tokens.shape[0])

    def test_duration_expansion_rules(self) -> None:
        durations = self.prepared.durations
        tokens = self.prepared.tokens[0]
        self.assertEqual(tokens.shape, durations.shape)
        self.assertEqual(0, int(durations[tokens == PAD_ID].sum()))
        if self.engine.config.edge_token_frames:
            self.assertGreater(int(durations[tokens == BOS_ID][0]), 0)
        else:
            self.assertEqual(0, int(durations[tokens == BOS_ID][0]))
        self.assertEqual(0, int(durations[tokens == EOS_ID][0]))
        spoken = np.isin(tokens, self.engine.phone_table.spoken_ids)
        self.assertTrue((durations[spoken] >= 1).all())
        self.assertEqual(int(durations.sum()), self.prepared.total_frames)
        self.assertEqual(
            int(durations.sum()), int(self.prepared.expanded.shape[1])
        )

    def test_expanded_width_is_width_plus_phase(self) -> None:
        cfg = self.engine.config
        self.assertEqual(cfg.width + 4, int(self.prepared.expanded.shape[-1]))
        self.assertEqual(cfg.width, int(self.prepared.encoded.shape[-1]))

    def test_decoder_output_shape_and_finiteness(self) -> None:
        cfg = self.engine.config
        self.assertEqual(
            (self.prepared.total_frames, cfg.feature_dim),
            self.features.shape,
        )
        self.assertTrue(np.isfinite(self.features).all())

    def test_decoder_is_independent_of_chunk_size(self) -> None:
        # The int8 graphs can differ by a few hundredths depending on the
        # chunk shape, but the causal result must remain essentially identical.
        alternate = VachikOnnxEngine(chunk_frames=7)
        alternative = alternate.decode_features(self.prepared)
        np.testing.assert_allclose(self.features, alternative, rtol=1e-3, atol=0.05)
        self.assertGreater(
            float(np.corrcoef(self.features.ravel(), alternative.ravel())[0, 1]),
            0.999,
        )

    def test_features_to_audio_length_and_finiteness(self) -> None:
        audio = self.engine.features_to_audio(self.features)
        self.assertEqual(
            self.prepared.total_frames * self.engine.samples_per_frame,
            audio.shape[0],
        )
        self.assertTrue(np.isfinite(audio).all())
        self.assertGreater(float(np.abs(audio).max()), 0.0)

    def test_full_synthesis_and_wav(self) -> None:
        audio = self.engine.synthesize(TARGET_TEXT)
        self.assertEqual(
            self.prepared.total_frames * self.engine.samples_per_frame,
            audio.shape[0],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = self.engine.synthesize_to_wav(TARGET_TEXT, Path(tmp) / "t.wav")
            with wave.open(str(path), "rb") as wav:
                self.assertEqual(1, wav.getnchannels())
                self.assertEqual(2, wav.getsampwidth())
                self.assertEqual(16000, wav.getframerate())
                self.assertEqual(audio.shape[0], wav.getnframes())

    def test_rejects_empty_text(self) -> None:
        with self.assertRaises(ValueError):
            self.engine.encode("   ")

    def test_rejects_non_telugu_text(self) -> None:
        with self.assertRaises(ValueError):
            self.engine.encode("hello world")


class TestHindiModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.engine = VachikOnnxEngine(
                repo_id="viswamaicoe/vachik-spanda-hindi-5M",
                text_to_token_ids=_hindi_text_to_token_ids,
                threads=1,
            )
        except Exception as exc:  # pragma: no cover - depends on Phase 2 cache
            raise unittest.SkipTest(
                f"Official Hindi model files are not available: {exc}"
            ) from exc

    def test_hindi_config_matches_spanda_contract(self) -> None:
        cfg = self.engine.config
        self.assertEqual("vachik-spanda", cfg.model_type)
        self.assertEqual("hi", cfg.language)
        self.assertEqual(16000, cfg.sample_rate)
        self.assertEqual(256, cfg.width)
        self.assertEqual(8, cfg.heads)
        self.assertEqual(2, cfg.kv_heads)
        self.assertEqual(32, cfg.head_dim)
        self.assertEqual(20, cfg.feature_dim)
        self.assertEqual(3, cfg.decoder_layers)
        self.assertEqual((200, 3000), (cfg.max_token_frames, cfg.max_utterance_frames))
        self.assertEqual(("synth_hi_kk",), cfg.voices)

    def test_hindi_graph_signatures_loaded(self) -> None:
        self.assertEqual(
            ("tokens", "voice", "lengths"),
            tuple(item.name for item in self.engine.sessions["encoder"].get_inputs()),
        )
        self.assertEqual(
            ("encoded", "log_durations"),
            tuple(item.name for item in self.engine.sessions["encoder"].get_outputs()),
        )
        self.assertEqual(
            (
                "expanded",
                "position",
                "key0",
                "value0",
                "key1",
                "value1",
                "key2",
                "value2",
            ),
            tuple(item.name for item in self.engine.sessions["decoder"].get_inputs()),
        )
        self.assertEqual(
            ("features", "key0_out", "value0_out", "key1_out", "value1_out", "key2_out", "value2_out"),
            tuple(item.name for item in self.engine.sessions["decoder"].get_outputs()),
        )
        self.assertEqual(
            ("features", "periods"),
            tuple(item.name for item in self.engine.sessions["conditioning"].get_inputs()),
        )
        self.assertEqual(
            ("conditioning",),
            tuple(item.name for item in self.engine.sessions["conditioning"].get_outputs()),
        )
        self.assertEqual(4, self.engine.subframes_per_frame)
        self.assertEqual(160, self.engine.samples_per_frame)

    def test_hindi_hindi_g2p_token_ids_are_in_vocab(self) -> None:
        token_ids = self.engine.text_to_token_ids("नमस्ते.", self.engine.phone_table)
        self.assertEqual([1, 42, 8, 47, 8, 54, 38, 15, 5, 2], token_ids)


if __name__ == "__main__":
    unittest.main()
