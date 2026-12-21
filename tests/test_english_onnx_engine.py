"""Tests for the direct Vachik Spanda English ONNX engine."""

from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

from app.english_g2p import ENGLISH_PHONES, english_text_to_ids
from app.onnx_engine import (
    DEFAULT_DECODER_CHUNK_FRAMES,
    ENGLISH_MODEL_ID,
    ENGLISH_PHONE_COUNT,
    ENGLISH_SKIP_IDS,
    ENGLISH_SPOKEN_IDS,
    ENGLISH_STRESS_IDS,
    FEAT_SHARPEN_OFFICIAL,
    PHASE_VAANIFLOW,
    PERIOD_VAANIFLOW,
    VAANIX_ENGLISH_POLICY,
    VOCODER_VAANIFLOW_CONTEXT,
    EnglishPhoneTable,
    VachikOnnxEngine,
    _periods_vaanix,
    apply_feat_sharpen,
    peak_normalize,
    phoneme_phase_features,
)
from app.tts_service import (
    OFFICIAL_MODELS,
    TTSService,
    _english_token_ids,
)

MODEL_FILES = (
    "encoder.onnx",
    "decoder.onnx",
    "conditioning.onnx",
    "vocoder_step.onnx",
    "config.json",
    "tokenizer.json",
)


def _english_cached() -> bool:
    try:
        snapshot_download(
            repo_id=ENGLISH_MODEL_ID,
            allow_patterns=list(MODEL_FILES),
            local_files_only=True,
        )
        return True
    except Exception:
        return False


EN_CACHED = _english_cached()


def _english_adapter(text: str, table: object) -> list[int]:
    del table
    ids, _phones = english_text_to_ids(text)
    return [int(value) for value in ids]


def _make_engine(chunk_frames: int = DEFAULT_DECODER_CHUNK_FRAMES) -> VachikOnnxEngine:
    return VachikOnnxEngine(
        repo_id=ENGLISH_MODEL_ID,
        text_to_token_ids=_english_adapter,
        chunk_frames=chunk_frames,
    )


def _read_wav(path: str | Path) -> tuple[int, int, int, int, np.ndarray]:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frames = wav.getnframes()
        raw = wav.readframes(frames)
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return channels, sample_width, sample_rate, frames, audio


class TestEnglishPhoneTableAndPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = _make_engine()

    def test_config_matches_english_contract(self) -> None:
        cfg = self.engine.config
        self.assertEqual("vachik-spanda", cfg.model_type)
        self.assertEqual("en", cfg.language)
        self.assertEqual(16000, cfg.sample_rate)
        self.assertEqual(128, cfg.vocab_size)
        self.assertEqual(2, cfg.n_voices)
        self.assertEqual(256, cfg.width)
        self.assertEqual(8, cfg.heads)
        self.assertEqual(2, cfg.kv_heads)
        self.assertEqual(32, cfg.head_dim)
        self.assertEqual(20, cfg.feature_dim)
        self.assertEqual(3, cfg.decoder_layers)
        self.assertEqual((200, 3000), (cfg.max_token_frames, cfg.max_utterance_frames))
        self.assertTrue(cfg.edge_token_frames)
        self.assertEqual(5, cfg.pause_floor)
        self.assertEqual(("synth_en_kk",), cfg.voices)
        self.assertEqual((20,), cfg.feat_sharpen.shape)

    def test_tokenizer_is_official_90_phone_inventory(self) -> None:
        table = self.engine.phone_table
        self.assertIsInstance(table, EnglishPhoneTable)
        self.assertEqual(ENGLISH_PHONE_COUNT, len(table.phones))
        self.assertEqual(tuple(ENGLISH_PHONES), table.phones)
        self.assertEqual(tuple(range(ENGLISH_PHONE_COUNT)), tuple(table.phone_to_id.values()))

        self.assertEqual("<pad>", table.phones[0])
        self.assertEqual("<bos>", table.phones[1])
        self.assertEqual("<eos>", table.phones[2])
        self.assertEqual("_", table.phones[3])
        self.assertEqual(",", table.phones[4])
        self.assertEqual(".", table.phones[5])
        self.assertEqual("?", table.phones[6])
        self.assertEqual("!", table.phones[7])

        self.assertEqual(ENGLISH_SPOKEN_IDS, table.spoken_ids)
        self.assertEqual(ENGLISH_SKIP_IDS, table.skip_ids)
        self.assertEqual(ENGLISH_STRESS_IDS, table.stress_ids)
        self.assertEqual("en_ˈ", table.phones[88])
        self.assertEqual("en_ˌ", table.phones[89])
        self.assertNotIn(88, table.spoken_ids)
        self.assertNotIn(89, table.spoken_ids)

    def test_english_policy_matches_official_runtime(self) -> None:
        self.assertEqual(VAANIX_ENGLISH_POLICY, self.engine.processing_policy)
        self.assertTrue(self.engine.processing_policy.apply_deemphasis)
        self.assertFalse(self.engine.processing_policy.peak_normalize)
        self.assertTrue(self.engine.processing_policy.enforce_pause_floor)
        self.assertEqual(PHASE_VAANIFLOW, self.engine.processing_policy.phase_mode)
        self.assertEqual(PERIOD_VAANIFLOW, self.engine.processing_policy.period_mode)
        self.assertEqual(
            VOCODER_VAANIFLOW_CONTEXT, self.engine.processing_policy.vocoder_mode
        )
        self.assertFalse(self.engine.processing_policy.english_polish)
        self.assertTrue(self.engine.processing_policy.english_declick)

    def test_english_expansion_uses_official_phase_features(self) -> None:
        prepared = self.engine.encode("Hello.")
        self.assertEqual(
            phoneme_phase_features(prepared.durations, self.engine.config.max_token_frames).shape,
            prepared.expanded[0, :, -4:].shape,
        )
        np.testing.assert_allclose(
            prepared.expanded[0, :, -4:],
            phoneme_phase_features(
                prepared.durations, self.engine.config.max_token_frames
            ),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_vaanix_period_formula(self) -> None:
        features = np.zeros((3, 20), dtype=np.float32)
        features[:, 18] = np.array([-1.5, 0.0, 10.0], dtype=np.float32)
        expected = np.floor(
            0.5 + 256.0 / np.power(2.0, features[:, 18].astype(np.float64) + 1.5)
        ).astype(np.int64)
        expected = np.clip(expected, 32, 255).reshape(1, -1)
        np.testing.assert_array_equal(_periods_vaanix(features), expected)

    def test_graph_signatures_and_dtypes(self) -> None:
        expected = {
            "encoder": {
                "inputs": ("tokens", "voice", "lengths"),
                "outputs": ("encoded", "log_durations"),
            },
            "decoder": {
                "inputs": (
                    "expanded",
                    "position",
                    "key0",
                    "value0",
                    "key1",
                    "value1",
                    "key2",
                    "value2",
                ),
                "outputs": (
                    "features",
                    "key0_out",
                    "value0_out",
                    "key1_out",
                    "value1_out",
                    "key2_out",
                    "value2_out",
                ),
            },
            "conditioning": {
                "inputs": ("features", "periods"),
                "outputs": ("conditioning",),
            },
            "vocoder_step": {
                "inputs": (
                    "conditioning",
                    "period",
                    "memory",
                    "gru1",
                    "gru2",
                    "gru3",
                    "frame_state",
                ),
                "outputs": (
                    "excitation",
                    "memory_out",
                    "gru1_out",
                    "gru2_out",
                    "gru3_out",
                    "frame_state_out",
                ),
            },
        }
        for name, signature in expected.items():
            session = self.engine.sessions[name]
            self.assertEqual(
                signature["inputs"], tuple(item.name for item in session.get_inputs())
            )
            self.assertEqual(
                signature["outputs"], tuple(item.name for item in session.get_outputs())
            )

        encoder = self.engine.sessions["encoder"]
        self.assertEqual("tensor(int64)", encoder.get_inputs()[0].type)
        self.assertEqual("tensor(float)", encoder.get_outputs()[0].type)

        decoder = self.engine.sessions["decoder"]
        self.assertEqual(260, int(decoder.get_inputs()[0].shape[-1]))
        self.assertEqual(20, int(decoder.get_outputs()[0].shape[-1]))
        self.assertEqual(2, int(decoder.get_inputs()[2].shape[1]))
        self.assertEqual(32, int(decoder.get_inputs()[2].shape[3]))

        self.assertEqual(
            320,
            int(self.engine.sessions["conditioning"].get_outputs()[0].shape[-1]),
        )
        self.assertEqual(
            40,
            int(self.engine.sessions["vocoder_step"].get_outputs()[0].shape[1]),
        )

    def test_g2p_token_ids_are_in_official_vocabulary(self) -> None:
        for text in (
            "Hello, how are you?",
            "Welcome to VaaniFlow.",
            "This is an English text to speech test.",
            "Good morning.",
        ):
            ids, phones = english_text_to_ids(text)
            with self.subTest(text=text):
                self.assertTrue(all(0 <= int(value) < 90 for value in ids))
                self.assertTrue(all(phone in ENGLISH_PHONES for phone in phones))

    def test_tts_service_adapter_and_enabled_state(self) -> None:
        ids = _english_token_ids("Hello.", object())
        self.assertTrue(ids)
        self.assertTrue(all(0 <= value < 90 for value in ids))
        self.assertTrue(OFFICIAL_MODELS["english"].enabled)

        service = TTSService()
        engine = service._engine_for("english")
        self.assertEqual("en", engine.language)
        self.assertEqual(1, engine.chunk_frames)

        wav = service.generate("Hello.", "english")
        self.assertTrue(wav.startswith(b"RIFF"))
        self.assertEqual(b"WAVE", wav[8:12])


class TestEnglishProcessingRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = _make_engine()

    def test_official_duration_rules(self) -> None:
        # BOS is kept (edge_token_frames=true); short pause/stress tokens are
        # zeroed, and only spoken ids get a minimum of one frame.
        tokens = np.array([1, 8, 88, 4, 2, 89], dtype=np.int64)
        log_durations = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, float(np.log(3.0))], dtype=np.float32
        )
        durations = self.engine._durations(tokens, log_durations)
        np.testing.assert_array_equal(durations, [0, 1, 0, 0, 0, 0])

    def test_punctuation_pause_floor(self) -> None:
        tokens = np.array([8, 5], dtype=np.int64)
        log_durations = np.full((2,), -20.0, dtype=np.float32)
        durations = self.engine._durations(tokens, log_durations)
        self.assertEqual(1, int(durations[0]))
        self.assertEqual(0, int(durations[1]))

    def test_stress_tokens_follow_official_pause_rule(self) -> None:
        for stress_id in ENGLISH_STRESS_IDS:
            tokens = np.array([stress_id], dtype=np.int64)
            log_durations = np.full((1,), -20.0, dtype=np.float32)
            durations = self.engine._durations(tokens, log_durations)
            self.assertEqual(0, int(durations[0]))

    def test_official_sharpen_mode(self) -> None:
        features = np.tile(
            np.arange(5, dtype=np.float32)[:, None], (1, 20)
        )
        sharpen = np.zeros(20, dtype=np.float32)
        sharpen[1] = 0.5
        output = apply_feat_sharpen(
            features, sharpen, mode=FEAT_SHARPEN_OFFICIAL
        )
        self.assertTrue(np.isfinite(output).all())
        np.testing.assert_allclose(output[:, 0], features[:, 0])
        self.assertFalse(np.allclose(output[:, 1], features[:, 1]))

    def test_peak_normalize(self) -> None:
        quiet = np.array([0.0, 0.5, 0.0], dtype=np.float32)
        np.testing.assert_allclose(peak_normalize(quiet), quiet)

        loud = np.array([0.0, 1.5, 0.0], dtype=np.float32)
        normalized = peak_normalize(loud)
        self.assertAlmostEqual(0.95, float(np.max(np.abs(normalized))), places=6)


@unittest.skipUnless(EN_CACHED, "Official English ONNX model files are not cached")
class TestEnglishRealSynthesis(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = _make_engine()

    def _synthesize_and_check(self, text: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "english.wav"
            self.engine.synthesize_to_wav(text, path)

            channels, sample_width, sample_rate, frames, audio = _read_wav(path)
            self.assertEqual(1, channels)
            self.assertEqual(2, sample_width)
            self.assertEqual(16000, sample_rate)
            self.assertGreater(frames, 0)

            duration = frames / sample_rate
            self.assertGreater(duration, 0.1)
            self.assertLess(duration, 30.0)
            self.assertTrue(np.isfinite(audio).all())

            rms = float(np.sqrt(np.mean(audio ** 2)))
            peak = float(np.max(np.abs(audio)))
            clipped = float(np.mean(np.abs(audio) >= 0.999))
            self.assertGreater(rms, 0.001)
            self.assertLessEqual(peak, 1.0)
            self.assertLessEqual(clipped, 0.01)

    def test_real_english_sentences(self) -> None:
        for text in (
            "Hello, how are you?",
            "Welcome to VaaniFlow.",
            "This is an English text to speech test.",
            "Good morning.",
        ):
            with self.subTest(text=text):
                self._synthesize_and_check(text)


@unittest.skipUnless(EN_CACHED, "Official English ONNX model files are not cached")
class TestEnglishDecoderChunkEquivalence(unittest.TestCase):
    def test_decoder_features_are_chunk_independent(self) -> None:
        single = _make_engine(chunk_frames=1)
        multi = _make_engine(chunk_frames=DEFAULT_DECODER_CHUNK_FRAMES)
        prepared = single.encode("Hello.")

        single_features = single.decode_features(prepared)
        multi_features = multi.decode_features(prepared)

        self.assertEqual(single_features.shape, multi_features.shape)
        np.testing.assert_allclose(
            single_features,
            multi_features,
            rtol=1e-3,
            atol=0.05,
        )
        correlation = float(
            np.corrcoef(single_features.ravel(), multi_features.ravel())[0, 1]
        )
        self.assertGreater(correlation, 0.999)


if __name__ == "__main__":
    unittest.main()
