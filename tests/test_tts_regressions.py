"""Regression tests for confirmed cross-language speech-quality defects.

Locks in:
  * complete HF snapshot selection (a stale partial Telugu snapshot broke TTS),
  * official Viswam duration/phase/vocoder invariants for all three voices,
  * disabled experimental English audio polish.
"""

from __future__ import annotations

import unittest

import numpy as np

from app.english_g2p import english_text_to_ids
from app.hindi_g2p import text_to_hindi_token_ids
from app.onnx_engine import (
    ENGLISH_MODEL_ID,
    FEAT_SHARPEN_OFFICIAL,
    MODEL_FILES,
    PAD_ID,
    VachikOnnxEngine,
    _resolve_model_directory,
)
from app.telugu_g2p import text_to_token_ids, load_phone_table

HINDI_MODEL_ID = "viswamaicoe/vachik-spanda-hindi-5M"
TELUGU_MODEL_ID = "viswamaicoe/vachik-spanda-telugu-callcentre-5M"

ADAPTERS = {
    "telugu": (
        TELUGU_MODEL_ID,
        lambda text, table: text_to_token_ids(text, table),
        "నమస్తే, కస్టమర్ కేర్ కు స్వాగతం.",
    ),
    "hindi": (
        HINDI_MODEL_ID,
        lambda text, table: text_to_hindi_token_ids(text),
        "नमस्ते, कस्टमर केयर में आपका स्वागत है.",
    ),
    "english": (
        ENGLISH_MODEL_ID,
        lambda text, table: [int(i) for i in english_text_to_ids(text)[0]],
        "Hello, how are you?",
    ),
}


class TestSnapshotSelection(unittest.TestCase):
    def test_all_official_model_dirs_are_complete(self) -> None:
        for repo_id in (TELUGU_MODEL_ID, HINDI_MODEL_ID, ENGLISH_MODEL_ID):
            with self.subTest(repo=repo_id):
                root = _resolve_model_directory(repo_id=repo_id)
                missing = [name for name in MODEL_FILES if not (root / name).is_file()]
                self.assertEqual([], missing, f"incomplete snapshot: {root}")


class TestOfficialInferenceInvariants(unittest.TestCase):
    def test_duration_phase_and_policy_for_all_languages(self) -> None:
        for language, (repo_id, adapter, text) in ADAPTERS.items():
            with self.subTest(language=language):
                engine = VachikOnnxEngine(
                    repo_id=repo_id,
                    text_to_token_ids=adapter,
                    chunk_frames=1,
                )
                policy = engine.processing_policy
                self.assertEqual(FEAT_SHARPEN_OFFICIAL, policy.feat_sharpen_mode)
                self.assertTrue(policy.apply_deemphasis)
                self.assertFalse(policy.peak_normalize)
                self.assertFalse(policy.english_polish)
                # Conservative English-only de-click is allowed; Telugu/Hindi must stay unchanged.
                self.assertEqual(language == "english", policy.english_declick)

                prepared = engine.encode(text)
                tokens = prepared.tokens[0]
                durations = prepared.durations

                # PAD is always silent; BOS is kept because config.json sets
                # edge_token_frames=true for all three Spanda models.
                self.assertEqual(0, int(durations[tokens == PAD_ID].sum()))
                self.assertGreater(int(durations[tokens == 1][0]), 0)
                # Spoken tokens must all receive at least one frame.
                spoken = np.isin(tokens, engine.phone_table.spoken_ids)
                self.assertTrue((durations[spoken] >= 1).all())
                # Phase expansion is the official computed timing signal.
                self.assertEqual((int(durations.sum()), 4), prepared.expanded[0, :, -4:].shape)

    def test_full_synthesis_is_finite_and_reasonable_for_all_languages(self) -> None:
        for language, (repo_id, adapter, text) in ADAPTERS.items():
            with self.subTest(language=language):
                engine = VachikOnnxEngine(
                    repo_id=repo_id,
                    text_to_token_ids=adapter,
                    chunk_frames=1,
                )
                audio = engine.synthesize(text)
                self.assertTrue(np.isfinite(audio).all())
                self.assertGreater(len(audio), 1000)
                self.assertLess(len(audio) / engine.config.sample_rate, 10.0)
                self.assertGreater(float(np.max(np.abs(audio))), 0.05)
                self.assertLessEqual(float(np.max(np.abs(audio))), 1.0)


if __name__ == "__main__":
    unittest.main()
