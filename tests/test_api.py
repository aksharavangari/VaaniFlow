"""API integration tests for VaaniFlow Phase 4.

These exercise the real FastAPI application and the real ONNX engine.  The
model files are local; no network access or prerecorded audio is used.
"""

from __future__ import annotations

import io
import unittest
import wave
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

from app.main import app, tts_service
from app.onnx_engine import OnnxEngineError
from app.tts_service import (
    TTSInferenceError,
    TTSService,
    TTSUnavailableError,
)

TARGET_TEXT = "మీ రీఫండ్ ఐదు పని దినాలలో మీ ఖాతాలో జమ అవుతుంది."


def _parse_wav(data: bytes) -> tuple[int, int, int, np.ndarray]:
    with wave.open(io.BytesIO(data), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frames = wav.getnframes()
        audio = (
            np.frombuffer(wav.readframes(frames), dtype="<i2").astype(np.float32)
            / 32768.0
        )
    return channels, sample_width, sample_rate, audio


class TestHealthAndStatic(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_reports_runtime_ready(self) -> None:
        res = self.client.get("/api/health")
        self.assertEqual(200, res.status_code)
        body = res.json()
        self.assertEqual("ok", body["status"])
        self.assertTrue(body["tts_ready"])
        self.assertEqual("", body["pending"])

    def test_languages_telugu_hindi_and_english_enabled(self) -> None:
        res = self.client.get("/api/languages")
        self.assertEqual(200, res.status_code)
        langs = {item["code"]: item for item in res.json()}
        self.assertTrue(langs["telugu"]["enabled"])
        self.assertTrue(langs["hindi"]["enabled"])
        self.assertTrue(langs["english"]["enabled"])
        self.assertEqual(
            "viswamaicoe/vachik-spanda-telugu-callcentre-5M",
            langs["telugu"]["model_id"],
        )
        self.assertEqual(
            "viswamaicoe/vachik-spanda-hindi-5M",
            langs["hindi"]["model_id"],
        )
        self.assertEqual(
            "viswamaicoe/vachik-spanda-english-5M",
            langs["english"]["model_id"],
        )

    def test_frontend_has_player_and_download(self) -> None:
        page = self.client.get("/")
        self.assertEqual(200, page.status_code)
        html = page.text
        self.assertIn('id="player"', html)
        self.assertIn('id="download"', html)
        self.assertIn('<option value="english">English</option>', html)
        script = self.client.get("/static/app.js")
        self.assertEqual(200, script.status_code)
        js = script.text
        self.assertIn("URL.createObjectURL", js)
        self.assertIn("downloadLink.href", js)
        self.assertIn('fetch("/api/tts"', js)
        self.assertIn("function validateEnglishText", js)
        self.assertIn('english: "vaaniflow-english.wav"', js)


class TestSynthesisEndpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        # Make sure the shared engine is initialized before timing checks.
        tts_service.is_ready()

    def test_valid_telugu_returns_wav_audio(self) -> None:
        res = self.client.post(
            "/api/tts", json={"text": TARGET_TEXT, "language": "telugu"}
        )
        self.assertEqual(200, res.status_code, res.text)
        self.assertEqual("audio/wav", res.headers["content-type"].split(";")[0])
        self.assertEqual("no-store", res.headers["cache-control"])
        data = res.content
        self.assertTrue(data.startswith(b"RIFF"))
        self.assertEqual(b"WAVE", data[8:12])

        channels, sample_width, sample_rate, audio = _parse_wav(data)
        self.assertEqual(1, channels)
        self.assertEqual(2, sample_width)
        self.assertEqual(16000, sample_rate)
        self.assertGreater(audio.shape[0], 0)
        self.assertTrue(np.isfinite(audio).all())
        # Real speech, not silence or a placeholder.
        self.assertGreater(float(np.abs(audio).max()), 0.05)
        duration = audio.shape[0] / sample_rate
        self.assertGreater(duration, 2.0)
        self.assertLess(duration, 8.0)

    def test_second_request_reuses_engine(self) -> None:
        first = self.client.post(
            "/api/tts", json={"text": "నమస్కారం.", "language": "telugu"}
        )
        second = self.client.post(
            "/api/tts", json={"text": "నమస్కారం.", "language": "telugu"}
        )
        self.assertEqual(200, first.status_code)
        self.assertEqual(200, second.status_code)
        self.assertEqual(first.content, second.content)

    def test_empty_text_rejected(self) -> None:
        res = self.client.post(
            "/api/tts", json={"text": "   ", "language": "telugu"}
        )
        self.assertEqual(400, res.status_code)
        self.assertIn("Please enter some Telugu text", res.json()["detail"])

    def test_digits_rejected(self) -> None:
        res = self.client.post(
            "/api/tts", json={"text": "నమస్కారం 123", "language": "telugu"}
        )
        self.assertEqual(400, res.status_code)
        self.assertIn("Numbers are not supported", res.json()["detail"])

    def test_latin_letters_rejected(self) -> None:
        res = self.client.post(
            "/api/tts", json={"text": "hello", "language": "telugu"}
        )
        self.assertEqual(400, res.status_code)
        self.assertIn("English/Latin letters", res.json()["detail"])

    def test_unsupported_symbol_rejected(self) -> None:
        res = self.client.post(
            "/api/tts", json={"text": "నమస్కారం @", "language": "telugu"}
        )
        self.assertEqual(400, res.status_code)
        self.assertIn("symbols are not supported", res.json()["detail"])

    def test_hindi_returns_wav_audio(self) -> None:
        res = self.client.post(
            "/api/tts",
            json={"text": "नमस्ते, कस्टमर केयर में आपका स्वागत है.", "language": "hindi"},
        )
        self.assertEqual(200, res.status_code, res.text)
        self.assertEqual("audio/wav", res.headers["content-type"].split(";")[0])
        self.assertEqual("no-store", res.headers["cache-control"])
        data = res.content
        self.assertTrue(data.startswith(b"RIFF"))
        self.assertEqual(b"WAVE", data[8:12])

        channels, sample_width, sample_rate, audio = _parse_wav(data)
        self.assertEqual(1, channels)
        self.assertEqual(2, sample_width)
        self.assertEqual(16000, sample_rate)
        self.assertGreater(audio.shape[0], 0)
        self.assertTrue(np.isfinite(audio).all())
        self.assertGreater(float(np.abs(audio).max()), 0.05)
        duration = audio.shape[0] / sample_rate
        self.assertGreater(duration, 2.0)
        self.assertLess(duration, 8.0)

    def test_english_returns_wav_audio(self) -> None:
        for text in (
            "Hello, how are you?",
            "Welcome to VaaniFlow.",
            "This is an English text to speech test.",
            "Good morning.",
        ):
            with self.subTest(text=text):
                res = self.client.post(
                    "/api/tts", json={"text": text, "language": "english"}
                )
                self.assertEqual(200, res.status_code, res.text)
                self.assertEqual(
                    "audio/wav", res.headers["content-type"].split(";")[0]
                )
                data = res.content
                self.assertTrue(data.startswith(b"RIFF"))
                self.assertEqual(b"WAVE", data[8:12])

                channels, sample_width, sample_rate, audio = _parse_wav(data)
                self.assertEqual(1, channels)
                self.assertEqual(2, sample_width)
                self.assertEqual(16000, sample_rate)
                self.assertTrue(np.isfinite(audio).all())
                self.assertGreater(float(np.abs(audio).max()), 0.05)
                duration = audio.shape[0] / sample_rate
                self.assertGreater(duration, 0.5)
                self.assertLess(duration, 8.0)

    def test_telugu_hindi_telugu_sequential(self) -> None:
        telugu1 = self.client.post(
            "/api/tts", json={"text": "నమస్కారం.", "language": "telugu"}
        )
        hindi = self.client.post(
            "/api/tts", json={"text": "नमस्ते.", "language": "hindi"}
        )
        telugu2 = self.client.post(
            "/api/tts", json={"text": "నమస్కారం.", "language": "telugu"}
        )
        for res, expected in ((telugu1, 200), (hindi, 200), (telugu2, 200)):
            self.assertEqual(expected, res.status_code, res.text)
        # The Telugu path must stay deterministic after the Hindi request.
        self.assertEqual(telugu1.content, telugu2.content)

    def test_hindi_empty_text_rejected(self) -> None:
        res = self.client.post("/api/tts", json={"text": "   ", "language": "hindi"})
        self.assertEqual(400, res.status_code)
        self.assertIn("Please enter some Hindi text", res.json()["detail"])

    def test_hindi_digits_rejected(self) -> None:
        res = self.client.post(
            "/api/tts", json={"text": "नमस्ते 123", "language": "hindi"}
        )
        self.assertEqual(400, res.status_code)
        self.assertIn("Numbers are not supported", res.json()["detail"])

    def test_hindi_latin_letters_rejected(self) -> None:
        res = self.client.post(
            "/api/tts", json={"text": "hello", "language": "hindi"}
        )
        self.assertEqual(400, res.status_code)
        self.assertIn("English/Latin letters", res.json()["detail"])

    def test_hindi_unsupported_symbol_rejected(self) -> None:
        res = self.client.post(
            "/api/tts", json={"text": "नमस्ते😀", "language": "hindi"}
        )
        self.assertEqual(400, res.status_code)
        self.assertIn("Unsupported character", res.json()["detail"])

    def test_hindi_native_danda_punctuation_accepted(self) -> None:
        for text in (
            "नमस्ते, कस्टमर केयर में आपका स्वागत है।",
            "आपका रीफंड पाँच कार्य दिनों में खाते में जमा होगा॥",
        ):
            with self.subTest(text=text):
                res = self.client.post(
                    "/api/tts", json={"text": text, "language": "hindi"}
                )
                self.assertEqual(200, res.status_code, res.text)
                self.assertEqual("audio/wav", res.headers["content-type"].split(";")[0])
                data = res.content
                self.assertTrue(data.startswith(b"RIFF"))
                channels, sample_width, sample_rate, audio = _parse_wav(data)
                self.assertEqual(1, channels)
                self.assertEqual(2, sample_width)
                self.assertEqual(16000, sample_rate)
                self.assertGreater(float(np.abs(audio).max()), 0.05)

    def test_hindi_unsupported_punctuation_rejected(self) -> None:
        res = self.client.post(
            "/api/tts", json={"text": "नमस्ते;", "language": "hindi"}
        )
        self.assertEqual(400, res.status_code)
        self.assertIn("Unsupported punctuation", res.json()["detail"])

    def test_hindi_requires_hindi_character(self) -> None:
        res = self.client.post(
            "/api/tts", json={"text": "?????", "language": "hindi"}
        )
        self.assertEqual(400, res.status_code)
        self.assertIn("at least one Hindi character", res.json()["detail"])

    def test_unknown_language_rejected(self) -> None:
        res = self.client.post(
            "/api/tts", json={"text": TARGET_TEXT, "language": "klingon"}
        )
        self.assertEqual(400, res.status_code)
        self.assertIn("Unsupported language", res.json()["detail"])

    def test_english_digits_are_spoken(self) -> None:
        res = self.client.post(
            "/api/tts", json={"text": "Hello 123.", "language": "english"}
        )
        self.assertEqual(200, res.status_code, res.text)
        self.assertTrue(res.content.startswith(b"RIFF"))

    def test_missing_text_field_is_422(self) -> None:
        res = self.client.post("/api/tts", json={"language": "telugu"})
        self.assertEqual(422, res.status_code)


class TestErrorMapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        tts_service.is_ready()

    def test_inference_error_returns_500(self) -> None:
        engine = tts_service._ensure_engine()
        with mock.patch.object(
            engine,
            "synthesize_to_wav_bytes",
            side_effect=OnnxEngineError("synthetic inference failure"),
        ):
            res = self.client.post(
                "/api/tts", json={"text": TARGET_TEXT, "language": "telugu"}
            )
        self.assertEqual(500, res.status_code)
        self.assertIn("Speech generation failed", res.json()["detail"])
        self.assertIn("synthetic inference failure", res.json()["detail"])

    def test_unavailable_runtime_returns_503(self) -> None:
        with mock.patch.object(
            tts_service,
            "_ensure_engine",
            side_effect=TTSUnavailableError("model files missing"),
        ):
            res = self.client.post(
                "/api/tts", json={"text": TARGET_TEXT, "language": "telugu"}
            )
        self.assertEqual(503, res.status_code)
        self.assertIn("model files missing", res.json()["detail"])


class TestServiceLifecycle(unittest.TestCase):
    def test_engine_is_created_once(self) -> None:
        calls = {"count": 0}

        class FakeEngine:
            def synthesize_to_wav_bytes(self, text: str) -> bytes:
                return b"RIFFfake"

        def factory() -> FakeEngine:
            calls["count"] += 1
            return FakeEngine()

        service = TTSService(engine_factory=factory)
        self.assertTrue(service.is_ready())
        self.assertEqual(b"RIFFfake", service.generate("నమస్కారం.", "telugu"))
        self.assertEqual(b"RIFFfake", service.generate("నమస్కారం.", "telugu"))
        self.assertEqual(1, calls["count"])

    def test_unavailable_engine_reports_not_ready(self) -> None:
        def factory():
            raise OnnxEngineError("missing")

        service = TTSService(engine_factory=factory)
        self.assertFalse(service.is_ready())
        self.assertIn("missing", service.readiness_detail())
        with self.assertRaises(TTSUnavailableError):
            service.generate("నమస్కారం.", "telugu")

    def test_inference_error_is_wrapped(self) -> None:
        class BrokenEngine:
            def synthesize_to_wav_bytes(self, text: str) -> bytes:
                raise OnnxEngineError("bad tensors")

        service = TTSService(engine_factory=BrokenEngine)
        with self.assertRaises(TTSInferenceError):
            service.generate("నమస్కారం.", "telugu")


if __name__ == "__main__":
    unittest.main()
