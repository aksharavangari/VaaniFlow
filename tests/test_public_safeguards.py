"""Tests for public-deployment safeguards (limits, rate limiting, concurrency)."""

from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from app import main
from app.main import app
from app.onnx_engine import OnnxEngineError
from app.tts_service import TTSBusyError, TTSInferenceError, TTSService


class TestInputAndBodyLimits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def setUp(self) -> None:
        main._rate_buckets.clear()

    def test_telugu_text_over_500_chars_rejected(self) -> None:
        text = "నమస్కారం " * 60  # > 500 chars
        res = self.client.post("/api/tts", json={"text": text, "language": "telugu"})
        self.assertEqual(400, res.status_code)
        self.assertIn("500", res.json()["detail"])

    def test_hindi_text_over_500_chars_rejected(self) -> None:
        text = "नमस्ते " * 100
        res = self.client.post("/api/tts", json={"text": text, "language": "hindi"})
        self.assertEqual(400, res.status_code)
        self.assertIn("500", res.json()["detail"])

    def test_english_text_over_500_chars_rejected(self) -> None:
        text = "hello " * 120
        res = self.client.post("/api/tts", json={"text": text, "language": "english"})
        self.assertEqual(400, res.status_code)
        self.assertIn("500", res.json()["detail"])

    def test_oversized_request_body_rejected(self) -> None:
        # Content-Length based guard should reject very large payloads.
        big = "a" * 20000
        res = self.client.post("/api/tts", json={"text": big, "language": "english"})
        self.assertIn(res.status_code, (400, 413))
        self.assertTrue(res.json().get("detail"))

    def test_chunked_oversized_body_rejected(self) -> None:
        # Simulate missing/lying content-length by streaming chunks.
        big = b'{"text":"' + (b"a" * 20000) + b'","language":"english"}'
        def gen():
            for i in range(0, len(big), 1024):
                yield big[i:i+1024]
        res = self.client.post("/api/tts", content=gen(), headers={"Content-Type":"application/json"})
        self.assertEqual(413, res.status_code)


class TestRateLimiting(unittest.TestCase):
    def setUp(self) -> None:
        main._rate_buckets.clear()

    def test_rate_limit_returns_429(self) -> None:
        client = TestClient(app)
        with mock.patch.object(main.tts_service, "generate", return_value=b"RIFFfakeWAVE"):
            with mock.patch.object(main, "RATE_LIMIT_REQUESTS", 2), mock.patch.object(
                main, "RATE_LIMIT_WINDOW_SECONDS", 60
            ):
                for _ in range(2):
                    ok = client.post("/api/tts", json={"text": "hello", "language": "english"})
                    self.assertEqual(200, ok.status_code)
                limited = client.post("/api/tts", json={"text": "hello", "language": "english"})
        self.assertEqual(429, limited.status_code)
        self.assertIn("Too many requests", limited.json()["detail"])
        self.assertIn("Retry-After", limited.headers)

    def test_xff_spoofing_does_not_bypass_when_proxy_untrusted(self) -> None:
        client = TestClient(app)
        with mock.patch.object(main.tts_service, "generate", return_value=b"RIFFfakeWAVE"):
            with mock.patch.object(main, "RATE_LIMIT_REQUESTS", 2), mock.patch.object(
                main, "RATE_LIMIT_WINDOW_SECONDS", 60
            ), mock.patch.object(main, "TRUST_PROXY_HEADERS", False):
                for i in range(2):
                    ok = client.post(
                        "/api/tts",
                        json={"text": "hello", "language": "english"},
                        headers={"X-Forwarded-For": f"1.2.3.{i}"},
                    )
                    self.assertEqual(200, ok.status_code)
                limited = client.post(
                    "/api/tts",
                    json={"text": "hello", "language": "english"},
                    headers={"X-Forwarded-For": "9.9.9.9"},
                )
        self.assertEqual(429, limited.status_code)

    def test_stale_rate_buckets_are_cleaned(self) -> None:
        # simulate stale buckets
        main._rate_buckets.clear()
        old_window = (int(time.time()) // max(1, main.RATE_LIMIT_WINDOW_SECONDS)) - 5
        main._rate_buckets["old-ip"] = (old_window, 999)
        client = TestClient(app)
        with mock.patch.object(main.tts_service, "generate", return_value=b"RIFFfakeWAVE"):
            ok = client.post("/api/tts", json={"text": "hello", "language": "english"})
        self.assertEqual(200, ok.status_code)
        self.assertNotIn("old-ip", main._rate_buckets)


class TestFrameBudgetErrorMapping(unittest.TestCase):
    def test_frame_budget_maps_to_400(self) -> None:
        client = TestClient(app)
        with mock.patch.object(
            main.tts_service,
            "generate",
            side_effect=ValueError("Text is too long for a single speech request. Please shorten it and try again."),
        ):
            res = client.post("/api/tts", json={"text": "hello", "language": "english"})
        self.assertEqual(400, res.status_code)
        self.assertIn("too long", res.json()["detail"].lower())

    def test_service_maps_frame_budget_to_value_error(self) -> None:
        class BadEngine:
            def __init__(self, **kwargs):
                self.config = type("C", (), {"sample_rate": 16000})()
            def synthesize(self, text: str, **kwargs):
                raise OnnxEngineError("The text exceeds the model's utterance frame budget (3901 > 3000).")
            def synthesize_to_wav_bytes(self, text: str, **kwargs) -> bytes:
                raise OnnxEngineError("The text exceeds the model's utterance frame budget (3901 > 3000).")

        service = TTSService(engine_factory=BadEngine, max_concurrent=1)
        with self.assertRaises(ValueError) as ctx:
            service.generate("hello world", "english")
        self.assertIn("too long", str(ctx.exception).lower())

    def test_service_maps_internal_onnx_error_to_500_class(self) -> None:
        class BadEngine:
            def __init__(self, **kwargs):
                pass
            def synthesize_to_wav_bytes(self, text: str) -> bytes:
                raise OnnxEngineError("tensor shape mismatch")

        service = TTSService(engine_factory=BadEngine, max_concurrent=1)
        with self.assertRaises(TTSInferenceError) as ctx:
            service.generate("hello world", "english")
        self.assertIn("Speech generation failed", str(ctx.exception))

    def test_internal_inference_failure_maps_to_500(self) -> None:
        client = TestClient(app)
        with mock.patch.object(
            main.tts_service,
            "generate",
            side_effect=main.TTSInferenceError("Speech generation failed: ONNX runtime blew up"),
        ):
            res = client.post("/api/tts", json={"text": "hello", "language": "english"})
        self.assertEqual(500, res.status_code)
        self.assertIn("Speech generation failed", res.json()["detail"])


class TestChunkedSynthesis(unittest.TestCase):
    def test_frame_budget_recovers_by_chunking(self):
        class FakeEngine:
            def __init__(self, **kwargs):
                self.calls = []
                self.config = type('C', (), {'sample_rate': 16000})()
            def synthesize(self, text, **kwargs):
                self.calls.append(text)
                # simulate frame budget for long text
                if len(text) > 40:
                    raise OnnxEngineError("The text exceeds the model's utterance frame budget (3901 > 3000).")
                return __import__('numpy').zeros(1600, dtype=__import__('numpy').float32)  # 0.1s
            def synthesize_to_wav_bytes(self, text, **kwargs):
                if len(text) > 40:
                    raise OnnxEngineError("The text exceeds the model's utterance frame budget (3901 > 3000).")
                return (b"RIFF" + b"fake")

        service = TTSService(engine_factory=FakeEngine, max_concurrent=1)
        text = "Hello world. This is a long sentence that should be split. Another sentence here."
        wav = service.generate(text, "english")
        self.assertTrue(wav.startswith(b"RIFF"))
        # should have produced combined wav, larger than a single 0.1s chunk
        import wave, io
        with wave.open(io.BytesIO(wav)) as wf:
            self.assertEqual(16000, wf.getframerate())
            self.assertEqual(1, wf.getnchannels())
            self.assertEqual(2, wf.getsampwidth())
            dur = wf.getnframes() / wf.getframerate()
            # multiple chunks + pauses
            self.assertGreater(dur, 0.3)

    def test_unrecoverable_frame_budget_returns_value_error(self):
        class FakeEngine:
            def __init__(self, **kwargs):
                self.config = type('C', (), {'sample_rate': 16000})()
            def synthesize(self, text, **kwargs):
                raise OnnxEngineError("The text exceeds the model's utterance frame budget (3901 > 3000).")
            def synthesize_to_wav_bytes(self, text, **kwargs):
                raise OnnxEngineError("The text exceeds the model's utterance frame budget (3901 > 3000).")

        service = TTSService(engine_factory=FakeEngine, max_concurrent=1)
        with self.assertRaises(ValueError):
            service.generate("a" * 20, "english")

    def test_internal_error_still_raises_inference_error(self):
        class FakeEngine:
            def __init__(self, **kwargs):
                self.config = type('C', (), {'sample_rate': 16000})()
            def synthesize(self, text, **kwargs):
                raise OnnxEngineError("shape mismatch")
            def synthesize_to_wav_bytes(self, text, **kwargs):
                raise OnnxEngineError("shape mismatch")

        service = TTSService(engine_factory=FakeEngine, max_concurrent=1)
        with self.assertRaises(TTSInferenceError):
            service.generate("hello world", "english")


class TestConcurrencyLimit(unittest.TestCase):
    def test_busy_service_raises(self) -> None:
        started = threading.Event()
        release = threading.Event()

        class SlowEngine:
            def synthesize_to_wav_bytes(self, text: str) -> bytes:
                started.set()
                release.wait(timeout=2)
                return b"RIFFfakeWAVE"

        service = TTSService(engine_factory=SlowEngine, max_concurrent=1)
        results = {}

        def first():
            results["first"] = service.generate("నమస్కారం.", "telugu")

        t = threading.Thread(target=first)
        t.start()
        self.assertTrue(started.wait(timeout=2))
        with self.assertRaises(TTSBusyError):
            service.generate("నమస్కారం.", "telugu")
        release.set()
        t.join(timeout=2)
        self.assertEqual(b"RIFFfakeWAVE", results["first"])

    def test_api_returns_503_when_busy(self) -> None:
        client = TestClient(app)
        with mock.patch.object(main.tts_service, "generate", side_effect=TTSBusyError("busy")):
            res = client.post("/api/tts", json={"text": "hello", "language": "english"})
        self.assertEqual(503, res.status_code)
        self.assertIn("busy", res.json()["detail"].lower())


if __name__ == "__main__":
    unittest.main()
