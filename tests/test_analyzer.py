import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from indonesian_sentiment_pipeline.analyzer import (
    IndonesianSentimentAnalyzer,
    OpenAICompatibleAdapter,
)
from indonesian_sentiment_pipeline.models import ReviewInput


class _MockAdapter:
    name = "llm:mock-flash"

    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def classify(self, review: ReviewInput, normalized_text: str) -> dict:
        if self.should_fail:
            raise TimeoutError("Simulated timeout")
        return {
            "sentiment": "positive",
            "score": 0.91,
            "confidence": 0.96,
            "sarcasm_flag": False,
            "key_phrases": ["respon cepat", "kualitas bagus"],
            "aspects": [
                {
                    "aspect": "customer_service",
                    "sentiment": "positive",
                    "score": 0.9,
                    "matched_terms": ["admin", "respon"],
                }
            ],
        }


class TestIndonesianSentimentAnalyzer(unittest.TestCase):
    def setUp(self) -> None:
        self.analyzer = IndonesianSentimentAnalyzer(engine="lexicon")

    def test_positive_review_with_slang_and_aspects(self) -> None:
        review = ReviewInput(
            review_id="r1",
            brand="NusantaraGlow",
            channel="shopee",
            text="Barangnya ori dan baguuusss bgt!! Packing rapi, kurir gercep, admin ramah ❤️",
        )
        result = self.analyzer.analyze(review)
        self.assertEqual(result.sentiment, "positive")
        self.assertGreater(result.score, 0.5)
        aspect_names = {a.aspect for a in result.aspects}
        self.assertIn("product_quality", aspect_names)
        self.assertIn("delivery_logistics", aspect_names)
        self.assertIn("customer_service", aspect_names)

    def test_negative_review(self) -> None:
        result = self.analyzer.analyze("Aplikasinya lemot banget selalu error dan CS jutek 😡")
        self.assertEqual(result.sentiment, "negative")
        self.assertLess(result.score, -0.4)
        aspect_names = {a.aspect for a in result.aspects}
        self.assertIn("app_ux", aspect_names)
        self.assertIn("customer_service", aspect_names)

    def test_negation_flips_polarity(self) -> None:
        positive = self.analyzer.analyze("Kualitas barang bagus")
        negated = self.analyzer.analyze("Kualitas barang gak bagus")
        self.assertEqual(positive.sentiment, "positive")
        self.assertEqual(negated.sentiment, "negative")
        self.assertIn("tidak bagus", negated.key_phrases)

    def test_contrast_clause_weights_second_half(self) -> None:
        mixed = self.analyzer.analyze("Produk bagus tapi pengiriman lama banget dan kemasan penyok")
        self.assertLess(mixed.score, 0.2)
        aspects = {a.aspect: a for a in mixed.aspects}
        self.assertEqual(aspects["product_quality"].sentiment, "positive")
        self.assertEqual(aspects["delivery_logistics"].sentiment, "negative")

    def test_empty_review_returns_neutral(self) -> None:
        result = self.analyzer.analyze("   ")
        self.assertEqual(result.sentiment, "neutral")
        self.assertEqual(result.score, 0.0)

    def test_sarcasm_detection_flips_false_positive(self) -> None:
        result = self.analyzer.analyze("Hebat banget paketnya sampai hilang dan rusak wkwk")
        self.assertTrue(result.sarcasm_flag)
        self.assertEqual(result.sentiment, "negative")

    def test_llm_adapter_used_and_fallback_on_failure(self) -> None:
        llm_analyzer = IndonesianSentimentAnalyzer(adapter=_MockAdapter(), engine="auto")
        res_llm = llm_analyzer.analyze("Admin cepat banget")
        self.assertEqual(res_llm.engine, "llm:mock-flash")
        self.assertEqual(res_llm.score, 0.91)

        fallback_analyzer = IndonesianSentimentAnalyzer(
            adapter=_MockAdapter(should_fail=True), engine="auto"
        )
        res_fb = fallback_analyzer.analyze("Barang rusak parah, kecewa!")
        self.assertEqual(res_fb.engine, "lexicon-baseline")
        self.assertEqual(res_fb.sentiment, "negative")

    def test_openai_compatible_adapter_http_roundtrip(self) -> None:
        class MockLLMHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args) -> None:
                return

            def do_POST(self) -> None:
                payload = {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "sentiment": "negative",
                                        "score": -0.77,
                                        "confidence": 0.92,
                                        "sarcasm_flag": False,
                                        "key_phrases": ["pengiriman telat"],
                                        "aspects": [
                                            {
                                                "aspect": "delivery_logistics",
                                                "sentiment": "negative",
                                                "score": -0.8,
                                                "matched_terms": ["pengiriman", "telat"],
                                            }
                                        ],
                                    }
                                )
                            }
                        }
                    ]
                }
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = ThreadingHTTPServer(("127.0.0.1", 0), MockLLMHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            adapter = OpenAICompatibleAdapter(
                base_url=f"http://{host}:{port}/v1",
                model="qwen2.5-7b-instruct",
                api_key="test-key",
            )
            analyzer = IndonesianSentimentAnalyzer(adapter=adapter, engine="llm")
            res = analyzer.analyze(ReviewInput(text="Pengiriman telat banget", brand="TokoA"))
            self.assertEqual(res.engine, "llm:qwen2.5-7b-instruct")
            self.assertEqual(res.sentiment, "negative")
            self.assertEqual(res.score, -0.77)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
