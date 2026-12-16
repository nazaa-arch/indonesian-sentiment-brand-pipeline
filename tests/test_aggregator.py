import unittest

from indonesian_sentiment_pipeline.aggregator import (
    BrandPerceptionAggregator,
    format_markdown_report,
)
from indonesian_sentiment_pipeline.analyzer import IndonesianSentimentAnalyzer
from indonesian_sentiment_pipeline.models import ReviewInput


class TestBrandPerceptionAggregator(unittest.TestCase):
    def setUp(self) -> None:
        self.analyzer = IndonesianSentimentAnalyzer(engine="lexicon")
        self.aggregator = BrandPerceptionAggregator()

    def test_empty_batch(self) -> None:
        report = self.aggregator.aggregate([])
        self.assertEqual(report.total_reviews, 0)
        self.assertEqual(report.brands, [])

    def test_multi_brand_ranking_and_metrics(self) -> None:
        reviews = [
            ReviewInput(
                review_id="1",
                brand="BrandBagus",
                channel="shopee",
                text="Kualitas barang bagus banget, pengiriman cepat, harga terjangkau",
            ),
            ReviewInput(
                review_id="2",
                brand="BrandBagus",
                channel="tokopedia",
                text="Admin ramah dan respon cepat, packing rapi",
            ),
            ReviewInput(
                review_id="3",
                brand="BrandBermasalah",
                channel="google_play",
                text="Aplikasi error terus, CS jutek dan pengiriman lama banget",
            ),
            ReviewInput(
                review_id="4",
                brand="BrandBermasalah",
                channel="x_twitter",
                text="Kecewa berat barang rusak dan harga mahal",
            ),
        ]
        analyses = self.analyzer.analyze_batch(reviews)
        report = self.aggregator.aggregate(analyses)

        self.assertEqual(report.total_reviews, 4)
        self.assertEqual(len(report.brands), 2)
        self.assertEqual(report.brands[0].brand, "BrandBagus")
        self.assertEqual(report.brands[0].net_brand_sentiment_index, 100.0)
        self.assertEqual(report.brands[1].brand, "BrandBermasalah")
        self.assertEqual(report.brands[1].net_brand_sentiment_index, -100.0)
        self.assertTrue(report.brands[0].strengths)
        self.assertTrue(report.brands[1].risk_alerts)
        self.assertIn("shopee", report.brands[0].channel_breakdown)

        md = format_markdown_report(report)
        self.assertIn("# Indonesian Brand Perception Report", md)
        self.assertIn("## Brand: BrandBagus", md)
        self.assertIn("Net Brand Sentiment Index", md)


if __name__ == "__main__":
    unittest.main()
