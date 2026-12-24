"""Tests for Indonesian live-commerce normalization, negation/sarcasm, multi-brand SOV, and benchmark."""

from __future__ import annotations

import json
import threading
import urllib.request

from indonesian_sentiment_pipeline import (
    BrandPerceptionAggregator,
    IndonesianSentimentAnalyzer,
    ReviewInput,
    format_markdown_report,
    normalize_indonesian_text,
)
from indonesian_sentiment_pipeline.api import create_stdlib_server
from indonesian_sentiment_pipeline.cli import main as cli_main


def test_live_commerce_normalization_and_whitelist_elongation() -> None:
    assert "checkout sekarang" in normalize_indonesian_text("kak co skrg mumpung gacoooor!")
    assert "gacor" in normalize_indonesian_text("gacoooor bgt")
    assert "bagus" in normalize_indonesian_text("baguuusss")
    assert "maaf" in normalize_indonesian_text("maaaaf kak")
    assert "saat" in normalize_indonesian_text("saaattt live")
    assert "keranjang belanja" in normalize_indonesian_text("klik keranjang kuning")
    assert "gratis ongkir" in normalize_indonesian_text("ada free ongkir dan vcr disc")


def test_negation_dissuasion_and_polarity_flips() -> None:
    analyzer = IndonesianSentimentAnalyzer(engine="lexicon")

    r_tidak_gacor = analyzer.analyze("Produknya tidak gacor sama sekali")
    assert r_tidak_gacor.sentiment == "negative"
    assert "tidak gacor" in r_tidak_gacor.key_phrases

    r_jangan_co = analyzer.analyze("Jangan co kak, barangnya mengecewakan")
    assert r_jangan_co.sentiment == "negative"
    assert "jangan checkout" in r_jangan_co.key_phrases

    r_bukan_ori = analyzer.analyze("Ini bukan ori, ternyata barang kw")
    assert r_bukan_ori.sentiment == "negative"
    aspect_names = {a.aspect for a in r_bukan_ori.aspects}
    assert "authenticity" in aspect_names

    r_kecewa = analyzer.analyze("Kecewa banget sama kualitasnya")
    assert r_kecewa.sentiment == "negative"
    assert r_kecewa.score < -0.5


def test_intensifier_amplification() -> None:
    analyzer = IndonesianSentimentAnalyzer(engine="lexicon")
    plain = analyzer.analyze("Produk bagus")
    intense = analyzer.analyze("Produk bagus banget dan sangat gacor")
    assert intense.score > plain.score
    assert intense.confidence >= plain.confidence


def test_sarcasm_detection_live_commerce() -> None:
    analyzer = IndonesianSentimentAnalyzer(engine="lexicon")
    sarcastic = analyzer.analyze("Mantap banget beli ori malah dikirim barang palsu dan penyok")
    assert sarcastic.sarcasm_flag is True
    assert sarcastic.sentiment == "negative"


def test_live_commerce_five_aspects_coverage() -> None:
    analyzer = IndonesianSentimentAnalyzer(engine="lexicon")
    text = (
        "Host live sangat interaktif dan jelas spill etalase 1, "
        "produk ori sudah BPOM kualitas premium, "
        "harga murmer ada voucher diskon dan flash sale, "
        "packing bubble wrap rapi pengiriman gercep!"
    )
    res = analyzer.analyze(text)
    assert res.sentiment == "positive"
    aspect_names = {a.aspect for a in res.aspects}
    assert {
        "product_quality",
        "price_value",
        "host_delivery_cta",
        "delivery_logistics",
        "authenticity",
    }.issubset(aspect_names)


def test_multi_brand_mentions_share_of_voice_and_executive_summary() -> None:
    known = ["NuraGlow", "KilaSkin", "SuryaBeauty"]
    analyzer = IndonesianSentimentAnalyzer(engine="lexicon", known_brands=known)
    aggregator = BrandPerceptionAggregator()

    reviews = [
        ReviewInput(
            review_id="lc-1",
            brand="NuraGlow",
            channel="tiktok_live",
            text="NuraGlow gacor banget, ori BPOM dan host live ramah!",
        ),
        ReviewInput(
            review_id="lc-2",
            brand="NuraGlow",
            channel="shopee_live",
            text="Bandingin NuraGlow sama KilaSkin, NuraGlow lebih bagus dan gratis ongkir.",
        ),
        ReviewInput(
            review_id="lc-3",
            brand="KilaSkin",
            channel="tiktok_live",
            text="KilaSkin jangan co, bukan ori dan pengiriman telat parah!",
        ),
        ReviewInput(
            review_id="lc-4",
            brand="SuryaBeauty",
            channel="shopee_live",
            text="SuryaBeauty lumayan oke buat harga promo.",
        ),
    ]

    analyses = analyzer.analyze_batch(reviews)
    assert set(analyses[1].mentioned_brands) == {"NuraGlow", "KilaSkin"}

    report = aggregator.aggregate(analyses, expand_brand_mentions=True)
    # 5 total mentions: NuraGlow (2), KilaSkin (2), SuryaBeauty (1)
    assert report.share_of_voice["NuraGlow"] == 40.0
    assert report.share_of_voice["KilaSkin"] == 40.0
    assert report.share_of_voice["SuryaBeauty"] == 20.0
    assert "Sentiment leader:" in report.executive_summary
    assert "Share-of-voice leader:" in report.executive_summary

    for b in report.brands:
        assert b.executive_summary
        assert 0.0 < b.average_confidence <= 1.0

    md = format_markdown_report(report)
    assert "Share of Voice" in md
    assert "Executive Summary" in md


def test_synthetic_live_commerce_comment_benchmark_accuracy() -> None:
    """Benchmark on 12 synthetic Indonesian live-commerce comments (>= 90% accuracy)."""
    dataset = [
        ("Barangnya ori dan gacoooor bgt, langsung co skrg!", "positive"),
        ("Host live interaktif, spill etalase 2 jelas, harga murmer!", "positive"),
        ("Packing bubble wrap rapi, kurir gercep, gratis ongkir mantul!", "positive"),
        ("Worth it banget dapat voucher diskon flash sale!", "positive"),
        ("Produk asli BPOM, tekstur ringan dan wangi banget!", "positive"),
        ("Sudah langganan, kualitas premium dan admin ramah.", "positive"),
        ("Tidak gacor sama sekali, kecewa banget!", "negative"),
        ("Jangan co kak, barang bukan ori alias kw!", "negative"),
        ("Pengiriman lama banget, paket penyok dan bocor parah!", "negative"),
        ("Hostnya jutek, barang rusak, rugi boncos!", "negative"),
        ("Mantap banget beli asli malah dikirim barang palsu wkwk", "negative"),
        ("Admin slow respon, komplain tidak dibalas, menyesal beli!", "negative"),
    ]
    analyzer = IndonesianSentimentAnalyzer(engine="lexicon")
    correct = sum(
        1 for text, expected in dataset if analyzer.analyze(text).sentiment == expected
    )
    accuracy = correct / len(dataset)
    assert accuracy >= 0.90, f"Benchmark accuracy {accuracy:.2%} below 90% ({correct}/{len(dataset)})"


def test_http_batch_api_with_known_brands_and_executive_summary() -> None:
    server = create_stdlib_server(host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        req = urllib.request.Request(
            f"http://{host}:{port}/analyze/batch",
            data=json.dumps(
                {
                    "known_brands": ["NuraGlow", "KilaSkin"],
                    "expand_brand_mentions": True,
                    "reviews": [
                        {"brand": "NuraGlow", "text": "NuraGlow gacor dan ori banget!"},
                        {"brand": "KilaSkin", "text": "KilaSkin bukan ori, jangan co!"},
                    ],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["share_of_voice"]["NuraGlow"] == 50.0
            assert data["share_of_voice"]["KilaSkin"] == 50.0
            assert data["executive_summary"]
            assert all(b["executive_summary"] for b in data["brands"])
    finally:
        server.shutdown()
        server.server_close()


def test_cli_brands_flag(capsys) -> None:
    code = cli_main([
        "analyze",
        "--text",
        "NuraGlow gacor banget tapi KilaSkin agak mahal",
        "--brands",
        "NuraGlow,KilaSkin",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload["mentioned_brands"]) == {"NuraGlow", "KilaSkin"}
