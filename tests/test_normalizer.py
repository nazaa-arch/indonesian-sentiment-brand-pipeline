import unittest

from indonesian_sentiment_pipeline.normalizer import (
    collapse_elongations,
    normalize_indonesian_text,
    tokenize_words,
)


class TestIndonesianNormalizer(unittest.TestCase):
    def test_empty_and_whitespace(self) -> None:
        self.assertEqual(normalize_indonesian_text(""), "")
        self.assertEqual(normalize_indonesian_text("   \n\t  "), "")

    def test_slang_and_elongation_normalization(self) -> None:
        raw = "Barangnya oriiiii bgt gak nyesel beli disini!!"
        normalized = normalize_indonesian_text(raw)
        self.assertIn("asli", normalized)
        self.assertIn("banget", normalized)
        self.assertIn("tidak", normalized)
        self.assertIn("menyesal", normalized)

    def test_multiword_slang_normalization(self) -> None:
        raw = "Admin fast respon, worth it buat harga segini"
        normalized = normalize_indonesian_text(raw)
        self.assertIn("respon cepat", normalized)
        self.assertIn("worth", normalized)

    def test_url_and_mention_handling(self) -> None:
        raw = "Cek https://example.com @tokoku barangnya bgs"
        normalized = normalize_indonesian_text(raw, mask_entities=True)
        self.assertNotIn("https://example.com", normalized)
        self.assertIn("bagus", normalized)
        self.assertIn("user", normalized)

    def test_collapse_elongations_and_tokenize(self) -> None:
        self.assertEqual(collapse_elongations("baguuusss"), "bagus")
        self.assertEqual(tokenize_words("pengiriman cepat, harga murah!"), ["pengiriman", "cepat", "harga", "murah"])


if __name__ == "__main__":
    unittest.main()
