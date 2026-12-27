# Changelog

All notable changes to **indonesian-sentiment-brand-pipeline** are documented in this file.

## [1.0.0] - 2026-12-27 (`update`)

### Stable Release
- Promoted to stable `v1.0.0` release.

## [0.2.0] - 2026-12-24 (`update`)

### Added
- Indonesian live-commerce slang & abbreviation lexicon compatible with `indoslang-nlp` (`co`, `co skrg`, `kak`, `gacor`, `gercep`, `keranjang kuning`, `etalase`, `ori`, `kw`, `gratis ongkir`, `flash sale`, `bundling`, `voucher`, `fyp`, `murmer`, `boncos`, `realpict`) with single-pass compiled multi-word regex and whitelist-aware elongation collapse (`gacoooor` -> `gacor`, `maaaaf` -> `maaf`).
- Imperative dissuasion (`jangan co`, `jangan beli`) and expanded sarcasm/polarity-flip handling (`tidak gacor`, `bukan ori`, `kecewa banget`).
- Live-commerce aspect taxonomy additions: `authenticity` and `host_delivery_cta` alongside `product_quality`, `price_value`, `delivery_logistics`, `customer_service`, and `app_ux`.
- Multi-brand mention detection (`known_brands`), **Share of Voice (%)** calculation (`expand_brand_mentions=True`), `average_confidence`, `sarcasm_count`, and per-brand & batch **executive summaries** across Python API, CLI (`--brands`, `--expand-brand-mentions`), and HTTP/FastAPI `/analyze` & `/analyze/batch` endpoints.
- Expanded `pytest` suite (`tests/test_live_commerce_brand_pipeline.py`, 27 total tests) including a synthetic Indonesian live-commerce comment accuracy benchmark (>= 90%).
- Upgraded `.github/workflows/ci.yml` to run pinned `ruff==0.11.12` and `pytest -v` on Python 3.11 and 3.13.

## [0.1.1] - 2026-12-19 (`update`)

### Added
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `unittest` on Python 3.11 and 3.13.
- CI status, update (`2026-12-19`), and MIT license badges in `README.md`.
- Repository `update` label and topic metadata for automated maintenance tracking.

### Verified
- All unit tests pass cleanly with `python -m unittest discover -s tests -v`.

## [0.1.0] - Selasa, 15 Desember 2026 (19.18 WIB)

### Added
- Initial MVP implementation for **Indonesian Customer Sentiment & Brand Perception Pipeline**.
