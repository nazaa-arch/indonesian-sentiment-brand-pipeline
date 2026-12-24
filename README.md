# Indonesian Customer Sentiment & Brand Perception Pipeline

[![CI](https://github.com/nazaa-arch/indonesian-sentiment-brand-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/nazaa-arch/indonesian-sentiment-brand-pipeline/actions/workflows/ci.yml) ![Version](https://img.shields.io/badge/version-v0.2.0-3B82F6) ![Update](https://img.shields.io/badge/label-update%20%7C%202026--12--24-2ea44f) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

FastAPI + Next.js Indonesian customer review sentiment and brand-perception pipeline built for flash and open-weight models, paired with a zero-dependency Python standard library core.

## Overview & Purpose

Customer feedback in Indonesia spans marketplaces (Shopee, Tokopedia), app stores (Google Play), and social channels (Instagram, X), packed with informal slang (`gak`, `bgt`, `gercep`, `lemot`, `recsel`, `zonk`), character elongations (`baguuusss`), and mixed-sentiment contrast clauses (`"barang bagus tapi pengiriman lama"`).

This repository provides a production-ready pipeline that:
- Normalizes colloquial Indonesian customer reviews & live-commerce comments (`co`, `co skrg`, `gacor`, `gercep`, `keranjang kuning`, `ori`, `kw`, `gratis ongkir`, `flash sale`, `voucher`) with whitelist-aware elongation collapse (`gacoooor` → `gacor`, `maaaaf` → `maaf`).
- Scores sentiment (`positive`, `neutral`, `negative`, continuous polarity `[-1.0, 1.0]`, confidence scores) with **negation scope, intensifier amplification, imperative dissuasion (`jangan co`, `jangan beli`), and sarcasm polarity-flip handling (`tidak gacor`, `bukan ori`, `kecewa banget`)**.
- Extracts aspect-based brand perception across `product_quality`, `price_value` (price/promo), `host_delivery_cta`, `delivery_logistics` (shipping/packaging), `authenticity`, `customer_service`, and `app_ux`.
- Connects seamlessly to **flash or open-weight models** (via any OpenAI-compatible endpoint such as Ollama, vLLM, llama.cpp, OpenRouter, or Gemini OpenAI-compat) using Python stdlib `urllib.request`, while gracefully falling back to a deterministic Indonesian lexicon/negation engine when offline.
- Aggregates multi-brand mentions into **Net Brand Sentiment Index (NBSI)**, **Share of Voice (SOV %)**, confidence summaries, aspect breakdowns, channel metrics, strengths, risk alerts, and per-brand **executive summaries**.
- Ships with both a **zero-dependency HTTP API / optional FastAPI app** and a **Next.js + TypeScript dashboard starter**.

## Architecture

```
indonesian-sentiment-brand-pipeline/
├── indonesian_sentiment_pipeline/
│   ├── normalizer.py      # Indonesian slang, elongation, multi-word phrase normalization
│   ├── lexicon.py         # Polarity lexicon, negations, intensifiers, contrast & aspect taxonomy
│   ├── analyzer.py        # Hybrid analyzer (lexicon-baseline + OpenAICompatibleAdapter)
│   ├── aggregator.py      # BrandPerceptionAggregator, NBSI, risk alerts & Markdown report
│   ├── api.py             # Stdlib ThreadingHTTPServer + optional create_fastapi_app()
│   ├── cli.py             # CLI: analyze, batch, serve
│   └── __main__.py        # `python -m indonesian_sentiment_pipeline`
├── frontend/              # Next.js 15 + TypeScript Brand Perception Dashboard
│   ├── src/lib/sentiment.ts
│   └── src/app/page.tsx
├── data/sample_reviews.jsonl
└── tests/                 # Python unittest suite (zero external dependencies)
```

## Quick Start (Zero Pip Installs Required)

Requirements: Python 3.10+.

### 1. Run the test suite & linter

```bash
pytest -v
ruff check indonesian_sentiment_pipeline tests
```

### 2. Analyze a single Indonesian review via CLI

```bash
python -m indonesian_sentiment_pipeline analyze \
  --text "Barangnya ori dan baguuusss bgt!! Packing rapi, tapi kurir agak lama" \
  --brand "NusantaraGlow" \
  --channel "shopee"
```

### 3. Generate a Multi-Brand Share-of-Voice & Executive Report from JSONL / CSV

```bash
python -m indonesian_sentiment_pipeline batch \
  --input data/sample_reviews.jsonl \
  --brands "NuraGlow,KilaSkin,SuryaBeauty" \
  --expand-brand-mentions \
  --format markdown
```

### 4. Start the API server (zero-dependency HTTP server)

```bash
python -m indonesian_sentiment_pipeline serve --host 127.0.0.1 --port 8000
```

Endpoints:
- `GET /health`
- `POST /analyze`
- `POST /analyze/batch`

### 5. Optional: Connect a Flash or Open-Weight LLM

Set environment variables before running the CLI or server to enable OpenAI-compatible inference (for example Ollama, vLLM, or a Flash endpoint):

```bash
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="qwen2.5:7b-instruct"
export LLM_API_KEY="ollama"
```

When `engine="auto"` (default), the pipeline uses the configured model and automatically falls back to `lexicon-baseline` if the endpoint is unavailable.

### 6. Optional: Run with FastAPI + Uvicorn & Next.js Dashboard

```bash
pip install -e .[api]
uvicorn indonesian_sentiment_pipeline.api:create_fastapi_app --factory --reload --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` to explore the interactive Indonesian Brand Perception Dashboard (includes an automatic client-side fallback if the Python API is not running).

## License

MIT License — Copyright (c) 2026 Muhammad Naza Firmansyah. See [LICENSE](LICENSE).
