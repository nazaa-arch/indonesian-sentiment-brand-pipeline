"""HTTP API server (stdlib zero-dependency + optional FastAPI adapter)."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .aggregator import BrandPerceptionAggregator
from .analyzer import IndonesianSentimentAnalyzer
from .models import ReviewInput


def handle_analyze_request(
    payload: dict[str, Any],
    analyzer: IndonesianSentimentAnalyzer,
) -> dict[str, Any]:
    """Validate and process a single-review analysis request."""
    text = str(payload.get("text", "")).strip()
    if not text:
        raise ValueError("Field 'text' must be a non-empty string.")
    engine = payload.get("engine")
    if engine is not None and engine not in {"auto", "lexicon", "llm"}:
        raise ValueError("Field 'engine' must be one of 'auto', 'lexicon', or 'llm'.")

    review = ReviewInput.from_dict(payload)
    if not review.review_id:
        review.review_id = "rev-api-0001"
    known_brands = payload.get("known_brands")
    active = (
        IndonesianSentimentAnalyzer(
            adapter=analyzer.adapter,
            engine=analyzer.engine,
            known_brands=[str(b) for b in known_brands],
        )
        if isinstance(known_brands, list) and known_brands
        else analyzer
    )
    analysis = active.analyze(review, engine=engine)
    return analysis.to_dict()


def handle_batch_request(
    payload: dict[str, Any],
    analyzer: IndonesianSentimentAnalyzer,
    aggregator: BrandPerceptionAggregator,
) -> dict[str, Any]:
    """Validate and process a batch brand-perception analysis request."""
    raw_reviews = payload.get("reviews")
    if not isinstance(raw_reviews, list) or not raw_reviews:
        raise ValueError("Field 'reviews' must be a non-empty list.")
    engine = payload.get("engine")
    if engine is not None and engine not in {"auto", "lexicon", "llm"}:
        raise ValueError("Field 'engine' must be one of 'auto', 'lexicon', or 'llm'.")

    known_brands = payload.get("known_brands")
    expand_mentions = bool(payload.get("expand_brand_mentions", False))
    active = (
        IndonesianSentimentAnalyzer(
            adapter=analyzer.adapter,
            engine=analyzer.engine,
            known_brands=[str(b) for b in known_brands],
        )
        if isinstance(known_brands, list) and known_brands
        else analyzer
    )
    analyses = active.analyze_batch(raw_reviews, engine=engine)
    report = aggregator.aggregate(analyses, expand_brand_mentions=expand_mentions)
    return report.to_dict()


def create_stdlib_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    analyzer: IndonesianSentimentAnalyzer | None = None,
    aggregator: BrandPerceptionAggregator | None = None,
) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer exposing /health, /analyze, and /analyze/batch."""
    active_analyzer = analyzer or IndonesianSentimentAnalyzer()
    active_aggregator = aggregator or BrandPerceptionAggregator()

    class SentimentRequestHandler(BaseHTTPRequestHandler):
        server_version = "IndonesianSentimentPipeline/0.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()
            self.wfile.write(encoded)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._send_json(HTTPStatus.NO_CONTENT, {})

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "engine": active_analyzer.engine,
                        "llm_configured": active_analyzer.adapter is not None,
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
                payload = json.loads(raw_body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Request body must be a JSON object.")
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            route = self.path.rstrip("/")
            try:
                if route == "/analyze":
                    result = handle_analyze_request(payload, active_analyzer)
                    self._send_json(HTTPStatus.OK, result)
                    return
                if route == "/analyze/batch":
                    result = handle_batch_request(payload, active_analyzer, active_aggregator)
                    self._send_json(HTTPStatus.OK, result)
                    return
            except ValueError as exc:
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {self.path}"})

    return ThreadingHTTPServer((host, port), SentimentRequestHandler)


def create_fastapi_app(
    analyzer: IndonesianSentimentAnalyzer | None = None,
    aggregator: BrandPerceptionAggregator | None = None,
) -> Any:
    """Build a FastAPI application when optional 'fastapi' dependencies are installed."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError(
            "FastAPI is not installed. Run `pip install -e .[api]` or use the built-in stdlib server."
        ) from exc

    active_analyzer = analyzer or IndonesianSentimentAnalyzer()
    active_aggregator = aggregator or BrandPerceptionAggregator()

    app = FastAPI(
        title="Indonesian Customer Sentiment & Brand Perception Pipeline",
        version="0.2.0",
        description="FastAPI service for Indonesian customer review & live-commerce sentiment and brand perception analytics.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": active_analyzer.engine,
            "llm_configured": active_analyzer.adapter is not None,
        }

    @app.post("/analyze")
    def analyze(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return handle_analyze_request(payload, active_analyzer)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/analyze/batch")
    def analyze_batch(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return handle_batch_request(payload, active_analyzer, active_aggregator)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app
