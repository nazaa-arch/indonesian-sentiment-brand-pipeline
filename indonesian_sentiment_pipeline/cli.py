"""Command-line interface for the Indonesian Sentiment & Brand Perception Pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

from .aggregator import BrandPerceptionAggregator, format_markdown_report
from .analyzer import IndonesianSentimentAnalyzer
from .api import create_stdlib_server
from .models import ReviewInput


def load_reviews_from_file(path: Path) -> list[ReviewInput]:
    """Load reviews from a JSONL, JSON array, or CSV file."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")

    if suffix == ".csv":
        reader = csv.DictReader(text.splitlines())
        return [ReviewInput.from_dict(dict(row)) for row in reader if row.get("text")]

    if suffix == ".json":
        data = json.loads(text)
        if isinstance(data, dict) and isinstance(data.get("reviews"), list):
            data = data["reviews"]
        if not isinstance(data, list):
            raise ValueError("JSON file must contain a list of reviews or a {'reviews': [...]} object.")
        return [ReviewInput.from_dict(item) for item in data]

    # Default: JSONL
    reviews: list[ReviewInput] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        item = json.loads(stripped)
        if not isinstance(item, dict):
            raise ValueError(f"Line {line_no} in {path} is not a JSON object.")
        reviews.append(ReviewInput.from_dict(item))
    return reviews


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="indonesian_sentiment_pipeline",
        description="Indonesian customer sentiment & brand perception CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Single review command
    analyze_cmd = subparsers.add_parser("analyze", help="Analyze a single Indonesian customer review.")
    analyze_cmd.add_argument("--text", required=True, help="Review text in Indonesian.")
    analyze_cmd.add_argument("--brand", default="default", help="Brand name.")
    analyze_cmd.add_argument("--channel", default="cli", help="Source channel (e.g. tokopedia, shopee).")
    analyze_cmd.add_argument("--rating", type=float, default=None, help="Optional star rating (1-5).")
    analyze_cmd.add_argument(
        "--brands",
        default="",
        help="Optional comma-separated known brand names for mention detection.",
    )
    analyze_cmd.add_argument(
        "--engine",
        choices=("auto", "lexicon", "llm"),
        default="auto",
        help="Execution engine.",
    )

    # Batch command
    batch_cmd = subparsers.add_parser(
        "batch",
        help="Analyze a JSONL/JSON/CSV batch and generate a brand perception report.",
    )
    batch_cmd.add_argument("--input", required=True, type=Path, help="Path to JSONL, JSON, or CSV file.")
    batch_cmd.add_argument("--output", type=Path, default=None, help="Optional output file path.")
    batch_cmd.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format.",
    )
    batch_cmd.add_argument(
        "--brands",
        default="",
        help="Optional comma-separated known brand names for multi-brand mention detection.",
    )
    batch_cmd.add_argument(
        "--expand-brand-mentions",
        action="store_true",
        help="Attribute multi-brand comments to every mentioned brand when computing share of voice.",
    )
    batch_cmd.add_argument(
        "--engine",
        choices=("auto", "lexicon", "llm"),
        default="auto",
        help="Execution engine.",
    )

    # Serve command
    serve_cmd = subparsers.add_parser("serve", help="Start the local HTTP API server.")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host.")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port.")
    serve_cmd.add_argument(
        "--engine",
        choices=("auto", "lexicon", "llm"),
        default="auto",
        help="Execution engine.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    known_brands = (
        [b.strip() for b in getattr(args, "brands", "").split(",") if b.strip()]
        if getattr(args, "brands", "")
        else None
    )
    analyzer = IndonesianSentimentAnalyzer(engine=args.engine, known_brands=known_brands)

    if args.command == "analyze":
        review = ReviewInput(
            text=args.text,
            review_id="cli-0001",
            brand=args.brand,
            channel=args.channel,
            rating=args.rating,
        )
        result = analyzer.analyze(review)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "batch":
        reviews = load_reviews_from_file(args.input)
        analyses = analyzer.analyze_batch(reviews)
        report = BrandPerceptionAggregator().aggregate(
            analyses,
            expand_brand_mentions=bool(getattr(args, "expand_brand_mentions", False)),
        )
        rendered = (
            format_markdown_report(report)
            if args.format == "markdown"
            else json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        else:
            print(rendered)
        return 0

    if args.command == "serve":
        server = create_stdlib_server(host=args.host, port=args.port, analyzer=analyzer)
        print(f"Serving Indonesian Sentiment API on http://{args.host}:{args.port} (engine={args.engine})")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server...", file=sys.stderr)
        finally:
            server.server_close()
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
