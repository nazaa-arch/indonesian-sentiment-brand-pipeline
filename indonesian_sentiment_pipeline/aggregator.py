"""Brand perception aggregation and executive insight reporting."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .models import (
    AspectPerceptionSummary,
    BatchReport,
    BrandPerceptionSummary,
    ReviewAnalysis,
)


class BrandPerceptionAggregator:
    """Aggregates analyzed Indonesian reviews into brand perception metrics."""

    def aggregate(self, analyses: list[ReviewAnalysis]) -> BatchReport:
        """Group review analyses by brand and compute perception KPIs."""
        by_brand: dict[str, list[ReviewAnalysis]] = defaultdict(list)
        engine_counts: Counter[str] = Counter()

        for item in analyses:
            by_brand[item.brand or "default"].append(item)
            engine_counts[item.engine] += 1

        brand_summaries = [
            self._summarize_brand(brand, items)
            for brand, items in sorted(by_brand.items(), key=lambda kv: kv[0].lower())
        ]
        # Rank brands by Net Brand Sentiment Index descending when comparing multiple brands.
        brand_summaries.sort(key=lambda b: (-b.net_brand_sentiment_index, -b.total_reviews))

        return BatchReport(
            total_reviews=len(analyses),
            engine_counts=dict(engine_counts),
            brands=brand_summaries,
            reviews=analyses,
        )

    def _summarize_brand(
        self,
        brand: str,
        items: list[ReviewAnalysis],
    ) -> BrandPerceptionSummary:
        total = len(items)
        pos = sum(1 for r in items if r.sentiment == "positive")
        neu = sum(1 for r in items if r.sentiment == "neutral")
        neg = sum(1 for r in items if r.sentiment == "negative")

        nbsi = round(((pos - neg) / total) * 100.0, 2) if total else 0.0
        avg_score = round(sum(r.score for r in items) / total, 4) if total else 0.0

        aspect_records: dict[str, list[tuple[str, float, list[str]]]] = defaultdict(list)
        channel_records: dict[str, list[ReviewAnalysis]] = defaultdict(list)

        for review in items:
            channel_records[review.channel or "unknown"].append(review)
            for aspect in review.aspects:
                aspect_records[aspect.aspect].append(
                    (aspect.sentiment, aspect.score, aspect.matched_terms)
                )

        aspect_summaries: list[AspectPerceptionSummary] = []
        for aspect_name, entries in sorted(aspect_records.items()):
            a_pos = sum(1 for s, _, _ in entries if s == "positive")
            a_neu = sum(1 for s, _, _ in entries if s == "neutral")
            a_neg = sum(1 for s, _, _ in entries if s == "negative")
            a_avg = round(sum(sc for _, sc, _ in entries) / len(entries), 4)
            term_counter = Counter(term for _, _, terms in entries for term in terms)
            top_terms = [term for term, _ in term_counter.most_common(4)]
            aspect_summaries.append(
                AspectPerceptionSummary(
                    aspect=aspect_name,
                    mentions=len(entries),
                    positive_count=a_pos,
                    neutral_count=a_neu,
                    negative_count=a_neg,
                    average_score=a_avg,
                    top_terms=top_terms,
                )
            )

        aspect_summaries.sort(key=lambda a: (-a.mentions, a.aspect))

        channel_breakdown: dict[str, dict[str, Any]] = {}
        for channel, ch_items in sorted(channel_records.items()):
            ch_total = len(ch_items)
            ch_pos = sum(1 for r in ch_items if r.sentiment == "positive")
            ch_neg = sum(1 for r in ch_items if r.sentiment == "negative")
            channel_breakdown[channel] = {
                "total": ch_total,
                "positive": ch_pos,
                "negative": ch_neg,
                "nbsi": round(((ch_pos - ch_neg) / ch_total) * 100.0, 2),
                "average_score": round(sum(r.score for r in ch_items) / ch_total, 4),
            }

        strengths, risk_alerts = self._derive_insights(aspect_summaries, nbsi, total)

        return BrandPerceptionSummary(
            brand=brand,
            total_reviews=total,
            positive_count=pos,
            neutral_count=neu,
            negative_count=neg,
            positive_rate=round(pos / total, 4) if total else 0.0,
            neutral_rate=round(neu / total, 4) if total else 0.0,
            negative_rate=round(neg / total, 4) if total else 0.0,
            net_brand_sentiment_index=nbsi,
            average_score=avg_score,
            aspects=aspect_summaries,
            channel_breakdown=channel_breakdown,
            strengths=strengths,
            risk_alerts=risk_alerts,
        )

    @staticmethod
    def _derive_insights(
        aspects: list[AspectPerceptionSummary],
        nbsi: float,
        total: int,
    ) -> tuple[list[str], list[str]]:
        strengths: list[str] = []
        risks: list[str] = []

        if nbsi >= 40.0 and total >= 2:
            strengths.append(f"Strong overall brand sentiment (NBSI +{nbsi}).")
        elif nbsi <= -20.0 and total >= 2:
            risks.append(f"Negative overall brand perception (NBSI {nbsi}).")

        for aspect in aspects:
            if aspect.average_score >= 0.25 and aspect.positive_count >= aspect.negative_count:
                terms = ", ".join(aspect.top_terms[:3])
                strengths.append(
                    f"{aspect.aspect}: positive perception ({aspect.average_score:+.2f}, terms: {terms})"
                )
            elif aspect.average_score <= -0.15 or aspect.negative_count > aspect.positive_count:
                terms = ", ".join(aspect.top_terms[:3])
                risks.append(
                    f"{aspect.aspect}: friction detected ({aspect.average_score:+.2f}, terms: {terms})"
                )

        return strengths[:4], risks[:4]


def format_markdown_report(report: BatchReport) -> str:
    """Render a BatchReport as a concise executive Markdown summary."""
    lines = [
        "# Indonesian Brand Perception Report",
        "",
        f"- **Total Reviews Analyzed:** {report.total_reviews}",
        f"- **Engines Used:** {', '.join(f'{k} ({v})' for k, v in report.engine_counts.items()) or 'none'}",
        "",
    ]
    for brand in report.brands:
        lines.extend(
            [
                f"## Brand: {brand.brand}",
                "",
                f"- **Net Brand Sentiment Index (NBSI):** {brand.net_brand_sentiment_index:+.2f}",
                f"- **Average Score:** {brand.average_score:+.3f}",
                (
                    f"- **Distribution:** {brand.positive_count} positive / "
                    f"{brand.neutral_count} neutral / {brand.negative_count} negative"
                ),
            ]
        )
        if brand.strengths:
            lines.append("- **Strengths:** " + "; ".join(brand.strengths))
        if brand.risk_alerts:
            lines.append("- **Risk Alerts:** " + "; ".join(brand.risk_alerts))
        if brand.aspects:
            lines.extend(
                [
                    "",
                    "| Aspect | Mentions | Avg Score | Pos / Neu / Neg | Top Terms |",
                    "|---|---:|---:|---|---|",
                ]
            )
            for asp in brand.aspects:
                lines.append(
                    f"| {asp.aspect} | {asp.mentions} | {asp.average_score:+.3f} | "
                    f"{asp.positive_count} / {asp.neutral_count} / {asp.negative_count} | "
                    f"{', '.join(asp.top_terms)} |"
                )
        lines.append("")
    return "\n".join(lines).strip() + "\n"
