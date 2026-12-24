"""Data models for the Indonesian customer sentiment and brand perception pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class ReviewInput:
    """Represents a single customer review to analyze."""

    text: str
    review_id: str = ""
    brand: str = "default"
    channel: str = "unknown"
    rating: float | None = None
    created_at: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ReviewInput":
        """Create a ReviewInput from a loosely typed dictionary."""
        raw_rating = payload.get("rating")
        rating: float | None = None
        if raw_rating is not None and raw_rating != "":
            rating = float(raw_rating)
        return cls(
            text=str(payload.get("text", "")),
            review_id=str(payload.get("review_id") or payload.get("id") or ""),
            brand=str(payload.get("brand") or "default"),
            channel=str(payload.get("channel") or payload.get("source") or "unknown"),
            rating=rating,
            created_at=(
                str(payload["created_at"])
                if payload.get("created_at") is not None
                else None
            ),
        )


@dataclass(slots=True)
class AspectSentiment:
    """Sentiment attribution for a single brand perception aspect."""

    aspect: str
    sentiment: str
    score: float
    matched_terms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ReviewAnalysis:
    """Result of analyzing a single Indonesian customer review."""

    review_id: str
    brand: str
    channel: str
    original_text: str
    normalized_text: str
    sentiment: str
    score: float
    confidence: float
    engine: str
    aspects: list[AspectSentiment] = field(default_factory=list)
    key_phrases: list[str] = field(default_factory=list)
    sarcasm_flag: bool = False
    mentioned_brands: list[str] = field(default_factory=list)
    created_at: str | None = None
    rating: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "review_id": self.review_id,
            "brand": self.brand,
            "channel": self.channel,
            "original_text": self.original_text,
            "normalized_text": self.normalized_text,
            "sentiment": self.sentiment,
            "score": self.score,
            "confidence": self.confidence,
            "engine": self.engine,
            "aspects": [item.to_dict() for item in self.aspects],
            "key_phrases": list(self.key_phrases),
            "sarcasm_flag": self.sarcasm_flag,
            "mentioned_brands": list(self.mentioned_brands),
            "created_at": self.created_at,
            "rating": self.rating,
        }


@dataclass(slots=True)
class AspectPerceptionSummary:
    """Aggregated brand perception metrics for a single aspect."""

    aspect: str
    mentions: int
    positive_count: int
    neutral_count: int
    negative_count: int
    average_score: float
    top_terms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BrandPerceptionSummary:
    """Aggregated sentiment and perception profile for one brand."""

    brand: str
    total_reviews: int
    positive_count: int
    neutral_count: int
    negative_count: int
    positive_rate: float
    neutral_rate: float
    negative_rate: float
    net_brand_sentiment_index: float
    average_score: float
    average_confidence: float = 0.0
    mention_count: int = 0
    share_of_voice_pct: float = 0.0
    sarcasm_count: int = 0
    aspects: list[AspectPerceptionSummary] = field(default_factory=list)
    channel_breakdown: dict[str, dict[str, Any]] = field(default_factory=dict)
    strengths: list[str] = field(default_factory=list)
    risk_alerts: list[str] = field(default_factory=list)
    executive_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "brand": self.brand,
            "total_reviews": self.total_reviews,
            "positive_count": self.positive_count,
            "neutral_count": self.neutral_count,
            "negative_count": self.negative_count,
            "positive_rate": self.positive_rate,
            "neutral_rate": self.neutral_rate,
            "negative_rate": self.negative_rate,
            "net_brand_sentiment_index": self.net_brand_sentiment_index,
            "average_score": self.average_score,
            "average_confidence": self.average_confidence,
            "mention_count": self.mention_count,
            "share_of_voice_pct": self.share_of_voice_pct,
            "sarcasm_count": self.sarcasm_count,
            "aspects": [aspect.to_dict() for aspect in self.aspects],
            "channel_breakdown": self.channel_breakdown,
            "strengths": list(self.strengths),
            "risk_alerts": list(self.risk_alerts),
            "executive_summary": self.executive_summary,
        }


@dataclass(slots=True)
class BatchReport:
    """Complete batch output containing individual analyses and brand summaries."""

    total_reviews: int
    engine_counts: dict[str, int]
    brands: list[BrandPerceptionSummary]
    reviews: list[ReviewAnalysis]
    share_of_voice: dict[str, float] = field(default_factory=dict)
    executive_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_reviews": self.total_reviews,
            "engine_counts": dict(self.engine_counts),
            "share_of_voice": dict(self.share_of_voice),
            "executive_summary": self.executive_summary,
            "brands": [brand.to_dict() for brand in self.brands],
            "reviews": [review.to_dict() for review in self.reviews],
        }
