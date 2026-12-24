"""Indonesian customer review sentiment & aspect analyzer.

Supports two execution engines:
1. ``lexicon-baseline``: Zero-dependency deterministic Indonesian NLP engine with
   slang normalization, negation scope, intensifiers, contrast weighting, emoji
   signals, and aspect-based brand perception extraction.
2. ``llm`` (``auto`` with fallback): Calls any OpenAI-compatible flash or open-weight
   model endpoint (e.g., Ollama, vLLM, llama.cpp, Gemini Flash OpenAI-compat,
   OpenRouter) via Python stdlib ``urllib.request``, falling back cleanly to the
   lexicon baseline when unconfigured or unreachable.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from .lexicon import (
    ASPECT_KEYWORDS,
    CONTRAST_MARKERS,
    DISSUASION_VERBS,
    INTENSIFIERS,
    NEGATIONS,
    NEGATIVE_EMOJIS,
    NEGATIVE_WORDS,
    POSITIVE_EMOJIS,
    POSITIVE_WORDS,
)
from .models import AspectSentiment, ReviewAnalysis, ReviewInput
from .normalizer import normalize_indonesian_text, tokenize_words

_CLAUSE_SPLIT_RE = re.compile(r"[,.;!?]+")
_SARCASM_PATTERNS = (
    re.compile(
        r"\b(selamat|hebat|mantap|bagus|keren|gacor|juara)\b.*"
        r"\b(rusak|hilang|kecewa|telat|bohong|palsu|tiruan|penyok|bocor|rugi|penipu)\b"
    ),
    re.compile(
        r"\b(wkwk+|haha+)\b.*\b(rusak|hilang|kecewa|telat|palsu|penyok|rugi|lambat|lama)\b|"
        r"\b(rusak|hilang|kecewa|telat|palsu|penyok|rugi|lambat|lama)\b.*\b(wkwk+|haha+)\b",
        re.IGNORECASE,
    ),
)


class ModelAdapter(Protocol):
    """Protocol for pluggable flash or open-weight LLM adapters."""

    @property
    def name(self) -> str: ...

    def classify(self, review: ReviewInput, normalized_text: str) -> dict[str, Any]: ...


@dataclass(slots=True)
class OpenAICompatibleAdapter:
    """Stdlib HTTP client for OpenAI-compatible Flash & Open-Weight model APIs.

    Works out of the box with Ollama (``http://localhost:11434/v1``), vLLM,
    llama.cpp server, OpenRouter, or Gemini OpenAI-compatibility endpoints.
    """

    base_url: str
    model: str
    api_key: str = ""
    timeout_seconds: float = 15.0

    @property
    def name(self) -> str:
        return f"llm:{self.model}"

    @classmethod
    def from_env(cls) -> "OpenAICompatibleAdapter | None":
        base_url = os.environ.get("LLM_BASE_URL", "").strip()
        model = os.environ.get("LLM_MODEL", "").strip()
        if not base_url or not model:
            return None
        return cls(
            base_url=base_url.rstrip("/"),
            model=model,
            api_key=os.environ.get("LLM_API_KEY", "").strip(),
            timeout_seconds=float(os.environ.get("LLM_TIMEOUT_SECONDS", "15.0")),
        )

    def classify(self, review: ReviewInput, normalized_text: str) -> dict[str, Any]:
        endpoint = self.base_url
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"

        system_prompt = (
            "You are an Indonesian customer sentiment & brand perception analyst. "
            "Return strictly valid JSON with keys: "
            "sentiment ('positive'|'neutral'|'negative'), "
            "score (float -1.0 to 1.0), "
            "confidence (float 0.0 to 1.0), "
            "sarcasm_flag (bool), "
            "key_phrases (list of short strings), "
            "aspects (list of {aspect, sentiment, score, matched_terms} where aspect is one of "
            "product_quality, delivery_logistics, customer_service, price_value, app_ux)."
        )
        user_payload = json.dumps(
            {
                "brand": review.brand,
                "channel": review.channel,
                "rating": review.rating,
                "original_text": review.text,
                "normalized_text": normalized_text,
            },
            ensure_ascii=False,
        )
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
            }
        ).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        content = raw["choices"][0]["message"]["content"]
        return json.loads(content)


def _label_from_score(score: float, threshold: float = 0.15) -> str:
    if score >= threshold:
        return "positive"
    if score <= -threshold:
        return "negative"
    return "neutral"


def _clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


class IndonesianSentimentAnalyzer:
    """Hybrid Indonesian customer sentiment & aspect perception analyzer."""

    def __init__(
        self,
        adapter: ModelAdapter | None = None,
        *,
        engine: str = "auto",
        known_brands: list[str] | None = None,
    ) -> None:
        if engine not in {"auto", "lexicon", "llm"}:
            raise ValueError(f"Unsupported engine '{engine}'. Choose 'auto', 'lexicon', or 'llm'.")
        self.engine = engine
        self.adapter = adapter if adapter is not None else OpenAICompatibleAdapter.from_env()
        self.known_brands = sorted(
            {b.strip() for b in (known_brands or []) if b and b.strip()},
            key=len,
            reverse=True,
        )
        self._brand_patterns: list[tuple[str, re.Pattern[str]]] = [
            (brand, re.compile(rf"\b{re.escape(brand)}\b", re.IGNORECASE))
            for brand in self.known_brands
        ]

    def detect_mentioned_brands(self, text: str, default_brand: str = "default") -> list[str]:
        """Detect known brand mentions in raw text, falling back to default_brand if provided."""
        hits: list[str] = []
        for canonical, pat in self._brand_patterns:
            if pat.search(text):
                hits.append(canonical)
        if not hits and default_brand and default_brand != "default":
            hits.append(default_brand)
        return hits

    def analyze(self, review: ReviewInput | str, *, engine: str | None = None) -> ReviewAnalysis:
        """Analyze a single customer review."""
        if isinstance(review, str):
            review_obj = ReviewInput(text=review)
        else:
            review_obj = review

        selected_engine = engine or self.engine
        normalized = normalize_indonesian_text(review_obj.text)

        if selected_engine in {"auto", "llm"} and self.adapter is not None and normalized:
            try:
                llm_data = self.adapter.classify(review_obj, normalized)
                return self._build_from_llm(review_obj, normalized, llm_data)
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError):
                if selected_engine == "llm":
                    # Still degrade safely while flagging fallback engine in metadata.
                    pass

        return self._analyze_lexicon(review_obj, normalized)

    def analyze_batch(
        self,
        reviews: list[ReviewInput | dict[str, Any] | str],
        *,
        engine: str | None = None,
    ) -> list[ReviewAnalysis]:
        """Analyze a list of reviews sequentially."""
        results: list[ReviewAnalysis] = []
        for idx, item in enumerate(reviews, start=1):
            if isinstance(item, dict):
                review_obj = ReviewInput.from_dict(item)
            elif isinstance(item, str):
                review_obj = ReviewInput(text=item, review_id=f"rev-{idx:04d}")
            else:
                review_obj = item
            if not review_obj.review_id:
                review_obj.review_id = f"rev-{idx:04d}"
            results.append(self.analyze(review_obj, engine=engine))
        return results

    def _build_from_llm(
        self,
        review: ReviewInput,
        normalized: str,
        payload: dict[str, Any],
    ) -> ReviewAnalysis:
        score = round(_clamp(float(payload.get("score", 0.0))), 4)
        sentiment = str(payload.get("sentiment") or _label_from_score(score)).lower()
        if sentiment not in {"positive", "neutral", "negative"}:
            sentiment = _label_from_score(score)
        confidence = round(_clamp(float(payload.get("confidence", 0.78)), 0.0, 1.0), 4)
        sarcasm_flag = bool(payload.get("sarcasm_flag", False))
        key_phrases = [str(p) for p in payload.get("key_phrases", [])][:6]

        aspects: list[AspectSentiment] = []
        for raw_aspect in payload.get("aspects", []):
            if not isinstance(raw_aspect, dict):
                continue
            aspect_name = str(raw_aspect.get("aspect", "")).strip()
            if not aspect_name:
                continue
            a_score = round(_clamp(float(raw_aspect.get("score", 0.0))), 4)
            a_sentiment = str(raw_aspect.get("sentiment") or _label_from_score(a_score)).lower()
            if a_sentiment not in {"positive", "neutral", "negative"}:
                a_sentiment = _label_from_score(a_score)
            matched = [str(t) for t in raw_aspect.get("matched_terms", [])]
            aspects.append(
                AspectSentiment(
                    aspect=aspect_name,
                    sentiment=a_sentiment,
                    score=a_score,
                    matched_terms=matched,
                )
            )

        return ReviewAnalysis(
            review_id=review.review_id,
            brand=review.brand,
            channel=review.channel,
            original_text=review.text,
            normalized_text=normalized,
            sentiment=sentiment,
            score=score,
            confidence=confidence,
            engine=self.adapter.name if self.adapter else "llm",
            aspects=aspects,
            key_phrases=key_phrases,
            sarcasm_flag=sarcasm_flag,
            mentioned_brands=self.detect_mentioned_brands(review.text, review.brand),
            created_at=review.created_at,
            rating=review.rating,
        )

    def _analyze_lexicon(self, review: ReviewInput, normalized: str) -> ReviewAnalysis:
        mentioned_brands = self.detect_mentioned_brands(review.text, review.brand)
        if not normalized:
            return ReviewAnalysis(
                review_id=review.review_id,
                brand=review.brand,
                channel=review.channel,
                original_text=review.text,
                normalized_text="",
                sentiment="neutral",
                score=0.0,
                confidence=0.25,
                engine="lexicon-baseline",
                aspects=[],
                key_phrases=[],
                sarcasm_flag=False,
                mentioned_brands=mentioned_brands,
                created_at=review.created_at,
                rating=review.rating,
            )

        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(normalized) if c.strip()]
        if not clauses:
            clauses = [normalized]

        clause_scores: list[tuple[list[str], float, list[str]]] = []
        all_matched_phrases: list[str] = []

        for clause in clauses:
            tokens = tokenize_words(clause)
            if not tokens:
                continue
            # Split further on contrast markers (e.g., "tapi", "namun") so post-contrast clause has higher weight.
            segments = self._split_on_contrast(tokens)
            for seg_idx, seg_tokens in enumerate(segments):
                seg_score, phrases = self._score_segment(seg_tokens)
                weight = 1.25 if seg_idx > 0 else 1.0
                clause_scores.append((seg_tokens, seg_score * weight, phrases))
                all_matched_phrases.extend(phrases)

        emoji_score = 0.0
        for ch in review.text:
            if ch in POSITIVE_EMOJIS:
                emoji_score += POSITIVE_EMOJIS[ch]
            elif ch in NEGATIVE_EMOJIS:
                emoji_score += NEGATIVE_EMOJIS[ch]

        if clause_scores:
            weighted_sum = sum(score for _, score, _ in clause_scores) + (emoji_score * 0.5)
            # Compress gently with a soft saturation factor rather than harsh clipping.
            raw_score = weighted_sum / max(1.0, len(clause_scores) ** 0.55)
        else:
            raw_score = emoji_score * 0.5

        sarcasm_flag = any(p.search(normalized) for p in _SARCASM_PATTERNS)
        if sarcasm_flag and raw_score > 0.15:
            raw_score = -abs(raw_score) * 0.75

        # Optional subtle rating prior when text itself is ambiguous.
        if review.rating is not None and abs(raw_score) < 0.15:
            rating_signal = (review.rating - 3.0) / 2.0 * 0.35
            raw_score += rating_signal

        final_score = round(_clamp(raw_score), 4)
        sentiment = _label_from_score(final_score)

        # Confidence grows with polarity magnitude and matched lexicon signal density.
        signal_count = len(all_matched_phrases) + (1 if abs(emoji_score) > 0 else 0)
        confidence = round(
            _clamp(0.45 + min(0.35, abs(final_score) * 0.40) + min(0.18, signal_count * 0.05), 0.35, 0.98),
            4,
        )

        aspects = self._extract_aspects(clause_scores, final_score)
        deduped_phrases = list(dict.fromkeys(all_matched_phrases))[:6]

        return ReviewAnalysis(
            review_id=review.review_id,
            brand=review.brand,
            channel=review.channel,
            original_text=review.text,
            normalized_text=normalized,
            sentiment=sentiment,
            score=final_score,
            confidence=confidence,
            engine="lexicon-baseline",
            aspects=aspects,
            key_phrases=deduped_phrases,
            sarcasm_flag=sarcasm_flag,
            mentioned_brands=mentioned_brands,
            created_at=review.created_at,
            rating=review.rating,
        )

    @staticmethod
    def _split_on_contrast(tokens: list[str]) -> list[list[str]]:
        segments: list[list[str]] = []
        current: list[str] = []
        for token in tokens:
            if token in CONTRAST_MARKERS and current:
                segments.append(current)
                current = [token]
            else:
                current.append(token)
        if current:
            segments.append(current)
        return segments

    @staticmethod
    def _score_segment(tokens: list[str]) -> tuple[float, list[str]]:
        total = 0.0
        phrases: list[str] = []

        for idx, token in enumerate(tokens):
            # Handle imperative dissuasion in Indonesian live-commerce: "jangan checkout" / "jangan co" / "jangan beli"
            if token in DISSUASION_VERBS:
                prev_window = tokens[max(0, idx - 2) : idx]
                if "jangan" in prev_window:
                    total += -0.84
                    phrases.append(f"jangan {token}")
                    continue

            base = POSITIVE_WORDS.get(token)
            if base is None:
                base = NEGATIVE_WORDS.get(token)
            if base is None:
                continue

            # Inspect up to 2 preceding tokens for negation or intensifiers.
            negated = False
            neg_phrase = ""
            multiplier = 1.0
            for back in range(max(0, idx - 2), idx):
                prev = tokens[back]
                if prev in NEGATIONS:
                    negated = True
                    neg_phrase = prev
                elif prev in INTENSIFIERS:
                    multiplier *= INTENSIFIERS[prev]

            # Post-modifier intensifier (common in Indonesian: "bagus banget", "lama sekali").
            if idx + 1 < len(tokens) and tokens[idx + 1] in INTENSIFIERS:
                multiplier *= INTENSIFIERS[tokens[idx + 1]]

            val = base * multiplier
            if negated:
                # Negating a positive ("tidak bagus") flips negative; negating a negative ("tidak rusak") softens to mild positive.
                val = -abs(val) * 0.85 if base > 0 else abs(val) * 0.55
                phrases.append(f"{neg_phrase} {token}")
            else:
                phrases.append(token)

            total += val

        return total, phrases

    @staticmethod
    def _extract_aspects(
        clause_scores: list[tuple[list[str], float, list[str]]],
        overall_score: float,
    ) -> list[AspectSentiment]:
        aspect_hits: dict[str, list[float]] = {}
        aspect_terms: dict[str, list[str]] = {}

        for seg_tokens, seg_score, _ in clause_scores:
            token_set = set(seg_tokens)
            for aspect_name, keywords in ASPECT_KEYWORDS.items():
                matched = sorted(token_set & keywords)
                if matched:
                    aspect_hits.setdefault(aspect_name, []).append(
                        seg_score if abs(seg_score) > 0.01 else overall_score * 0.5
                    )
                    aspect_terms.setdefault(aspect_name, []).extend(matched)

        results: list[AspectSentiment] = []
        for aspect_name, scores in sorted(aspect_hits.items()):
            avg = round(_clamp(sum(scores) / len(scores)), 4)
            results.append(
                AspectSentiment(
                    aspect=aspect_name,
                    sentiment=_label_from_score(avg),
                    score=avg,
                    matched_terms=list(dict.fromkeys(aspect_terms[aspect_name]))[:5],
                )
            )
        return results
