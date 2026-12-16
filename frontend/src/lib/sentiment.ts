export type SentimentLabel = "positive" | "neutral" | "negative";
export type EngineMode = "auto" | "lexicon" | "llm";

export interface ReviewInput {
  review_id?: string;
  brand: string;
  channel: string;
  text: string;
  rating?: number | null;
  created_at?: string | null;
}

export interface AspectSentiment {
  aspect: string;
  sentiment: SentimentLabel;
  score: number;
  matched_terms: string[];
}

export interface ReviewAnalysis {
  review_id: string;
  brand: string;
  channel: string;
  original_text: string;
  normalized_text: string;
  sentiment: SentimentLabel;
  score: number;
  confidence: number;
  engine: string;
  aspects: AspectSentiment[];
  key_phrases: string[];
  sarcasm_flag: boolean;
  created_at?: string | null;
  rating?: number | null;
}

export interface AspectPerceptionSummary {
  aspect: string;
  mentions: number;
  positive_count: number;
  neutral_count: number;
  negative_count: number;
  average_score: number;
  top_terms: string[];
}

export interface BrandPerceptionSummary {
  brand: string;
  total_reviews: number;
  positive_count: number;
  neutral_count: number;
  negative_count: number;
  positive_rate: number;
  neutral_rate: number;
  negative_rate: number;
  net_brand_sentiment_index: number;
  average_score: number;
  aspects: AspectPerceptionSummary[];
  strengths: string[];
  risk_alerts: string[];
}

export interface BatchReport {
  total_reviews: number;
  engine_counts: Record<string, number>;
  brands: BrandPerceptionSummary[];
  reviews: ReviewAnalysis[];
}

const SLANG_MAP: Record<string, string> = {
  ga: "tidak",
  gak: "tidak",
  gk: "tidak",
  nggak: "tidak",
  bgt: "banget",
  bgs: "bagus",
  mantul: "mantap",
  gercep: "cepat",
  lemot: "lambat",
  lelet: "lambat",
  ori: "asli",
  kw: "palsu",
  tp: "tapi",
  yg: "yang",
  krn: "karena",
  zonk: "kecewa",
};

const POSITIVE_WORDS: Record<string, number> = {
  bagus: 0.72,
  mantap: 0.8,
  puas: 0.82,
  cepat: 0.65,
  ramah: 0.74,
  aman: 0.62,
  rapi: 0.64,
  asli: 0.68,
  worth: 0.76,
  murah: 0.58,
  terjangkau: 0.62,
  enak: 0.68,
  lancar: 0.65,
  solutif: 0.75,
  recommended: 0.86,
};

const NEGATIVE_WORDS: Record<string, number> = {
  buruk: -0.82,
  jelek: -0.78,
  kecewa: -0.85,
  mengecewakan: -0.88,
  lambat: -0.68,
  lama: -0.58,
  rusak: -0.88,
  palsu: -0.92,
  mahal: -0.56,
  jutek: -0.76,
  error: -0.76,
  gagal: -0.78,
  ribet: -0.66,
  penyok: -0.7,
  hilang: -0.82,
};

const NEGATIONS = new Set(["tidak", "bukan", "belum", "kurang", "jangan"]);

const ASPECT_KEYWORDS: Record<string, string[]> = {
  product_quality: ["kualitas", "barang", "produk", "asli", "palsu", "rusak", "enak"],
  delivery_logistics: ["pengiriman", "kurir", "paket", "packing", "kemasan", "cepat", "lama", "lambat", "penyok", "rapi"],
  customer_service: ["admin", "cs", "penjual", "respon", "ramah", "jutek", "solutif", "chat"],
  price_value: ["harga", "murah", "mahal", "worth", "diskon", "promo", "terjangkau"],
  app_ux: ["aplikasi", "app", "error", "lancar", "login", "checkout", "bayar", "ribet"],
};

export function normalizeIndonesianClient(text: string): string {
  return text
    .toLowerCase()
    .replace(/(.)\1{2,}/g, "$1")
    .split(/\s+/)
    .map((tok) => {
      const clean = tok.replace(/[^a-z0-9]/g, "");
      return SLANG_MAP[clean] ?? clean;
    })
    .filter(Boolean)
    .join(" ");
}

export function analyzeReviewOffline(input: ReviewInput): ReviewAnalysis {
  const normalized = normalizeIndonesianClient(input.text);
  const tokens = normalized ? normalized.split(" ") : [];
  let total = 0;
  const keyPhrases: string[] = [];

  for (let i = 0; i < tokens.length; i += 1) {
    const token = tokens[i];
    const base = POSITIVE_WORDS[token] ?? NEGATIVE_WORDS[token];
    if (base === undefined) continue;
    const prev = i > 0 ? tokens[i - 1] : "";
    const negated = NEGATIONS.has(prev);
    const val = negated ? (base > 0 ? -Math.abs(base) * 0.85 : Math.abs(base) * 0.55) : base;
    total += val;
    keyPhrases.push(negated ? `${prev} ${token}` : token);
  }

  const score = Math.max(-1, Math.min(1, Number((total / Math.max(1, Math.sqrt(tokens.length / 4))).toFixed(4))));
  const sentiment: SentimentLabel = score >= 0.15 ? "positive" : score <= -0.15 ? "negative" : "neutral";

  const aspects: AspectSentiment[] = Object.entries(ASPECT_KEYWORDS)
    .map(([aspect, kws]) => {
      const matched = tokens.filter((t) => kws.includes(t));
      if (matched.length === 0) return null;
      return {
        aspect,
        sentiment,
        score,
        matched_terms: Array.from(new Set(matched)).slice(0, 4),
      };
    })
    .filter((a): a is AspectSentiment => a !== null);

  return {
    review_id: input.review_id || "client-preview",
    brand: input.brand || "default",
    channel: input.channel || "web",
    original_text: input.text,
    normalized_text: normalized,
    sentiment,
    score,
    confidence: Number(Math.min(0.95, 0.5 + Math.abs(score) * 0.4).toFixed(4)),
    engine: "client-fallback",
    aspects,
    key_phrases: Array.from(new Set(keyPhrases)).slice(0, 5),
    sarcasm_flag: false,
    created_at: input.created_at ?? null,
    rating: input.rating ?? null,
  };
}

export function buildBatchReportOffline(reviews: ReviewInput[]): BatchReport {
  const analyses = reviews.map((rev, idx) =>
    analyzeReviewOffline({ ...rev, review_id: rev.review_id || `rev-${idx + 1}` })
  );
  const byBrand = new Map<string, ReviewAnalysis[]>();
  for (const item of analyses) {
    const list = byBrand.get(item.brand) ?? [];
    list.push(item);
    byBrand.set(item.brand, list);
  }

  const brands: BrandPerceptionSummary[] = Array.from(byBrand.entries()).map(([brand, items]) => {
    const total = items.length;
    const pos = items.filter((i) => i.sentiment === "positive").length;
    const neu = items.filter((i) => i.sentiment === "neutral").length;
    const neg = items.filter((i) => i.sentiment === "negative").length;
    const nbsi = total ? Number((((pos - neg) / total) * 100).toFixed(2)) : 0;
    const avgScore = total ? Number((items.reduce((acc, cur) => acc + cur.score, 0) / total).toFixed(4)) : 0;

    const aspectMap = new Map<string, AspectSentiment[]>();
    for (const r of items) {
      for (const asp of r.aspects) {
        const arr = aspectMap.get(asp.aspect) ?? [];
        arr.push(asp);
        aspectMap.set(asp.aspect, arr);
      }
    }

    const aspects: AspectPerceptionSummary[] = Array.from(aspectMap.entries()).map(([aspect, entries]) => ({
      aspect,
      mentions: entries.length,
      positive_count: entries.filter((e) => e.sentiment === "positive").length,
      neutral_count: entries.filter((e) => e.sentiment === "neutral").length,
      negative_count: entries.filter((e) => e.sentiment === "negative").length,
      average_score: Number((entries.reduce((acc, e) => acc + e.score, 0) / entries.length).toFixed(4)),
      top_terms: Array.from(new Set(entries.flatMap((e) => e.matched_terms))).slice(0, 4),
    }));

    return {
      brand,
      total_reviews: total,
      positive_count: pos,
      neutral_count: neu,
      negative_count: neg,
      positive_rate: total ? Number((pos / total).toFixed(4)) : 0,
      neutral_rate: total ? Number((neu / total).toFixed(4)) : 0,
      negative_rate: total ? Number((neg / total).toFixed(4)) : 0,
      net_brand_sentiment_index: nbsi,
      average_score: avgScore,
      aspects,
      strengths: aspects.filter((a) => a.average_score >= 0.25).map((a) => `${a.aspect} (${a.average_score.toFixed(2)})`),
      risk_alerts: aspects.filter((a) => a.average_score <= -0.15).map((a) => `${a.aspect} (${a.average_score.toFixed(2)})`),
    };
  });

  return {
    total_reviews: analyses.length,
    engine_counts: { "client-fallback": analyses.length },
    brands,
    reviews: analyses,
  };
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export async function analyzeBatchWithApi(
  reviews: ReviewInput[],
  engine: EngineMode = "auto"
): Promise<{ report: BatchReport; viaApi: boolean }> {
  try {
    const res = await fetch(`${API_BASE}/analyze/batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reviews, engine }),
    });
    if (!res.ok) {
      throw new Error(`API responded with ${res.status}`);
    }
    const report = (await res.json()) as BatchReport;
    return { report, viaApi: true };
  } catch {
    return { report: buildBatchReportOffline(reviews), viaApi: false };
  }
}
