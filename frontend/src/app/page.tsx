"use client";

import { FormEvent, useEffect, useId, useState } from "react";
import {
  analyzeBatchWithApi,
  BatchReport,
  buildBatchReportOffline,
  EngineMode,
  ReviewInput,
} from "../lib/sentiment";

const SAMPLE_REVIEWS: ReviewInput[] = [
  {
    review_id: "rev-001",
    brand: "NusantaraGlow",
    channel: "shopee",
    rating: 5,
    text: "Barangnya ori dan baguuusss bgt!! Packing rapi, kurir gercep, admin fast respon ramah pol",
  },
  {
    review_id: "rev-002",
    brand: "NusantaraGlow",
    channel: "tokopedia",
    rating: 3,
    text: "Kualitas produknya bagus cocok di kulit, tapi pengiriman lama banget dan kemasan agak penyok",
  },
  {
    review_id: "rev-003",
    brand: "NusantaraGlow",
    channel: "instagram",
    rating: 2,
    text: "Adminnya jutek bgt bales chat lama, kecewa padahal harganya lumayan mahal",
  },
  {
    review_id: "rev-004",
    brand: "KopiLokalApp",
    channel: "google_play",
    rating: 2,
    text: "Aplikasinya lemot banget tiap mau checkout selalu error dan gagal bayar, ribet!",
  },
  {
    review_id: "rev-005",
    brand: "KopiLokalApp",
    channel: "google_play",
    rating: 5,
    text: "Setelah update fitur promo lancar jaya, kopi enak seger dan harga terjangkau",
  },
];

export default function BrandPerceptionDashboard() {
  const [reviews, setReviews] = useState<ReviewInput[]>(SAMPLE_REVIEWS);
  const [report, setReport] = useState<BatchReport>(() =>
    buildBatchReportOffline(SAMPLE_REVIEWS)
  );
  const [viaApi, setViaApi] = useState<boolean>(false);
  const [engine, setEngine] = useState<EngineMode>("auto");
  const [brandInput, setBrandInput] = useState<string>("NusantaraGlow");
  const [channelInput, setChannelInput] = useState<string>("shopee");
  const [textInput, setTextInput] = useState<string>("");
  const [statusMessage, setStatusMessage] = useState<string>(
    "Menampilkan hasil analisis lokal awal."
  );

  const textHintId = useId();
  const tableCaptionId = useId();

  useEffect(() => {
    let active = true;
    analyzeBatchWithApi(reviews, engine).then((res) => {
      if (!active) return;
      setReport(res.report);
      setViaApi(res.viaApi);
      setStatusMessage(
        res.viaApi
          ? `Terhubung ke API FastAPI/Python (${res.report.total_reviews} ulasan dianalisis).`
          : `Mode offline aktif (${res.report.total_reviews} ulasan dianalisis di browser).`
      );
    });
    return () => {
      active = false;
    };
  }, [reviews, engine]);

  function handleAddReview(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = textInput.trim();
    if (!trimmed) return;

    const next: ReviewInput = {
      review_id: `rev-${String(reviews.length + 1).padStart(3, "0")}`,
      brand: brandInput.trim() || "default",
      channel: channelInput,
      text: trimmed,
    };
    setReviews((prev) => [next, ...prev]);
    setTextInput("");
  }

  return (
    <>
      <header className="header">
        <div className="header-inner">
          <div>
            <p className="eyebrow">Indonesian Brand Perception Pipeline</p>
            <h1 id="main-content" tabIndex={-1}>
              Dasbor Sentimen Ulasan Pelanggan
            </h1>
          </div>
          <div className="status-pill" aria-live="polite">
            <span>{viaApi ? "API Python Terhubung" : "Fallback Lokal"}</span>
          </div>
        </div>
      </header>

      <main className="container">
        <div className="grid-2">
          <section className="card" aria-labelledby="input-heading">
            <h2 id="input-heading">Analisis Ulasan Baru</h2>
            <form className="form-grid" onSubmit={handleAddReview}>
              <div className="form-row">
                <div>
                  <label htmlFor="brand-field">Merek / Brand</label>
                  <input
                    id="brand-field"
                    value={brandInput}
                    onChange={(e) => setBrandInput(e.target.value)}
                    required
                  />
                </div>
                <div>
                  <label htmlFor="channel-field">Kanal Ulasan</label>
                  <select
                    id="channel-field"
                    value={channelInput}
                    onChange={(e) => setChannelInput(e.target.value)}
                  >
                    <option value="shopee">Shopee</option>
                    <option value="tokopedia">Tokopedia</option>
                    <option value="google_play">Google Play</option>
                    <option value="instagram">Instagram</option>
                    <option value="x_twitter">X / Twitter</option>
                  </select>
                </div>
                <div>
                  <label htmlFor="engine-field">Mode Model</label>
                  <select
                    id="engine-field"
                    value={engine}
                    onChange={(e) => setEngine(e.target.value as EngineMode)}
                  >
                    <option value="auto">Auto (Flash/Open-Weight + Fallback)</option>
                    <option value="lexicon">Lexicon Baseline</option>
                    <option value="llm">LLM Endpoint</option>
                  </select>
                </div>
              </div>

              <div>
                <label htmlFor="review-textarea">Teks Ulasan Pelanggan</label>
                <span id={textHintId} className="hint">
                  Mendukung bahasa santai/slang Indonesia (mis. gak, bgt, gercep, lemot).
                </span>
                <textarea
                  id="review-textarea"
                  rows={3}
                  aria-describedby={textHintId}
                  value={textInput}
                  onChange={(e) => setTextInput(e.target.value)}
                  placeholder="Contoh: Barangnya ori bgt tapi pengiriman agak lama..."
                  required
                />
              </div>

              <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
                <button type="submit" className="btn btn-primary">
                  Tambahkan &amp; Analisis
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setReviews(SAMPLE_REVIEWS)}
                >
                  Reset Data Contoh
                </button>
              </div>
              <p className="sr-live" aria-live="polite">
                {statusMessage}
              </p>
            </form>
          </section>

          <section className="card" aria-labelledby="summary-heading">
            <h2 id="summary-heading">Ringkasan Persepsi Merek</h2>
            {report.brands.map((brand) => (
              <article key={brand.brand} style={{ marginBlockEnd: "1.25rem" }}>
                <h3 style={{ marginBlock: "0 0.5rem" }}>{brand.brand}</h3>
                <div className="kpi-grid">
                  <div className="kpi-box">
                    <p className="kpi-label">Net Brand Sentiment Index</p>
                    <p className="kpi-value">
                      {brand.net_brand_sentiment_index >= 0 ? "+" : ""}
                      {brand.net_brand_sentiment_index}
                    </p>
                  </div>
                  <div className="kpi-box">
                    <p className="kpi-label">Distribusi (Pos / Neu / Neg)</p>
                    <p className="kpi-value" style={{ fontSize: "1.15rem" }}>
                      {brand.positive_count} / {brand.neutral_count} / {brand.negative_count}
                    </p>
                  </div>
                </div>
                {brand.risk_alerts.length > 0 && (
                  <p style={{ margin: "0.25rem 0", fontSize: "0.875rem", color: "var(--neg)" }}>
                    <strong>Area Risiko:</strong> {brand.risk_alerts.join("; ")}
                  </p>
                )}
                {brand.strengths.length > 0 && (
                  <p style={{ margin: "0.25rem 0", fontSize: "0.875rem", color: "var(--pos)" }}>
                    <strong>Kekuatan:</strong> {brand.strengths.join("; ")}
                  </p>
                )}
              </article>
            ))}
          </section>
        </div>

        <section className="card" aria-labelledby="table-heading">
          <h2 id="table-heading">Detail Analisis per Ulasan</h2>
          <div
            tabIndex={0}
            role="region"
            aria-labelledby={tableCaptionId}
            className="table-wrapper"
          >
            <table>
              <caption id={tableCaptionId}>
                Daftar ulasan pelanggan Indonesia beserta skor sentimen dan aspek merek
              </caption>
              <thead>
                <tr>
                  <th scope="col">Brand</th>
                  <th scope="col">Channel</th>
                  <th scope="col">Ulasan</th>
                  <th scope="col">Sentimen</th>
                  <th scope="col">Skor</th>
                  <th scope="col">Aspek Terdeteksi</th>
                </tr>
              </thead>
              <tbody>
                {report.reviews.map((rev) => (
                  <tr key={rev.review_id}>
                    <th scope="row">{rev.brand}</th>
                    <td>{rev.channel}</td>
                    <td>{rev.original_text}</td>
                    <td>
                      <span className={`badge badge-${rev.sentiment}`}>{rev.sentiment}</span>
                    </td>
                    <td>{rev.score.toFixed(2)}</td>
                    <td>
                      {rev.aspects.length > 0
                        ? rev.aspects.map((a) => `${a.aspect} (${a.sentiment})`).join(", ")
                        : "-"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <footer className="footer">
          Indonesian Customer Sentiment &amp; Brand Perception Pipeline — Python + FastAPI + Next.js
        </footer>
      </main>
    </>
  );
}
