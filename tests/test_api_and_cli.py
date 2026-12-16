import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from indonesian_sentiment_pipeline.api import create_stdlib_server
from indonesian_sentiment_pipeline.cli import main as cli_main


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_analyze_single(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["analyze", "--text", "Barangnya ori dan bagus banget!", "--brand", "KopiKita"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["brand"], "KopiKita")
        self.assertEqual(data["sentiment"], "positive")

    def test_cli_batch_jsonl_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            jsonl_path = tmp / "reviews.jsonl"
            jsonl_path.write_text(
                "\n".join(
                    [
                        json.dumps({"brand": "BrandX", "channel": "shopee", "text": "Produk bagus, kurir cepat"}),
                        json.dumps({"brand": "BrandX", "channel": "shopee", "text": "Admin jutek, kecewa"}),
                    ]
                ),
                encoding="utf-8",
            )
            out_md = tmp / "report.md"
            code = cli_main(
                ["batch", "--input", str(jsonl_path), "--output", str(out_md), "--format", "markdown"]
            )
            self.assertEqual(code, 0)
            self.assertIn("## Brand: BrandX", out_md.read_text(encoding="utf-8"))

            csv_path = tmp / "reviews.csv"
            csv_path.write_text(
                "review_id,brand,channel,rating,text\n1,BrandY,tokopedia,5,Mantap banget barang asli\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code_csv = cli_main(["batch", "--input", str(csv_path), "--format", "json"])
            self.assertEqual(code_csv, 0)
            report = json.loads(buf.getvalue())
            self.assertEqual(report["total_reviews"], 1)
            self.assertEqual(report["brands"][0]["brand"], "BrandY")

    def test_stdlib_http_server_endpoints(self) -> None:
        server = create_stdlib_server(host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            base = f"http://{host}:{port}"

            with urllib.request.urlopen(f"{base}/health") as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            req = urllib.request.Request(
                f"{base}/analyze",
                data=json.dumps({"brand": "TokoLokal", "text": "Pengiriman cepat tapi barang rusak"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                analyzed = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(analyzed["brand"], "TokoLokal")
                self.assertGreaterEqual(len(analyzed["aspects"]), 1)

            batch_req = urllib.request.Request(
                f"{base}/analyze/batch",
                data=json.dumps(
                    {
                        "reviews": [
                            {"brand": "TokoLokal", "text": "Bagus banget"},
                            {"brand": "TokoLokal", "text": "Sangat puas"},
                        ]
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(batch_req) as resp:
                self.assertEqual(resp.status, 200)
                batch_data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(batch_data["total_reviews"], 2)
                self.assertEqual(batch_data["brands"][0]["net_brand_sentiment_index"], 100.0)

            bad_req = urllib.request.Request(
                f"{base}/analyze",
                data=json.dumps({"text": ""}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req)
            self.assertEqual(ctx.exception.code, 422)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
