"""Zero-dependency HTTP API for serving trained predictions locally."""

from __future__ import annotations

import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fake_news_detector.model import FakeNewsClassifier
from fake_news_detector.preprocessing import combine_article

MODEL_PATH = ROOT / "artifacts" / "fake_news_model.joblib"


class PredictionHandler(BaseHTTPRequestHandler):
    model: FakeNewsClassifier | None = None

    def _respond(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._respond(HTTPStatus.OK, {"status": "ok", "model_loaded": self.model is not None})
        else:
            self._respond(HTTPStatus.NOT_FOUND, {"error": "Use GET /health or POST /predict"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/predict":
            self._respond(HTTPStatus.NOT_FOUND, {"error": "Use POST /predict"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            article = combine_article(payload.get("title", ""), payload.get("text", ""))
            result = self.model.predict(article)  # type: ignore[union-attr]
            self._respond(
                HTTPStatus.OK,
                {
                    "label": result.label,
                    "confidence": result.confidence,
                    "probabilities": result.probabilities,
                    "influential_terms": result.influential_terms,
                    "disclaimer": "Prediction only. Verify claims using reputable sources.",
                },
            )
        except (ValueError, json.JSONDecodeError) as error:
            self._respond(HTTPStatus.BAD_REQUEST, {"error": str(error)})

    def log_message(self, format: str, *args: object) -> None:
        print(f"[API] {format % args}")


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit("Train a model first: make train")
    PredictionHandler.model = FakeNewsClassifier.load(MODEL_PATH)
    server = ThreadingHTTPServer(("127.0.0.1", 8000), PredictionHandler)
    print("API running at http://127.0.0.1:8000 - POST /predict, GET /health")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping API")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
