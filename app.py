"""Flask API for smart-farm sensor ML predictions."""

from __future__ import annotations

from flask import Flask, jsonify, request

from src.predict import SmartFarmPredictor

app = Flask(__name__)
predictor: SmartFarmPredictor | None = None


def get_predictor() -> SmartFarmPredictor:
    global predictor
    if predictor is None:
        predictor = SmartFarmPredictor()
    return predictor


@app.get("/health")
def health():
    return jsonify({"status": "ok", "service": "smart-farm-sensor-ml"})


@app.post("/predict")
def predict():
    body = request.get_json(silent=True) or {}
    try:
        result = get_predictor().predict_row(body)
        return jsonify(result)
    except FileNotFoundError:
        return jsonify({"error": "Models not trained. Run: python -m src.train"}), 503
    except (ValueError, KeyError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/metrics")
def metrics():
    from pathlib import Path

    p = Path(__file__).parent / "models" / "metrics.json"
    if not p.exists():
        return jsonify({"error": "No metrics.json — train models first."}), 404
    import json

    return jsonify(json.loads(p.read_text(encoding="utf-8")))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8092, debug=True)
