from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .features import CATEGORICAL, NUMERIC, build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


class SmartFarmPredictor:
    def __init__(self, model_dir: Path | None = None):
        d = model_dir or MODEL_DIR
        self.stress_model = joblib.load(d / "crop_stress_model.joblib")
        self.irrigation_model = joblib.load(d / "irrigation_model.joblib")
        self.yield_model = joblib.load(d / "yield_model.joblib")

    def predict_row(self, row: dict) -> dict:
        df = pd.DataFrame([row])
        for col in NUMERIC + CATEGORICAL:
            if col not in df.columns:
                raise ValueError(f"Missing feature: {col}")
        x = df[NUMERIC + CATEGORICAL]
        return {
            "crop_stress_score": round(float(self.stress_model.predict(x)[0]), 2),
            "irrigation_needed": int(self.irrigation_model.predict(x)[0]),
            "irrigation_probability": round(
                float(self.irrigation_model.predict_proba(x)[0][1]), 4
            ),
            "predicted_yield_kg_per_ha": round(float(self.yield_model.predict(x)[0]), 1),
        }
