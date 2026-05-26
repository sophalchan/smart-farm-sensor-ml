#!/usr/bin/env python3
"""Train ML models on smart-farm sensor data."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .features import (
    TARGET_IRRIGATION,
    TARGET_STRESS,
    TARGET_YIELD,
    build_preprocessor,
    feature_target_frames,
    load_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
METRICS_PATH = MODEL_DIR / "metrics.json"


def train_all(test_size: float = 0.2, random_state: int = 42) -> dict:
    df = load_dataset()
    x, targets = feature_target_frames(df)
    x_train, x_test, idx_train, idx_test = train_test_split(
        x, df.index, test_size=test_size, random_state=random_state
    )

    preprocessor = build_preprocessor()
    metrics: dict = {"rows": len(df), "train_rows": len(x_train), "test_rows": len(x_test)}

    # 1) Crop stress regression
    y_stress = targets[TARGET_STRESS]
    y_tr, y_te = y_stress.loc[idx_train], y_stress.loc[idx_test]
    stress_pipe = Pipeline(
        [
            ("prep", preprocessor),
            ("model", GradientBoostingRegressor(n_estimators=120, max_depth=5, random_state=random_state)),
        ]
    )
    stress_pipe.fit(x.loc[idx_train], y_tr)
    pred = stress_pipe.predict(x.loc[idx_test])
    metrics["crop_stress"] = {
        "mae": round(float(mean_absolute_error(y_te, pred)), 3),
        "r2": round(float(r2_score(y_te, pred)), 4),
    }
    joblib.dump(stress_pipe, MODEL_DIR / "crop_stress_model.joblib")

    # 2) Irrigation classifier
    y_irr = targets[TARGET_IRRIGATION]
    y_tr, y_te = y_irr.loc[idx_train], y_irr.loc[idx_test]
    irr_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("model", GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=random_state)),
        ]
    )
    irr_pipe.fit(x.loc[idx_train], y_tr)
    pred_cls = irr_pipe.predict(x.loc[idx_test])
    metrics["irrigation"] = {
        "accuracy": round(float(accuracy_score(y_te, pred_cls)), 4),
        "f1": round(float(f1_score(y_te, pred_cls, zero_division=0)), 4),
        "report": classification_report(y_te, pred_cls, output_dict=True),
    }
    joblib.dump(irr_pipe, MODEL_DIR / "irrigation_model.joblib")

    # 3) Yield regression
    y_yield = targets[TARGET_YIELD]
    y_tr, y_te = y_yield.loc[idx_train], y_yield.loc[idx_test]
    yield_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=150, max_depth=12, random_state=random_state, n_jobs=-1)),
        ]
    )
    yield_pipe.fit(x.loc[idx_train], y_tr)
    pred_y = yield_pipe.predict(x.loc[idx_test])
    metrics["yield"] = {
        "mae_kg_ha": round(float(mean_absolute_error(y_te, pred_y)), 1),
        "r2": round(float(r2_score(y_te, pred_y)), 4),
    }
    joblib.dump(yield_pipe, MODEL_DIR / "yield_model.joblib")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    m = train_all()
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
