from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = [
    "air_temp_c",
    "humidity_pct",
    "soil_temp_c",
    "soil_moisture_pct",
    "soil_ph",
    "nitrogen_ppm",
    "phosphorus_ppm",
    "potassium_ppm",
    "solar_radiation_wm2",
    "rainfall_mm_24h",
    "wind_speed_ms",
    "co2_ppm",
    "pest_risk_index",
]

CATEGORICAL = ["crop_type", "growth_stage", "field_id"]

TARGET_STRESS = "crop_stress_score"
TARGET_IRRIGATION = "irrigation_needed"
TARGET_YIELD = "yield_kg_per_ha"


def load_dataset(path: str | None = None) -> pd.DataFrame:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    csv = Path(path) if path else root / "data" / "smart_farm_sensors.csv"
    return pd.read_csv(csv)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


def feature_target_frames(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    x = df[NUMERIC + CATEGORICAL].copy()
    y = {
        TARGET_STRESS: df[TARGET_STRESS],
        TARGET_IRRIGATION: df[TARGET_IRRIGATION],
        TARGET_YIELD: df[TARGET_YIELD],
    }
    return x, y
