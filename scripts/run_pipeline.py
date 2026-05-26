#!/usr/bin/env python3
"""Generate dataset, train models, and print sample prediction."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.generate_dataset import generate, OUT
from src.predict import SmartFarmPredictor
from src.train import train_all

if __name__ == "__main__":
    df = generate(1500)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Dataset: {len(df)} rows → {OUT}")
    metrics = train_all()
    print("Training metrics:", metrics)
    sample = df.iloc[0][
        [
            "crop_type",
            "growth_stage",
            "field_id",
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
    ].to_dict()
    pred = SmartFarmPredictor().predict_row(sample)
    print("Sample prediction:", pred)
