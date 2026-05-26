#!/usr/bin/env python3
"""
Generate a synthetic smart-farm IoT sensor dataset (1,500+ rows).

Sensors: soil moisture/temp, air temp/humidity, pH, NPK, light, rainfall, wind, CO2.
Targets: crop_stress_score (0-100), irrigation_needed (0/1), yield_kg_per_ha.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "smart_farm_sensors.csv"

CROPS = ["rice", "corn", "cassava", "vegetables", "soybean"]
GROWTH_STAGES = ["seedling", "vegetative", "flowering", "maturity"]
FIELD_IDS = [f"FIELD-{i:02d}" for i in range(1, 13)]
RNG = np.random.default_rng(42)


def _crop_params(crop: str) -> dict:
    """Ideal ranges per crop type (simplified agronomy)."""
    base = {
        "rice": {"moist_lo": 55, "moist_hi": 85, "ph_lo": 5.5, "ph_hi": 6.8, "yield_base": 5200},
        "corn": {"moist_lo": 45, "moist_hi": 70, "ph_lo": 5.8, "ph_hi": 7.0, "yield_base": 6800},
        "cassava": {"moist_lo": 35, "moist_hi": 60, "ph_lo": 5.0, "ph_hi": 6.5, "yield_base": 18500},
        "vegetables": {"moist_lo": 50, "moist_hi": 75, "ph_lo": 6.0, "ph_hi": 7.2, "yield_base": 24000},
        "soybean": {"moist_lo": 40, "moist_hi": 65, "ph_lo": 6.0, "ph_hi": 7.0, "yield_base": 2800},
    }
    return base[crop]


def generate(n_rows: int = 1500) -> pd.DataFrame:
    rows = []
    start = pd.Timestamp("2025-01-01 06:00:00")

    for i in range(n_rows):
        crop = RNG.choice(CROPS)
        stage = RNG.choice(GROWTH_STAGES, p=[0.15, 0.35, 0.30, 0.20])
        field = RNG.choice(FIELD_IDS)
        hour_offset = int(RNG.integers(0, 24 * 120))  # ~120 days hourly-ish
        ts = start + pd.Timedelta(hours=hour_offset)

        params = _crop_params(crop)
        season_heat = 1.0 + 0.15 * np.sin(2 * np.pi * hour_offset / (24 * 30))

        air_temp_c = float(RNG.normal(28 * season_heat, 4))
        humidity_pct = float(np.clip(RNG.normal(72, 12), 35, 99))
        soil_temp_c = float(air_temp_c - RNG.uniform(1, 4))
        soil_moisture_pct = float(
            np.clip(RNG.normal((params["moist_lo"] + params["moist_hi"]) / 2, 12), 8, 98)
        )
        ph = float(np.clip(RNG.normal(6.2, 0.45), 4.5, 8.5))
        nitrogen_ppm = float(np.clip(RNG.normal(45, 12), 5, 120))
        phosphorus_ppm = float(np.clip(RNG.normal(28, 8), 3, 80))
        potassium_ppm = float(np.clip(RNG.normal(180, 40), 40, 400))
        solar_wm2 = float(np.clip(RNG.normal(520 * max(0.2, np.sin(np.pi * ts.hour / 24)), 120), 0, 1100))
        rainfall_mm_24h = float(np.clip(RNG.exponential(3.5), 0, 85))
        wind_speed_ms = float(np.clip(RNG.normal(2.2, 1.1), 0, 14))
        co2_ppm = float(np.clip(RNG.normal(415, 25), 360, 520))
        pest_risk_index = float(np.clip(RNG.beta(2, 5), 0, 1))

        # Stress from deviation from ideal moisture / pH / heat
        moist_mid = (params["moist_lo"] + params["moist_hi"]) / 2
        moist_dev = abs(soil_moisture_pct - moist_mid) / moist_mid
        ph_dev = 0.0
        if ph < params["ph_lo"]:
            ph_dev = params["ph_lo"] - ph
        elif ph > params["ph_hi"]:
            ph_dev = ph - params["ph_hi"]
        heat_stress = max(0, air_temp_c - 36) * 2.5
        npk_low = max(0, 30 - nitrogen_ppm) / 30 + max(0, 15 - phosphorus_ppm) / 15

        crop_stress_score = float(
            np.clip(
                12
                + moist_dev * 35
                + ph_dev * 18
                + heat_stress
                + npk_low * 12
                + pest_risk_index * 22
                + (1 - solar_wm2 / 900) * 8
                + RNG.normal(0, 4),
                0,
                100,
            )
        )

        irrigation_needed = int(
            soil_moisture_pct < params["moist_lo"] + 5
            or (crop_stress_score > 55 and rainfall_mm_24h < 2)
        )

        yield_kg_per_ha = float(
            np.clip(
                params["yield_base"]
                * (1 - crop_stress_score / 130)
                * (0.85 + 0.15 * (nitrogen_ppm / 50))
                * (0.9 + 0.1 * (potassium_ppm / 200))
                * {"seedling": 0.4, "vegetative": 0.75, "flowering": 0.95, "maturity": 1.0}[stage]
                + RNG.normal(0, params["yield_base"] * 0.04),
                params["yield_base"] * 0.25,
                params["yield_base"] * 1.15,
            )
        )

        rows.append(
            {
                "record_id": f"SF-{i+1:05d}",
                "timestamp": ts.isoformat(),
                "field_id": field,
                "crop_type": crop,
                "growth_stage": stage,
                "air_temp_c": round(air_temp_c, 2),
                "humidity_pct": round(humidity_pct, 2),
                "soil_temp_c": round(soil_temp_c, 2),
                "soil_moisture_pct": round(soil_moisture_pct, 2),
                "soil_ph": round(ph, 2),
                "nitrogen_ppm": round(nitrogen_ppm, 2),
                "phosphorus_ppm": round(phosphorus_ppm, 2),
                "potassium_ppm": round(potassium_ppm, 2),
                "solar_radiation_wm2": round(solar_wm2, 2),
                "rainfall_mm_24h": round(rainfall_mm_24h, 2),
                "wind_speed_ms": round(wind_speed_ms, 2),
                "co2_ppm": round(co2_ppm, 1),
                "pest_risk_index": round(pest_risk_index, 3),
                "crop_stress_score": round(crop_stress_score, 2),
                "irrigation_needed": irrigation_needed,
                "yield_kg_per_ha": round(yield_kg_per_ha, 1),
            }
        )

    df = pd.DataFrame(rows)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=1500)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    df = generate(args.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows → {args.out}")


if __name__ == "__main__":
    main()
