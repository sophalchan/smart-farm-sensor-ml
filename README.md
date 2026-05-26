# Smart Farm Sensor ML — Agriculture IoT Analytics

Machine learning on **1,500+ rows** of synthetic **IoT sensor data** for precision agriculture: predict **crop stress**, **irrigation need**, and **yield** from soil, weather, and nutrient readings.

## Dataset (1,500+ records)

| Column | Description |
|--------|-------------|
| `soil_moisture_pct`, `soil_temp_c`, `soil_ph` | Soil probes |
| `air_temp_c`, `humidity_pct`, `rainfall_mm_24h`, `wind_speed_ms` | Weather |
| `nitrogen_ppm`, `phosphorus_ppm`, `potassium_ppm` | NPK nutrients |
| `solar_radiation_wm2`, `co2_ppm`, `pest_risk_index` | Environment / risk |
| `crop_type`, `growth_stage`, `field_id` | Farm context |
| **Targets** | `crop_stress_score`, `irrigation_needed`, `yield_kg_per_ha` |

## Models

| Model | Algorithm | Purpose |
|-------|-----------|---------|
| Crop stress | Gradient Boosting Regressor | 0–100 stress index |
| Irrigation | Gradient Boosting Classifier | Irrigate now? (0/1) |
| Yield | Random Forest Regressor | kg/ha forecast |

## Quick start

```bash
cd projects/smart-farm-sensor-ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_pipeline.py
python app.py
```

```bash
curl -X POST http://localhost:8092/predict -H "Content-Type: application/json" -d '{
  "crop_type": "rice", "growth_stage": "flowering", "field_id": "FIELD-03",
  "air_temp_c": 32, "humidity_pct": 78, "soil_temp_c": 29, "soil_moisture_pct": 42,
  "soil_ph": 6.1, "nitrogen_ppm": 38, "phosphorus_ppm": 22, "potassium_ppm": 165,
  "solar_radiation_wm2": 650, "rainfall_mm_24h": 0.5, "wind_speed_ms": 2.1,
  "co2_ppm": 410, "pest_risk_index": 0.15
}'
```

**Author:** Sophal Chan · Portfolio: [sophalchan.github.io](https://sophalchan.github.io/)
