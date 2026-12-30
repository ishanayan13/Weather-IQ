# WeatherIQ Climate & Risk Analysis Report (2010–2019)

**Station:** Greater Noida, Uttar Pradesh, India (`28.50615°N, 77.50853°E`, `207.0 m` elevation)  
**Observation Window:** `2010-01-01` to `2019-12-31` (**3,652** consecutive daily records, **0** missing cells, **0** duplicate dates)

---

## 1. Executive Summary

- **Thermal Profile:** Mean daily temperature averaged **24.41 °C** across the decade, spanning an extreme low of **0.9 °C** (`2019-12-30`) to an extreme peak of **45.1 °C** (`2010-05-26`).
- **Warmest & Coolest Years:** **2010** was the warmest year (**25.39 °C** mean, **63** days ≥ 40 °C), whereas **2013** was the coolest (**23.90 °C** mean). Across the 10-year window, the linear annual trend is **-0.53 °C/decade** (`p = 0.33`, not statistically significant over a single 10-year span due to inter-annual monsoon variability).
- **Precipitation & Monsoon Concentration:** Cumulative 10-year rainfall totaled **7,330.9 mm** (mean **733.1 mm/year**). **83.7%** of all rainfall occurred during the June–September Monsoon season. **2010** was the wettest year (**914.5 mm**) and **2014** was the driest (**534.1 mm**). Single-day peak rainfall reached **134.3 mm** on `2016-07-16`.
- **Wind & Humidity:** Mean relative humidity was **63.1%** (driest in May at **35.2%**, highest in August at **82.5%**). Maximum daily wind speed averaged **14.2 km/h**, peaking at **34.4 km/h** on `2017-05-10`.

---

## 2. Composite Weather Risk Methodology & Findings

Earlier exploratory scripts used a fixed `wind >= 40 km/h` and simultaneous `temp >= 40°C & rain >= 50 mm` rule that produced **0 High Risk days** because daily wind never exceeded `34.4 km/h` and dry summer heatwaves do not coincide with monsoon cloudbursts.

WeatherIQ applies a multi-hazard **Composite Daily Risk Score (0–9)** capturing heatwaves, sultry heat-humidity stress, cold waves, heavy rainfall, and strong wind gusts:

| Hazard Dimension | Threshold | Points |
|---|---|---|
| Severe Heatwave / Extreme Heat | `Tmax >= 43 °C` / `40–42.9 °C` | +3 / +2 |
| Sultry Heat Stress | `Tmax >= 38 °C` and `Humidity >= 60%` | +1 |
| Cold Wave / Cold Day | `Tmin <= 4 °C` or (`Tmin <= 5 °C` & `Tmax <= 16 °C`) | +2 |
| Rainfall Hazard | `>= 50 mm` / `25–49.9 mm` / `15–24.9 mm` | +3 / +2 / +1 |
| Wind Gust Hazard | `>= 30 km/h` / `25–29.9 km/h` | +2 / +1 |

- **Low Risk (Score 0):** **3,124** days (**85.54%**)
- **Moderate Risk (Score 1–2):** **447** days (**12.24%**)
- **High Risk (Score ≥ 3):** **81** days (**2.22%**)

### Notable Multi-Day Streaks (2010–2019)
- **Longest Heatwave (`Tmax >= 40 °C`):** **22 consecutive days** (`2012-06-10` to `2012-07-01`)
- **Longest Severe Heatwave (`Tmax >= 43 °C`):** **7 consecutive days** (`2013-05-19` to `2013-05-25`)
- **Longest Dry Spell (`Rain < 1 mm`):** **103 consecutive days** (`2011-09-19` to `2011-12-30`)
- **Longest Wet Spell (`Rain >= 1 mm`):** **38 consecutive days** (`2010-08-10` to `2010-09-16`)

---

## 3. Annual Summary (2010–2019)

| year | mean_temp_c | max_temp_c | min_temp_c | total_rain_mm | wet_days | extreme_heat_days | heavy_rain_days | high_risk_days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2010 | 25.39 | 45.1 | 5.3 | 914.5 | 99 | 63 | 6 | 25 |
| 2011 | 24.23 | 42.9 | 3.2 | 710.8 | 92 | 23 | 3 | 0 |
| 2012 | 24.26 | 44.7 | 4.4 | 597.1 | 74 | 44 | 1 | 15 |
| 2013 | 23.9 | 44.5 | 2.5 | 798.9 | 99 | 25 | 3 | 9 |
| 2014 | 24.34 | 45.0 | 4.3 | 534.1 | 72 | 30 | 6 | 8 |
| 2015 | 24.37 | 43.8 | 4.8 | 780.0 | 87 | 27 | 9 | 7 |
| 2016 | 25.07 | 42.9 | 5.3 | 817.6 | 86 | 23 | 5 | 2 |
| 2017 | 24.44 | 43.8 | 4.0 | 835.1 | 87 | 23 | 8 | 5 |
| 2018 | 24.14 | 42.8 | 3.9 | 713.3 | 97 | 22 | 2 | 5 |
| 2019 | 24.0 | 43.8 | 0.9 | 629.5 | 91 | 31 | 1 | 5 |

---

## 4. Seasonal Profile

| season | days | mean_temp_c | max_temp_c | min_temp_c | mean_diurnal_c | avg_seasonal_rain_mm | mean_humidity_pct | mean_wind_kmh | high_risk_days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Winter | 902 | 14.91 | 31.5 | 0.9 | 12.75 | 58.87 | 70.53 | 12.79 | 1 |
| Summer | 920 | 27.78 | 45.1 | 7.5 | 14.9 | 49.06 | 43.03 | 16.5 | 39 |
| Monsoon | 1220 | 29.71 | 45.0 | 19.2 | 8.03 | 613.64 | 72.23 | 14.68 | 41 |
| Post-Monsoon | 610 | 22.8 | 36.0 | 8.8 | 12.75 | 11.52 | 63.94 | 11.66 | 0 |

---

## 5. Predictive Weather Intelligence (Chronological Holdout: 2018–2019)

Models were trained strictly on **2010–2017** (`2,915` days) using lag, 7-day rolling, and cyclical day-of-year features, and evaluated out-of-sample on **2018–2019** (`730` days; test wet-day base rate = **25.8%**).

### Next-Day Maximum Temperature Regression
| Model | MAE (°C) | RMSE (°C) | R² |
| --- | --- | --- | --- |
| Ridge Regression | 0.947 | 1.28 | 0.9642 |
| HistGradientBoosting | 0.964 | 1.329 | 0.9614 |
| Random Forest | 0.973 | 1.324 | 0.9617 |
| Persistence Baseline (Yesterday = Today) | 1.014 | 1.378 | 0.9585 |

### Next-Day Rain Occurrence (`>= 1.0 mm`) Classification
| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Random Forest Classifier | 0.868 | 0.742 | 0.75 | 0.746 | 0.901 |
| Logistic Regression | 0.868 | 0.811 | 0.638 | 0.714 | 0.899 |
| HistGradientBoosting Classifier | 0.866 | 0.785 | 0.66 | 0.717 | 0.898 |
| Persistence Baseline (Rain Today -> Tomorrow) | 0.86 | 0.729 | 0.729 | 0.729 | nan |

---

*Generated reproducibly by `scripts/generate_deliverables.py` from `dataset/GreaterNoida_Weather_2010_2019.csv.csv`.*
