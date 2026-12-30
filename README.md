<<<<<<< HEAD
# WeatherIQ — Smart Weather Intelligence & Analytics

Historical weather intelligence, composite hazard risk scoring, and chronological machine learning forecasting for **Greater Noida, Uttar Pradesh, India** (`28.50615°N, 77.50853°E`, `207 m` elevation) covering **3,652 consecutive daily records (2010–2019)**.

## Project Structure

```text
weatheriq/
├── app/
│   ├── .streamlit/config.toml        # Dual-mode (light/dark) Streamlit theme & chart palettes
│   ├── app.py                        # Multi-page Streamlit router (st.navigation)
│   ├── app_pages/
│   │   ├── overview.py               # Climate overview, KPI cards, annual/monthly trajectories
│   │   ├── trends.py                 # Year-over-year overlays, seasonal profiles, correlations
│   │   ├── extremes.py               # Multi-hazard composite risk, streaks & severe event catalog
│   │   ├── intelligence.py           # Chronological 2018–2019 ML benchmarks & forecast simulator
│   │   └── explorer.py               # Filterable dataset explorer, data audit, report & chart viewer
│   └── utils/
│       ├── weather_data.py           # Data loading, enrichment, risk scoring, climatology & streaks
│       ├── forecasting.py            # Chronological ML models & next-day simulator
│       └── cached_data.py            # @st.cache_data / @st.cache_resource wrappers & sidebar
├── dataset/
│   ├── GreaterNoida_Weather_2010_2019.csv.csv   # Raw Open-Meteo daily historical dataset
│   └── WeatherIQ_Final_Analysis.csv.csv         # Enriched analysis dataset (29 columns)
├── notebook/
│   └── weatheriq_analysiss.ipynb     # Reproducible EDA, risk scoring, and ML benchmark notebook
├── reports/
│   ├── WeatherIQ_Analysis_Report.md  # Full 2010–2019 climate & ML findings report
│   ├── yearly_summary_2010_2019.csv
│   ├── monthly_climatology.csv
│   ├── seasonal_summary.csv
│   ├── extreme_weather_events.csv
│   ├── ml_regression_benchmarks.csv
│   └── ml_classification_benchmarks.csv
├── scripts/
│   └── generate_deliverables.py      # Reproducibly generates dataset, charts, CSVs, and report
├── tests/
│   └── test_weatheriq.py             # Unit + Streamlit AppTest integration tests
├── visualizations/                   # 7 publication-grade PNG charts (180 DPI)
└── requirements.txt
```

## Key Features & Findings

- **Complete Data Integrity:** `3,652` consecutive daily records (`2010-01-01` to `2019-12-31`) with `0` missing values, `0` missing calendar days, and `0` duplicates.
- **Climate Highlights:**
  - Mean temperature: **24.41 °C** (extremes from **0.9 °C** on `2019-12-30` to **45.1 °C** on `2010-05-26`).
  - Total 10-year rainfall: **7,330.9 mm** (**83.7%** concentrated in the June–September Monsoon season; peak single-day rainfall **134.3 mm** on `2016-07-16`).
  - Longest heatwave (`Tmax >= 40 °C`): **22 consecutive days** (`2012-06-10` to `2012-07-01`).
  - Longest dry spell (`Rain < 1 mm`): **103 consecutive days** (`2011-09-19` to `2011-12-30`).
- **Composite Multi-Hazard Risk Model:** Replaces uncalibrated single-threshold rules with a 0–9 daily risk score spanning Severe/Extreme Heat, Sultry Heat Stress, Cold Wave/Cold Day, Rainfall Intensity, and Wind Gusts (`85.54%` Low Risk, `12.24%` Moderate Risk, `2.22%` High Risk).
- **Chronological ML Forecasting (Trained 2010–2017, Evaluated Out-of-Sample 2018–2019):**
  - **Next-Day Max Temperature:** Ridge Regression achieves **MAE = 0.947 °C**, **RMSE = 1.280 °C**, **R² = 0.9642** (outperforming the persistence baseline MAE of `1.014 °C`).
  - **Next-Day Rain Occurrence (`>= 1.0 mm`):** Random Forest Classifier achieves **ROC-AUC = 0.901**, **Accuracy = 86.8%**, **F1 = 0.746**.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Interactive Dashboard

```bash
streamlit run app/app.py
```

### 3. Regenerate Reports, Charts & Enriched Dataset

```bash
python scripts/generate_deliverables.py
```

### 4. Run Automated Tests

```bash
python -m unittest discover -s tests -v
```
=======
# WeatherIQ – Smart Weather Intelligence & Analytics

## Project Overview
WeatherIQ is a weather analytics application developed using Python and Streamlit. It analyzes historical weather data of Greater Noida from 2010 to 2019.

## Objectives
- Analyze historical weather patterns.
- Understand temperature and rainfall trends.
- Study humidity and wind speed.
- Identify extreme heat conditions.
- Present insights through interactive visualizations.

## Technologies Used
- Python
- Pandas
- Streamlit
- Plotly
- Jupyter Notebook

## Dataset
Historical Greater Noida weather data (2010–2019).

## Key Features
- Climate overview dashboard.
- Temperature analysis.
- Rainfall analysis.
- Humidity analysis.
- Wind speed analysis.
- Extreme heat detection.

## How to Run

1. Clone this repository.
2. Install dependencies:
   `pip install -r requirements.txt`
3. Run the application:
   `streamlit run app/app.py`

## Project Type
Data Analytics | Python | Streamlit
>>>>>>> 7a7f044273ccdd21255ec9ec355bc8c6f91fb1ad
