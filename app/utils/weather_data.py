"""Data loading, enrichment, risk scoring, and climatology analytics for WeatherIQ."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

COL_TIME = "time"
COL_TMEAN = "temperature_2m_mean (°C)"
COL_TMAX = "temperature_2m_max (°C)"
COL_TMIN = "temperature_2m_min (°C)"
COL_PRECIP = "precipitation_sum (mm)"
COL_RAIN = "rain_sum (mm)"
COL_HUM = "relative_humidity_2m_mean (%)"
COL_WIND = "wind_speed_10m_max (km/h)"

NUMERIC_WEATHER_COLS = [
    COL_TMEAN,
    COL_TMAX,
    COL_TMIN,
    COL_PRECIP,
    COL_RAIN,
    COL_HUM,
    COL_WIND,
]

SEASON_ORDER = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
RISK_ORDER = ["Low Risk", "Moderate Risk", "High Risk"]

HEAT_THRESHOLD_C = 40.0
SEVERE_HEAT_THRESHOLD_C = 43.0
COLD_WAVE_MIN_C = 4.0
HEAVY_RAIN_THRESHOLD_MM = 25.0
VERY_HEAVY_RAIN_THRESHOLD_MM = 50.0
STRONG_WIND_THRESHOLD_KMH = 25.0
SEVERE_WIND_THRESHOLD_KMH = 30.0
WET_DAY_MM = 1.0

DEFAULT_STATION_METADATA: dict[str, Any] = {
    "location": "Greater Noida, Uttar Pradesh, India",
    "latitude": 28.50615,
    "longitude": 77.50853,
    "elevation_m": 207.0,
    "timezone": "GMT",
    "period": "2010-2019",
}


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def resolve_raw_dataset_path() -> Path:
    """Return the path to the raw Open-Meteo CSV dataset."""
    return get_project_root() / "dataset" / "GreaterNoida_Weather_2010_2019.csv.csv"


def resolve_final_dataset_path() -> Path:
    """Return the path to the enriched WeatherIQ final CSV dataset."""
    return get_project_root() / "dataset" / "WeatherIQ_Final_Analysis.csv.csv"


def load_raw_weather(path: Path | None = None) -> tuple[dict[str, Any], pd.DataFrame]:
    """Load station metadata and raw daily weather observations from Open-Meteo CSV."""
    csv_path = path or resolve_raw_dataset_path()
    meta_df = pd.read_csv(csv_path, nrows=1)
    metadata = DEFAULT_STATION_METADATA.copy()
    if not meta_df.empty:
        row = meta_df.iloc[0]
        metadata.update(
            {
                "latitude": float(row.get("latitude", metadata["latitude"])),
                "longitude": float(row.get("longitude", metadata["longitude"])),
                "elevation_m": float(row.get("elevation", metadata["elevation_m"])),
                "timezone": str(row.get("timezone", metadata["timezone"])),
            }
        )

    df = pd.read_csv(csv_path, skiprows=3)
    df[COL_TIME] = pd.to_datetime(df[COL_TIME])
    df = df.sort_values(COL_TIME).reset_index(drop=True)
    return metadata, df


def classify_season(month: int) -> str:
    """Map calendar month (1-12) to North India meteorological seasons."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def compute_heat_index_c(temp_c: pd.Series, rel_humidity: pd.Series) -> pd.Series:
    """Compute approximate Rothfusz Heat Index in °C (falls back to ambient temp below 27 °C)."""
    t_f = temp_c * 9.0 / 5.0 + 32.0
    rh = rel_humidity.clip(lower=0, upper=100)

    hi_f = (
        -42.379
        + 2.04901523 * t_f
        + 10.14333127 * rh
        - 0.22475541 * t_f * rh
        - 0.00683783 * (t_f**2)
        - 0.05481717 * (rh**2)
        + 0.00122874 * (t_f**2) * rh
        + 0.00085282 * t_f * (rh**2)
        - 0.00000199 * (t_f**2) * (rh**2)
    )
    hi_c = (hi_f - 32.0) * 5.0 / 9.0
    apply_mask = (temp_c >= 27.0) & (rh >= 40.0)
    return pd.Series(np.where(apply_mask, np.maximum(hi_c, temp_c), temp_c), index=temp_c.index).round(2)


def _format_hazard_tags(df: pd.DataFrame) -> list[str]:
    """Build semicolon-delimited hazard labels for each day."""
    tags_list: list[str] = []
    for row in df.itertuples(index=False):
        tags: list[str] = []
        if row.Severe_Heat:
            tags.append("Severe Heatwave (>=43°C)")
        elif row.Extreme_Heat:
            tags.append("Extreme Heat (>=40°C)")
        if row.Sultry_Heat:
            tags.append("Sultry Heat Stress")
        if row.Cold_Wave:
            tags.append("Cold Wave / Cold Day")
        if row.Very_Heavy_Rain:
            tags.append("Very Heavy Rain (>=50mm)")
        elif row.Heavy_Rain:
            tags.append("Heavy Rain (>=25mm)")
        if row.Severe_Wind:
            tags.append("Severe Gusts (>=30km/h)")
        elif row.Strong_Wind:
            tags.append("Strong Wind (>=25km/h)")
        tags_list.append("; ".join(tags) if tags else "Normal")
    return tags_list


def enrich_weather_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, derived thermal metrics, hazard flags, and composite risk scores."""
    df = raw_df.copy()
    df[COL_TIME] = pd.to_datetime(df[COL_TIME])
    df = df.sort_values(COL_TIME).reset_index(drop=True)

    df["month"] = df[COL_TIME].dt.month
    df["year"] = df[COL_TIME].dt.year
    df["month_name"] = df[COL_TIME].dt.strftime("%b")
    df["day_of_year"] = df[COL_TIME].dt.dayofyear
    df["season"] = df["month"].map(classify_season)
    df["diurnal_range_c"] = (df[COL_TMAX] - df[COL_TMIN]).round(2)
    df["heat_index_c"] = compute_heat_index_c(df[COL_TMAX], df[COL_HUM])
    df["is_wet_day"] = df[COL_RAIN] >= WET_DAY_MM

    # Operational hazard indicators
    df["Extreme_Heat"] = df[COL_TMAX] >= HEAT_THRESHOLD_C
    df["Severe_Heat"] = df[COL_TMAX] >= SEVERE_HEAT_THRESHOLD_C
    df["Heavy_Rain"] = df[COL_RAIN] >= HEAVY_RAIN_THRESHOLD_MM
    df["Very_Heavy_Rain"] = df[COL_RAIN] >= VERY_HEAVY_RAIN_THRESHOLD_MM
    df["Cold_Wave"] = (df[COL_TMIN] <= COLD_WAVE_MIN_C) | (
        (df[COL_TMIN] <= 5.0) & (df[COL_TMAX] <= 16.0)
    )
    df["Strong_Wind"] = df[COL_WIND] >= STRONG_WIND_THRESHOLD_KMH
    df["Severe_Wind"] = df[COL_WIND] >= SEVERE_WIND_THRESHOLD_KMH
    df["Sultry_Heat"] = (df[COL_TMAX] >= 38.0) & (df[COL_HUM] >= 60.0)

    # 95th-percentile statistical thresholds (for comparison with EDA notebook)
    p95_heat = float(df[COL_TMAX].quantile(0.95))
    p95_rain = float(df[COL_RAIN].quantile(0.95))
    df["Extreme_Heat_P95"] = df[COL_TMAX] > p95_heat
    df["Heavy_Rain_P95"] = df[COL_RAIN] > p95_rain

    # Composite daily Weather Risk Score (0 to 9 scale)
    score = np.zeros(len(df), dtype=int)
    score += np.where(df["Severe_Heat"], 3, np.where(df["Extreme_Heat"], 2, 0))
    score += np.where(df["Cold_Wave"], 2, 0)
    score += np.where(
        df["Very_Heavy_Rain"],
        3,
        np.where(df["Heavy_Rain"], 2, np.where(df[COL_RAIN] >= 15.0, 1, 0)),
    )
    score += np.where(df["Severe_Wind"], 2, np.where(df["Strong_Wind"], 1, 0))
    score += np.where(df["Sultry_Heat"], 1, 0)

    df["Risk_Score"] = score
    df["Weather_Risk"] = np.where(
        score >= 3,
        "High Risk",
        np.where(score >= 1, "Moderate Risk", "Low Risk"),
    )
    df["Triggered_Hazards"] = _format_hazard_tags(df)
    return df


def compute_yearly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate annual climate metrics and hazard counts by year."""
    summary = (
        df.groupby("year", as_index=False)
        .agg(
            days=(COL_TIME, "count"),
            mean_temp_c=(COL_TMEAN, "mean"),
            max_temp_c=(COL_TMAX, "max"),
            min_temp_c=(COL_TMIN, "min"),
            mean_diurnal_c=("diurnal_range_c", "mean"),
            total_rain_mm=(COL_RAIN, "sum"),
            wet_days=("is_wet_day", "sum"),
            mean_humidity_pct=(COL_HUM, "mean"),
            mean_wind_kmh=(COL_WIND, "mean"),
            max_wind_kmh=(COL_WIND, "max"),
            extreme_heat_days=("Extreme_Heat", "sum"),
            severe_heat_days=("Severe_Heat", "sum"),
            heavy_rain_days=("Heavy_Rain", "sum"),
            cold_wave_days=("Cold_Wave", "sum"),
            strong_wind_days=("Strong_Wind", "sum"),
            high_risk_days=("Weather_Risk", lambda s: int((s == "High Risk").sum())),
            moderate_risk_days=("Weather_Risk", lambda s: int((s == "Moderate Risk").sum())),
        )
        .sort_values("year")
        .reset_index(drop=True)
    )
    for col in ("mean_temp_c", "mean_diurnal_c", "total_rain_mm", "mean_humidity_pct", "mean_wind_kmh"):
        summary[col] = summary[col].round(2)
    return summary


def compute_monthly_climatology(df: pd.DataFrame) -> pd.DataFrame:
    """Compute average monthly climatology across the selected years."""
    n_years = max(1, df["year"].nunique())
    monthly = (
        df.groupby(["month", "month_name"], as_index=False)
        .agg(
            mean_temp_c=(COL_TMEAN, "mean"),
            mean_max_temp_c=(COL_TMAX, "mean"),
            mean_min_temp_c=(COL_TMIN, "mean"),
            record_max_temp_c=(COL_TMAX, "max"),
            record_min_temp_c=(COL_TMIN, "min"),
            avg_monthly_rain_mm=(COL_RAIN, lambda s: float(s.sum()) / n_years),
            avg_wet_days=("is_wet_day", lambda s: float(s.sum()) / n_years),
            mean_humidity_pct=(COL_HUM, "mean"),
            mean_wind_kmh=(COL_WIND, "mean"),
            extreme_heat_days=("Extreme_Heat", "sum"),
            heavy_rain_days=("Heavy_Rain", "sum"),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    for col in (
        "mean_temp_c",
        "mean_max_temp_c",
        "mean_min_temp_c",
        "avg_monthly_rain_mm",
        "avg_wet_days",
        "mean_humidity_pct",
        "mean_wind_kmh",
    ):
        monthly[col] = monthly[col].round(2)
    return monthly


def compute_seasonal_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate climate statistics across North India meteorological seasons."""
    n_years = max(1, df["year"].nunique())
    seasonal = (
        df.groupby("season", as_index=False)
        .agg(
            days=(COL_TIME, "count"),
            mean_temp_c=(COL_TMEAN, "mean"),
            max_temp_c=(COL_TMAX, "max"),
            min_temp_c=(COL_TMIN, "min"),
            mean_diurnal_c=("diurnal_range_c", "mean"),
            avg_seasonal_rain_mm=(COL_RAIN, lambda s: float(s.sum()) / n_years),
            mean_humidity_pct=(COL_HUM, "mean"),
            mean_wind_kmh=(COL_WIND, "mean"),
            high_risk_days=("Weather_Risk", lambda s: int((s == "High Risk").sum())),
        )
    )
    seasonal["season"] = pd.Categorical(seasonal["season"], categories=SEASON_ORDER, ordered=True)
    seasonal = seasonal.sort_values("season").reset_index(drop=True)
    for col in ("mean_temp_c", "mean_diurnal_c", "avg_seasonal_rain_mm", "mean_humidity_pct", "mean_wind_kmh"):
        seasonal[col] = seasonal[col].round(2)
    return seasonal


def _longest_streak(dates: pd.Series, mask: pd.Series) -> dict[str, Any]:
    """Return length and start/end dates of the longest consecutive True run in mask."""
    best_len = 0
    best_start = None
    best_end = None
    cur_len = 0
    cur_start = None

    for dt, flag in zip(dates, mask):
        if bool(flag):
            if cur_len == 0:
                cur_start = dt
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_start = cur_start
                best_end = dt
        else:
            cur_len = 0
            cur_start = None

    return {
        "length_days": int(best_len),
        "start_date": best_start.strftime("%Y-%m-%d") if best_start is not None else None,
        "end_date": best_end.strftime("%Y-%m-%d") if best_end is not None else None,
    }


def compute_streaks(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Calculate longest consecutive streaks for heatwaves, dry spells, and wet spells."""
    ordered = df.sort_values(COL_TIME).reset_index(drop=True)
    dates = ordered[COL_TIME]
    return {
        "heatwave_40c": _longest_streak(dates, ordered[COL_TMAX] >= 40.0),
        "severe_heat_43c": _longest_streak(dates, ordered[COL_TMAX] >= 43.0),
        "dry_spell": _longest_streak(dates, ordered[COL_RAIN] < WET_DAY_MM),
        "wet_spell": _longest_streak(dates, ordered[COL_RAIN] >= WET_DAY_MM),
        "high_risk": _longest_streak(dates, ordered["Weather_Risk"] == "High Risk"),
    }


def compute_warming_trend(yearly_df: pd.DataFrame) -> dict[str, float]:
    """Fit ordinary least squares trend on annual mean temperature (°C per decade)."""
    if len(yearly_df) < 2:
        return {"slope_per_year": 0.0, "slope_per_decade": 0.0, "r_value": 0.0, "p_value": 1.0}
    res = stats.linregress(yearly_df["year"].astype(float), yearly_df["mean_temp_c"].astype(float))
    return {
        "slope_per_year": float(round(res.slope, 4)),
        "slope_per_decade": float(round(res.slope * 10.0, 3)),
        "r_value": float(round(res.rvalue, 4)),
        "p_value": float(round(res.pvalue, 4)),
    }


def audit_data_quality(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Run data integrity checks on the raw daily weather table."""
    df = raw_df.copy()
    df[COL_TIME] = pd.to_datetime(df[COL_TIME])
    expected_days = len(pd.date_range(df[COL_TIME].min(), df[COL_TIME].max(), freq="D"))
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "start_date": df[COL_TIME].min().strftime("%Y-%m-%d"),
        "end_date": df[COL_TIME].max().strftime("%Y-%m-%d"),
        "expected_calendar_days": int(expected_days),
        "missing_calendar_days": int(expected_days - len(df)),
        "null_cells": int(df.isna().sum().sum()),
        "duplicate_dates": int(df[COL_TIME].duplicated().sum()),
        "precip_equals_rain": bool((df[COL_PRECIP] == df[COL_RAIN]).all()),
    }
