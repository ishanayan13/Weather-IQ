"""Generate enriched dataset, visualizations, summary CSVs, and analysis report for WeatherIQ."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parents[1]
APP_DIR = ROOT_DIR / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils.forecasting import train_and_evaluate_models  # noqa: E402
from utils.weather_data import (  # noqa: E402
    COL_HUM,
    COL_RAIN,
    COL_TIME,
    COL_TMAX,
    COL_TMEAN,
    COL_TMIN,
    COL_WIND,
    RISK_ORDER,
    SEASON_ORDER,
    audit_data_quality,
    compute_monthly_climatology,
    compute_seasonal_summary,
    compute_streaks,
    compute_warming_trend,
    compute_yearly_summary,
    enrich_weather_data,
    load_raw_weather,
    resolve_final_dataset_path,
)

VIS_DIR = ROOT_DIR / "visualizations"
REPORTS_DIR = ROOT_DIR / "reports"

sns.set_theme(style="whitegrid", context="notebook")


def _save_fig(fig: plt.Figure, filename: str) -> None:
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = VIS_DIR / filename
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_visualizations(
    df: pd.DataFrame,
    yearly: pd.DataFrame,
    monthly: pd.DataFrame,
    trend: dict[str, float],
    ml_bundle: dict[str, object],
) -> None:
    """Create all 7 publication-grade weather analytics visualizations."""
    # 1. Monthly Climatology (Dual axis: Temperature range + Monthly Avg Rainfall)
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(monthly))
    ax1.bar(x, monthly["avg_monthly_rain_mm"], width=0.55, color="#93c5fd", alpha=0.85, label="Avg Monthly Rainfall (mm)")
    ax1.set_ylabel("Rainfall (mm)", color="#1d4ed8", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#1d4ed8")
    ax1.set_xticks(x)
    ax1.set_xticklabels(monthly["month_name"])

    ax2 = ax1.twinx()
    ax2.fill_between(x, monthly["mean_min_temp_c"], monthly["mean_max_temp_c"], color="#fb923c", alpha=0.18, label="Mean Min–Max Envelope")
    ax2.plot(x, monthly["mean_temp_c"], color="#dc2626", marker="o", linewidth=2.3, label="Mean Temperature (°C)")
    ax2.plot(x, monthly["mean_max_temp_c"], color="#9a3412", linestyle="--", linewidth=1.3, label="Mean Max Temp (°C)")
    ax2.plot(x, monthly["mean_min_temp_c"], color="#0284c7", linestyle="--", linewidth=1.3, label="Mean Min Temp (°C)")
    ax2.set_ylabel("Temperature (°C)", color="#b91c1c", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#b91c1c")
    ax2.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=9)
    ax1.set_title("Greater Noida Monthly Climatology (2010–2019 Average)", fontsize=13, fontweight="bold", pad=12)
    _save_fig(fig, "01_monthly_climatology.png")

    # 2. Annual Temperature Trend & Annual Rainfall
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    years = yearly["year"].to_numpy()
    mean_t = yearly["mean_temp_c"].to_numpy()
    ax_top.plot(years, mean_t, marker="o", color="#dc2626", linewidth=2.2, label="Annual Mean Temp (°C)")
    coeffs = np.polyfit(years, mean_t, 1)
    ax_top.plot(
        years,
        np.polyval(coeffs, years),
        linestyle="--",
        color="#334155",
        linewidth=1.5,
        label=f"Linear Trend ({trend['slope_per_decade']:+.2f} °C/decade, p={trend['p_value']:.2f})",
    )
    ax_top.set_ylabel("Mean Temp (°C)", fontweight="bold")
    ax_top.set_title("Annual Temperature Trend & Total Rainfall (2010–2019)", fontsize=13, fontweight="bold", pad=10)
    ax_top.legend(loc="upper right", frameon=True)

    ax_bot.bar(years, yearly["total_rain_mm"], color="#2563eb", alpha=0.85, width=0.6)
    ax_bot.axhline(yearly["total_rain_mm"].mean(), color="#0f172a", linestyle=":", linewidth=1.3, label=f"10-Yr Mean ({yearly['total_rain_mm'].mean():.0f} mm)")
    ax_bot.set_ylabel("Total Rainfall (mm)", fontweight="bold")
    ax_bot.set_xlabel("Year", fontweight="bold")
    ax_bot.set_xticks(years)
    ax_bot.legend(loc="upper right", frameon=True)
    _save_fig(fig, "02_annual_temperature_trend.png")

    # 3. Seasonal Distribution (Temperature & Humidity)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(data=df, x="season", y=COL_TMEAN, order=SEASON_ORDER, hue="season", legend=False, palette="YlOrRd", ax=axes[0])
    axes[0].set_title("Daily Mean Temperature by Season", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Season")
    axes[0].set_ylabel("Mean Temperature (°C)")

    sns.boxplot(data=df, x="season", y=COL_HUM, order=SEASON_ORDER, hue="season", legend=False, palette="Blues", ax=axes[1])
    axes[1].set_title("Daily Relative Humidity by Season", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Season")
    axes[1].set_ylabel("Relative Humidity (%)")
    fig.suptitle("Greater Noida Seasonal Climate Profiles (2010–2019)", fontsize=13, fontweight="bold", y=1.02)
    _save_fig(fig, "03_seasonal_distribution.png")

    # 4. Weather Correlation Heatmap
    corr_cols = [COL_TMEAN, COL_TMAX, COL_TMIN, "diurnal_range_c", "heat_index_c", COL_RAIN, COL_HUM, COL_WIND]
    rename_map = {
        COL_TMEAN: "Mean Temp",
        COL_TMAX: "Max Temp",
        COL_TMIN: "Min Temp",
        "diurnal_range_c": "Diurnal Range",
        "heat_index_c": "Heat Index",
        COL_RAIN: "Rainfall",
        COL_HUM: "Humidity",
        COL_WIND: "Max Wind",
    }
    corr = df[corr_cols].rename(columns=rename_map).corr()
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Weather Variables Correlation Matrix (2010–2019)", fontsize=13, fontweight="bold", pad=12)
    _save_fig(fig, "04_correlation_heatmap.png")

    # 5. Extreme Weather Timeline by Year
    fig, ax = plt.subplots(figsize=(11, 5.2))
    hazard_df = yearly.set_index("year")[
        ["extreme_heat_days", "cold_wave_days", "heavy_rain_days", "strong_wind_days"]
    ].rename(
        columns={
            "extreme_heat_days": "Extreme Heat (>=40°C)",
            "cold_wave_days": "Cold Wave (<=4°C / Cold Day)",
            "heavy_rain_days": "Heavy Rain (>=25mm)",
            "strong_wind_days": "Strong Wind (>=25km/h)",
        }
    )
    hazard_df.plot(
        kind="bar",
        ax=ax,
        color=["#dc2626", "#0284c7", "#2563eb", "#7c3aed"],
        width=0.75,
    )
    ax.set_title("Annual Extreme Weather Event Days (2010–2019)", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Year", fontweight="bold")
    ax.set_ylabel("Number of Days", fontweight="bold")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(frameon=True)
    _save_fig(fig, "05_extreme_weather_timeline.png")

    # 6. Weather Risk Distribution & Monthly High-Risk Share
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    risk_counts = df["Weather_Risk"].value_counts().reindex(RISK_ORDER, fill_value=0)
    bars = ax1.bar(risk_counts.index, risk_counts.values, color=["#16a34a", "#f59e0b", "#dc2626"], width=0.55)
    for bar, count in zip(bars, risk_counts.values):
        pct = 100.0 * count / len(df)
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 40, f"{count}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9.5)
    ax1.set_ylim(0, risk_counts.max() * 1.18)
    ax1.set_title("Composite Daily Weather Risk Distribution", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Days (2010–2019)")

    monthly_risk = df.groupby(["month", "month_name", "Weather_Risk"]).size().unstack(fill_value=0).reindex(columns=RISK_ORDER, fill_value=0).reset_index()
    ax2.bar(monthly_risk["month_name"], monthly_risk["Moderate Risk"], color="#f59e0b", label="Moderate Risk")
    ax2.bar(monthly_risk["month_name"], monthly_risk["High Risk"], bottom=monthly_risk["Moderate Risk"], color="#dc2626", label="High Risk")
    ax2.set_title("Elevated Weather Risk Days by Calendar Month", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Days across 10 Years")
    ax2.legend(frameon=True)
    _save_fig(fig, "06_weather_risk_distribution.png")

    # 7. ML Holdout Evaluation (2018–2019)
    holdout: pd.DataFrame = ml_bundle["holdout_predictions"]  # type: ignore[assignment]
    roc_df: pd.DataFrame = ml_bundle["roc_curves"]  # type: ignore[assignment]
    reg_metrics: pd.DataFrame = ml_bundle["reg_metrics"]  # type: ignore[assignment]
    best_row = reg_metrics.iloc[0]

    fig, (ax_sc, ax_roc) = plt.subplots(1, 2, figsize=(12.2, 5))
    ax_sc.scatter(holdout["actual_max_temp_c"], holdout["predicted_max_temp_c"], alpha=0.45, s=18, color="#2563eb", edgecolors="none")
    lims = [min(holdout["actual_max_temp_c"].min(), holdout["predicted_max_temp_c"].min()) - 1, max(holdout["actual_max_temp_c"].max(), holdout["predicted_max_temp_c"].max()) + 1]
    ax_sc.plot(lims, lims, "--", color="#dc2626", linewidth=1.5, label="Perfect Prediction (y = x)")
    ax_sc.set_xlim(lims)
    ax_sc.set_ylim(lims)
    ax_sc.set_xlabel("Actual Next-Day Max Temp (°C)")
    ax_sc.set_ylabel("Predicted Next-Day Max Temp (°C)")
    ax_sc.set_title(
        f"Next-Day Max Temp ({ml_bundle['best_reg_name']})\nHoldout 2018–2019: MAE={best_row['MAE (°C)']}°C, R²={best_row['R²']}",
        fontsize=11,
        fontweight="bold",
    )
    ax_sc.legend(frameon=True)

    for model_label, grp in roc_df.groupby("Model"):
        ax_roc.plot(grp["fpr"], grp["tpr"], linewidth=1.9, label=model_label)
    ax_roc.plot([0, 1], [0, 1], "--", color="#64748b", linewidth=1.2, label="Random Chance (AUC 0.500)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("Next-Day Rain (>=1 mm) ROC Curves (2018–2019)", fontsize=11, fontweight="bold")
    ax_roc.legend(loc="lower right", frameon=True, fontsize=8.5)
    _save_fig(fig, "07_ml_forecast_evaluation.png")


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    """Render a small DataFrame as a clean GitHub-flavored markdown table without extra deps."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in df.itertuples(index=False):
        cells = [str(val) for val in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def generate_reports(
    metadata: dict[str, object],
    quality: dict[str, object],
    df: pd.DataFrame,
    yearly: pd.DataFrame,
    monthly: pd.DataFrame,
    seasonal: pd.DataFrame,
    streaks: dict[str, dict[str, object]],
    trend: dict[str, float],
    ml_bundle: dict[str, object],
) -> None:
    """Write summary CSVs and the WeatherIQ Markdown Climate Analysis Report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    yearly.to_csv(REPORTS_DIR / "yearly_summary_2010_2019.csv", index=False)
    monthly.to_csv(REPORTS_DIR / "monthly_climatology.csv", index=False)
    seasonal.to_csv(REPORTS_DIR / "seasonal_summary.csv", index=False)

    elevated = df[df["Weather_Risk"] != "Low Risk"][
        [
            COL_TIME,
            COL_TMEAN,
            COL_TMAX,
            COL_TMIN,
            COL_RAIN,
            COL_HUM,
            COL_WIND,
            "heat_index_c",
            "Risk_Score",
            "Weather_Risk",
            "Triggered_Hazards",
        ]
    ].sort_values(["Risk_Score", COL_TIME], ascending=[False, True])
    elevated.to_csv(REPORTS_DIR / "extreme_weather_events.csv", index=False)

    reg_metrics: pd.DataFrame = ml_bundle["reg_metrics"]  # type: ignore[assignment]
    clf_metrics: pd.DataFrame = ml_bundle["clf_metrics"]  # type: ignore[assignment]
    reg_metrics.to_csv(REPORTS_DIR / "ml_regression_benchmarks.csv", index=False)
    clf_metrics.to_csv(REPORTS_DIR / "ml_classification_benchmarks.csv", index=False)

    hottest = df.loc[df[COL_TMAX].idxmax()]
    coldest = df.loc[df[COL_TMIN].idxmin()]
    wettest = df.loc[df[COL_RAIN].idxmax()]
    windiest = df.loc[df[COL_WIND].idxmax()]
    wettest_year = yearly.loc[yearly["total_rain_mm"].idxmax()]
    driest_year = yearly.loc[yearly["total_rain_mm"].idxmin()]
    warmest_year = yearly.loc[yearly["mean_temp_c"].idxmax()]
    coolest_year = yearly.loc[yearly["mean_temp_c"].idxmin()]

    monsoon_share = (
        100.0 * df[df["season"] == "Monsoon"][COL_RAIN].sum() / df[COL_RAIN].sum()
    )
    risk_counts = df["Weather_Risk"].value_counts().reindex(RISK_ORDER, fill_value=0)

    report = f"""# WeatherIQ Climate & Risk Analysis Report (2010–2019)

**Station:** {metadata['location']} (`{metadata['latitude']}°N, {metadata['longitude']}°E`, `{metadata['elevation_m']} m` elevation)  
**Observation Window:** `{quality['start_date']}` to `{quality['end_date']}` (**{quality['rows']:,}** consecutive daily records, **{quality['null_cells']}** missing cells, **{quality['duplicate_dates']}** duplicate dates)

---

## 1. Executive Summary

- **Thermal Profile:** Mean daily temperature averaged **{df[COL_TMEAN].mean():.2f} °C** across the decade, spanning an extreme low of **{coldest[COL_TMIN]:.1f} °C** (`{coldest[COL_TIME]:%Y-%m-%d}`) to an extreme peak of **{hottest[COL_TMAX]:.1f} °C** (`{hottest[COL_TIME]:%Y-%m-%d}`).
- **Warmest & Coolest Years:** **{int(warmest_year['year'])}** was the warmest year (**{warmest_year['mean_temp_c']:.2f} °C** mean, **{int(warmest_year['extreme_heat_days'])}** days ≥ 40 °C), whereas **{int(coolest_year['year'])}** was the coolest (**{coolest_year['mean_temp_c']:.2f} °C** mean). Across the 10-year window, the linear annual trend is **{trend['slope_per_decade']:+.2f} °C/decade** (`p = {trend['p_value']:.2f}`, not statistically significant over a single 10-year span due to inter-annual monsoon variability).
- **Precipitation & Monsoon Concentration:** Cumulative 10-year rainfall totaled **{df[COL_RAIN].sum():,.1f} mm** (mean **{yearly['total_rain_mm'].mean():.1f} mm/year**). **{monsoon_share:.1f}%** of all rainfall occurred during the June–September Monsoon season. **{int(wettest_year['year'])}** was the wettest year (**{wettest_year['total_rain_mm']:.1f} mm**) and **{int(driest_year['year'])}** was the driest (**{driest_year['total_rain_mm']:.1f} mm**). Single-day peak rainfall reached **{wettest[COL_RAIN]:.1f} mm** on `{wettest[COL_TIME]:%Y-%m-%d}`.
- **Wind & Humidity:** Mean relative humidity was **{df[COL_HUM].mean():.1f}%** (driest in May at **{monthly.loc[monthly['month']==5, 'mean_humidity_pct'].iloc[0]:.1f}%**, highest in August at **{monthly.loc[monthly['month']==8, 'mean_humidity_pct'].iloc[0]:.1f}%**). Maximum daily wind speed averaged **{df[COL_WIND].mean():.1f} km/h**, peaking at **{windiest[COL_WIND]:.1f} km/h** on `{windiest[COL_TIME]:%Y-%m-%d}`.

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

- **Low Risk (Score 0):** **{risk_counts['Low Risk']:,}** days (**{100.0 * risk_counts['Low Risk'] / len(df):.2f}%**)
- **Moderate Risk (Score 1–2):** **{risk_counts['Moderate Risk']:,}** days (**{100.0 * risk_counts['Moderate Risk'] / len(df):.2f}%**)
- **High Risk (Score ≥ 3):** **{risk_counts['High Risk']:,}** days (**{100.0 * risk_counts['High Risk'] / len(df):.2f}%**)

### Notable Multi-Day Streaks (2010–2019)
- **Longest Heatwave (`Tmax >= 40 °C`):** **{streaks['heatwave_40c']['length_days']} consecutive days** (`{streaks['heatwave_40c']['start_date']}` to `{streaks['heatwave_40c']['end_date']}`)
- **Longest Severe Heatwave (`Tmax >= 43 °C`):** **{streaks['severe_heat_43c']['length_days']} consecutive days** (`{streaks['severe_heat_43c']['start_date']}` to `{streaks['severe_heat_43c']['end_date']}`)
- **Longest Dry Spell (`Rain < 1 mm`):** **{streaks['dry_spell']['length_days']} consecutive days** (`{streaks['dry_spell']['start_date']}` to `{streaks['dry_spell']['end_date']}`)
- **Longest Wet Spell (`Rain >= 1 mm`):** **{streaks['wet_spell']['length_days']} consecutive days** (`{streaks['wet_spell']['start_date']}` to `{streaks['wet_spell']['end_date']}`)

---

## 3. Annual Summary (2010–2019)

{_df_to_markdown_table(yearly[['year', 'mean_temp_c', 'max_temp_c', 'min_temp_c', 'total_rain_mm', 'wet_days', 'extreme_heat_days', 'heavy_rain_days', 'high_risk_days']])}

---

## 4. Seasonal Profile

{_df_to_markdown_table(seasonal)}

---

## 5. Predictive Weather Intelligence (Chronological Holdout: 2018–2019)

Models were trained strictly on **2010–2017** (`{ml_bundle['train_rows']:,}` days) using lag, 7-day rolling, and cyclical day-of-year features, and evaluated out-of-sample on **2018–2019** (`{ml_bundle['test_rows']:,}` days; test wet-day base rate = **{100.0 * ml_bundle['test_wet_rate']:.1f}%**).

### Next-Day Maximum Temperature Regression
{_df_to_markdown_table(reg_metrics)}

### Next-Day Rain Occurrence (`>= 1.0 mm`) Classification
{_df_to_markdown_table(clf_metrics)}

---

*Generated reproducibly by `scripts/generate_deliverables.py` from `dataset/GreaterNoida_Weather_2010_2019.csv.csv`.*
"""
    (REPORTS_DIR / "WeatherIQ_Analysis_Report.md").write_text(report, encoding="utf-8")


def main() -> None:
    metadata, raw_df = load_raw_weather()
    quality = audit_data_quality(raw_df)
    enriched_df = enrich_weather_data(raw_df)

    # Save enriched final analysis dataset
    out_csv = resolve_final_dataset_path()
    enriched_df.to_csv(out_csv, index=False)

    yearly = compute_yearly_summary(enriched_df)
    monthly = compute_monthly_climatology(enriched_df)
    seasonal = compute_seasonal_summary(enriched_df)
    streaks = compute_streaks(enriched_df)
    trend = compute_warming_trend(yearly)
    ml_bundle = train_and_evaluate_models(enriched_df, split_year=2018)

    generate_visualizations(enriched_df, yearly, monthly, trend, ml_bundle)
    generate_reports(metadata, quality, enriched_df, yearly, monthly, seasonal, streaks, trend, ml_bundle)

    print(f"Saved enriched dataset: {out_csv} ({len(enriched_df)} rows, {enriched_df.shape[1]} cols)")
    print(f"Saved 7 charts in: {VIS_DIR}")
    print(f"Saved report and summary CSVs in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
