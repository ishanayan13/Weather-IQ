"""Executive overview & multi-year KPIs page."""

import altair as alt
import pandas as pd
import streamlit as st

from utils.cached_data import get_weather_bundle, render_global_sidebar
from utils.weather_data import (
    COL_HUM,
    COL_RAIN,
    COL_TIME,
    COL_TMAX,
    COL_TMEAN,
    COL_TMIN,
    COL_WIND,
    RISK_ORDER,
    compute_monthly_climatology,
    compute_warming_trend,
    compute_yearly_summary,
)

metadata, full_df, _ = get_weather_bundle()
selected_years, selected_seasons = render_global_sidebar(full_df, metadata, show_filters=True)

st.caption(
    "Historical weather intelligence and climate analytics for Greater Noida, India (2010–2019)."
)

filtered_df = full_df[
    full_df["year"].isin(selected_years) & full_df["season"].isin(selected_seasons)
].copy()

if filtered_df.empty:
    st.warning("Select at least one season to display climate metrics.", icon=":material/warning:")
    st.stop()

baseline_df = full_df[full_df["season"].isin(selected_seasons)]
yearly_filtered = compute_yearly_summary(filtered_df)
monthly_filtered = compute_monthly_climatology(filtered_df)
trend_stats = compute_warming_trend(yearly_filtered)

# Baseline comparison calculations
mean_temp = float(filtered_df[COL_TMEAN].mean())
base_mean_temp = float(baseline_df[COL_TMEAN].mean())
temp_diff = round(mean_temp - base_mean_temp, 2)

peak_max_temp = float(filtered_df[COL_TMAX].max())
peak_max_date = filtered_df.loc[filtered_df[COL_TMAX].idxmax(), COL_TIME].strftime("%Y-%m-%d")

lowest_min_temp = float(filtered_df[COL_TMIN].min())
lowest_min_date = filtered_df.loc[filtered_df[COL_TMIN].idxmin(), COL_TIME].strftime("%Y-%m-%d")

n_years = max(1, len(selected_years))
avg_annual_rain = float(filtered_df[COL_RAIN].sum()) / n_years
base_annual_rain = float(baseline_df[COL_RAIN].sum()) / max(1, baseline_df["year"].nunique())
rain_diff_pct = (
    round(((avg_annual_rain - base_annual_rain) / base_annual_rain) * 100.0, 1)
    if base_annual_rain > 0
    else 0.0
)

mean_humidity = float(filtered_df[COL_HUM].mean())
high_risk_count = int((filtered_df["Weather_Risk"] == "High Risk").sum())

# Monthly sparklines for KPI cards
monthly_spark = (
    filtered_df.assign(ym=filtered_df[COL_TIME].dt.to_period("M").dt.to_timestamp())
    .groupby("ym", as_index=False)
    .agg(
        mean_t=(COL_TMEAN, "mean"),
        max_t=(COL_TMAX, "max"),
        rain=(COL_RAIN, "sum"),
        hum=(COL_HUM, "mean"),
    )
    .sort_values("ym")
)

with st.grid(4, gap="medium"):
    st.metric(
        "Mean temperature",
        f"{mean_temp:.1f} °C",
        delta=f"{temp_diff:+.2f} °C" if temp_diff != 0 else 0,
        delta_description="vs. 10-yr baseline",
        delta_color="inverse",
        icon=":material/thermostat:",
        chart_data=monthly_spark["mean_t"].tolist(),
        chart_type="line",
        border=True,
        height="stretch",
    )
    st.metric(
        "Peak temperature",
        f"{peak_max_temp:.1f} °C",
        delta=f"{lowest_min_temp:.1f} °C min",
        delta_color="off",
        delta_description=f"Peak on {peak_max_date}",
        icon=":material/sunny:",
        chart_data=monthly_spark["max_t"].tolist(),
        chart_type="area",
        border=True,
        height="stretch",
    )
    st.metric(
        "Annual rainfall (avg)",
        f"{avg_annual_rain:,.0f} mm",
        delta=f"{rain_diff_pct:+.1f}%" if rain_diff_pct != 0 else 0,
        delta_description="vs. 10-yr baseline",
        icon=":material/rainy:",
        chart_data=monthly_spark["rain"].tolist(),
        chart_type="bar",
        border=True,
        height="stretch",
    )
    st.metric(
        "Mean humidity",
        f"{mean_humidity:.1f}%",
        delta=f"{high_risk_count} high-risk days",
        delta_color="off",
        delta_description=f"Coldest: {lowest_min_temp:.1f}°C ({lowest_min_date})",
        icon=":material/water_drop:",
        chart_data=monthly_spark["hum"].tolist(),
        chart_type="line",
        border=True,
        height="stretch",
    )

st.space("small")

# Primary visual row: Annual temperature & rainfall trends + Risk mix
col_left, col_right = st.columns([2, 1])

with col_left.container(border=True, height="stretch"):
    st.subheader("Annual temperature and rainfall trajectory", icon=":material/monitoring:")
    yearly_plot = yearly_filtered.copy()
    yearly_plot["year_str"] = yearly_plot["year"].astype(str)

    base_year = alt.Chart(yearly_plot).encode(x=alt.X("year_str:N", title="Year"))
    rain_bars = base_year.mark_bar(opacity=0.35, color="#38bdf8").encode(
        y=alt.Y("total_rain_mm:Q", title="Total rainfall (mm)"),
        tooltip=[
            alt.Tooltip("year_str:N", title="Year"),
            alt.Tooltip("total_rain_mm:Q", title="Rainfall (mm)", format=",.1f"),
            alt.Tooltip("wet_days:Q", title="Wet days (>=1mm)"),
        ],
    )
    temp_line = base_year.mark_line(point=True, strokeWidth=2.5, color="#dc2626").encode(
        y=alt.Y("mean_temp_c:Q", title="Mean temperature (°C)", scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("year_str:N", title="Year"),
            alt.Tooltip("mean_temp_c:Q", title="Mean temp (°C)", format=".2f"),
            alt.Tooltip("max_temp_c:Q", title="Peak max (°C)", format=".1f"),
            alt.Tooltip("min_temp_c:Q", title="Lowest min (°C)", format=".1f"),
        ],
    )
    dual_annual = alt.layer(rain_bars, temp_line).resolve_scale(y="independent").properties(height=320)
    st.altair_chart(
        dual_annual,
        alt="Annual mean temperature line overlaid on total annual rainfall bars from 2010 to 2019",
    )

with col_right.container(border=True, height="stretch"):
    st.subheader("Weather risk breakdown", icon=":material/warning:")
    risk_counts = (
        filtered_df["Weather_Risk"]
        .value_counts()
        .reindex(RISK_ORDER, fill_value=0)
        .reset_index()
    )
    risk_counts.columns = ["Weather_Risk", "Days"]
    risk_counts["Share (%)"] = (risk_counts["Days"] / len(filtered_df) * 100.0).round(2)

    risk_chart = (
        alt.Chart(risk_counts)
        .mark_arc(innerRadius=55)
        .encode(
            theta=alt.Theta("Days:Q"),
            color=alt.Color(
                "Weather_Risk:N",
                title="Risk tier",
                scale=alt.Scale(
                    domain=RISK_ORDER,
                    range=["#10b981", "#f59e0b", "#ef4444"],
                ),
                legend=alt.Legend(orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("Weather_Risk:N", title="Risk Tier"),
                alt.Tooltip("Days:Q", title="Days", format=","),
                alt.Tooltip("Share (%):Q", title="Share (%)", format=".2f"),
            ],
        )
        .properties(height=320)
    )
    st.altair_chart(
        risk_chart,
        alt="Donut chart showing Low, Moderate, and High Weather Risk day proportions",
    )

# Monthly Climatology chart
with st.container(border=True):
    st.subheader("Monthly climatology envelope (temperature & rainfall)", icon=":material/calendar_month:")
    monthly_plot = monthly_filtered.copy()

    base_m = alt.Chart(monthly_plot).encode(
        x=alt.X("month_name:N", sort=monthly_plot["month_name"].tolist(), title="Month")
    )
    rain_m = base_m.mark_bar(opacity=0.35, color="#0284c7").encode(
        y=alt.Y("avg_monthly_rain_mm:Q", title="Avg monthly rainfall (mm)"),
        tooltip=[
            alt.Tooltip("month_name:N", title="Month"),
            alt.Tooltip("avg_monthly_rain_mm:Q", title="Avg rainfall (mm)", format=".1f"),
            alt.Tooltip("avg_wet_days:Q", title="Avg wet days", format=".1f"),
        ],
    )
    band_m = base_m.mark_area(opacity=0.22, color="#f97316").encode(
        y=alt.Y("mean_min_temp_c:Q", title="Temperature (°C)"),
        y2="mean_max_temp_c:Q",
    )
    line_m = base_m.mark_line(point=True, strokeWidth=2.5, color="#dc2626").encode(
        y=alt.Y("mean_temp_c:Q", title="Temperature (°C)"),
        tooltip=[
            alt.Tooltip("month_name:N", title="Month"),
            alt.Tooltip("mean_temp_c:Q", title="Mean temp (°C)", format=".2f"),
            alt.Tooltip("mean_max_temp_c:Q", title="Mean max (°C)", format=".2f"),
            alt.Tooltip("mean_min_temp_c:Q", title="Mean min (°C)", format=".2f"),
            alt.Tooltip("mean_humidity_pct:Q", title="Mean humidity (%)", format=".1f"),
        ],
    )
    climatology_chart = (
        alt.layer(rain_m, alt.layer(band_m, line_m))
        .resolve_scale(y="independent")
        .properties(height=330)
    )
    st.altair_chart(
        climatology_chart,
        alt="Monthly average rainfall bars with mean temperature line and min-max temperature envelope",
    )

# Automated Data-Driven Insights
with st.container(border=True):
    st.subheader("Key takeaways for selected window", icon=":material/info:")
    wettest_row = filtered_df.loc[filtered_df[COL_RAIN].idxmax()]
    windiest_row = filtered_df.loc[filtered_df[COL_WIND].idxmax()]
    total_rain_period = float(filtered_df[COL_RAIN].sum())
    monsoon_rain = float(filtered_df.loc[filtered_df["season"] == "Monsoon", COL_RAIN].sum())
    monsoon_pct = (monsoon_rain / total_rain_period * 100.0) if total_rain_period > 0 else 0.0

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"- **Selected records:** `{len(filtered_df):,}` days across `{len(selected_years)}` year(s)\n"
            f"- **Temperature span:** `{lowest_min_temp:.1f} °C` to `{peak_max_temp:.1f} °C`\n"
            f"- **Linear temp trend:** `{trend_stats['slope_per_decade']:+.2f} °C/decade` (`p={trend_stats['p_value']:.2f}`)"
        )
    with c2:
        st.markdown(
            f"- **Cumulative rainfall:** `{total_rain_period:,.1f} mm`\n"
            f"- **Monsoon concentration:** `{monsoon_pct:.1f}%` of selected rainfall\n"
            f"- **Wettest single day:** `{wettest_row[COL_RAIN]:.1f} mm` on `{wettest_row[COL_TIME]:%Y-%m-%d}`"
        )
    with c3:
        st.markdown(
            f"- **Peak wind gust:** `{windiest_row[COL_WIND]:.1f} km/h` on `{windiest_row[COL_TIME]:%Y-%m-%d}`\n"
            f"- **Mean wind speed:** `{filtered_df[COL_WIND].mean():.1f} km/h`\n"
            f"- **Elevated risk days:** `{int((filtered_df['Weather_Risk'] != 'Low Risk').sum()):,}` Moderate/High risk days"
        )
