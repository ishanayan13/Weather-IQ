"""Extreme weather detection, multi-hazard composite risk scoring, and streak explorer."""

import altair as alt
import pandas as pd
import streamlit as st

from utils.cached_data import get_weather_bundle, render_global_sidebar
from utils.weather_data import (
    COL_HUM,
    COL_RAIN,
    COL_TIME,
    COL_TMAX,
    COL_TMIN,
    COL_WIND,
    RISK_ORDER,
    compute_streaks,
    compute_yearly_summary,
)

metadata, full_df, _ = get_weather_bundle()
selected_years, selected_seasons = render_global_sidebar(full_df, metadata, show_filters=True)

st.caption(
    "Detect heatwaves, cold waves, heavy rainfall, strong gusts, multi-day hazard streaks, "
    "and daily composite Weather Risk tiers."
)

filtered_df = full_df[
    full_df["year"].isin(selected_years) & full_df["season"].isin(selected_seasons)
].copy()

if filtered_df.empty:
    st.warning("Select at least one season to inspect extreme events.", icon=":material/warning:")
    st.stop()

streaks = compute_streaks(filtered_df)
yearly = compute_yearly_summary(filtered_df)

heat_days = int(filtered_df["Extreme_Heat"].sum())
severe_heat_days = int(filtered_df["Severe_Heat"].sum())
heavy_rain_days = int(filtered_df["Heavy_Rain"].sum())
cold_wave_days = int(filtered_df["Cold_Wave"].sum())
strong_wind_days = int(filtered_df["Strong_Wind"].sum())
high_risk_days = int((filtered_df["Weather_Risk"] == "High Risk").sum())

with st.grid(4, gap="medium"):
    st.metric(
        "Extreme heat days (>=40°C)",
        f"{heat_days:,}",
        delta=f"{severe_heat_days} severe (>=43°C)",
        delta_color="off",
        delta_description=f"Longest streak: {streaks['heatwave_40c']['length_days']}d",
        icon=":material/sunny:",
        border=True,
        height="stretch",
    )
    st.metric(
        "Heavy rain days (>=25mm)",
        f"{heavy_rain_days:,}",
        delta=f"{int(filtered_df['Very_Heavy_Rain'].sum())} very heavy (>=50mm)",
        delta_color="off",
        delta_description=f"Longest dry spell: {streaks['dry_spell']['length_days']}d",
        icon=":material/rainy:",
        border=True,
        height="stretch",
    )
    st.metric(
        "Cold wave / cold days",
        f"{cold_wave_days:,}",
        delta=f"{strong_wind_days} strong wind days (>=25km/h)",
        delta_color="off",
        delta_description="Min <=4°C or Tmin<=5 & Tmax<=16°C",
        icon=":material/air:",
        border=True,
        height="stretch",
    )
    st.metric(
        "High risk days (score >=3)",
        f"{high_risk_days:,}",
        delta=f"{(high_risk_days / len(filtered_df) * 100):.2f}% of days",
        delta_color="off",
        delta_description=f"Moderate risk: {int((filtered_df['Weather_Risk'] == 'Moderate Risk').sum()):,} days",
        icon=":material/warning:",
        border=True,
        height="stretch",
    )

st.space("small")

# Hazard timeline + Risk distribution by month
c1, c2 = st.columns([1.4, 1])

with c1.container(border=True, height="stretch"):
    st.subheader("Annual hazard frequency", icon=":material/bar_chart:")
    hazard_long = yearly.melt(
        id_vars="year",
        value_vars=["extreme_heat_days", "heavy_rain_days", "cold_wave_days", "strong_wind_days"],
        var_name="Hazard",
        value_name="Days",
    )
    hazard_long["Hazard"] = hazard_long["Hazard"].map(
        {
            "extreme_heat_days": "Extreme Heat (>=40°C)",
            "heavy_rain_days": "Heavy Rain (>=25mm)",
            "cold_wave_days": "Cold Wave (<=4°C / Cold Day)",
            "strong_wind_days": "Strong Wind (>=25km/h)",
        }
    )
    hazard_long["year_str"] = hazard_long["year"].astype(str)

    hazard_chart = (
        alt.Chart(hazard_long)
        .mark_bar()
        .encode(
            x=alt.X("year_str:N", title="Year"),
            y=alt.Y("Days:Q", title="Number of hazard days"),
            color=alt.Color(
                "Hazard:N",
                scale=alt.Scale(
                    domain=[
                        "Extreme Heat (>=40°C)",
                        "Heavy Rain (>=25mm)",
                        "Cold Wave (<=4°C / Cold Day)",
                        "Strong Wind (>=25km/h)",
                    ],
                    range=["#dc2626", "#2563eb", "#0284c7", "#7c3aed"],
                ),
                legend=alt.Legend(orient="bottom"),
            ),
            xOffset="Hazard:N",
            tooltip=["year_str:N", "Hazard:N", "Days:Q"],
        )
        .properties(height=320)
    )
    st.altair_chart(
        hazard_chart,
        alt="Grouped bar chart comparing annual counts of extreme heat, heavy rain, cold wave, and strong wind days",
    )

with c2.container(border=True, height="stretch"):
    st.subheader("Elevated risk days by month", icon=":material/calendar_month:")
    elevated_m = (
        filtered_df[filtered_df["Weather_Risk"] != "Low Risk"]
        .groupby(["month", "month_name", "Weather_Risk"], as_index=False)
        .size()
        .rename(columns={"size": "Days"})
        .sort_values("month")
    )
    if elevated_m.empty:
        st.info("No Moderate or High risk days in the current filter.")
    else:
        month_order = (
            filtered_df[["month", "month_name"]]
            .drop_duplicates()
            .sort_values("month")["month_name"]
            .tolist()
        )
        risk_m_chart = (
            alt.Chart(elevated_m)
            .mark_bar()
            .encode(
                x=alt.X("month_name:N", sort=month_order, title="Month"),
                y=alt.Y("Days:Q", title="Elevated risk days"),
                color=alt.Color(
                    "Weather_Risk:N",
                    scale=alt.Scale(domain=["Moderate Risk", "High Risk"], range=["#f59e0b", "#dc2626"]),
                    title="Risk tier",
                    legend=alt.Legend(orient="bottom"),
                ),
                tooltip=["month_name:N", "Weather_Risk:N", "Days:Q"],
            )
            .properties(height=320)
        )
        st.altair_chart(
            risk_m_chart,
            alt="Stacked bar chart of Moderate and High Weather Risk days across calendar months",
        )

# Streaks & Methodology Expander
with st.container(border=True):
    st.subheader("Longest consecutive weather streaks", icon=":material/bolt:")
    streak_rows = [
        {
            "Streak type": "Extreme Heatwave (Tmax >= 40°C)",
            "Duration (days)": streaks["heatwave_40c"]["length_days"],
            "Start date": streaks["heatwave_40c"]["start_date"] or "—",
            "End date": streaks["heatwave_40c"]["end_date"] or "—",
        },
        {
            "Streak type": "Severe Heatwave (Tmax >= 43°C)",
            "Duration (days)": streaks["severe_heat_43c"]["length_days"],
            "Start date": streaks["severe_heat_43c"]["start_date"] or "—",
            "End date": streaks["severe_heat_43c"]["end_date"] or "—",
        },
        {
            "Streak type": "Dry Spell (Rainfall < 1.0 mm)",
            "Duration (days)": streaks["dry_spell"]["length_days"],
            "Start date": streaks["dry_spell"]["start_date"] or "—",
            "End date": streaks["dry_spell"]["end_date"] or "—",
        },
        {
            "Streak type": "Wet Spell (Rainfall >= 1.0 mm)",
            "Duration (days)": streaks["wet_spell"]["length_days"],
            "Start date": streaks["wet_spell"]["start_date"] or "—",
            "End date": streaks["wet_spell"]["end_date"] or "—",
        },
        {
            "Streak type": "High Risk Streak (Risk Score >= 3)",
            "Duration (days)": streaks["high_risk"]["length_days"],
            "Start date": streaks["high_risk"]["start_date"] or "—",
            "End date": streaks["high_risk"]["end_date"] or "—",
        },
    ]
    st.dataframe(
        pd.DataFrame(streak_rows),
        hide_index=True,
        alt="Table of longest consecutive heatwave, dry spell, wet spell, and high-risk streaks",
    )

method_exp = st.expander(
    "Composite risk scoring & 95th-percentile comparison",
    icon=":material/info:",
    key="extremes_method_exp",
    on_change="rerun",
)
if method_exp.open:
    with method_exp:
        p95_heat_cnt = int(filtered_df["Extreme_Heat_P95"].sum())
        p95_rain_cnt = int(filtered_df["Heavy_Rain_P95"].sum())
        st.markdown(
            f"""
WeatherIQ scores each day from `0` to `9` across five hazard dimensions:
- **Heat:** `Tmax >= 43 °C` (+3), `40–42.9 °C` (+2), or sultry heat `Tmax >= 38 °C & Humidity >= 60%` (+1)
- **Cold:** `Tmin <= 4 °C` or (`Tmin <= 5 °C & Tmax <= 16 °C`) (+2)
- **Rain:** `>= 50 mm` (+3), `25–49.9 mm` (+2), `15–24.9 mm` (+1)
- **Wind:** `>= 30 km/h` (+2), `25–29.9 km/h` (+1)

Days with score `>= 3` are **High Risk**, `1–2` are **Moderate Risk**, and `0` are **Low Risk**.
For comparison against the raw 95th-percentile EDA definitions (`Tmax > 41.1 °C` and `Rain > 11.7 mm`), the current filter contains **{p95_heat_cnt:,}** 95th-percentile heat days and **{p95_rain_cnt:,}** 95th-percentile rain days.
            """
        )

# High / Moderate Risk Event Log
with st.container(border=True):
    st.subheader("Severe & elevated risk event catalog", icon=":material/table_chart:")
    tier_choice = st.segmented_control(
        "Filter event log by risk tier",
        options=["High Risk only", "Moderate + High Risk"],
        default="High Risk only",
        key="extremes_tier_filter",
    )
    if tier_choice == "Moderate + High Risk":
        events_df = filtered_df[filtered_df["Weather_Risk"].isin(["Moderate Risk", "High Risk"])].copy()
    else:
        events_df = filtered_df[filtered_df["Weather_Risk"] == "High Risk"].copy()

    if events_df.empty:
        st.success("No matching risk events found in the selected period.", icon=":material/check_circle:")
    else:
        events_df = events_df.sort_values(["Risk_Score", COL_TIME], ascending=[False, True]).copy()
        events_df["Hazard_Tags"] = events_df["Triggered_Hazards"].apply(
            lambda s: [item.strip() for item in str(s).split(";") if item.strip()]
        )
        all_hazard_options = sorted(
            {tag for tags in events_df["Hazard_Tags"] for tag in tags}
        )
        show_cols = [
            COL_TIME,
            "season",
            COL_TMAX,
            COL_TMIN,
            "heat_index_c",
            COL_RAIN,
            COL_HUM,
            COL_WIND,
            "Risk_Score",
            "Weather_Risk",
            "Hazard_Tags",
        ]
        st.dataframe(
            events_df[show_cols],
            hide_index=True,
            column_config={
                COL_TIME: st.column_config.DateColumn("Date", format="YYYY-MM-DD", pinned=True),
                "season": "Season",
                COL_TMAX: st.column_config.NumberColumn("Max (°C)", format="%.1f"),
                COL_TMIN: st.column_config.NumberColumn("Min (°C)", format="%.1f"),
                "heat_index_c": st.column_config.NumberColumn("Heat Index (°C)", format="%.1f"),
                COL_RAIN: st.column_config.NumberColumn("Rain (mm)", format="%.1f"),
                COL_HUM: st.column_config.NumberColumn("Humidity (%)", format="%d%%"),
                COL_WIND: st.column_config.NumberColumn("Max Wind (km/h)", format="%.1f"),
                "Risk_Score": st.column_config.ProgressColumn(
                    "Risk Score",
                    min_value=0,
                    max_value=6,
                    format="%d",
                    color="auto-inverse",
                ),
                "Weather_Risk": "Risk Tier",
                "Hazard_Tags": st.column_config.MultiselectColumn(
                    "Triggered Hazards",
                    options=all_hazard_options,
                    color="auto",
                ),
            },
            alt="Catalog of elevated and high-risk weather days with triggered hazard badges",
        )
