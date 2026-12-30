"""Climate trends, seasonal profiles, year-over-year overlays, and correlations."""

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
    SEASON_ORDER,
    compute_seasonal_summary,
)

metadata, full_df, _ = get_weather_bundle()
selected_years, selected_seasons = render_global_sidebar(full_df, metadata, show_filters=True)

st.caption(
    "Compare year-over-year daily weather trajectories, North India seasonal regimes, "
    "wind/humidity patterns, and inter-variable correlations."
)

filtered_df = full_df[
    full_df["year"].isin(selected_years) & full_df["season"].isin(selected_seasons)
].copy()

if filtered_df.empty:
    st.warning("Select at least one season to inspect climate trends.", icon=":material/warning:")
    st.stop()

# Year-over-year comparison selector
all_years = sorted(full_df["year"].unique().tolist())
compare_years = st.pills(
    "Years to overlay (day-of-year comparison)",
    options=all_years,
    default=[2010, 2015, 2019],
    selection_mode="multi",
    key="trends_compare_years",
)

metric_choice = st.segmented_control(
    "Overlay variable",
    options=[COL_TMEAN, COL_TMAX, COL_HUM, COL_WIND],
    default=COL_TMEAN,
    format_func=lambda c: {
        COL_TMEAN: "Mean temp (°C)",
        COL_TMAX: "Max temp (°C)",
        COL_HUM: "Humidity (%)",
        COL_WIND: "Max wind (km/h)",
    }[c],
    key="trends_overlay_metric",
)

with st.container(border=True):
    st.subheader("Year-over-year daily profile (7-day rolling smooth)", icon=":material/show_chart:")
    if not compare_years:
        st.info("Select one or more years above to overlay daily profiles.", icon=":material/info:")
    else:
        yoy_df = full_df[full_df["year"].isin(compare_years)].copy().sort_values(COL_TIME)
        selected_col = metric_choice or COL_TMEAN
        yoy_df["smoothed"] = (
            yoy_df.groupby("year")[selected_col]
            .transform(lambda s: s.rolling(7, min_periods=1).mean())
            .round(2)
        )
        # Break lines across excluded seasons instead of connecting gaps across months
        yoy_df.loc[~yoy_df["season"].isin(selected_seasons), "smoothed"] = None
        yoy_df["year_str"] = yoy_df["year"].astype(str)
        yoy_df["date_str"] = yoy_df[COL_TIME].dt.strftime("%Y-%m-%d")

        yoy_chart = (
            alt.Chart(yoy_df)
            .mark_line(strokeWidth=2.0)
            .encode(
                x=alt.X("day_of_year:Q", title="Day of year (1 = Jan 1, 365 = Dec 31)", scale=alt.Scale(domain=[1, 366])),
                y=alt.Y("smoothed:Q", title=selected_col, scale=alt.Scale(zero=False)),
                color=alt.Color("year_str:N", title="Year", legend=alt.Legend(orient="bottom")),
                tooltip=[
                    alt.Tooltip("date_str:N", title="Date"),
                    alt.Tooltip("season:N", title="Season"),
                    alt.Tooltip("smoothed:Q", title="7-day avg", format=".2f"),
                    alt.Tooltip(f"{selected_col}:Q", title="Daily value", format=".1f"),
                ],
            )
            .properties(height=330)
        )
        st.altair_chart(
            yoy_chart,
            alt=f"Year-over-year 7-day rolling average comparison of {selected_col}",
        )

# Seasonal breakdown + Summary Table
col_s1, col_s2 = st.columns([1.3, 1])

with col_s1.container(border=True, height="stretch"):
    st.subheader("Seasonal temperature distribution", icon=":material/thermostat:")
    season_box = (
        alt.Chart(filtered_df)
        .mark_boxplot(extent="min-max", size=42)
        .encode(
            x=alt.X("season:N", sort=SEASON_ORDER, title="Season"),
            y=alt.Y(f"{COL_TMEAN}:Q", title="Daily mean temperature (°C)"),
            color=alt.Color("season:N", sort=SEASON_ORDER, legend=None),
        )
        .properties(height=320)
    )
    st.altair_chart(
        season_box,
        alt="Boxplot comparing daily mean temperature distributions across Winter, Summer, Monsoon, and Post-Monsoon",
    )

with col_s2.container(border=True, height="stretch"):
    st.subheader("Seasonal summary metrics", icon=":material/table_chart:")
    seasonal_tbl = compute_seasonal_summary(filtered_df)
    st.dataframe(
        seasonal_tbl,
        hide_index=True,
        column_config={
            "season": "Season",
            "days": st.column_config.NumberColumn("Days", format="%d"),
            "mean_temp_c": st.column_config.NumberColumn("Mean (°C)", format="%.1f"),
            "max_temp_c": st.column_config.NumberColumn("Peak (°C)", format="%.1f"),
            "min_temp_c": st.column_config.NumberColumn("Min (°C)", format="%.1f"),
            "mean_diurnal_c": st.column_config.NumberColumn("Diurnal (°C)", format="%.1f"),
            "avg_seasonal_rain_mm": st.column_config.NumberColumn("Rain/yr (mm)", format="%.1f"),
            "mean_humidity_pct": st.column_config.NumberColumn("Humidity (%)", format="%.1f"),
            "mean_wind_kmh": None,
            "high_risk_days": st.column_config.NumberColumn("High risk", format="%d"),
        },
        alt="Seasonal climate metrics summary table",
    )

# Correlation Matrix + Humidity vs Diurnal Range scatter
col_c1, col_c2 = st.columns(2)

with col_c1.container(border=True, height="stretch"):
    st.subheader("Weather correlation matrix", icon=":material/analytics:")
    corr_map = {
        COL_TMEAN: "Mean Temp",
        COL_TMAX: "Max Temp",
        COL_TMIN: "Min Temp",
        "diurnal_range_c": "Diurnal Range",
        "heat_index_c": "Heat Index",
        COL_RAIN: "Rainfall",
        COL_HUM: "Humidity",
        COL_WIND: "Max Wind",
    }
    corr_mat = (
        filtered_df[list(corr_map.keys())]
        .rename(columns=corr_map)
        .corr()
        .round(2)
        .reset_index()
        .melt(id_vars="index", var_name="Var2", value_name="Correlation")
        .rename(columns={"index": "Var1"})
    )
    order_vars = list(corr_map.values())
    base_corr = alt.Chart(corr_mat).encode(
        x=alt.X("Var1:N", sort=order_vars, title=None),
        y=alt.Y("Var2:N", sort=order_vars, title=None),
    )
    rects = base_corr.mark_rect().encode(
        color=alt.Color(
            "Correlation:Q",
            scale=alt.Scale(scheme="redblue", domain=[-1, 1], reverse=True),
            title="r",
        ),
        tooltip=["Var1:N", "Var2:N", alt.Tooltip("Correlation:Q", format=".2f")],
    )
    labels = base_corr.mark_text(fontSize=11).encode(
        text=alt.Text("Correlation:Q", format=".2f"),
        color=alt.condition(
            "abs(datum.Correlation) > 0.55",
            alt.value("white"),
            alt.value("#0f172a"),
        ),
    )
    st.altair_chart(
        (rects + labels).properties(height=360),
        alt="Correlation heatmap across temperature, diurnal range, heat index, rainfall, humidity, and wind",
    )

with col_c2.container(border=True, height="stretch"):
    st.subheader("Humidity vs. diurnal temperature swing", icon=":material/water_drop:")
    sample_df = filtered_df if len(filtered_df) <= 1500 else filtered_df.sample(1500, random_state=42)
    scatter_chart = (
        alt.Chart(sample_df)
        .mark_circle(size=35, opacity=0.55)
        .encode(
            x=alt.X(f"{COL_HUM}:Q", title="Mean relative humidity (%)"),
            y=alt.Y("diurnal_range_c:Q", title="Diurnal temperature range (Tmax - Tmin, °C)"),
            color=alt.Color("season:N", sort=SEASON_ORDER, title="Season", legend=alt.Legend(orient="bottom")),
            tooltip=[
                alt.Tooltip(f"{COL_TIME}:T", title="Date"),
                alt.Tooltip("season:N", title="Season"),
                alt.Tooltip(f"{COL_HUM}:Q", title="Humidity (%)"),
                alt.Tooltip("diurnal_range_c:Q", title="Diurnal range (°C)"),
                alt.Tooltip(f"{COL_RAIN}:Q", title="Rain (mm)"),
            ],
        )
        .properties(height=360)
    )
    st.altair_chart(
        scatter_chart,
        alt="Scatter plot showing higher humidity suppresses daily diurnal temperature range",
    )
