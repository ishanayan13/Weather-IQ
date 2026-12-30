"""Data explorer, quality audit, and saved visualizations/reports viewer."""

from pathlib import Path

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
    get_project_root,
)

metadata, full_df, quality = get_weather_bundle()
selected_years, selected_seasons = render_global_sidebar(full_df, metadata, show_filters=True)

st.caption(
    "Verify data integrity, filter and export daily observations, "
    "and inspect saved analytical charts and markdown reports."
)

filtered_df = full_df[
    full_df["year"].isin(selected_years) & full_df["season"].isin(selected_seasons)
].copy()

if filtered_df.empty:
    st.warning("Select at least one season to explore records.", icon=":material/warning:")
    st.stop()

tab_data, tab_audit, tab_artifacts = st.tabs(
    [
        ":material/table_chart: Dataset explorer",
        ":material/check_circle: Data quality audit",
        ":material/description: Saved reports & charts",
    ],
    key="explorer_tabs",
    on_change="rerun",
)

if tab_data.open:
    with tab_data:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            risk_filter = st.pills(
                "Risk filter",
                options=RISK_ORDER,
                default=RISK_ORDER,
                selection_mode="multi",
                key="explorer_risk_pills",
            )
            min_rain_filter = st.number_input(
                "Minimum rainfall (mm)",
                min_value=0.0,
                max_value=140.0,
                value=0.0,
                step=5.0,
                key="explorer_min_rain",
            )
            min_temp_filter = st.number_input(
                "Minimum max-temp (°C)",
                min_value=0.0,
                max_value=46.0,
                value=0.0,
                step=2.0,
                key="explorer_min_temp",
            )

        view_df = filtered_df[
            filtered_df["Weather_Risk"].isin(risk_filter or [])
            & (filtered_df[COL_RAIN] >= min_rain_filter)
            & (filtered_df[COL_TMAX] >= min_temp_filter)
        ].copy()

        display_cols = [
            COL_TIME,
            "season",
            COL_TMEAN,
            COL_TMAX,
            COL_TMIN,
            "diurnal_range_c",
            "heat_index_c",
            COL_RAIN,
            COL_HUM,
            COL_WIND,
            "Risk_Score",
            "Weather_Risk",
            "Triggered_Hazards",
        ]

        st.dataframe(
            view_df[display_cols],
            hide_index=True,
            column_config={
                COL_TIME: st.column_config.DateColumn("Date", format="YYYY-MM-DD", pinned=True),
                "season": "Season",
                COL_TMEAN: st.column_config.NumberColumn("Mean (°C)", format="%.1f"),
                COL_TMAX: st.column_config.NumberColumn("Max (°C)", format="%.1f"),
                COL_TMIN: st.column_config.NumberColumn("Min (°C)", format="%.1f"),
                "diurnal_range_c": st.column_config.NumberColumn("Diurnal (°C)", format="%.1f"),
                "heat_index_c": st.column_config.NumberColumn("Heat Index (°C)", format="%.1f"),
                COL_RAIN: st.column_config.NumberColumn("Rain (mm)", format="%.1f"),
                COL_HUM: st.column_config.NumberColumn("Humidity (%)", format="%d%%"),
                COL_WIND: st.column_config.NumberColumn("Max Wind (km/h)", format="%.1f"),
                "Risk_Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=6, format="%d"),
                "Weather_Risk": "Risk Tier",
                "Triggered_Hazards": "Triggered Hazards",
            },
            alt="Filtered daily historical weather observations for Greater Noida",
        )

        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.caption(f"Showing **{len(view_df):,}** of **{len(filtered_df):,}** records in the active window.")
            st.download_button(
                "Download filtered CSV",
                data=view_df.to_csv(index=False).encode("utf-8"),
                file_name=f"WeatherIQ_{min(selected_years)}_{max(selected_years)}.csv",
                mime="text/csv",
                icon=":material/download:",
                key="explorer_download_csv",
            )

if tab_audit.open:
    with tab_audit:
        c1, c2 = st.columns(2)
        with c1.container(border=True, height="stretch"):
            st.subheader("Raw dataset integrity checks", icon=":material/check_circle:")
            st.table(
                {
                    "Source file": "`dataset/GreaterNoida_Weather_2010_2019.csv.csv`",
                    "Observation span": f"`{quality['start_date']}` to `{quality['end_date']}`",
                    "Total records": f"**{quality['rows']:,}** days (expected {quality['expected_calendar_days']:,})",
                    "Missing calendar days": ":green-badge[0 days]" if quality["missing_calendar_days"] == 0 else f":red-badge[{quality['missing_calendar_days']}]",
                    "Missing cell values": ":green-badge[0 nulls]" if quality["null_cells"] == 0 else f":red-badge[{quality['null_cells']}]",
                    "Duplicate dates": ":green-badge[0 duplicates]" if quality["duplicate_dates"] == 0 else f":red-badge[{quality['duplicate_dates']}]",
                    "Precipitation vs. rain": (
                        "Identical across all 3,652 days (no solid snowfall recorded)"
                        if quality["precip_equals_rain"]
                        else "Differs on selected days"
                    ),
                },
                border="horizontal",
                width="stretch",
                alt="Data quality audit summary for the raw Greater Noida weather dataset",
            )

        with c2.container(border=True, height="stretch"):
            st.subheader("Descriptive statistics (filtered selection)", icon=":material/analytics:")
            desc_cols = [
                COL_TMEAN,
                COL_TMAX,
                COL_TMIN,
                "diurnal_range_c",
                "heat_index_c",
                COL_RAIN,
                COL_HUM,
                COL_WIND,
            ]
            stats_df = filtered_df[desc_cols].describe().T.round(2).reset_index()
            stats_df = stats_df.rename(columns={"index": "Metric"})
            st.dataframe(
                stats_df,
                hide_index=True,
                alt="Descriptive statistics for weather features in the active filter",
            )

if tab_artifacts.open:
    with tab_artifacts:
        root_dir: Path = get_project_root()
        report_path = root_dir / "reports" / "WeatherIQ_Analysis_Report.md"
        vis_dir = root_dir / "visualizations"

        if report_path.exists():
            report_text = report_path.read_text(encoding="utf-8")
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.subheader("Generated climate analysis report", icon=":material/description:")
                st.download_button(
                    "Download report (.md)",
                    data=report_text.encode("utf-8"),
                    file_name="WeatherIQ_Analysis_Report.md",
                    mime="text/markdown",
                    icon=":material/download:",
                    key="download_report_md",
                )
            report_exp = st.expander(
                "Read full WeatherIQ Analysis Report",
                key="explorer_report_exp",
                on_change="rerun",
            )
            if report_exp.open:
                with report_exp:
                    st.markdown(report_text)
        else:
            st.info("Run `python scripts/generate_deliverables.py` to generate the markdown report.")

        st.subheader("Saved publication charts", icon=":material/image:")
        chart_files = sorted(vis_dir.glob("*.png")) if vis_dir.exists() else []
        if chart_files:
            with st.grid(2, gap="medium"):
                for img_path in chart_files:
                    with st.container(border=True):
                        caption = img_path.stem.replace("_", " ").title()
                        st.image(
                            str(img_path),
                            caption=caption,
                            alt=f"Saved weather visualization: {caption}",
                        )
        else:
            st.info("No saved charts found in `visualizations/`. Run `python scripts/generate_deliverables.py`.")
