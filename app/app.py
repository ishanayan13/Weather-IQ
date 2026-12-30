"""WeatherIQ multi-page Streamlit application entrypoint."""

import streamlit as st

st.set_page_config(
    page_title="WeatherIQ | Smart Weather Intelligence",
    page_icon=":material/sunny:",
    layout="wide",
)

page = st.navigation(
    [
        st.Page(
            "app_pages/overview.py",
            title="Climate overview",
            icon=":material/dashboard:",
            default=True,
            help=(
                "Executive climate summary for Greater Noida (2010-2019): key KPIs, "
                "annual temperature and rainfall trends, monthly climatology, and automated insights."
            ),
        ),
        st.Page(
            "app_pages/trends.py",
            title="Trends & correlations",
            icon=":material/analytics:",
            help=(
                "Explore seasonal profiles, year-over-year daily temperature overlays, "
                "humidity and wind patterns, and feature correlations."
            ),
        ),
        st.Page(
            "app_pages/extremes.py",
            title="Extremes & risk",
            icon=":material/warning:",
            help=(
                "Analyze composite weather risk scores, multi-hazard thresholds, "
                "consecutive heatwave and dry spells, and severe weather event logs."
            ),
        ),
        st.Page(
            "app_pages/intelligence.py",
            title="Predictive intelligence",
            icon=":material/query_stats:",
            help=(
                "Inspect chronological out-of-sample ML benchmarks (2018-2019) and simulate "
                "next-day temperature, rainfall probability, and risk tier."
            ),
        ),
        st.Page(
            "app_pages/explorer.py",
            title="Data & reports",
            icon=":material/table_chart:",
            help=(
                "Inspect data quality audits, filter and export daily observations, "
                "and browse saved visualization charts and analysis reports."
            ),
        ),
    ],
    position="top",
)

st.title(page.title, icon=page.icon)
page.run()
