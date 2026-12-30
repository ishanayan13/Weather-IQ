"""Cached Streamlit data loaders and shared filter helpers for WeatherIQ."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from utils.forecasting import train_and_evaluate_models
from utils.weather_data import (
    SEASON_ORDER,
    audit_data_quality,
    enrich_weather_data,
    load_raw_weather,
)


@st.cache_data(show_spinner="Loading Greater Noida climate dataset...")
def get_weather_bundle() -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Load station metadata, enriched weather data, and quality audit metrics."""
    metadata, raw_df = load_raw_weather()
    quality = audit_data_quality(raw_df)
    enriched_df = enrich_weather_data(raw_df)
    return metadata, enriched_df, quality


@st.cache_resource(show_spinner="Training weather intelligence models...")
def get_ml_bundle() -> dict[str, Any]:
    """Train and cache chronological ML benchmarks and predictors."""
    _, raw_df = load_raw_weather()
    enriched_df = enrich_weather_data(raw_df)
    return train_and_evaluate_models(enriched_df, split_year=2018)


def render_global_sidebar(
    df: pd.DataFrame,
    metadata: dict[str, Any],
    *,
    show_filters: bool = True,
) -> tuple[list[int], list[str]]:
    """Render shared sidebar metadata and optional year/season filters."""
    all_years = sorted(df["year"].unique().tolist())

    with st.sidebar:
        if show_filters:
            st.subheader("Global filters", icon=":material/tune:")
            selected_range = st.slider(
                "Year range",
                min_value=int(all_years[0]),
                max_value=int(all_years[-1]),
                value=(int(all_years[0]), int(all_years[-1])),
                key="global_year_range",
            )
            selected_years = [y for y in all_years if selected_range[0] <= y <= selected_range[1]]

            selected_seasons = st.pills(
                "Seasons",
                options=SEASON_ORDER,
                default=SEASON_ORDER,
                selection_mode="multi",
                key="global_seasons",
            )
            if not selected_seasons:
                selected_seasons = []
        else:
            selected_years = all_years
            selected_seasons = SEASON_ORDER

        st.space("small")
        st.caption(
            f"**Station:** {metadata['location']}\n\n"
            f"**Coordinates:** {metadata['latitude']:.4f}°N, {metadata['longitude']:.4f}°E\n\n"
            f"**Elevation:** {metadata['elevation_m']:.0f} m · **Records:** {len(df):,} days"
        )

    return selected_years, list(selected_seasons)
