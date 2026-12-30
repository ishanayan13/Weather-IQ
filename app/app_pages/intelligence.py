"""Predictive weather intelligence (chronological ML benchmarks & interactive simulator)."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from utils.cached_data import get_ml_bundle, get_weather_bundle, render_global_sidebar
from utils.forecasting import FEATURE_COLUMNS, predict_next_day
from utils.weather_data import (
    COL_HUM,
    COL_RAIN,
    COL_TIME,
    COL_TMAX,
    COL_TMEAN,
    COL_TMIN,
    COL_WIND,
)

metadata, full_df, _ = get_weather_bundle()
render_global_sidebar(full_df, metadata, show_filters=False)

st.caption(
    "Chronological out-of-sample evaluation (trained on 2010–2017, tested on 2018–2019) "
    "with an interactive next-day temperature and rainfall probability simulator."
)

ml_bundle = get_ml_bundle()
reg_metrics: pd.DataFrame = ml_bundle["reg_metrics"]
clf_metrics: pd.DataFrame = ml_bundle["clf_metrics"]
holdout_df: pd.DataFrame = ml_bundle["holdout_predictions"].copy()
holdout_df["date"] = pd.to_datetime(holdout_df["date"])
roc_df: pd.DataFrame = ml_bundle["roc_curves"]
feat_imp: pd.DataFrame = ml_bundle["feature_importance"]
supervised_df: pd.DataFrame = ml_bundle["supervised_df"]

best_reg_row = reg_metrics.iloc[0]
best_clf_row = clf_metrics.iloc[0]

with st.grid(4, gap="medium"):
    st.metric(
        "Best max-temp model",
        str(best_reg_row["Model"]),
        delta=f"MAE {best_reg_row['MAE (°C)']:.3f} °C",
        delta_color="off",
        delta_description=f"R² = {best_reg_row['R²']:.4f} (2018–2019)",
        icon=":material/thermostat:",
        border=True,
        height="stretch",
    )
    st.metric(
        "Best rain classifier",
        str(best_clf_row["Model"]).replace(" Classifier", ""),
        delta=f"ROC-AUC {best_clf_row['ROC-AUC']:.3f}",
        delta_color="off",
        delta_description=f"Acc {best_clf_row['Accuracy']:.1%} · F1 {best_clf_row['F1 Score']:.3f}",
        icon=":material/rainy:",
        border=True,
        height="stretch",
    )
    st.metric(
        "Training window",
        f"{ml_bundle['train_rows']:,} days",
        delta="2010–2017",
        delta_color="off",
        delta_description="Strict chronological train split",
        icon=":material/calendar_month:",
        border=True,
        height="stretch",
    )
    st.metric(
        "Holdout evaluation",
        f"{ml_bundle['test_rows']:,} days",
        delta=f"{ml_bundle['test_wet_rate']:.1%} wet days",
        delta_color="off",
        delta_description="Out-of-sample 2018–2019",
        icon=":material/query_stats:",
        border=True,
        height="stretch",
    )

st.space("small")

# Interactive Simulator + Benchmark Tabs
tab_sim, tab_eval, tab_feat = st.tabs(
    [
        ":material/tune: Next-day forecast simulator",
        ":material/monitoring: Holdout benchmarks (2018–2019)",
        ":material/bar_chart: Feature drivers",
    ],
    key="intel_tabs",
    on_change="rerun",
)

if tab_sim.open:
    with tab_sim:
        st.caption(
            "Seed the simulator from any historical observation (which loads real yesterday and 7-day rolling context) "
            "or adjust today's conditions to inspect the model's next-day prediction."
        )
        supervised_dates = supervised_df[COL_TIME].dt.strftime("%Y-%m-%d").tolist()
        default_idx = max(0, len(supervised_dates) - 180)

        seed_col, info_col = st.columns([1.2, 2], vertical_alignment="center")
        with seed_col:
            selected_date_str = st.selectbox(
                "Load baseline context from historical date",
                options=supervised_dates,
                index=default_idx,
                key="sim_seed_date",
            )
        seed_row = supervised_df.loc[
            supervised_df[COL_TIME].dt.strftime("%Y-%m-%d") == selected_date_str
        ].iloc[0]

        with info_col:
            st.markdown(
                f"Actual next-day (`{pd.Timestamp(seed_row['target_date']):%Y-%m-%d}`) outcome: "
                f"**{seed_row['target_temp_max_next']:.1f} °C** max temp · "
                f"**{'Rain (>=1 mm)' if seed_row['target_rain_next'] == 1 else 'Dry (<1 mm)'}**"
            )

        if st.session_state.get("_sim_last_seed") != selected_date_str:
            st.session_state["sim_tmax"] = float(round(seed_row[COL_TMAX], 1))
            st.session_state["sim_tmin"] = float(round(seed_row[COL_TMIN], 1))
            st.session_state["sim_tmean"] = float(round(seed_row[COL_TMEAN], 1))
            st.session_state["sim_hum"] = int(round(seed_row[COL_HUM]))
            st.session_state["sim_wind"] = float(round(seed_row[COL_WIND], 1))
            st.session_state["sim_rain"] = float(round(seed_row[COL_RAIN], 1))
            st.session_state["_sim_last_seed"] = selected_date_str

        with st.form("weather_simulator_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                sim_tmax = st.slider(
                    "Today max temp (°C)",
                    min_value=10.0,
                    max_value=47.0,
                    step=0.5,
                    key="sim_tmax",
                )
                sim_tmin = st.slider(
                    "Today min temp (°C)",
                    min_value=0.0,
                    max_value=35.0,
                    step=0.5,
                    key="sim_tmin",
                )
            with c2:
                sim_hum = st.slider(
                    "Today mean humidity (%)",
                    min_value=10,
                    max_value=100,
                    step=1,
                    key="sim_hum",
                )
                sim_wind = st.slider(
                    "Today max wind (km/h)",
                    min_value=3.0,
                    max_value=45.0,
                    step=0.5,
                    key="sim_wind",
                )
            with c3:
                sim_rain = st.slider(
                    "Today rainfall (mm)",
                    min_value=0.0,
                    max_value=140.0,
                    step=0.5,
                    key="sim_rain",
                )
                sim_tmean = st.slider(
                    "Today mean temp (°C)",
                    min_value=5.0,
                    max_value=40.0,
                    step=0.5,
                    key="sim_tmean",
                )

            st.form_submit_button("Predict next-day weather", type="primary", icon=":material/bolt:")

        feature_payload = {col: float(seed_row[col]) for col in FEATURE_COLUMNS}
        feature_payload[COL_TMAX] = float(sim_tmax)
        feature_payload[COL_TMIN] = float(min(sim_tmin, sim_tmax))
        feature_payload[COL_TMEAN] = float(sim_tmean)
        feature_payload[COL_HUM] = float(sim_hum)
        feature_payload[COL_WIND] = float(sim_wind)
        feature_payload[COL_RAIN] = float(sim_rain)
        feature_payload["diurnal_range_c"] = float(max(0.0, sim_tmax - sim_tmin))

        prediction = predict_next_day(ml_bundle, feature_payload)

        p1, p2, p3 = st.columns(3)
        p1.metric(
            "Predicted next-day max temp",
            f"{prediction['predicted_max_temp_c']:.1f} °C",
            delta=f"{prediction['predicted_max_temp_c'] - sim_tmax:+.1f} °C vs today",
            delta_color="inverse",
            border=True,
            height="stretch",
        )
        p2.metric(
            "Predicted next-day mean temp",
            f"{prediction['predicted_mean_temp_c']:.1f} °C",
            delta=f"{prediction['predicted_mean_temp_c'] - sim_tmean:+.1f} °C vs today",
            delta_color="off",
            border=True,
            height="stretch",
        )
        p3.metric(
            "Next-day rain probability (>=1 mm)",
            f"{prediction['rain_probability_pct']:.1f}%",
            delta=prediction["projected_risk"],
            delta_color="off",
            border=True,
            height="stretch",
        )

if tab_eval.open:
    with tab_eval:
        m1, m2 = st.columns(2)
        with m1.container(border=True, height="stretch"):
            st.subheader("Max-temperature regression benchmarks", icon=":material/thermostat:")
            st.dataframe(
                reg_metrics,
                hide_index=True,
                alt="Comparison of persistence baseline and regression models on 2018-2019 holdout",
            )
        with m2.container(border=True, height="stretch"):
            st.subheader("Rain occurrence classification benchmarks", icon=":material/rainy:")
            st.dataframe(
                clf_metrics,
                hide_index=True,
                alt="Comparison of persistence baseline and classification models on 2018-2019 holdout",
            )

        c1, c2 = st.columns(2)
        with c1.container(border=True, height="stretch"):
            st.subheader("Actual vs. predicted max temperature", icon=":material/show_chart:")
            holdout_year = st.segmented_control(
                "Holdout year",
                options=[2018, 2019],
                default=2019,
                key="eval_holdout_year",
            )
            year_slice = holdout_df[holdout_df["date"].dt.year == (holdout_year or 2019)].copy()
            melted = year_slice.melt(
                id_vars="date",
                value_vars=["actual_max_temp_c", "predicted_max_temp_c"],
                var_name="Series",
                value_name="Temp (°C)",
            )
            melted["Series"] = melted["Series"].map(
                {"actual_max_temp_c": "Actual Max Temp", "predicted_max_temp_c": "Predicted Max Temp"}
            )
            line_eval = (
                alt.Chart(melted)
                .mark_line(strokeWidth=1.8)
                .encode(
                    x=alt.X("date:T", title="Date"),
                    y=alt.Y("Temp (°C):Q", title="Max temperature (°C)", scale=alt.Scale(zero=False)),
                    color=alt.Color(
                        "Series:N",
                        scale=alt.Scale(domain=["Actual Max Temp", "Predicted Max Temp"], range=["#0f172a", "#0284c7"]),
                        legend=alt.Legend(orient="bottom"),
                    ),
                    tooltip=[
                        alt.Tooltip("date:T", title="Date"),
                        alt.Tooltip("Series:N", title="Series"),
                        alt.Tooltip("Temp (°C):Q", title="Temp (°C)", format=".1f"),
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(
                line_eval,
                alt=f"Actual versus predicted daily maximum temperature across {holdout_year or 2019}",
            )

        with c2.container(border=True, height="stretch"):
            st.subheader("Rain classifier ROC curves (2018–2019)", icon=":material/analytics:")
            roc_chart = (
                alt.Chart(roc_df)
                .mark_line(strokeWidth=2.0)
                .encode(
                    x=alt.X("fpr:Q", title="False positive rate"),
                    y=alt.Y("tpr:Q", title="True positive rate"),
                    color=alt.Color("Model:N", legend=alt.Legend(orient="bottom")),
                    tooltip=[
                        alt.Tooltip("Model:N", title="Model"),
                        alt.Tooltip("fpr:Q", title="FPR", format=".3f"),
                        alt.Tooltip("tpr:Q", title="TPR", format=".3f"),
                    ],
                )
                .properties(height=345)
            )
            st.altair_chart(
                roc_chart,
                alt="ROC curves for next-day rainfall occurrence classifiers on 2018-2019 holdout",
            )

if tab_feat.open:
    with tab_feat:
        f1, f2 = st.columns(2)
        with f1.container(border=True, height="stretch"):
            st.subheader("Top predictors: next-day max temperature", icon=":material/thermostat:")
            top_temp = feat_imp.sort_values("Temp Importance", ascending=False).head(10)
            temp_imp_chart = (
                alt.Chart(top_temp)
                .mark_bar(color="#dc2626")
                .encode(
                    x=alt.X("Temp Importance:Q", title="Relative importance"),
                    y=alt.Y("Feature:N", sort="-x", title=None),
                    tooltip=["Feature:N", alt.Tooltip("Temp Importance:Q", format=".3f")],
                )
                .properties(height=340)
            )
            st.altair_chart(
                temp_imp_chart,
                alt="Top 10 random forest feature importances for next-day maximum temperature prediction",
            )
        with f2.container(border=True, height="stretch"):
            st.subheader("Top predictors: next-day rainfall", icon=":material/rainy:")
            top_rain = feat_imp.sort_values("Rain Importance", ascending=False).head(10)
            rain_imp_chart = (
                alt.Chart(top_rain)
                .mark_bar(color="#0284c7")
                .encode(
                    x=alt.X("Rain Importance:Q", title="Relative importance"),
                    y=alt.Y("Feature:N", sort="-x", title=None),
                    tooltip=["Feature:N", alt.Tooltip("Rain Importance:Q", format=".3f")],
                )
                .properties(height=340)
            )
            st.altair_chart(
                rain_imp_chart,
                alt="Top 10 random forest feature importances for next-day rainfall prediction",
            )
