"""Unit and Streamlit AppTest integration suite for WeatherIQ."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parents[1]
APP_DIR = ROOT_DIR / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils.forecasting import FEATURE_COLUMNS, predict_next_day, train_and_evaluate_models  # noqa: E402
from utils.weather_data import (  # noqa: E402
    COL_RAIN,
    COL_TMAX,
    RISK_ORDER,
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


class TestWeatherDataPipeline(unittest.TestCase):
    """Verify data loading, quality audit, risk scoring, and summary outputs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.metadata, cls.raw_df = load_raw_weather()
        cls.quality = audit_data_quality(cls.raw_df)
        cls.enriched = enrich_weather_data(cls.raw_df)

    def test_raw_data_integrity(self) -> None:
        self.assertEqual(self.quality["rows"], 3652)
        self.assertEqual(self.quality["missing_calendar_days"], 0)
        self.assertEqual(self.quality["null_cells"], 0)
        self.assertEqual(self.quality["duplicate_dates"], 0)
        self.assertEqual(self.quality["start_date"], "2010-01-01")
        self.assertEqual(self.quality["end_date"], "2019-12-31")
        self.assertAlmostEqual(self.metadata["latitude"], 28.50615, places=4)

    def test_composite_risk_tiers_populated(self) -> None:
        counts = self.enriched["Weather_Risk"].value_counts()
        for tier in RISK_ORDER:
            self.assertIn(tier, counts.index)
            self.assertGreater(counts[tier], 0)
        self.assertEqual(int(counts.sum()), 3652)

    def test_summaries_and_streaks(self) -> None:
        yearly = compute_yearly_summary(self.enriched)
        monthly = compute_monthly_climatology(self.enriched)
        seasonal = compute_seasonal_summary(self.enriched)
        streaks = compute_streaks(self.enriched)
        trend = compute_warming_trend(yearly)

        self.assertEqual(len(yearly), 10)
        self.assertEqual(len(monthly), 12)
        self.assertEqual(len(seasonal), 4)
        self.assertEqual(streaks["heatwave_40c"]["length_days"], 22)
        self.assertEqual(streaks["dry_spell"]["length_days"], 103)
        self.assertIn("slope_per_decade", trend)

    def test_saved_final_csv_matches_pipeline(self) -> None:
        final_path = resolve_final_dataset_path()
        self.assertTrue(final_path.exists())
        import pandas as pd

        saved = pd.read_csv(final_path)
        self.assertEqual(len(saved), len(self.enriched))
        self.assertEqual(list(saved.columns), list(self.enriched.columns))

    def test_deliverables_exist(self) -> None:
        vis_dir = ROOT_DIR / "visualizations"
        reports_dir = ROOT_DIR / "reports"
        self.assertEqual(len(list(vis_dir.glob("*.png"))), 7)
        self.assertTrue((reports_dir / "WeatherIQ_Analysis_Report.md").exists())
        self.assertTrue((reports_dir / "yearly_summary_2010_2019.csv").exists())


class TestForecastingPipeline(unittest.TestCase):
    """Verify chronological split, holdout metrics, and next-day predictor."""

    @classmethod
    def setUpClass(cls) -> None:
        _, raw_df = load_raw_weather()
        cls.enriched = enrich_weather_data(raw_df)
        cls.bundle = train_and_evaluate_models(cls.enriched, split_year=2018)

    def test_chronological_holdout_benchmarks(self) -> None:
        self.assertEqual(self.bundle["train_rows"], 2915)
        self.assertEqual(self.bundle["test_rows"], 730)
        reg_df = self.bundle["reg_metrics"]
        clf_df = self.bundle["clf_metrics"]

        best_mae = float(reg_df.iloc[0]["MAE (°C)"])
        persist_mae = float(reg_df.loc[reg_df["Model"].str.contains("Persistence"), "MAE (°C)"].iloc[0])
        self.assertLess(best_mae, persist_mae)

        best_auc = float(clf_df.iloc[0]["ROC-AUC"])
        self.assertGreater(best_auc, 0.88)

    def test_predict_next_day(self) -> None:
        sample = self.bundle["supervised_df"].iloc[-1]
        payload = {col: float(sample[col]) for col in FEATURE_COLUMNS}
        payload[COL_TMAX] = 43.5
        payload[COL_RAIN] = 0.0
        result = predict_next_day(self.bundle, payload)
        self.assertIn("predicted_max_temp_c", result)
        self.assertGreaterEqual(result["rain_probability_pct"], 0.0)
        self.assertLessEqual(result["rain_probability_pct"], 100.0)
        self.assertIn(result["projected_risk"], RISK_ORDER)


class TestStreamlitPages(unittest.TestCase):
    """Verify every page of the WeatherIQ Streamlit app renders and responds cleanly."""

    def test_all_pages_render_without_exception(self) -> None:
        app_path = str(ROOT_DIR / "app" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20).run()
        self.assertFalse(at.exception, msg=f"Overview exception: {at.exception}")
        self.assertGreaterEqual(len(at.metric), 4)

        # Interact with season filter on overview
        at.pills(key="global_seasons").select(["Summer", "Monsoon"]).run()
        self.assertFalse(at.exception)

        # Navigate across remaining pages
        for page_rel in (
            "app_pages/trends.py",
            "app_pages/extremes.py",
            "app_pages/intelligence.py",
            "app_pages/explorer.py",
        ):
            at.switch_page(page_rel).run(timeout=25)
            self.assertFalse(at.exception, msg=f"{page_rel} raised: {at.exception}")

        # Test interactive controls and methodology expander on extremes page
        at.switch_page("app_pages/extremes.py").run(timeout=25)
        at.segmented_control(key="extremes_tier_filter").set_value("Moderate + High Risk").run(timeout=20)
        self.assertFalse(at.exception)
        at.session_state["extremes_method_exp"] = True
        at.run(timeout=20)
        self.assertFalse(at.exception)

        # Exercise date seed change, simulator submit, and all tabs on intelligence page
        at.switch_page("app_pages/intelligence.py").run(timeout=25)
        at.selectbox(key="sim_seed_date").select("2015-06-15").run(timeout=20)
        self.assertFalse(at.exception)
        at.form_submit_button[0].click().run(timeout=20)
        self.assertFalse(at.exception)
        for tab_label in (
            ":material/monitoring: Holdout benchmarks (2018–2019)",
            ":material/bar_chart: Feature drivers",
        ):
            at.session_state["intel_tabs"] = tab_label
            at.run(timeout=20)
            self.assertFalse(at.exception, msg=f"Intelligence tab {tab_label} failed: {at.exception}")

        # Exercise all tabs and report expander on explorer page
        at.switch_page("app_pages/explorer.py").run(timeout=25)
        self.assertFalse(at.exception)
        at.session_state["explorer_tabs"] = ":material/check_circle: Data quality audit"
        at.run(timeout=20)
        self.assertFalse(at.exception)
        at.session_state["explorer_tabs"] = ":material/description: Saved reports & charts"
        at.run(timeout=20)
        self.assertFalse(at.exception)
        at.session_state["explorer_report_exp"] = True
        at.run(timeout=20)
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
