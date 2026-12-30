"""Chronological machine learning models for next-day temperature and rain prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.weather_data import (
    COL_HUM,
    COL_RAIN,
    COL_TIME,
    COL_TMAX,
    COL_TMEAN,
    COL_TMIN,
    COL_WIND,
    WET_DAY_MM,
)

FEATURE_COLUMNS = [
    COL_TMEAN,
    COL_TMAX,
    COL_TMIN,
    COL_RAIN,
    COL_HUM,
    COL_WIND,
    "diurnal_range_c",
    "sin_doy",
    "cos_doy",
    "temp_mean_lag1",
    "temp_max_lag1",
    "temp_min_lag1",
    "rain_lag1",
    "hum_lag1",
    "temp_mean_roll7",
    "temp_max_roll7",
    "rain_roll7",
    "hum_roll7",
]

FEATURE_LABELS = {
    COL_TMEAN: "Today Mean Temp (°C)",
    COL_TMAX: "Today Max Temp (°C)",
    COL_TMIN: "Today Min Temp (°C)",
    COL_RAIN: "Today Rainfall (mm)",
    COL_HUM: "Today Mean Humidity (%)",
    COL_WIND: "Today Max Wind (km/h)",
    "diurnal_range_c": "Diurnal Temp Range (°C)",
    "sin_doy": "Seasonality sin(Day of Year)",
    "cos_doy": "Seasonality cos(Day of Year)",
    "temp_mean_lag1": "Yesterday Mean Temp (°C)",
    "temp_max_lag1": "Yesterday Max Temp (°C)",
    "temp_min_lag1": "Yesterday Min Temp (°C)",
    "rain_lag1": "Yesterday Rainfall (mm)",
    "hum_lag1": "Yesterday Humidity (%)",
    "temp_mean_roll7": "7-Day Mean Temp (°C)",
    "temp_max_roll7": "7-Day Max Temp (°C)",
    "rain_roll7": "7-Day Cumulative Rain (mm)",
    "hum_roll7": "7-Day Mean Humidity (%)",
}


def build_supervised_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Create lag, rolling, and cyclical seasonality features for next-day forecasting."""
    data = df.copy()
    data[COL_TIME] = pd.to_datetime(data[COL_TIME])
    data = data.sort_values(COL_TIME).reset_index(drop=True)

    doy = data[COL_TIME].dt.dayofyear
    data["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    data["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
    if "diurnal_range_c" not in data.columns:
        data["diurnal_range_c"] = (data[COL_TMAX] - data[COL_TMIN]).round(2)

    data["temp_mean_lag1"] = data[COL_TMEAN].shift(1)
    data["temp_max_lag1"] = data[COL_TMAX].shift(1)
    data["temp_min_lag1"] = data[COL_TMIN].shift(1)
    data["rain_lag1"] = data[COL_RAIN].shift(1)
    data["hum_lag1"] = data[COL_HUM].shift(1)

    data["temp_mean_roll7"] = data[COL_TMEAN].rolling(7).mean()
    data["temp_max_roll7"] = data[COL_TMAX].rolling(7).mean()
    data["rain_roll7"] = data[COL_RAIN].rolling(7).sum()
    data["hum_roll7"] = data[COL_HUM].rolling(7).mean()

    data["target_date"] = data[COL_TIME].shift(-1)
    data["target_temp_max_next"] = data[COL_TMAX].shift(-1)
    data["target_temp_mean_next"] = data[COL_TMEAN].shift(-1)
    data["target_rain_next"] = (data[COL_RAIN].shift(-1) >= WET_DAY_MM).astype(int)

    required = [*FEATURE_COLUMNS, "target_date", "target_temp_max_next", "target_temp_mean_next", "target_rain_next"]
    return data.dropna(subset=required).reset_index(drop=True)


def train_and_evaluate_models(df: pd.DataFrame, split_year: int = 2018) -> dict[str, Any]:
    """Train regression and classification models on < split_year and benchmark on >= split_year."""
    supervised = build_supervised_dataset(df)
    train_df = supervised[supervised["target_date"].dt.year < split_year].copy()
    test_df = supervised[supervised["target_date"].dt.year >= split_year].copy()

    x_train = train_df[FEATURE_COLUMNS]
    x_test = test_df[FEATURE_COLUMNS]

    y_reg_train = train_df["target_temp_max_next"]
    y_reg_test = test_df["target_temp_max_next"]

    y_mean_train = train_df["target_temp_mean_next"]
    y_mean_test = test_df["target_temp_mean_next"]

    y_clf_train = train_df["target_rain_next"]
    y_clf_test = test_df["target_rain_next"]

    # 1. Next-day Max Temperature models
    reg_candidates: dict[str, Pipeline | Any] = {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=160, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_depth=5, learning_rate=0.05, max_iter=200, random_state=42
        ),
    }

    reg_metrics: list[dict[str, Any]] = [
        {
            "Model": "Persistence Baseline (Yesterday = Today)",
            "MAE (°C)": round(float(mean_absolute_error(y_reg_test, test_df[COL_TMAX])), 3),
            "RMSE (°C)": round(float(root_mean_squared_error(y_reg_test, test_df[COL_TMAX])), 3),
            "R²": round(float(r2_score(y_reg_test, test_df[COL_TMAX])), 4),
        }
    ]
    reg_predictions: dict[str, np.ndarray] = {}
    fitted_reg_models: dict[str, Any] = {}

    for name, model in reg_candidates.items():
        model.fit(x_train, y_reg_train)
        preds = model.predict(x_test)
        fitted_reg_models[name] = model
        reg_predictions[name] = preds
        reg_metrics.append(
            {
                "Model": name,
                "MAE (°C)": round(float(mean_absolute_error(y_reg_test, preds)), 3),
                "RMSE (°C)": round(float(root_mean_squared_error(y_reg_test, preds)), 3),
                "R²": round(float(r2_score(y_reg_test, preds)), 4),
            }
        )

    reg_metrics_df = pd.DataFrame(reg_metrics).sort_values("MAE (°C)").reset_index(drop=True)
    best_reg_name = str(reg_metrics_df.iloc[0]["Model"])
    best_reg_model = fitted_reg_models[best_reg_name]

    # Auxiliary next-day Mean Temperature Ridge model (for simulator completeness)
    mean_temp_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    mean_temp_model.fit(x_train, y_mean_train)
    mean_temp_mae = round(float(mean_absolute_error(y_mean_test, mean_temp_model.predict(x_test))), 3)

    # 2. Next-day Rain Occurrence (>= 1.0 mm) classifiers
    clf_candidates: dict[str, Pipeline | Any] = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=180, max_depth=8, min_samples_leaf=4, class_weight="balanced", random_state=42, n_jobs=1
        ),
        "HistGradientBoosting Classifier": HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=180, random_state=42
        ),
    }

    persist_rain = (test_df[COL_RAIN] >= WET_DAY_MM).astype(int)
    clf_metrics: list[dict[str, Any]] = [
        {
            "Model": "Persistence Baseline (Rain Today -> Tomorrow)",
            "Accuracy": round(float(accuracy_score(y_clf_test, persist_rain)), 3),
            "Precision": round(float(precision_score(y_clf_test, persist_rain, zero_division=0)), 3),
            "Recall": round(float(recall_score(y_clf_test, persist_rain, zero_division=0)), 3),
            "F1 Score": round(float(f1_score(y_clf_test, persist_rain, zero_division=0)), 3),
            "ROC-AUC": np.nan,
        }
    ]
    clf_probs: dict[str, np.ndarray] = {}
    fitted_clf_models: dict[str, Any] = {}
    roc_rows: list[pd.DataFrame] = []

    for name, clf in clf_candidates.items():
        clf.fit(x_train, y_clf_train)
        probs = clf.predict_proba(x_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        fitted_clf_models[name] = clf
        clf_probs[name] = probs
        auc = float(roc_auc_score(y_clf_test, probs))
        clf_metrics.append(
            {
                "Model": name,
                "Accuracy": round(float(accuracy_score(y_clf_test, preds)), 3),
                "Precision": round(float(precision_score(y_clf_test, preds, zero_division=0)), 3),
                "Recall": round(float(recall_score(y_clf_test, preds, zero_division=0)), 3),
                "F1 Score": round(float(f1_score(y_clf_test, preds, zero_division=0)), 3),
                "ROC-AUC": round(auc, 3),
            }
        )
        fpr, tpr, _ = roc_curve(y_clf_test, probs)
        roc_rows.append(
            pd.DataFrame({"fpr": fpr, "tpr": tpr, "Model": f"{name} (AUC {auc:.3f})"})
        )

    clf_metrics_df = (
        pd.DataFrame(clf_metrics)
        .sort_values("ROC-AUC", ascending=False, na_position="last")
        .reset_index(drop=True)
    )
    best_clf_name = str(clf_metrics_df.iloc[0]["Model"])
    best_clf_model = fitted_clf_models[best_clf_name]

    # Feature importances from RandomForestRegressor and RandomForestClassifier
    rf_reg = fitted_reg_models["Random Forest"]
    rf_clf = fitted_clf_models["Random Forest Classifier"]
    feat_imp_df = pd.DataFrame(
        {
            "feature_key": FEATURE_COLUMNS,
            "Feature": [FEATURE_LABELS[c] for c in FEATURE_COLUMNS],
            "Temp Importance": rf_reg.feature_importances_,
            "Rain Importance": rf_clf.feature_importances_,
        }
    ).sort_values("Temp Importance", ascending=False).reset_index(drop=True)

    # Holdout predictions table
    holdout_df = pd.DataFrame(
        {
            "date": test_df["target_date"].values,
            "actual_max_temp_c": y_reg_test.values,
            "predicted_max_temp_c": np.round(reg_predictions[best_reg_name], 2),
            "residual_c": np.round(y_reg_test.values - reg_predictions[best_reg_name], 2),
            "actual_rain_next": y_clf_test.values,
            "rain_probability": np.round(clf_probs[best_clf_name], 3),
        }
    )

    return {
        "split_year": split_year,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_wet_rate": round(float(y_clf_test.mean()), 4),
        "reg_metrics": reg_metrics_df,
        "clf_metrics": clf_metrics_df,
        "best_reg_name": best_reg_name,
        "best_reg_model": best_reg_model,
        "mean_temp_model": mean_temp_model,
        "mean_temp_mae": mean_temp_mae,
        "best_clf_name": best_clf_name,
        "best_clf_model": best_clf_model,
        "feature_importance": feat_imp_df,
        "roc_curves": pd.concat(roc_rows, ignore_index=True),
        "holdout_predictions": holdout_df,
        "supervised_df": supervised,
    }


def predict_next_day(bundle: dict[str, Any], feature_values: dict[str, float]) -> dict[str, Any]:
    """Predict next-day max/mean temperature and rain probability for one feature vector."""
    row_df = pd.DataFrame([[feature_values[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    pred_max = float(bundle["best_reg_model"].predict(row_df)[0])
    pred_mean = float(bundle["mean_temp_model"].predict(row_df)[0])
    rain_prob = float(bundle["best_clf_model"].predict_proba(row_df)[0, 1])

    if pred_max >= 43.0 or rain_prob >= 0.75:
        advisory = "High Risk"
    elif pred_max >= 40.0 or rain_prob >= 0.50:
        advisory = "Moderate Risk"
    else:
        advisory = "Low Risk"

    return {
        "predicted_max_temp_c": round(pred_max, 1),
        "predicted_mean_temp_c": round(pred_mean, 1),
        "rain_probability_pct": round(rain_prob * 100.0, 1),
        "projected_risk": advisory,
    }
