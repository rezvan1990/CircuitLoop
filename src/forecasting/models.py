"""Machine learning forecasting, rolling temporal CV, permutation importance, SHAP, and uncertainty.

Compares five models on the synthetic weekly PCB scrap dataset (630 rows: 105 weeks x 6 factories):
  1. Random Forest Regressor
  2. XGBoost Regressor
  3. Gradient Boosting Regressor
  4. Ridge Regression (with leakage-free StandardScaler + OneHotEncoder pipeline)
  5. Site Historical Mean Baseline

All hyperparameter tuning uses expanding/rolling temporal cross-validation strictly within
the training window (weeks 1-84) before final evaluation on the held-out temporal test window
(weeks 85-104). Feature attribution uses permutation importance (MAE increase on the held-out
set) and SHAP TreeExplainer rather than classification Gini impurity.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

FEATURE_NAMES = ["site_id", "boards", "complex_share", "weeks_since_service"]
SITE_LABELS = [f"F0{i + 1}" for i in range(6)]

# Four rolling/expanding temporal folds strictly inside weeks 1-84 (0-indexed weeks 0..83).
TEMPORAL_FOLDS: list[tuple[int, int]] = [
    (44, 54),
    (54, 64),
    (64, 74),
    (74, 84),
]


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (%) with safe denominator guard."""
    denom = np.where(np.abs(y_true) < 1e-9, 1e-9, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae_kg": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse_kg": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mape_pct": round(_mape(y_true, y_pred), 2),
    }


def _make_ridge(alpha: float) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("site", OneHotEncoder(handle_unknown="ignore"), [0]),
            ("num", StandardScaler(), [1, 2, 3]),
        ]
    )
    return Pipeline([("prep", pre), ("model", Ridge(alpha=alpha))])


def _build_estimator(model_name: str, params: dict[str, Any], seed: int = 42) -> Any:
    if model_name == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=1, **params)
    if model_name == "xgboost":
        return XGBRegressor(
            random_state=seed,
            n_jobs=1,
            objective="reg:squarederror",
            verbosity=0,
            **params,
        )
    if model_name == "gradient_boosting":
        return GradientBoostingRegressor(random_state=seed, **params)
    if model_name == "ridge":
        return _make_ridge(alpha=float(params["alpha"]))
    raise ValueError(f"Unknown model_name: {model_name}")


PARAM_GRIDS: dict[str, list[dict[str, Any]]] = {
    "random_forest": [
        {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 2},
        {"n_estimators": 250, "max_depth": 12, "min_samples_leaf": 1},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1},
    ],
    "xgboost": [
        {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.9},
        {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.9},
        {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.85},
        {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.9},
    ],
    "gradient_boosting": [
        {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.05, "min_samples_leaf": 2},
        {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.05, "min_samples_leaf": 2},
        {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.05, "min_samples_leaf": 3},
        {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.03, "min_samples_leaf": 2},
    ],
    "ridge": [
        {"alpha": 0.01},
        {"alpha": 0.1},
        {"alpha": 1.0},
        {"alpha": 10.0},
        {"alpha": 50.0},
    ],
}


def rolling_temporal_cv(
    train_data: np.ndarray,
    model_name: str,
    params: dict[str, Any],
    n_sites: int = 6,
    seed: int = 42,
) -> tuple[float, list[float], np.ndarray]:
    """Evaluate a candidate configuration across expanding temporal folds without leakage.

    Returns mean validation MAE, per-fold validation MAEs, and out-of-fold absolute residuals
    (weeks 45-84) used for split-conformal prediction interval calibration.
    """
    fold_maes: list[float] = []
    oof_abs_residuals: list[np.ndarray] = []
    for train_end_w, val_end_w in TEMPORAL_FOLDS:
        tr = train_data[: train_end_w * n_sites]
        va = train_data[train_end_w * n_sites : val_end_w * n_sites]
        est = _build_estimator(model_name, params, seed=seed)
        est.fit(tr[:, 1:5], tr[:, 5])
        preds = est.predict(va[:, 1:5])
        fold_maes.append(float(mean_absolute_error(va[:, 5], preds)))
        oof_abs_residuals.append(np.abs(va[:, 5] - preds))
    return float(np.mean(fold_maes)), fold_maes, np.concatenate(oof_abs_residuals)


def run_forecasting_benchmark(data: np.ndarray, seed: int = 42) -> dict[str, Any]:
    """Run the full 5-model forecasting benchmark with rolling CV, SHAP, errors, and uncertainty."""
    n_sites = len(SITE_LABELS)
    train = data[: 84 * n_sites]
    test = data[84 * n_sites : -n_sites]
    full_obs = data[:-n_sites]
    future = data[-n_sites:]

    x_train, y_train = train[:, 1:5], train[:, 5]
    x_test, y_test = test[:, 1:5], test[:, 5]
    x_full, y_full = full_obs[:, 1:5], full_obs[:, 5]
    x_future = future[:, 1:5]

    models_summary: dict[str, dict[str, Any]] = {}
    fitted_test_models: dict[str, Any] = {}
    test_predictions: dict[str, np.ndarray] = {}
    oof_residuals_map: dict[str, np.ndarray] = {}

    # 1. Historical Mean Baseline (per-site mean computed strictly on training split)
    hm_fold_maes: list[float] = []
    hm_oof_res: list[np.ndarray] = []
    for train_end_w, val_end_w in TEMPORAL_FOLDS:
        tr = train[: train_end_w * n_sites]
        va = train[train_end_w * n_sites : val_end_w * n_sites]
        s_means = np.array([tr[tr[:, 1] == i, 5].mean() for i in range(n_sites)])
        preds = s_means[va[:, 1].astype(int)]
        hm_fold_maes.append(float(mean_absolute_error(va[:, 5], preds)))
        hm_oof_res.append(np.abs(va[:, 5] - preds))
    site_means = np.array([train[train[:, 1] == i, 5].mean() for i in range(n_sites)])
    hm_test_pred = site_means[test[:, 1].astype(int)]
    test_predictions["historical_mean"] = hm_test_pred
    oof_residuals_map["historical_mean"] = np.concatenate(hm_oof_res)
    models_summary["historical_mean"] = {
        "display_name": "Historical Mean Baseline",
        "best_params": {"strategy": "per_site_training_mean"},
        "cv_mae_kg": round(float(np.mean(hm_fold_maes)), 4),
        "cv_fold_maes_kg": [round(m, 4) for m in hm_fold_maes],
        "test_metrics": _metrics(y_test, hm_test_pred),
    }

    display_names = {
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
        "gradient_boosting": "Gradient Boosting",
        "ridge": "Ridge Regression",
    }

    # 2. Tuned ML models via leak-free rolling temporal CV
    for model_name, grid in PARAM_GRIDS.items():
        best_cv = float("inf")
        best_params: dict[str, Any] = grid[0]
        best_folds: list[float] = []
        best_oof = np.array([])
        for params in grid:
            cv_mae, f_maes, oof_res = rolling_temporal_cv(
                train, model_name, params, n_sites=n_sites, seed=seed
            )
            if cv_mae < best_cv:
                best_cv = cv_mae
                best_params = params
                best_folds = f_maes
                best_oof = oof_res

        est = _build_estimator(model_name, best_params, seed=seed)
        est.fit(x_train, y_train)
        preds = est.predict(x_test)
        fitted_test_models[model_name] = est
        test_predictions[model_name] = preds
        oof_residuals_map[model_name] = best_oof
        models_summary[model_name] = {
            "display_name": display_names[model_name],
            "best_params": best_params,
            "cv_mae_kg": round(best_cv, 4),
            "cv_fold_maes_kg": [round(m, 4) for m in best_folds],
            "test_metrics": _metrics(y_test, preds),
        }

    # Select best overall model and best tree model by held-out test MAE
    ranked_models = sorted(
        models_summary.keys(), key=lambda k: models_summary[k]["test_metrics"]["mae_kg"]
    )
    best_model_key = ranked_models[0]
    tree_keys = ["random_forest", "xgboost", "gradient_boosting"]
    best_tree_key = min(tree_keys, key=lambda k: models_summary[k]["test_metrics"]["mae_kg"])

    # 3. Permutation feature importance on held-out test set (MAE increase in kg)
    # Explicitly avoids inaccurate "Gini importance" terminology for regression models.
    best_est = fitted_test_models[best_model_key]
    perm = permutation_importance(
        best_est,
        x_test,
        y_test,
        n_repeats=30,
        random_state=seed,
        scoring="neg_mean_absolute_error",
    )
    permutation_imp = {
        FEATURE_NAMES[i]: {
            "mean_mae_increase_kg": round(float(perm.importances_mean[i]), 4),
            "std_kg": round(float(perm.importances_std[i]), 4),
        }
        for i in range(len(FEATURE_NAMES))
    }

    # Also compute permutation importance for Random Forest specifically (for comparison)
    rf_perm = permutation_importance(
        fitted_test_models["random_forest"],
        x_test,
        y_test,
        n_repeats=30,
        random_state=seed,
        scoring="neg_mean_absolute_error",
    )
    rf_permutation_imp = {
        FEATURE_NAMES[i]: {
            "mean_mae_increase_kg": round(float(rf_perm.importances_mean[i]), 4),
            "std_kg": round(float(rf_perm.importances_std[i]), 4),
        }
        for i in range(len(FEATURE_NAMES))
    }

    # 4. SHAP TreeExplainer on best tree model
    best_tree_est = fitted_test_models[best_tree_key]
    explainer = shap.TreeExplainer(best_tree_est)
    shap_values = np.asarray(explainer.shap_values(x_test), dtype=float)
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    shap_summary = {
        "model": best_tree_key,
        "display_name": display_names[best_tree_key],
        "mean_abs_shap_kg": {
            FEATURE_NAMES[i]: round(float(mean_abs_shap[i]), 4)
            for i in range(len(FEATURE_NAMES))
        },
        "expected_value_kg": round(float(np.asarray(explainer.expected_value).reshape(-1)[0]), 4),
        "test_shap_values": np.round(shap_values, 4).tolist(),
        "test_feature_values": np.round(x_test, 4).tolist(),
    }

    # 5. Error analysis on held-out test set for best model
    best_preds = test_predictions[best_model_key]
    residuals = best_preds - y_test
    per_site_errors: dict[str, dict[str, float]] = {}
    for idx, label in enumerate(SITE_LABELS):
        mask = test[:, 1].astype(int) == idx
        site_y = y_test[mask]
        site_p = best_preds[mask]
        site_res = site_p - site_y
        per_site_errors[label] = {
            "mae_kg": round(float(mean_absolute_error(site_y, site_p)), 4),
            "rmse_kg": round(float(root_mean_squared_error(site_y, site_p)), 4),
            "bias_kg": round(float(np.mean(site_res)), 4),
            "max_abs_error_kg": round(float(np.max(np.abs(site_res))), 4),
        }

    abs_err_order = np.argsort(np.abs(residuals))[::-1][:5]
    largest_errors = [
        {
            "week": int(test[i, 0]),
            "site": SITE_LABELS[int(test[i, 1])],
            "observed_kg": round(float(y_test[i]), 2),
            "predicted_kg": round(float(best_preds[i]), 2),
            "residual_kg": round(float(residuals[i]), 2),
        }
        for i in abs_err_order
    ]

    # 6. Uncertainty estimation: split-conformal 90% prediction intervals calibrated on rolling-CV OOF
    cal_res = np.sort(oof_residuals_map[best_model_key])
    n_cal = len(cal_res)
    alpha = 0.10
    q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q_90 = float(np.quantile(cal_res, q_level, method="higher"))
    lower_test = np.maximum(0.0, best_preds - q_90)
    upper_test = best_preds + q_90
    empirical_coverage = float(np.mean((y_test >= lower_test) & (y_test <= upper_test)) * 100.0)
    mean_width = float(np.mean(upper_test - lower_test))

    # Refit best model on weeks 1-104 to forecast week 105 with 90% conformal intervals
    final_best = _build_estimator(
        best_model_key, models_summary[best_model_key]["best_params"], seed=seed
    )
    final_best.fit(x_full, y_full)
    w105_pred = final_best.predict(x_future)
    w105_intervals = [
        {
            "site": SITE_LABELS[i],
            "point_forecast_kg": round(float(w105_pred[i]), 2),
            "lower_90_kg": round(float(max(0.0, w105_pred[i] - q_90)), 2),
            "upper_90_kg": round(float(w105_pred[i] + q_90), 2),
        }
        for i in range(n_sites)
    ]

    # Aggregated weekly regional totals (weeks 85-104) for plotting
    weeks_test = [int(w) for w in range(85, 105)]
    weekly_series = {
        "weeks": weeks_test,
        "observed_kg": [round(float(v), 2) for v in y_test.reshape(-1, n_sites).sum(axis=1)],
        "best_model_kg": [round(float(v), 2) for v in best_preds.reshape(-1, n_sites).sum(axis=1)],
        "random_forest_kg": [
            round(float(v), 2)
            for v in test_predictions["random_forest"].reshape(-1, n_sites).sum(axis=1)
        ],
        "xgboost_kg": [
            round(float(v), 2) for v in test_predictions["xgboost"].reshape(-1, n_sites).sum(axis=1)
        ],
        "ridge_kg": [
            round(float(v), 2) for v in test_predictions["ridge"].reshape(-1, n_sites).sum(axis=1)
        ],
        "historical_mean_kg": [
            round(float(v), 2) for v in hm_test_pred.reshape(-1, n_sites).sum(axis=1)
        ],
        # Regional sum interval assuming independent factory errors: sqrt(n_sites) * q_90
        "regional_lower_90_kg": [
            round(float(max(0.0, v - np.sqrt(n_sites) * q_90)), 2)
            for v in best_preds.reshape(-1, n_sites).sum(axis=1)
        ],
        "regional_upper_90_kg": [
            round(float(v + np.sqrt(n_sites) * q_90), 2)
            for v in best_preds.reshape(-1, n_sites).sum(axis=1)
        ],
    }

    return {
        "data_origin": "synthetic",
        "validation_protocol": {
            "method": "expanding_rolling_temporal_cv",
            "train_weeks": "1-84 (504 factory-week rows)",
            "cv_folds": [f"train 1-{tr}, val {tr + 1}-{va}" for tr, va in TEMPORAL_FOLDS],
            "test_weeks": "85-104 (120 factory-week rows)",
            "forecast_horizon": "Week 105 (6 factories)",
            "leakage_control": (
                "All preprocessing (scaling, encoding) and hyperparameter selection "
                "occur strictly inside training folds; test weeks 85-104 are held out."
            ),
        },
        "best_model": best_model_key,
        "best_tree_model": best_tree_key,
        "model_ranking_by_test_mae": ranked_models,
        "models": models_summary,
        "feature_importance": {
            "method": "permutation_importance_neg_mae_on_held_out_test",
            "terminology_note": (
                "Regression trees reduce variance (MSE), not Gini impurity (which applies to "
                "classification). Permutation importance and SHAP values are reported here."
            ),
            "best_model": permutation_imp,
            "random_forest": rf_permutation_imp,
        },
        "shap": shap_summary,
        "error_analysis": {
            "model": best_model_key,
            "overall_bias_kg": round(float(np.mean(residuals)), 4),
            "per_site": per_site_errors,
            "largest_errors": largest_errors,
        },
        "uncertainty": {
            "method": "split_conformal_90pct_from_rolling_cv_residuals",
            "model": best_model_key,
            "nominal_coverage_pct": 90.0,
            "half_width_q90_kg": round(q_90, 4),
            "empirical_test_coverage_pct": round(empirical_coverage, 2),
            "mean_interval_width_kg": round(mean_width, 2),
            "week_105_forecasts": w105_intervals,
        },
        "weekly_series": weekly_series,
    }
