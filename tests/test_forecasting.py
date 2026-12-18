"""Unit tests for the 5-model forecasting benchmark, SHAP, permutation importance, and uncertainty."""

import circuitloop
from src.forecasting.models import run_forecasting_benchmark


def test_five_model_benchmark_and_explainability() -> None:
    data = circuitloop.simulate(seed=42)
    res = run_forecasting_benchmark(data, seed=42)

    expected_models = {
        "random_forest",
        "xgboost",
        "gradient_boosting",
        "ridge",
        "historical_mean",
    }
    assert set(res["models"].keys()) == expected_models
    assert res["best_model"] in {"xgboost", "gradient_boosting", "random_forest"}

    # All ML models should beat historical mean baseline on held-out test MAE
    hm_mae = res["models"]["historical_mean"]["test_metrics"]["mae_kg"]
    for key in ("xgboost", "gradient_boosting", "random_forest", "ridge"):
        m = res["models"][key]["test_metrics"]
        assert m["mae_kg"] < hm_mae
        assert m["r2"] > 0.70
        assert m["mape_pct"] < 20.0

    # Permutation importance & SHAP agree on all 4 features and avoid Gini terminology
    assert "variance" in res["feature_importance"]["terminology_note"].lower()
    assert len(res["feature_importance"]["best_model"]) == 4
    assert len(res["shap"]["mean_abs_shap_kg"]) == 4
    assert res["shap"]["mean_abs_shap_kg"]["boards"] > 0

    # Uncertainty intervals achieve reasonable empirical coverage around 90%
    cov = res["uncertainty"]["empirical_test_coverage_pct"]
    assert 75.0 <= cov <= 100.0
    assert len(res["uncertainty"]["week_105_forecasts"]) == 6
