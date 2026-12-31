"""Tests for the pure helpers in src/train_models.py.

These cover the training-pipeline helpers without running the pipeline or
needing xgboost/lightgbm — the heavy ML imports live inside main(), so
this module imports with numpy/pandas only.
"""

import numpy as np
import pytest

from src.train_models import (
    PHYSICS_FEATURES,
    RAW_FEATURES,
    TARGETS,
    bootstrap_indices,
    compute_metrics,
    render_metrics_report,
    ridge_feature_columns,
)


def test_feature_lists_cover_expected_columns():
    assert RAW_FEATURES[0] == "Cycle"
    assert "Cycle_x_PR" in PHYSICS_FEATURES
    assert TARGETS == [
        "CompressorHealth",
        "CombustorHealth",
        "TurbineHealth",
        "OverallHealth",
        "Thrust_N",
        "TSFC_g_N_s",
    ]
    assert len(set(RAW_FEATURES) & set(PHYSICS_FEATURES)) == 0


def test_compute_metrics_perfect_predictions():
    m = compute_metrics([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    assert m == {"r2": 1.0, "mae": 0.0, "rmse": 0.0}


def test_compute_metrics_known_values():
    # errors [0, 0, 1, 0]: MAE 0.25, RMSE 0.5, SSres 1, SStot 5 -> R2 0.8
    m = compute_metrics([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 4.0, 4.0])
    assert m["r2"] == pytest.approx(0.8)
    assert m["mae"] == pytest.approx(0.25)
    assert m["rmse"] == pytest.approx(0.5)


def test_compute_metrics_constant_target_has_zero_r2():
    m = compute_metrics([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])
    assert m["r2"] == 0.0
    assert m["mae"] == pytest.approx(2.0 / 3.0)


def test_ridge_feature_columns_keeps_cycle_first_and_filters_missing():
    cols = ["Cycle", "Compressor_Eff", "Turbine_Eff", "Other"]
    assert ridge_feature_columns(
        ["Compressor_Eff", "Missing_Feature", "Turbine_Eff"], cols
    ) == ["Cycle", "Compressor_Eff", "Turbine_Eff"]


def test_bootstrap_indices_deterministic_and_in_range():
    first = bootstrap_indices(10, seed=7)
    assert np.array_equal(first, bootstrap_indices(10, seed=7))
    assert len(first) == 10
    assert first.min() >= 0 and first.max() < 10
    # A different seed draws a different resample.
    assert not np.array_equal(first, bootstrap_indices(10, seed=8))


def test_render_metrics_report_matches_known_values():
    Y = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    perfect = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    report = render_metrics_report(
        ["CompressorHealth", "Thrust_N"], [("XGBoost", perfect)], Y
    )
    assert report.startswith(
        "# Turbojet Digital Twin - Model Training Metrics Report\n"
    )
    assert "| **CompressorHealth** | XGBoost | 1.0000 | 0.0000 | 0.0000 |" in report
    assert "| **Thrust_N** | XGBoost | 1.0000 | 0.0000 | 0.0000 |" in report
    # One separator row per target, and the report ends with a newline.
    assert report.count("| | | | | |") == 2
    assert report.endswith("\n")


def test_render_metrics_report_uses_compute_metrics():
    Y = np.array([[1.0], [2.0], [3.0], [4.0]])
    off = np.array([[1.0], [2.0], [4.0], [4.0]])
    report = render_metrics_report(["OverallHealth"], [("Ridge", off)], Y)
    assert "| **OverallHealth** | Ridge | 0.8000 | 0.2500 | 0.5000 |" in report


def test_compute_metrics_column_vector_matches_flat():
    # (n, 1) truth vs (n,) predictions must not broadcast to n x n.
    m = compute_metrics(np.array([[1.0], [2.0], [3.0]]), [1.0, 2.0, 3.0])
    assert m == {"r2": 1.0, "mae": 0.0, "rmse": 0.0}


def test_compute_metrics_rejects_empty_and_mismatched():
    with pytest.raises(ValueError):
        compute_metrics([], [])
    with pytest.raises(ValueError):
        compute_metrics([1.0, 2.0, 3.0], [1.0, 2.0])


def test_compute_metrics_rejects_non_finite_values():
    with pytest.raises(ValueError):
        compute_metrics([1.0, float("nan")], [1.0, 2.0])
    with pytest.raises(ValueError):
        compute_metrics([1.0, 2.0], [1.0, float("inf")])


def test_bootstrap_indices_rejects_non_positive_or_fractional_n():
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            bootstrap_indices(bad, seed=0)
