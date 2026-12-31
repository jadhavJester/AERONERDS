"""Tests for the inference-benchmark helpers in src/benchmark_inference.py.

Uses stub models and a fake timer — no trained model files or
xgboost/lightgbm needed to run them.
"""

import numpy as np
import pytest

from src.benchmark_inference import (
    benchmark_model_pass,
    render_benchmark_markdown,
    throughput_hz,
)


class StubModel:
    """A model that counts its predict calls and returns fixed output."""

    def __init__(self):
        self.calls = 0

    def predict(self, X):
        self.calls += 1
        return np.zeros(len(X))


class FakeTimer:
    """A timer returning a fixed sequence of timestamps."""

    def __init__(self, timestamps):
        self._timestamps = iter(timestamps)

    def __call__(self):
        return next(self._timestamps)


X = np.zeros((1, 2))


def test_benchmark_model_pass_converts_elapsed_seconds_to_ms_per_pass():
    models = [StubModel()]
    # 2.0 s of wall time over 1000 passes -> 2.0 ms per pass.
    ms = benchmark_model_pass(models, X, n_runs=1000, timer=FakeTimer([0.0, 2.0]))
    assert ms == 2.0


def test_benchmark_model_pass_calls_every_model_every_run():
    models = [StubModel(), StubModel(), StubModel()]
    benchmark_model_pass(models, X, n_runs=10, timer=FakeTimer([0.0, 1.0]))
    assert [m.calls for m in models] == [10, 10, 10]


def test_benchmark_model_pass_scales_with_run_count():
    models = [StubModel()]
    ms = benchmark_model_pass(models, X, n_runs=100, timer=FakeTimer([0.0, 2.0]))
    assert ms == 20.0


def test_throughput_hz_is_predictions_per_second():
    assert throughput_hz(2.0) == 500.0
    assert throughput_hz(0.5) == 2000.0


def test_render_benchmark_markdown_includes_latencies_and_throughputs():
    md = render_benchmark_markdown(0.5, 2.0, 0.05)
    assert "0.5000 ms" in md
    assert "2000.0 Hz" in md
    assert "2.0000 ms" in md
    assert "500.0 Hz" in md
    assert "0.0500 ms" in md
    assert "20000.0 Hz" in md
    assert "XGBoost (Surrogate)" in md
    assert "Random Forest (Baseline)" in md
    assert "Ridge (Physics-Only)" in md


def test_render_benchmark_markdown_matches_saved_report_shape():
    md = render_benchmark_markdown(0.5, 2.0, 0.05)
    assert md.startswith("# Computational Efficiency & Inference Latency Report")
    assert "Architectural Context" in md


def test_benchmark_model_pass_rejects_non_positive_run_count():
    with pytest.raises(ValueError):
        benchmark_model_pass([StubModel()], X, n_runs=0, timer=FakeTimer([0.0, 1.0]))
    with pytest.raises(ValueError):
        benchmark_model_pass([StubModel()], X, n_runs=-5, timer=FakeTimer([0.0, 1.0]))


def test_throughput_hz_zero_latency_is_unbounded_not_a_crash():
    assert throughput_hz(0) == float("inf")
    # The report renderer must survive a sub-timer-resolution latency too.
    assert "inf Hz" in render_benchmark_markdown(0, 2.0, 0.05)


def test_throughput_hz_rejects_negative_latency():
    with pytest.raises(ValueError):
        throughput_hz(-1.0)


def test_render_benchmark_markdown_verdict_follows_latency():
    fast = render_benchmark_markdown(0.5, 2.0, 0.05)
    assert "**Yes (Sub-millisecond)**" in fast
    assert "**Yes (Microsecond level)**" in fast
    slow = render_benchmark_markdown(500.0, 2000.0, 50.0)
    assert "Sub-millisecond" not in slow
    assert "Microsecond" not in slow
    assert slow.count("**No (>= 10 ms)**") == 3


def test_benchmark_model_pass_rejects_empty_model_list():
    with pytest.raises(ValueError):
        benchmark_model_pass([], X, n_runs=3, timer=FakeTimer([0.0, 1.0]))


def test_throughput_hz_rejects_nan_latency():
    with pytest.raises(ValueError):
        throughput_hz(float("nan"))
