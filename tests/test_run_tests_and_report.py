"""Tests for the report-runner helpers in src/run_tests_and_report.py.

Covers the report assembly (pure markdown rendering) and the command
runner — no model files, datasets, or heavy dependencies needed.
"""

import sys

from src.run_tests_and_report import assemble_report, exit_code_for, run_command

TIMESTAMP = "2026-11-21 10:30:00"


def test_assemble_report_embeds_all_four_step_outputs_and_timestamp():
    md = assemble_report("PREDICT", "BENCH", "CORR", "CMAPSS", TIMESTAMP)
    assert "PREDICT" in md
    assert "BENCH" in md
    assert "CORR" in md
    assert "CMAPSS" in md
    assert TIMESTAMP in md
    assert md.startswith("# Digital Twin Integrity & Comprehensive Test Report")
    # data/test.csv has 60 data rows (61 lines including the header).
    assert "(60 records)" in md


def test_assemble_report_defaults_to_all_passed_like_the_old_report():
    md = assemble_report("P", "B", "C", "M", TIMESTAMP)
    assert md.count("✅ **PASSED**") == 5
    assert "❌ **FAILED**" not in md
    assert "ALL SYSTEMS FUNCTIONAL & VERIFIED" in md


def test_assemble_report_marks_a_failed_step_and_flips_overall_status():
    md = assemble_report(
        "P", "B", "C", "M", TIMESTAMP,
        statuses={"predict": False, "benchmark": True,
                  "correlation": True, "cmapss": True},
    )
    # Both accuracy lines come from the predict step.
    assert md.count("❌ **FAILED**") == 2
    assert md.count("✅ **PASSED**") == 3
    assert "ONE OR MORE CHECKS FAILED" in md
    assert "ALL SYSTEMS FUNCTIONAL & VERIFIED" not in md


def test_assemble_report_marks_each_step_independently():
    md = assemble_report(
        "P", "B", "C", "M", TIMESTAMP,
        statuses={"predict": True, "benchmark": False,
                  "correlation": False, "cmapss": True},
    )
    assert "Sub-millisecond Edge Latency (< 10 ms)**: ❌ **FAILED**" in md
    assert "Physics Consistency Correlations**: ❌ **FAILED**" in md
    assert "NASA C-MAPSS Generalization MAE (< 15 cycles)**: ✅ **PASSED**" in md


def test_run_command_returns_stdout_and_zero_on_success(tmp_path):
    out, err, rc = run_command(
        [sys.executable, "-c", "print('hello')"], cwd=str(tmp_path))
    assert out.strip() == "hello"
    assert err == ""
    assert rc == 0


def test_run_command_returns_stderr_and_nonzero_on_failure(tmp_path):
    out, err, rc = run_command(
        [sys.executable, "-c", "import sys; print('boom', file=sys.stderr); sys.exit(3)"],
        cwd=str(tmp_path))
    assert "boom" in err
    assert rc == 3


def test_exit_code_for_is_zero_only_when_all_steps_pass():
    assert exit_code_for({"predict": True, "benchmark": True,
                          "correlation": True, "cmapss": True}) == 0
    assert exit_code_for({"predict": False, "benchmark": True,
                          "correlation": True, "cmapss": True}) == 1
    assert exit_code_for({"predict": True, "benchmark": True,
                          "correlation": True, "cmapss": False}) == 1
