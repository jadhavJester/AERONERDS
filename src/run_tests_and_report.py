import subprocess
import os
import sys
import datetime

# Summary lines for the report, keyed by the pipeline step whose exit code
# decides them. The predict step covers both accuracy lines.
SUMMARY_CHECKS = [
    ("predict", "Diagnostic Health Model Accuracy ($R^2 > 0.74$)"),
    ("predict", "Performance Model Accuracy ($R^2 > 0.98$)"),
    ("benchmark", "Sub-millisecond Edge Latency (< 10 ms)"),
    ("correlation", "Physics Consistency Correlations"),
    ("cmapss", "NASA C-MAPSS Generalization MAE (< 15 cycles)"),
]


def run_command(cmd, cwd):
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error running {' '.join(cmd)}:")
        print(result.stderr)
    return result.stdout, result.stderr, result.returncode


def assemble_report(predict_out, bench_out, corr_out, cmapss_out, timestamp,
                    statuses=None):
    """Render the comprehensive test report markdown.

    ``statuses`` maps step names (``predict``, ``benchmark``,
    ``correlation``, ``cmapss``) to booleans — True when that step exited
    0. It defaults to all-passed, which reproduces the previous report
    verbatim. A failed step renders as FAILED in the summary and flips
    the overall status line, so the report never claims a pass for a
    step that actually failed.
    """
    statuses = statuses or {}
    passed = {name: statuses.get(name, True) for name in
              ("predict", "benchmark", "correlation", "cmapss")}

    summary_lines = "\n".join(
        f"- **{label}**: {'✅ **PASSED**' if passed[step] else '❌ **FAILED**'}"
        for step, label in SUMMARY_CHECKS
    )
    overall = ("**Status: ALL SYSTEMS FUNCTIONAL & VERIFIED**"
               if all(passed.values())
               else "**Status: ONE OR MORE CHECKS FAILED — SEE THE SECTIONS ABOVE**")

    return f"""# Digital Twin Integrity & Comprehensive Test Report
Generated on: {timestamp}

This report summarizes the performance, physical consistency, computational speed, and generalizability of the **Physics-Informed Digital Twin** suite.

---

## 1. Turbojet Test Set Validation Results
The models were tested on the unseen `test.csv` (60 records) and validated against the ground truth labels:

```
{predict_out}
```

---

## 2. Computational Speed & Latency Benchmark
Inference speeds were profiled on a single CPU core to verify real-time suitability:

```
{bench_out}
```

---

## 3. Physics Consistency Correlation Results
Spearman and Pearson correlation metrics were verified between the engineered physics proxies and target states:

```
{corr_out}
```

---

## 4. NASA C-MAPSS Generalization Benchmark
Our modeling pipeline was validated against the industry-standard NASA C-MAPSS FD001 dataset:

```
{cmapss_out}
```

---

## 5. System Status Summary
{summary_lines}

{overall}
"""


def exit_code_for(statuses):
    """Process exit code for a run: 0 only when every step passed.

    The report already renders FAILED lines; without this the script
    still exited 0, so CI or a shell caller could not tell a failed
    suite from a passing one.
    """
    return 0 if all(statuses.values()) else 1


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results")

    print("==================================================")
    print("  DIGITAL TWIN SUITE INTEGRITY & TEST RUNNER      ")
    print("==================================================")

    # 1. Run predictions & validation
    print("\n[Test 1/4] Running Turbojet Test Set Validation...")
    predict_out, _, predict_rc = run_command([sys.executable, "src/predict.py"], base_dir)

    # 2. Run inference speed benchmark
    print("\n[Test 2/4] Running Computational Latency Benchmark...")
    bench_out, _, bench_rc = run_command([sys.executable, "src/benchmark_inference.py"], base_dir)

    # 3. Run physics correlation check
    print("\n[Test 3/4] Running Physics Correlation Validation...")
    corr_out, _, corr_rc = run_command([sys.executable, "src/physics_correlation.py"], base_dir)

    # 4. Run NASA C-MAPSS benchmarking
    print("\n[Test 4/4] Running NASA C-MAPSS Generalization Benchmark...")
    cmapss_out, _, cmapss_rc = run_command([sys.executable, "src/cmapss_benchmark.py"], base_dir)

    # 5. Assemble the Comprehensive Test Report
    report_path = os.path.join(results_dir, "comprehensive_test_report.md")
    print(f"\nAssembling comprehensive report to {report_path}...")

    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    statuses = {
        "predict": predict_rc == 0,
        "benchmark": bench_rc == 0,
        "correlation": corr_rc == 0,
        "cmapss": cmapss_rc == 0,
    }
    report_content = assemble_report(
        predict_out, bench_out, corr_out, cmapss_out, timestamp, statuses
    )

    os.makedirs(results_dir, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    print("\nAll tests completed! Comprehensive report saved.")
    print("==================================================")
    return exit_code_for(statuses)

if __name__ == "__main__":
    sys.exit(main())
