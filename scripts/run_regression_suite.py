"""Ask Himanshu — offline regression test runner.

Place this file in scripts/ and run from the project root:
    uv run --locked python scripts/run_regression_suite.py

No new dependencies. Tests execute in separate Python processes.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter


# Known test files from the development history. Unrecognized files are
# listed, not automatically executed: some tests call paid/live APIs.
CORE = {
    "schemas": [
        "test_schemas",
        "test_forecasting_schemas",
    ],
    "forecasting": [
        "test_forecasting_dependencies",
        "test_statsforecast",
        "test_forecasting_validation",
        "test_forecasting_preprocessing",
        "test_forecasting_framework",
        "test_baseline_models",
        "test_statistical_models",
        "test_model_registry",
        "test_forecasting_metrics",
        "test_demand_pattern",
        "test_backtesting",
        "test_model_selection",
        "test_forecasting_pipeline",
        "test_forecasting_results",
    ],
    "ui_analytics": [
        "test_ui_foundation",
        "test_model_benchmark",
    ],
    "security": [
        "test_rate_limiter",
        "test_privacy_security",
        "test_rag_security_integration",
        "test_file_guard",
    ],
}

# Run matching files if present; names vary across versions of the project.
OPTIONAL = {
    "ui_analytics": [
        "test_decomposition",
        "test_time_series_decomposition",
        "test_stationarity",
        "test_time_series_stationarity",
        "test_outliers",
        "test_time_series_outliers",
        "test_rolling_statistics",
        "test_time_series_exports",
        "test_time_series_data",
        "test_ui_components",
    ],
    "security": [
        "test_privacy_edge_cases",
        "test_privacy_edge",
        "test_prompt_guard",
        "test_prompt_guard_security",
        "test_security_integration",
        "test_input_security",
    ],
}

# Explicit opt-in only: may require cached models or prepared benchmark data.
CACHED_MODELS = [
    "test_document_processing",
    "test_embedding_service",
    "test_chronos_inference",
    "test_chronos_model",
    "test_forecasting_integration",
]

LIVE_EXCLUDED = {
    "test_llm_handler",
    "test_rag_pipeline",
    "list_groq_models",
    "benchmark_llm_models",
    "evaluate_rag",
    "test_vector_store",
}

# Block real Python socket operations, in addition to cache-only settings.
# This is a best-effort guard, not an OS-level network sandbox.
BOOTSTRAP = r"""
import runpy
import socket
import sys

def blocked(*args, **kwargs):
    raise RuntimeError("Network access disabled by offline regression runner")

socket.socket.connect = blocked
socket.socket.connect_ex = blocked
socket.socket.sendto = blocked
socket.getaddrinfo = blocked
socket.gethostbyname = blocked
socket.gethostbyname_ex = blocked
module = sys.argv[1]
sys.argv = [module]
runpy.run_module(module, run_name="__main__", alter_sys=True)
"""

FAIL_RE = re.compile(
    r"(?im)^\s*(?:\[FAIL\]|FAIL:|Failed\s*:\s*[1-9]\d*\b|"
    r"Failed\s+(?:checks|tests)\s*:\s*[1-9]\d*\b|"
    r"FAILED\s*\(|FAILED\s+\b)"
)
PASS_RE = re.compile(
    r"(?im)(?:^\s*\[PASS\]|^\s*PASS:|^\s*OK\s*$|"
    r"all\s+[^\r\n]*\b(?:passed|checks passed)\b)"
)


def find_root():
    # Allows the downloaded file to be run from root or from scripts/.
    for path in (Path.cwd(), Path(__file__).resolve().parent,
                 Path(__file__).resolve().parent.parent):
        if (path / "pyproject.toml").is_file() and (path / "tests").is_dir():
            return path
    raise SystemExit("Run from the portfolio_rag project root.")


def environment(root):
    env = os.environ.copy()
    # Keep normal environment settings so the existing mocking tests work.
    # No secrets or environment values are written to the regression report.
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(root) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return env


def classify(returncode, output):
    if returncode != 0:
        return "FAIL", f"Exit code {returncode}"
    if FAIL_RE.search(output):
        return "FAIL", "Failure marker in test output"
    if not PASS_RE.search(output):
        return "UNVERIFIED", "No recognized success marker in output"
    return "PASS", ""


def run_test(root, module, group, timeout):
    start = perf_counter()
    output = ""
    try:
        process = subprocess.run(
            [sys.executable, "-c", BOOTSTRAP, f"tests.{module}"],
            cwd=root,
            env=environment(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        output = process.stdout + "\n" + process.stderr
        status, reason = classify(process.returncode, output)
        returncode = process.returncode
    except subprocess.TimeoutExpired as exc:
        status, reason, returncode = "TIMEOUT", f"Exceeded {timeout}s", None
        def to_text(data):
            if isinstance(data, bytes):
                return data.decode("utf-8", errors="replace")
            return data or ""
        output = to_text(exc.stdout) + "\n" + to_text(exc.stderr)
    except OSError as exc:
        status, reason, returncode = "FAIL", type(exc).__name__, None
    result = {
        "module": module,
        "group": group,
        "status": status,
        "reason": reason,
        "exit_code": returncode,
        "seconds": round(perf_counter() - start, 3),
    }
    return result, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Show the plan; run nothing.")
    parser.add_argument("--group", choices=["all", *CORE], default="all")
    parser.add_argument("--include-cached-models", action="store_true",
                        help="Include cached-model and full integration tests; network remains blocked.")
    parser.add_argument("--timeout", type=int, default=180,
                        help="Maximum seconds per test module (default: 180).")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--verbose", action="store_true",
                        help="Print child output to terminal; raw output is not saved.")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    root = find_root()
    discovered = {path.stem for path in (root / "tests").glob("*.py")
                  if path.name.startswith(("test_", "benchmark_", "evaluate_", "list_"))}

    groups = CORE.keys() if args.group == "all" else [args.group]
    plan = []
    missing = []
    for group in groups:
        for module in CORE[group]:
            if module in discovered:
                plan.append((group, module))
            else:
                missing.append((group, module))
        for module in OPTIONAL.get(group, []):
            if module in discovered:
                plan.append((group, module))
    if args.include_cached_models and args.group in ("all", "forecasting"):
        for module in CACHED_MODELS:
            if module in discovered:
                plan.append(("cached_models", module))
            else:
                missing.append(("cached_models", module))

    planned_names = {module for _, module in plan}
    excluded_live = sorted(discovered & LIVE_EXCLUDED)
    not_run = sorted(discovered - planned_names - LIVE_EXCLUDED)
    print("=" * 76)
    print("ASK HIMANSHU — OFFLINE REGRESSION SUITE")
    print("=" * 76)
    print(f"Selected group: {args.group}")
    print(f"Planned modules: {len(plan)}")
    print(f"Missing required modules: {len(missing)}")
    print(f"Known live tests excluded: {len(excluded_live)}")
    print(f"Other modules not selected: {len(not_run)}")
    for _, module in missing:
        print(f"  MISSING: {module}")
    for module in excluded_live:
        print(f"  LIVE EXCLUDED: {module}")
    for module in not_run:
        print(f"  NOT SELECTED: {module}")

    if args.list:
        for i, (group, module) in enumerate(plan, 1):
            print(f"  {i:02d}. [{group}] {module}")
        return 1 if missing or not plan else 0

    if not plan and not missing:
        print("No test modules selected.")
        return 1

    start = perf_counter()
    results = [
        {"group": group, "module": module, "status": "MISSING",
         "reason": "Required test file not found", "exit_code": None, "seconds": 0}
        for group, module in missing
    ]
    for i, (group, module) in enumerate(plan, 1):
        print(f"\n[{i:02d}/{len(plan):02d}] {module}", flush=True)
        result, output = run_test(root, module, group, args.timeout)
        results.append(result)
        print(f"  {result['status']} | {result['seconds']:.3f}s"
              + (f" | {result['reason']}" if result["reason"] else ""), flush=True)
        if args.verbose:
            print(output.rstrip())
        elif result["status"] != "PASS":
            # Re-run an individual failed module yourself for full output.
            lines = output.strip().splitlines()
            if lines:
                print("  Last output lines:")
                print("\n".join(lines[-15:]))
        if args.fail_fast and result["status"] != "PASS":
            break

    executed = {item["module"] for item in results}
    for group, module in plan:
        if module not in executed:
            results.append({"group": group, "module": module,
                            "status": "NOT_RUN", "reason": "Stopped early",
                            "exit_code": None, "seconds": 0})

    counts = {}
    for result in results:
        counts[result["status"]] = counts.get(result["status"], 0) + 1
    all_passed = bool(results) and all(item["status"] == "PASS" for item in results)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "group": args.group,
        "cached_models_included": args.include_cached_models,
        "planned_modules": len(plan) + len(missing),
        "status": "pass" if all_passed else "needs_attention",
        "counts": counts,
        "elapsed_seconds": round(perf_counter() - start, 3),
        "excluded_live_modules": excluded_live,
        "other_modules_not_selected": not_run,
        "results": results,
    }
    report_dir = root / "data" / "processed" / "regression"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "regression_summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 76)
    print("REGRESSION SUMMARY")
    print("=" * 76)
    for status in ("PASS", "FAIL", "TIMEOUT", "UNVERIFIED", "MISSING", "NOT_RUN"):
        print(f"{status:12}: {counts.get(status, 0)}")
    print(f"Total time  : {report['elapsed_seconds']:.3f}s")
    print(f"Report      : {report_path.relative_to(root)}")
    if all_passed:
        print("ALL SELECTED REGRESSION MODULES PASSED")
    else:
        print("REGRESSION NEEDS ATTENTION")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
