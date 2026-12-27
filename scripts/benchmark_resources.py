
"""
Ask Himanshu â€” Resource utilization benchmark.

Measures:
- Import latency
- Process memory utilization
- Forecasting execution time
- Chronos cold and warm performance
- Export generation overhead

Does not call Pinecone or Groq.
"""

import os
import sys
import gc
import time
import json
import threading
import importlib
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

os.chdir(ROOT)

PROCESS = psutil.Process(os.getpid())

RESULTS = []


def memory_mb():

    return PROCESS.memory_info().rss / (1024 ** 2)


class ResourceMonitor:

    def __init__(self, interval=0.05):

        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None
        self.peak_memory = memory_mb()

    def monitor(self):

        while not self.stop_event.is_set():

            self.peak_memory = max(
                self.peak_memory,
                memory_mb(),
            )

            self.stop_event.wait(self.interval)

    def start(self):

        self.thread = threading.Thread(
            target=self.monitor,
            daemon=True,
        )

        self.thread.start()

    def stop(self):

        self.stop_event.set()

        if self.thread is not None:
            self.thread.join()

        self.peak_memory = max(
            self.peak_memory,
            memory_mb(),
        )


def benchmark(name, function):

    gc.collect()

    before = memory_mb()

    monitor = ResourceMonitor()

    start = time.perf_counter()

    monitor.start()

    output = None
    status = "success"
    error = None

    try:

        output = function()

    except Exception as exc:

        status = "failed"

        error = (
            f"{type(exc).__name__}: {exc}"
        )

    finally:

        monitor.stop()

    elapsed = time.perf_counter() - start

    after = memory_mb()

    record = {
        "benchmark": name,
        "status": status,
        "seconds": round(elapsed, 4),
        "memory_before_mb": round(before, 2),
        "memory_after_mb": round(after, 2),
        "memory_change_mb": round(after - before, 2),
        "peak_memory_mb": round(
            monitor.peak_memory,
            2,
        ),
        "error": error,
    }

    RESULTS.append(record)

    print(
        f"\n[{status.upper()}] {name}"
    )

    print(
        f"  Time: {elapsed:.4f} seconds"
    )

    print(
        f"  RAM before: {before:.2f} MB"
    )

    print(
        f"  RAM after: {after:.2f} MB"
    )

    print(
        f"  Peak RAM: "
        f"{monitor.peak_memory:.2f} MB"
    )

    if error:
        print(f"  Error: {error}")

    return output


print("=" * 65)
print("ASK HIMANSHU â€” PERFORMANCE BENCHMARK")
print("=" * 65)

print(
    f"Logical CPUs: "
    f"{psutil.cpu_count(logical=True)}"
)

print(
    f"System RAM: "
    f"{psutil.virtual_memory().total / 1024**3:.2f} GB"
)

print(
    f"Initial process RAM: "
    f"{memory_mb():.2f} MB"
)


# ==========================================================
# 1. Import performance
# ==========================================================

MODULES = [
    "torch",
    "numpy",
    "pandas",
    "streamlit",
    "statsforecast",
    "statsmodels",
    "plotly",
    "fastembed",
    "pinecone",
    "groq",
    "chronos",
]

for module_name in MODULES:

    module = benchmark(
        f"Import: {module_name}",
        lambda name=module_name:
            importlib.import_module(name),
    )

    if module is None:

        raise RuntimeError(
            f"Required import failed: {module_name}"
        )


# ==========================================================
# 2. Forecasting backend
# ==========================================================

import numpy as np
import pandas as pd

from src.forecasting.schemas import (
    ForecastConfig,
    ModelName,
)

from src.forecasting.backtesting import (
    BacktestConfig,
)

from src.forecasting.pipeline import (
    ForecastingPipeline,
)

from src.forecasting.registry import (
    ModelRegistry,
)

from src.forecasting.results import (
    ForecastResultService,
)


data = pd.read_csv(
    ROOT
    / "data"
    / "sample_datasets"
    / "monthly_demand.csv"
)

baseline_config = ForecastConfig(
    date_column="date",
    target_column="demand",
    id_column="sku",
    frequency="MS",
    horizon=6,
    holdout_periods=6,
    models=[
        ModelName.NAIVE,
        ModelName.SEASONAL_NAIVE,
        ModelName.RECURSIVE_6MA,
    ],
    confidence_levels=[80],
)

backtest_config = BacktestConfig(
    n_folds=3,
    validation_horizon=6,
    step_size=6,
    minimum_training_periods=12,
    reserve_final_holdout=True,
)

pipeline = ForecastingPipeline()

baseline_result = benchmark(
    "Baseline forecasting pipeline",
    lambda: pipeline.run(
        data=data,
        forecast_config=baseline_config,
        backtest_config=backtest_config,
    ),
)

if baseline_result is not None:

    print(
        "\nBaseline summary:",
        baseline_result.summary,
    )


# ==========================================================
# 3. Statistical models
# ==========================================================

statistical_config = (
    baseline_config.model_copy(
        update={
            "models": [
                ModelName.AUTO_ETS,
                ModelName.AUTO_ARIMA,
                ModelName.CROSTON,
                ModelName.TSB,
            ],
        }
    )
)

statistical_result = benchmark(
    "Statistical forecasting pipeline",
    lambda: pipeline.run(
        data=data,
        forecast_config=statistical_config,
        backtest_config=backtest_config,
    ),
)

if statistical_result is not None:

    print(
        "\nStatistical summary:",
        statistical_result.summary,
    )

del statistical_result

gc.collect()


# ==========================================================
# 4. Chronos cold and warm execution
# ==========================================================

chronos_config = (
    baseline_config.model_copy(
        update={
            "models": [
                ModelName.CHRONOS_BOLT_TINY,
            ],
        }
    )
)

registry = ModelRegistry()

chronos_model = registry.create_model(
    ModelName.CHRONOS_BOLT_TINY,
    chronos_config,
)

history = (
    data.groupby("sku")
    .get_group(data["sku"].iloc[0])
    .sort_values("date")["demand"]
    .to_numpy(dtype=float)
)

cold_result = benchmark(
    "Chronos first inference",
    lambda: chronos_model.forecast(
        history,
        6,
    ),
)

if cold_result is not None:

    for iteration in range(1, 4):

        warm_result = benchmark(
            f"Chronos warm inference {iteration}",
            lambda: chronos_model.forecast(
                history,
                6,
            ),
        )

        del warm_result

del cold_result

gc.collect()


# ==========================================================
# 5. Export performance
# ==========================================================

if baseline_result is not None:

    service = benchmark(
        "Result service initialization",
        lambda: ForecastResultService(
            result=baseline_result,
            forecast_config=baseline_config,
            backtest_config=backtest_config,
        ),
    )

    if service is not None:

        for name, function in [
            (
                "CSV export",
                lambda: service.export_csv(
                    "future_forecasts"
                ),
            ),
            (
                "Excel export",
                service.export_excel,
            ),
            (
                "JSON export",
                service.export_json,
            ),
            (
                "ZIP export",
                service.export_zip,
            ),
        ]:

            exported = benchmark(
                name,
                function,
            )

            if exported is not None:

                print(
                    f"  Export size: "
                    f"{len(exported.content) / 1024:.2f} KB"
                )

            del exported

    del service

del baseline_result

gc.collect()


# ==========================================================
# 6. Final resource summary
# ==========================================================

report = pd.DataFrame(RESULTS)

print("\n" + "=" * 65)
print("PERFORMANCE SUMMARY")
print("=" * 65)

print(
    report[
        [
            "benchmark",
            "status",
            "seconds",
            "memory_change_mb",
            "peak_memory_mb",
        ]
    ].to_string(index=False)
)

print(
    f"\nFinal process RAM: "
    f"{memory_mb():.2f} MB"
)

print(
    f"Highest sampled RAM: "
    f"{report['peak_memory_mb'].max():.2f} MB"
)

print(
    f"Successful benchmarks: "
    f"{(report['status'] == 'success').sum()}"
)

print(
    f"Failed benchmarks: "
    f"{(report['status'] == 'failed').sum()}"
)

output_dir = ROOT / "data" / "benchmarks"

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)

report.to_csv(
    output_dir / "resource_benchmark.csv",
    index=False,
)

with open(
    output_dir / "resource_benchmark.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        RESULTS,
        file,
        indent=2,
    )

print(
    "\nReports saved to data/benchmarks/"
)

print("=" * 65)

