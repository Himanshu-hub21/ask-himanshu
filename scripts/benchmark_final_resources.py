
"""
Ask Himanshu - Final resource benchmark.

Measures combined embedding and forecasting
model memory consumption.

No Groq or Pinecone API calls.
"""

import os
import sys
import gc
import time
import json
import threading
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

os.chdir(ROOT)

PROCESS = psutil.Process(os.getpid())

RESULTS = []


def memory_mb():

    return PROCESS.memory_info().rss / 1024**2


def benchmark(name, function):

    gc.collect()

    before = memory_mb()

    peak = [before]

    stop_event = threading.Event()

    def monitor():

        while not stop_event.is_set():

            peak[0] = max(
                peak[0],
                memory_mb(),
            )

            stop_event.wait(0.02)

    thread = threading.Thread(
        target=monitor,
        daemon=True,
    )

    start = time.perf_counter()

    thread.start()

    status = "success"
    error = None
    result = None

    try:

        result = function()

    except Exception as exc:

        status = "failed"

        error = (
            f"{type(exc).__name__}: {exc}"
        )

    finally:

        stop_event.set()

        thread.join()

    elapsed = time.perf_counter() - start

    after = memory_mb()

    peak[0] = max(
        peak[0],
        after,
    )

    record = {
        "benchmark": name,
        "status": status,
        "seconds": round(elapsed, 4),
        "memory_before_mb": round(before, 2),
        "memory_after_mb": round(after, 2),
        "memory_change_mb": round(
            after - before,
            2,
        ),
        "peak_memory_mb": round(peak[0], 2),
        "error": error,
    }

    RESULTS.append(record)

    print(f"\n[{status.upper()}] {name}")

    print(f"  Time: {elapsed:.4f} seconds")

    print(f"  RAM before: {before:.2f} MB")

    print(f"  RAM after: {after:.2f} MB")

    print(f"  Peak RAM: {peak[0]:.2f} MB")

    if error:

        print(f"  Error: {error}")

    return result


print("=" * 65)
print("ASK HIMANSHU - FINAL RESOURCE BENCHMARK")
print("=" * 65)

print(
    f"Initial process RAM: "
    f"{memory_mb():.2f} MB"
)


# ==========================================================
# 1. Application startup dependencies
# ==========================================================

def initialize_startup():

    # Required Windows import order.
    import torch

    import streamlit

    from src.ui.theme import APP_NAME

    from src.ui.session import (
        initialize_session_state,
    )

    from src.ui.components import (
        render_sidebar_brand,
    )

    from src.ui.services import (
        get_backend_information,
    )

    return get_backend_information()


startup = benchmark(
    "Lightweight startup dependencies",
    initialize_startup,
)

if startup is None:

    raise RuntimeError(
        "Startup dependency initialization failed."
    )

print("\nBackend information:")

for key, value in startup.items():

    print(f"  {key}: {value}")


# ==========================================================
# 2. Deferred import verification
# ==========================================================

print("\nDeferred import verification:")

deferred_modules = [
    "src.rag_pipeline",
    "src.forecasting.registry",
    "src.forecasting.pipeline",
    "statsforecast",
    "chronos",
    "fastembed",
    "pinecone",
    "groq",
]

unexpected_imports = []

for module in deferred_modules:

    loaded = module in sys.modules

    print(
        f"  {module}: "
        f"{'LOADED' if loaded else 'DEFERRED'}"
    )

    if loaded:

        unexpected_imports.append(module)


# ==========================================================
# 3. FastEmbed initialization
# ==========================================================

def initialize_embedding_model():

    from src.embeddings import (
        EmbeddingGenerator,
    )

    return EmbeddingGenerator()


embedding_model = benchmark(
    "FastEmbed initialization",
    initialize_embedding_model,
)

if embedding_model is None:

    raise RuntimeError(
        "Embedding initialization failed."
    )


# ==========================================================
# 4. Embedding inference
# ==========================================================

import numpy as np
import pandas as pd


def embed_query(query):

    vector = np.asarray(
        embedding_model.embed_query(query),
        dtype=float,
    )

    assert vector.shape == (384,), (
        f"Unexpected embedding shape: {vector.shape}"
    )

    assert np.isfinite(vector).all()

    assert np.linalg.norm(vector) > 0

    return vector


query = (
    "What forecasting models and data science "
    "projects has Himanshu worked on?"
)

vector = benchmark(
    "FastEmbed first query",
    lambda: embed_query(query),
)

if vector is None:

    raise RuntimeError(
        "Embedding inference failed."
    )

print(f"  Embedding dimension: {len(vector)}")

for iteration in range(1, 4):

    benchmark(
        f"FastEmbed warm query {iteration}",
        lambda: embed_query(query),
    )


# ==========================================================
# 5. Forecasting backend initialization
# ==========================================================

def initialize_forecasting():

    from src.forecasting.registry import (
        ModelRegistry,
    )

    from src.forecasting.pipeline import (
        ForecastingPipeline,
    )

    return (
        ModelRegistry(),
        ForecastingPipeline(),
    )


backend = benchmark(
    "Forecasting backend initialization",
    initialize_forecasting,
)

if backend is None:

    raise RuntimeError(
        "Forecasting initialization failed."
    )

registry, pipeline = backend


from src.forecasting.schemas import (
    ForecastConfig,
    ModelName,
)

from src.forecasting.backtesting import (
    BacktestConfig,
)


data = pd.read_csv(
    ROOT
    / "data"
    / "sample_datasets"
    / "monthly_demand.csv"
)

config = ForecastConfig(
    date_column="date",
    target_column="demand",
    id_column="sku",
    frequency="MS",
    horizon=6,
    holdout_periods=6,
    models=[
        ModelName.CHRONOS_BOLT_TINY,
    ],
    confidence_levels=[80],
)

chronos_model = registry.create_model(
    ModelName.CHRONOS_BOLT_TINY,
    config,
)

history = (
    data.groupby("sku")
    .get_group(data["sku"].iloc[0])
    .sort_values("date")["demand"]
    .to_numpy(dtype=float)
)


# ==========================================================
# 6. Chronos initialization and inference
# ==========================================================

def forecast_chronos():

    result = chronos_model.forecast(
        history,
        6,
    )

    predictions = np.asarray(
        result.predictions
    )

    assert predictions.shape == (6,)

    assert np.isfinite(predictions).all()

    return result


forecast = benchmark(
    "Chronos first inference with FastEmbed loaded",
    forecast_chronos,
)

if forecast is None:

    raise RuntimeError(
        "Chronos inference failed."
    )

for iteration in range(1, 4):

    benchmark(
        f"Chronos warm inference {iteration}",
        forecast_chronos,
    )


# ==========================================================
# 7. Combined forecasting experiment
# ==========================================================

full_config = ForecastConfig(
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
        ModelName.AUTO_ETS,
        ModelName.AUTO_ARIMA,
        ModelName.CROSTON,
        ModelName.TSB,
        ModelName.CHRONOS_BOLT_TINY,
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


def run_full_experiment():

    result = pipeline.run(
        data=data,
        forecast_config=full_config,
        backtest_config=backtest_config,
    )

    assert result.summary["status"] == "success"

    assert result.summary["forecasted_series"] == 8

    assert result.summary["backtest_failed_runs"] == 0

    assert len(result.future_forecasts) == 48

    return result


forecast_result = benchmark(
    "Full eight-model forecasting experiment",
    run_full_experiment,
)

if forecast_result is not None:

    print("\nForecasting summary:")

    for key, value in forecast_result.summary.items():

        print(f"  {key}: {value}")


# ==========================================================
# 8. Export generation
# ==========================================================

if forecast_result is not None:

    from src.forecasting.results import (
        ForecastResultService,
    )

    service = ForecastResultService(
        result=forecast_result,
        forecast_config=full_config,
        backtest_config=backtest_config,
    )

    exported = benchmark(
        "Excel export with both models loaded",
        service.export_excel,
    )

    if exported is not None:

        print(
            f"  Export size: "
            f"{len(exported.content) / 1024:.2f} KB"
        )

    del exported

    del service


# ==========================================================
# 9. Repeated combined inference
# ==========================================================

def repeated_inference():

    for iteration in range(20):

        embed_query(
            f"Explain forecasting concept {iteration}."
        )

        forecast_chronos()

    return True


benchmark(
    "20 alternating embedding and Chronos queries",
    repeated_inference,
)


# ==========================================================
# 10. Cleanup and retained memory
# ==========================================================

del forecast_result

del forecast

del vector

del data

del history

gc.collect()

print(
    f"\nRetained process RAM: "
    f"{memory_mb():.2f} MB"
)

from src.forecasting.models.chronos import (
    ChronosModelCache,
)

print(
    "Chronos cache:",
    ChronosModelCache.cache_info(),
)


# ==========================================================
# 11. Final report
# ==========================================================

report = pd.DataFrame(RESULTS)

peak_memory = float(
    report["peak_memory_mb"].max()
)

successful = int(
    (report["status"] == "success").sum()
)

failed = int(
    (report["status"] == "failed").sum()
)

print("\n" + "=" * 65)
print("FINAL PERFORMANCE SUMMARY")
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
    f"\nSuccessful benchmarks: {successful}"
)

print(
    f"Failed benchmarks: {failed}"
)

print(
    f"Peak sampled RAM: {peak_memory:.2f} MB"
)

print(
    f"Final process RAM: {memory_mb():.2f} MB"
)

print(
    f"Unexpected startup imports: "
    f"{unexpected_imports}"
)

print(
    f"Memory target: 1024 MB"
)

print(
    f"Memory target status: "
    f"{'PASS' if peak_memory < 1024 else 'REVIEW'}"
)


output_dir = ROOT / "data" / "benchmarks"

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)

report.to_csv(
    output_dir / "final_resource_benchmark.csv",
    index=False,
)

summary = {
    "successful_benchmarks": successful,
    "failed_benchmarks": failed,
    "peak_memory_mb": peak_memory,
    "final_memory_mb": round(memory_mb(), 2),
    "unexpected_startup_imports": unexpected_imports,
    "memory_target_mb": 1024,
    "memory_target_passed": peak_memory < 1024,
    "benchmarks": RESULTS,
}

with open(
    output_dir / "final_resource_benchmark.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=2,
    )

print("\nReports saved to data/benchmarks/")

print("=" * 65)

if failed:

    raise SystemExit(1)
