

import os
import time
from pathlib import Path

# Import PyTorch before NumPy and Pandas
# to avoid Windows DLL initialization conflicts.
import torch

import numpy as np
import pandas as pd

from dotenv import load_dotenv
from chronos import BaseChronosPipeline

from src.forecasting.metrics import ForecastMetrics



load_dotenv()


MODEL_ID = os.getenv(
    "CHRONOS_MODEL_ID",
    "amazon/chronos-bolt-tiny"
)

CACHE_DIR = Path(
    os.getenv(
        "CHRONOS_CACHE_DIR",
        ".cache/chronos"
    )
)

CPU_THREADS = int(
    os.getenv("CHRONOS_CPU_THREADS", "4")
)


def main():

    print("=" * 70)
    print("CHRONOS-BOLT TINY INFERENCE TEST")
    print("=" * 70)

    total_start = time.perf_counter()

    torch.set_num_threads(CPU_THREADS)

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"\nModel: {MODEL_ID}")
    print("Device: CPU")
    print("Precision: float32")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Cache: {CACHE_DIR.resolve()}")

    # 1. Load pretrained model

    print("\nLoading pretrained model...")

    start = time.perf_counter()

    pipeline = BaseChronosPipeline.from_pretrained(
        MODEL_ID,
        device_map="cpu",
        torch_dtype=torch.float32,
        cache_dir=str(CACHE_DIR)
    )

    load_seconds = time.perf_counter() - start

    print(
        f"[PASS] Model loading | "
        f"{load_seconds:.3f}s"
    )

    print(
        f"Pipeline type: "
        f"{type(pipeline).__name__}"
    )

    # 2. Load our existing sample dataset

    df = pd.read_csv(
        "data/sample_datasets/monthly_demand.csv"
    )

    series = (
        df[df["sku"] == "SKU_004"]
        .sort_values("date")
    )

    values = series["demand"].to_numpy(
        dtype=np.float32
    )

    horizon = 6

    history = values[:-horizon]

    actual = values[-horizon:]

    context = torch.tensor(
        history,
        dtype=torch.float32
    )

    print("\nDataset: SKU_004")
    print("Pattern: Trend + seasonality")
    print(f"Training observations: {len(history)}")
    print(f"Holdout observations: {len(actual)}")

    # 3. First zero-shot inference

    print("\nGenerating first forecast...")

    start = time.perf_counter()

    with torch.inference_mode():

        quantiles, mean = pipeline.predict_quantiles(
            context=context,
            prediction_length=horizon,
            quantile_levels=[0.1, 0.5, 0.9]
        )

    first_inference = time.perf_counter() - start

    quantiles = (
        quantiles.detach()
        .cpu()
        .numpy()
    )

    mean = (
        mean.detach()
        .cpu()
        .numpy()
    )

    print(
        f"[PASS] Zero-shot inference | "
        f"{first_inference:.4f}s"
    )

    # 4. Validate output dimensions

    print(
        f"\nQuantile shape: {quantiles.shape}"
    )

    print(
        f"Mean output shape: {mean.shape}"
    )

    assert quantiles.shape == (
        1, horizon, 3
    ), f"Unexpected shape: {quantiles.shape}"

    assert mean.shape == (
        1, horizon
    ), f"Unexpected mean shape: {mean.shape}"

    print("[PASS] Forecast output dimensions")

    # 5. Extract quantiles

    p10 = quantiles[0, :, 0]

    p50 = quantiles[0, :, 1]

    p90 = quantiles[0, :, 2]

    assert np.isfinite(quantiles).all()

    assert np.isfinite(mean).all()

    print("[PASS] Finite predictions")

    # 6. Validate quantile ordering

    assert np.all(p10 <= p50)

    assert np.all(p50 <= p90)

    print("[PASS] Quantile ordering")

    # 7. Forecast evaluation

    predictions = np.maximum(
        p50, 0
    )

    metrics = ForecastMetrics.calculate(
        actual=actual,
        predicted=predictions,
        training_history=history,
        season_length=12
    )

    result = pd.DataFrame({
        "date": series["date"].iloc[-horizon:].values,
        "actual": actual,
        "p10": np.maximum(p10, 0),
        "p50": predictions,
        "p90": np.maximum(p90, 0)
    })

    print("\n" + "=" * 70)
    print("CHRONOS FORECAST RESULTS")
    print("=" * 70)

    print(
        result.round(3).to_string(index=False)
    )

    print("\nForecast metrics:")

    for metric in [
        "mae",
        "rmse",
        "mape",
        "wmape",
        "mase",
        "bias",
        "bias_pct"
    ]:

        print(
            f"{metric.upper():12}: "
            f"{metrics[metric]:.4f}"
        )

    print("[PASS] Forecast metrics integration")

    # 8. Prediction interval coverage

    lower = np.maximum(p10, 0)

    upper = np.maximum(p90, 0)

    coverage = np.mean(
        (actual >= lower)
        & (actual <= upper)
    ) * 100

    average_width = np.mean(
        upper - lower
    )

    print(
        f"\n80% interval observed coverage: "
        f"{coverage:.2f}%"
    )

    print(
        f"Average interval width: "
        f"{average_width:.4f}"
    )

    # 9. Warm inference performance

    timings = []

    for _ in range(3):

        start = time.perf_counter()

        with torch.inference_mode():

            q, _ = pipeline.predict_quantiles(
                context=context,
                prediction_length=horizon,
                quantile_levels=[0.1, 0.5, 0.9]
            )

        timings.append(
            time.perf_counter() - start
        )

        assert q.shape == (1, horizon, 3)

    print("[PASS] Repeated inference")

    # 10. Input history preservation

    np.testing.assert_array_equal(
        context.cpu().numpy(),
        history
    )

    print("[PASS] Input history preservation")

    # 11. Model cache size

    cache_size = sum(
        file.stat().st_size
        for file in CACHE_DIR.rglob("*")
        if file.is_file()
        and not file.is_symlink()
    ) / (1024 ** 2)

    print("\n" + "=" * 70)
    print("PERFORMANCE SUMMARY")
    print("=" * 70)

    print(
        f"Model loading time       : "
        f"{load_seconds:.4f}s"
    )

    print(
        f"First inference time     : "
        f"{first_inference:.4f}s"
    )

    print(
        f"Mean warm inference time : "
        f"{np.mean(timings):.4f}s"
    )

    print(
        f"Median warm inference    : "
        f"{np.median(timings):.4f}s"
    )

    print(
        f"Cache directory size     : "
        f"{cache_size:.2f} MB"
    )

    print(
        f"Total execution time     : "
        f"{time.perf_counter() - total_start:.3f}s"
    )

    print("\nAll Chronos inference tests passed.")


if __name__ == "__main__":

    main()
