
from pathlib import Path
import time
import warnings
import json

# Windows DLL initialization workaround.
# PyTorch must be imported before NumPy and Pandas.
import torch

import numpy as np
import pandas as pd

from src.forecasting.schemas import ForecastConfig

from src.forecasting.preprocessing import (
    ForecastPreprocessor
)

from src.forecasting.registry import ModelRegistry

from src.forecasting.metrics import ForecastMetrics

from src.forecasting.models.chronos import (
    ChronosModelCache
)


DATA_PATH = Path(
    "data/sample_datasets/monthly_demand.csv"
)

# Preserve the previous seven-model benchmark.
OUTPUT_DIR = Path(
    "data/processed/forecast_benchmark_foundation"
)


def calculate_interval_metrics(
    actual,
    lower,
    upper
):

    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if not (
        actual.shape == lower.shape == upper.shape
    ):
        raise ValueError(
            "Prediction interval shape mismatch."
        )

    if not (
        np.isfinite(lower).all()
        and np.isfinite(upper).all()
    ):
        raise ValueError(
            "Non-finite prediction intervals."
        )

    if np.any(lower > upper):
        raise ValueError(
            "Invalid prediction interval ordering."
        )

    mask = np.isfinite(actual)

    if not mask.any():
        return {
            "coverage_pct": np.nan,
            "mean_width": np.nan,
            "covered_observations": 0,
            "interval_observations": 0,
            "interval_width_sum": 0.0
        }

    actual = actual[mask]
    lower = lower[mask]
    upper = upper[mask]

    covered = (
        (actual >= lower)
        & (actual <= upper)
    )

    widths = upper - lower

    return {
        "coverage_pct": float(
            covered.mean() * 100
        ),
        "mean_width": float(
            widths.mean()
        ),
        "covered_observations": int(
            covered.sum()
        ),
        "interval_observations": int(
            len(actual)
        ),
        "interval_width_sum": float(
            widths.sum()
        )
    }


def main():

    print("=" * 90)
    print("TRADITIONAL VS FOUNDATION MODEL BENCHMARK")
    print("=" * 90)

    start = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Ensure the first Chronos forecast measures
    # model loading from the existing disk cache.
    ChronosModelCache.clear()

    df = pd.read_csv(DATA_PATH)

    registry = ModelRegistry()

    config = ForecastConfig(
        date_column="date",
        target_column="demand",
        id_column="sku",
        frequency="MS",
        horizon=6,
        holdout_periods=6,
        ranking_metric="wmape",
        confidence_levels=[80],
        models=[
            spec.name
            for spec in registry.list_models()
        ]
    )

    processor = ForecastPreprocessor()

    prepared = processor.preprocess(
        df, config
    )

    patterns = (
        df.groupby("sku")["demand_pattern"]
        .first()
        .to_dict()
    )

    print(f"\nDataset: {DATA_PATH}")
    print(f"Total rows: {len(df)}")
    print(
        f"Total series: "
        f"{prepared.summary['total_series']}"
    )
    print(f"Models: {len(config.models)}")
    print(f"Frequency: {config.frequency.value}")
    print(f"Season length: {config.season_length}")
    print(f"Forecast horizon: {config.horizon}")
    print(f"Holdout periods: {config.holdout_periods}")
    print(f"Ranking metric: {config.ranking_metric.value}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    print("\nSelected models:")

    for model_name in config.models:

        spec = registry.get_spec(model_name)

        print(
            f"  {spec.display_name:25} "
            f"{spec.category}"
        )

    results = []

    prediction_records = []

    interval_records = []

    failures = []

    skipped = []

    total_runs = (
        prepared.summary["total_series"]
        * len(config.models)
    )

    completed = 0

    for series_id, training in (
        prepared.training_data.groupby(
            "unique_id"
        )
    ):

        holdout = prepared.holdout_data[
            prepared.holdout_data["unique_id"]
            == series_id
        ].sort_values("ds")

        history = (
            training.sort_values("ds")["y"]
            .to_numpy(dtype=float)
        )

        actual = holdout["y"].to_numpy(
            dtype=float
        )

        pattern = patterns.get(
            series_id,
            "unknown"
        )

        print(
            f"\n{series_id} | {pattern}"
        )

        print(
            f"Training: {len(history)} | "
            f"Holdout: {len(actual)}"
        )

        print("-" * 90)

        for model_name in config.models:

            completed += 1

            name = model_name.value

            spec = registry.get_spec(
                model_name
            )

            eligibility = (
                prepared.model_eligibility[
                    series_id
                ][name]
            )

            if not eligibility["eligible"]:

                reason = (
                    eligibility.get("reason")
                    or "Model is ineligible."
                )

                skipped.append({
                    "unique_id": series_id,
                    "demand_pattern": pattern,
                    "model": name,
                    "reason": reason
                })

                print(
                    f"[{completed:02}/{total_runs}] "
                    f"[SKIP] {name}: {reason}"
                )

                continue

            run_start = time.perf_counter()

            try:

                # Capture warnings generated during
                # model initialization and execution.

                with warnings.catch_warnings(
                    record=True
                ) as captured:

                    warnings.simplefilter(
                        "always"
                    )

                    model = registry.create_model(
                        model_name,
                        config
                    )

                    forecast = model.forecast(
                        history,
                        horizon=len(actual)
                    )

                model_run_seconds = (
                    time.perf_counter()
                    - run_start
                )

                metrics = ForecastMetrics.calculate(
                    actual=actual,
                    predicted=forecast.predictions,
                    training_history=history,
                    season_length=config.season_length
                )

                metadata = forecast.metadata

                external_warnings = [
                    str(item.message)
                    for item in captured
                ]

                internal_warnings = metadata.get(
                    "warnings",
                    []
                )

                warning_messages = list(
                    dict.fromkeys(
                        external_warnings
                        + internal_warnings
                    )
                )

                warning_count = (
                    len(captured)
                    + metadata.get(
                        "warning_count",
                        0
                    )
                )

                model_loading_seconds = (
                    metadata.get(
                        "model_loading_seconds",
                        0.0
                    )
                )

                inference_seconds = metadata.get(
                    "inference_seconds",
                    np.nan
                )

                cache_hit = metadata.get(
                    "cache_hit",
                    None
                )

                interval_metrics = {}

                run_interval_records = []

                for level, bounds in (
                    forecast.intervals.items()
                ):

                    lower = np.asarray(
                        bounds["lower"],
                        dtype=float
                    )

                    upper = np.asarray(
                        bounds["upper"],
                        dtype=float
                    )

                    interval_result = (
                        calculate_interval_metrics(
                            actual,
                            lower,
                            upper
                        )
                    )

                    interval_metrics[level] = (
                        interval_result
                    )

                    run_interval_records.append({
                        "unique_id": series_id,
                        "demand_pattern": pattern,
                        "model": name,
                        "confidence_level": level,
                        **interval_result
                    })

                interval_80 = (
                    interval_metrics.get(80, {})
                )

                run_predictions = []

                for i, (date, y, prediction) in enumerate(
                    zip(
                        holdout["ds"],
                        actual,
                        forecast.predictions
                    )
                ):

                    record = {
                        "unique_id": series_id,
                        "demand_pattern": pattern,
                        "model": name,
                        "category": spec.category,
                        "date": date,
                        "actual": y,
                        "prediction": prediction,
                        "error": prediction - y,
                        "absolute_error": abs(
                            prediction - y
                        ),
                        "lower_80": np.nan,
                        "upper_80": np.nan,
                        "covered_80": None
                    }

                    if 80 in forecast.intervals:

                        bounds = (
                            forecast.intervals[80]
                        )

                        lower = float(
                            bounds["lower"][i]
                        )

                        upper = float(
                            bounds["upper"][i]
                        )

                        record["lower_80"] = lower

                        record["upper_80"] = upper

                        if np.isfinite(y):

                            record["covered_80"] = bool(
                                lower <= y <= upper
                            )

                    run_predictions.append(
                        record
                    )

                # Commit records only after the entire
                # forecast and evaluation succeed.

                results.append({
                    "unique_id": series_id,
                    "demand_pattern": pattern,
                    "model": name,
                    "category": spec.category,
                    "training_observations": len(
                        history
                    ),
                    "holdout_observations": len(
                        actual
                    ),
                    **metrics,
                    "execution_seconds": (
                        forecast.execution_seconds
                    ),
                    "model_run_seconds": (
                        model_run_seconds
                    ),
                    "model_loading_seconds": (
                        model_loading_seconds
                    ),
                    "inference_seconds": (
                        inference_seconds
                    ),
                    "cache_hit": cache_hit,
                    "context_length": metadata.get(
                        "context_length",
                        np.nan
                    ),
                    "context_truncated": metadata.get(
                        "context_truncated",
                        False
                    ),
                    "point_forecast": metadata.get(
                        "point_forecast",
                        "model_default"
                    ),
                    "coverage_80_pct": (
                        interval_80.get(
                            "coverage_pct",
                            np.nan
                        )
                    ),
                    "mean_interval_width_80": (
                        interval_80.get(
                            "mean_width",
                            np.nan
                        )
                    ),
                    "covered_observations_80": (
                        interval_80.get(
                            "covered_observations",
                            0
                        )
                    ),
                    "interval_observations_80": (
                        interval_80.get(
                            "interval_observations",
                            0
                        )
                    ),
                    "interval_width_sum_80": (
                        interval_80.get(
                            "interval_width_sum",
                            0.0
                        )
                    ),
                    "quantile_crossing_count": (
                        metadata.get(
                            "quantile_crossing_count",
                            0
                        )
                    ),
                    "retry_used": metadata.get(
                        "retry_used",
                        False
                    ),
                    "attempt_count": metadata.get(
                        "attempt_count",
                        1
                    ),
                    "warning_count": warning_count,
                    "warnings": " | ".join(
                        warning_messages
                    )
                })

                prediction_records.extend(
                    run_predictions
                )

                interval_records.extend(
                    run_interval_records
                )

                message = (
                    f"[{completed:02}/{total_runs}] "
                    f"{name:20} "
                    f"WMAPE={metrics['wmape']:8.2f}% "
                    f"MAE={metrics['mae']:8.2f} "
                    f"Time={forecast.execution_seconds:.4f}s"
                )

                if spec.category == "foundation":

                    cache_status = (
                        "WARM"
                        if cache_hit
                        else "COLD"
                    )

                    message += (
                        f" | {cache_status}"
                        f" | Inference="
                        f"{inference_seconds:.4f}s"
                    )

                    if interval_80:

                        message += (
                            f" | Coverage80="
                            f"{interval_80['coverage_pct']:.1f}%"
                        )

                print(message)

            except Exception as error:

                failures.append({
                    "unique_id": series_id,
                    "demand_pattern": pattern,
                    "model": name,
                    "error_type": (
                        type(error).__name__
                    ),
                    "error": str(error),
                    "execution_seconds": (
                        time.perf_counter()
                        - run_start
                    )
                })

                print(
                    f"[{completed:02}/{total_runs}] "
                    f"[FAIL] {name}: {error}"
                )

    # =====================================================
    # CREATE REPORT DATAFRAMES
    # =====================================================

    results_df = pd.DataFrame(results)

    predictions_df = pd.DataFrame(
        prediction_records
    )

    intervals_df = pd.DataFrame(
        interval_records,
        columns=[
            "unique_id",
            "demand_pattern",
            "model",
            "confidence_level",
            "coverage_pct",
            "mean_width",
            "covered_observations",
            "interval_observations",
            "interval_width_sum"
        ]
    )

    failures_df = pd.DataFrame(
        failures,
        columns=[
            "unique_id",
            "demand_pattern",
            "model",
            "error_type",
            "error",
            "execution_seconds"
        ]
    )

    skipped_df = pd.DataFrame(
        skipped,
        columns=[
            "unique_id",
            "demand_pattern",
            "model",
            "reason"
        ]
    )

    failures_df.to_csv(
        OUTPUT_DIR / "failures.csv",
        index=False
    )

    skipped_df.to_csv(
        OUTPUT_DIR / "skipped.csv",
        index=False
    )

    if results_df.empty:

        raise RuntimeError(
            "All benchmark model executions "
            "failed or were skipped."
        )

    # =====================================================
    # MODEL RANKING
    # =====================================================

    # Rank models independently for each SKU.
    # Undefined WMAPE values are not ranked.
    # Tied champions are preserved.

    results_df["rank"] = (
        results_df.groupby("unique_id")["wmape"]
        .rank(method="min")
    )

    results_df = results_df.sort_values(
        ["unique_id", "rank", "model"],
        na_position="last"
    )

    champions = results_df[
        results_df["rank"] == 1
    ].copy()

    # Restrict overall accuracy comparison to
    # series successfully forecast by every model.

    coverage = results_df.groupby(
        "unique_id"
    )["model"].nunique()

    common_series = coverage[
        coverage == len(config.models)
    ].index

    comparable = results_df[
        results_df["unique_id"].isin(
            common_series
        )
    ]

    comparable_champions = champions[
        champions["unique_id"].isin(
            common_series
        )
    ]

    if len(common_series) == 0:

        print(
            "\n[WARNING] No common successfully "
            "forecast series. Overall accuracy "
            "comparison will be undefined."
        )

    # =====================================================
    # OVERALL MODEL LEADERBOARD
    # =====================================================

    leaderboard_rows = []

    for model_name in config.models:

        name = model_name.value

        spec = registry.get_spec(
            model_name
        )

        all_successful = results_df[
            results_df["model"] == name
        ]

        group = comparable[
            comparable["model"] == name
        ]

        total_actual = group[
            "absolute_actual_sum"
        ].sum()

        total_observations = group[
            "observations"
        ].sum()

        total_absolute_error = group[
            "absolute_error_sum"
        ].sum()

        pooled_wmape = (
            ForecastMetrics.safe_divide(
                total_absolute_error * 100,
                total_actual
            )
        )

        pooled_mae = (
            ForecastMetrics.safe_divide(
                total_absolute_error,
                total_observations
            )
        )

        pooled_rmse = np.sqrt(
            ForecastMetrics.safe_divide(
                (
                    group["rmse"] ** 2
                    * group["observations"]
                ).sum(),
                total_observations
            )
        )

        pooled_bias = (
            ForecastMetrics.safe_divide(
                (
                    group["bias"]
                    * group["observations"]
                ).sum(),
                total_observations
            )
        )

        pooled_bias_pct = (
            ForecastMetrics.safe_divide(
                (
                    group["bias"]
                    * group["observations"]
                ).sum() * 100,
                total_actual
            )
        )

        pooled_coverage_80 = (
            ForecastMetrics.safe_divide(
                group[
                    "covered_observations_80"
                ].sum() * 100,
                group[
                    "interval_observations_80"
                ].sum()
            )
        )

        pooled_interval_width_80 = (
            ForecastMetrics.safe_divide(
                group[
                    "interval_width_sum_80"
                ].sum(),
                group[
                    "interval_observations_80"
                ].sum()
            )
        )

        warm_runs = all_successful[
            all_successful["cache_hit"].eq(True)
        ]

        cold_runs = all_successful[
            all_successful["cache_hit"].eq(False)
        ]

        leaderboard_rows.append({
            "model": name,
            "category": spec.category,
            "successful_series": len(
                all_successful
            ),
            "comparable_series": len(group),
            "failed_series": int(
                (
                    failures_df["model"] == name
                ).sum()
            ),
            "skipped_series": int(
                (
                    skipped_df["model"] == name
                ).sum()
            ),
            "pooled_wmape": pooled_wmape,
            "pooled_mae": pooled_mae,
            "pooled_rmse": pooled_rmse,
            "pooled_bias": pooled_bias,
            "pooled_bias_pct": pooled_bias_pct,
            "mean_series_wmape": (
                group["wmape"].mean()
            ),
            "mean_mae": group["mae"].mean(),
            "mean_rmse": group["rmse"].mean(),
            "mean_mape": group["mape"].mean(),
            "mean_mase": group["mase"].mean(),
            "champion_count": int(
                (
                    comparable_champions["model"]
                    == name
                ).sum()
            ),
            "all_series_champion_count": int(
                (
                    champions["model"] == name
                ).sum()
            ),
            "total_seconds": (
                all_successful[
                    "execution_seconds"
                ].sum()
            ),
            "mean_seconds": (
                all_successful[
                    "execution_seconds"
                ].mean()
            ),
            "total_model_run_seconds": (
                all_successful[
                    "model_run_seconds"
                ].sum()
            ),
            "mean_model_run_seconds": (
                all_successful[
                    "model_run_seconds"
                ].mean()
            ),
            "total_model_loading_seconds": (
                all_successful[
                    "model_loading_seconds"
                ].sum()
            ),
            "mean_inference_seconds": (
                all_successful[
                    "inference_seconds"
                ].mean()
            ),
            "mean_warm_inference_seconds": (
                warm_runs[
                    "inference_seconds"
                ].mean()
            ),
            "warm_cache_runs": len(warm_runs),
            "cold_cache_runs": len(cold_runs),
            "coverage_80_pct": pooled_coverage_80,
            "mean_interval_width_80": (
                pooled_interval_width_80
            ),
            "interval_observations_80": int(
                group[
                    "interval_observations_80"
                ].sum()
            ),
            "quantile_crossing_count": int(
                all_successful[
                    "quantile_crossing_count"
                ].sum()
            ),
            "retry_count": int(
                all_successful[
                    "retry_used"
                ].sum()
            ),
            "warning_count": int(
                all_successful[
                    "warning_count"
                ].sum()
            )
        })

    leaderboard = pd.DataFrame(
        leaderboard_rows
    ).sort_values(
        "pooled_wmape",
        na_position="last"
    )

    leaderboard["overall_rank"] = (
        leaderboard["pooled_wmape"]
        .rank(method="min")
    )

    # =====================================================
    # DEMAND PATTERN COMPARISON
    # =====================================================

    pattern_comparison = (
        results_df.pivot_table(
            index=[
                "unique_id",
                "demand_pattern"
            ],
            columns="model",
            values="wmape",
            aggfunc="first"
        )
        .reset_index()
    )

    # =====================================================
    # FOUNDATION MODEL DIAGNOSTICS
    # =====================================================

    foundation_results = results_df[
        results_df["category"] == "foundation"
    ].copy()

    foundation_leaderboard = leaderboard[
        leaderboard["category"] == "foundation"
    ].copy()

    # =====================================================
    # SAVE REPORTS
    # =====================================================

    results_df.to_csv(
        OUTPUT_DIR / "model_results.csv",
        index=False
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False
    )

    champions.to_csv(
        OUTPUT_DIR / "champions.csv",
        index=False
    )

    leaderboard.to_csv(
        OUTPUT_DIR / "leaderboard.csv",
        index=False
    )

    intervals_df.to_csv(
        OUTPUT_DIR / "prediction_intervals.csv",
        index=False
    )

    pattern_comparison.to_csv(
        OUTPUT_DIR / "demand_pattern_comparison.csv",
        index=False
    )

    foundation_results.to_csv(
        OUTPUT_DIR / "foundation_model_results.csv",
        index=False
    )

    foundation_leaderboard.to_csv(
        OUTPUT_DIR / "foundation_model_summary.csv",
        index=False
    )

    benchmark_seconds = (
        time.perf_counter() - start
    )

    summary = {
        "dataset": str(DATA_PATH),
        "total_rows": int(len(df)),
        "total_series": int(
            prepared.summary["total_series"]
        ),
        "models": [
            model.value
            for model in config.models
        ],
        "total_models": len(config.models),
        "frequency": config.frequency.value,
        "season_length": config.season_length,
        "forecast_horizon": config.horizon,
        "holdout_periods": config.holdout_periods,
        "ranking_metric": config.ranking_metric.value,
        "confidence_levels": config.confidence_levels,
        "total_executions": total_runs,
        "successful": len(results_df),
        "failed": len(failures_df),
        "skipped": len(skipped_df),
        "comparable_series": len(common_series),
        "common_series_ids": [
            str(series_id)
            for series_id in common_series
        ],
        "total_predictions": len(predictions_df),
        "benchmark_seconds": benchmark_seconds,
        "torch_version": str(torch.__version__),
        "cuda_available": torch.cuda.is_available(),
        "chronos_cache": (
            ChronosModelCache.cache_info()
        ),
        "config": config.model_dump(
            mode="json"
        )
    }

    with open(
        OUTPUT_DIR / "benchmark_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            allow_nan=False
        )

    # =====================================================
    # PRINT OVERALL LEADERBOARD
    # =====================================================

    print("\n" + "=" * 90)
    print("OVERALL MODEL LEADERBOARD")
    print("=" * 90)

    print(
        leaderboard[[
            "overall_rank",
            "model",
            "successful_series",
            "comparable_series",
            "pooled_wmape",
            "pooled_bias_pct",
            "champion_count",
            "total_seconds"
        ]]
        .round(4)
        .to_string(index=False)
    )

    # =====================================================
    # PRINT DEMAND PATTERN CHAMPIONS
    # =====================================================

    print("\n" + "=" * 90)
    print("CHAMPION MODEL BY DEMAND PATTERN")
    print("=" * 90)

    print(
        champions[[
            "unique_id",
            "demand_pattern",
            "model",
            "wmape",
            "mae",
            "bias_pct"
        ]]
        .round(4)
        .to_string(index=False)
    )

    # =====================================================
    # PRINT DEMAND PATTERN COMPARISON
    # =====================================================

    print("\n" + "=" * 90)
    print("WMAPE BY DEMAND PATTERN")
    print("=" * 90)

    print(
        pattern_comparison
        .round(2)
        .to_string(index=False)
    )

    # =====================================================
    # PRINT FOUNDATION MODEL ACCURACY
    # =====================================================

    print("\n" + "=" * 90)
    print("FOUNDATION MODEL ACCURACY")
    print("=" * 90)

    if not foundation_results.empty:

        print(
            foundation_results[[
                "unique_id",
                "demand_pattern",
                "wmape",
                "mae",
                "mase",
                "bias_pct",
                "rank",
                "coverage_80_pct",
                "mean_interval_width_80"
            ]]
            .round(4)
            .to_string(index=False)
        )

    else:

        print(
            "No successful foundation model forecasts."
        )

    # =====================================================
    # PRINT FOUNDATION MODEL PERFORMANCE
    # =====================================================

    print("\n" + "=" * 90)
    print("FOUNDATION MODEL PERFORMANCE")
    print("=" * 90)

    for _, row in (
        foundation_leaderboard.iterrows()
    ):

        print(f"\nModel: {row['model']}")

        print(
            "Model loading time: "
            f"{row['total_model_loading_seconds']:.4f}s"
        )

        print(
            "Mean inference time: "
            f"{row['mean_inference_seconds']:.4f}s"
        )

        print(
            "Mean warm inference time: "
            f"{row['mean_warm_inference_seconds']:.4f}s"
        )

        print(
            "Cold cache runs: "
            f"{row['cold_cache_runs']}"
        )

        print(
            "Warm cache runs: "
            f"{row['warm_cache_runs']}"
        )

        print(
            "Total execution time: "
            f"{row['total_seconds']:.4f}s"
        )

        print(
            "Total model run time: "
            f"{row['total_model_run_seconds']:.4f}s"
        )

        print(
            "Observed 80% interval coverage: "
            f"{row['coverage_80_pct']:.2f}%"
        )

        print(
            "Average 80% interval width: "
            f"{row['mean_interval_width_80']:.4f}"
        )

        print(
            "Evaluated interval observations: "
            f"{row['interval_observations_80']}"
        )

        print(
            "Quantile crossings: "
            f"{row['quantile_crossing_count']}"
        )

    # =====================================================
    # PRINT BENCHMARK SUMMARY
    # =====================================================

    print("\n" + "=" * 90)
    print("BENCHMARK SUMMARY")
    print("=" * 90)

    print(f"Total executions: {total_runs}")
    print(f"Successful: {len(results_df)}")
    print(f"Failed: {len(failures_df)}")
    print(f"Skipped: {len(skipped_df)}")
    print(f"Comparable series: {len(common_series)}")
    print(f"Total predictions: {len(predictions_df)}")

    print(
        f"Total benchmark time: "
        f"{benchmark_seconds:.3f}s"
    )

    print(
        f"Chronos model cache: "
        f"{ChronosModelCache.cache_info()}"
    )

    print(
        f"\nReports saved to: {OUTPUT_DIR}"
    )

    if (
        len(failures_df) == 0
        and len(skipped_df) == 0
        and len(results_df) == total_runs
    ):

        print(
            "\nAll benchmark executions "
            "completed successfully."
        )

    else:

        print(
            "\nBenchmark completed with failed "
            "or skipped executions. "
            "Review the generated reports."
        )


if __name__ == "__main__":
    main()
