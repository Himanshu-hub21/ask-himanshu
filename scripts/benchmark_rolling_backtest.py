
from pathlib import Path
import json
import time

# Windows DLL compatibility
import torch

import numpy as np
import pandas as pd

from src.forecasting.schemas import ForecastConfig
from src.forecasting.registry import ModelRegistry
from src.forecasting.preprocessing import ForecastPreprocessor

from src.forecasting.backtesting import (
    BacktestEngine,
    BacktestConfig
)

from src.forecasting.models.chronos import (
    ChronosModelCache
)

from src.analytics.demand_pattern import (
    DemandPatternClassifier
)


DATA_PATH = Path(
    "data/sample_datasets/monthly_demand.csv"
)

OUTPUT_DIR = Path(
    "data/processed/rolling_backtest_benchmark"
)


def build_rankings(model_summary):

    rankings = model_summary.copy()

    rankings["rank"] = np.nan

    eligible = rankings["rank_eligible"]

    rankings.loc[eligible, "rank"] = (

        rankings.loc[eligible]

        .groupby("unique_id")["ranking_score"]

        .rank(
            method="min",
            ascending=True
        )
    )

    return rankings.sort_values(
        [
            "unique_id",
            "rank",
            "model"
        ],
        na_position="last"
    ).reset_index(drop=True)


def build_leaderboard(rankings, expected_models):

    eligible = rankings.loc[
        rankings["rank_eligible"]
    ].copy()

    if eligible.empty:

        return pd.DataFrame(), []

    # Compare models using only series for
    # which every selected model is rank eligible.

    coverage = (
        eligible.groupby("unique_id")["model"]
        .nunique()
    )

    common_series = coverage.loc[
        coverage == expected_models
    ].index.tolist()

    if not common_series:

        return pd.DataFrame(), []

    comparable = eligible.loc[
        eligible["unique_id"].isin(
            common_series
        )
    ]

    records = []

    for model_name, group in comparable.groupby(
        "model",
        sort=False
    ):

        absolute_error = float(
            group["absolute_error_sum"].sum()
        )

        absolute_actual = float(
            group["absolute_actual_sum"].sum()
        )

        observations = int(
            group["observations"].sum()
        )

        signed_error = float(
            (
                group["bias"]
                * group["observations"]
            ).sum()
        )

        squared_error = float(
            (
                group["rmse"] ** 2
                * group["observations"]
            ).sum()
        )

        records.append({

            "model": model_name,

            "series_evaluated": len(group),

            "completed_folds": int(
                group["completed_folds"].sum()
            ),

            "mean_ranking_score": float(
                group["ranking_score"].mean()
            ),

            "mean_fold_metric_std": float(
                group["ranking_metric_std"].mean()
            ),

            "pooled_wmape": (

                absolute_error
                / absolute_actual
                * 100

                if absolute_actual > 0

                else np.nan
            ),

            "pooled_mae": (
                absolute_error / observations
            ),

            "pooled_rmse": float(
                np.sqrt(
                    squared_error / observations
                )
            ),

            "pooled_bias": (
                signed_error / observations
            ),

            "pooled_bias_pct": (

                signed_error
                / absolute_actual
                * 100

                if absolute_actual > 0

                else np.nan
            ),

            "mean_series_mase": float(
                group["mean_fold_mase"].mean()
            ),

            "champion_count": int(
                (group["rank"] == 1).sum()
            ),

            "total_execution_seconds": float(
                group["total_execution_seconds"]
                .sum()
            ),

            "mean_execution_seconds": float(
                group["total_execution_seconds"]
                .sum()
                / group["completed_folds"].sum()
            ),

            "retry_count": int(
                group["retry_count"].sum()
            ),

            "warning_count": int(
                group["warning_count"].sum()
            )
        })

    leaderboard = pd.DataFrame(records)

    leaderboard["overall_rank"] = (

        leaderboard["mean_ranking_score"]

        .rank(
            method="min",
            ascending=True
        )

        .astype(int)
    )

    leaderboard = leaderboard.sort_values(
        [
            "overall_rank",
            "model"
        ]
    ).reset_index(drop=True)

    return leaderboard, common_series


def calculate_interval_performance(predictions):

    required = {
        "lower_80",
        "upper_80",
        "actual",
        "actual_observed"
    }

    if not required.issubset(
        predictions.columns
    ):

        return pd.DataFrame(), pd.DataFrame()

    intervals = predictions.loc[

        predictions["actual_observed"]

        & predictions["lower_80"].notna()

        & predictions["upper_80"].notna()

    ].copy()

    if intervals.empty:

        return pd.DataFrame(), pd.DataFrame()

    bounds = intervals[
        ["lower_80", "upper_80"]
    ].to_numpy(dtype=float)

    if not np.isfinite(bounds).all():

        raise ValueError(
            "Non-finite prediction interval bounds."
        )

    if (
        intervals["lower_80"]
        > intervals["upper_80"]
    ).any():

        raise ValueError(
            "Invalid prediction interval ordering."
        )

    intervals["covered_80"] = (

        (
            intervals["actual"]
            >= intervals["lower_80"]
        )

        & (
            intervals["actual"]
            <= intervals["upper_80"]
        )
    )

    intervals["interval_width_80"] = (

        intervals["upper_80"]

        - intervals["lower_80"]
    )

    records = []

    for (
        series_id,
        model_name
    ), group in intervals.groupby(
        ["unique_id", "model"]
    ):

        records.append({

            "unique_id": series_id,

            "model": model_name,

            "nominal_coverage_pct": 80.0,

            "observations": len(group),

            "covered_observations": int(
                group["covered_80"].sum()
            ),

            "empirical_coverage_pct": float(
                group["covered_80"].mean()
                * 100
            ),

            "mean_interval_width": float(
                group["interval_width_80"].mean()
            )
        })

    return (
        pd.DataFrame(records),
        intervals
    )


def main():

    print("=" * 85)
    print("FULL ROLLING-ORIGIN FORECAST BENCHMARK")
    print("=" * 85)

    start = time.perf_counter()

    registry = ModelRegistry()

    available_models = [
        spec.name
        for spec in registry.list_models(
            available_only=True
        )
    ]

    forecast_config = ForecastConfig(

        date_column="date",

        target_column="demand",

        id_column="sku",

        frequency="MS",

        horizon=6,

        holdout_periods=6,

        ranking_metric="wmape",

        models=available_models,

        confidence_levels=[80]
    )

    backtest_config = BacktestConfig(

        mode="rolling_origin",

        n_folds=3,

        validation_horizon=6,

        step_size=6,

        minimum_training_periods=12,

        reserve_final_holdout=True,

        max_model_runs=1000
    )

    print(f"\nDataset: {DATA_PATH}")

    print(f"PyTorch version: {torch.__version__}")

    print(
        f"Available models: "
        f"{len(available_models)}"
    )

    for model_name in available_models:

        print(f"  - {model_name.value}")

    data = pd.read_csv(DATA_PATH)

    prepared = ForecastPreprocessor().preprocess(
        data,
        forecast_config
    )

    total_series = (
        prepared.historical_data["unique_id"]
        .nunique()
    )

    print(f"\nTotal series: {total_series}")

    print(
        f"Expected model runs: "
        f"{total_series * len(available_models) * 3}"
    )

    print(
        "\nStarting rolling-origin backtesting..."
    )

    # Clear the in-memory model cache.
    # Cached model weights on disk remain available.

    ChronosModelCache.clear()

    engine = BacktestEngine()

    result = engine.run(

        historical_data=prepared.historical_data,

        forecast_config=forecast_config,

        backtest_config=backtest_config
    )

    print("\nBacktesting execution completed.")

    # =============================================
    # RANK MODELS
    # =============================================

    if result.model_summary.empty:

        raise RuntimeError(
            "No successful model evaluations. "
            f"Failures: {len(result.failures)}; "
            f"skipped: {len(result.skipped)}."
        )

    rankings = build_rankings(
        result.model_summary
    )

    champions = rankings.loc[
        rankings["rank"] == 1
    ].copy()

    leaderboard, common_series = (
        build_leaderboard(
            rankings,
            len(available_models)
        )
    )

    # =============================================
    # DEMAND PATTERN DIAGNOSTICS
    # =============================================

    diagnostics = (
        DemandPatternClassifier
        .classify_dataframe(
            prepared.training_data
        )
    )

    pattern_map = (
        data.groupby("sku")["demand_pattern"]
        .first()
        .to_dict()
    )

    diagnostics["synthetic_pattern"] = (

        diagnostics["unique_id"]

        .map(pattern_map)
    )

    rankings = rankings.merge(

        diagnostics[[
            "unique_id",
            "synthetic_pattern",
            "demand_pattern",
            "adi",
            "cv2"
        ]],

        on="unique_id",

        how="left",

        validate="many_to_one"
    )

    champions = rankings.loc[
        rankings["rank"] == 1
    ].copy()

    pattern_comparison = rankings.pivot(

        index=[
            "unique_id",
            "synthetic_pattern"
        ],

        columns="model",

        values="ranking_score"
    ).reset_index()

    # =============================================
    # PREDICTION INTERVAL PERFORMANCE
    # =============================================

    interval_summary, interval_predictions = (
        calculate_interval_performance(
            result.predictions
        )
    )

    foundation_results = rankings.loc[
        rankings["model"]
        == "chronos_bolt_tiny"
    ].copy()

    # =============================================
    # BENCHMARK SUMMARY
    # =============================================

    summary = {

        **result.summary,

        "available_models": len(
            available_models
        ),

        "comparable_series": len(
            common_series
        ),

        "common_series": [
            str(series_id)
            for series_id in common_series
        ],

        "rank_eligible_model_series_pairs": int(
            rankings["rank_eligible"].sum()
        ),

        "series_with_champions": int(
            champions["unique_id"].nunique()
        ),

        "series_without_champions": sorted(

            set(
                prepared.historical_data[
                    "unique_id"
                ].astype(str)
            )

            - set(
                champions["unique_id"]
                .astype(str)
            )
        ),

        "champion_records": len(champions),

        "champion_ties_allowed": True,

        "chronos_cache": (
            ChronosModelCache.cache_info()
        )
    }

    if not interval_predictions.empty:

        summary["interval_performance"] = {

            "nominal_coverage_pct": 80.0,

            "observations": len(
                interval_predictions
            ),

            "covered_observations": int(
                interval_predictions[
                    "covered_80"
                ].sum()
            ),

            "empirical_coverage_pct": float(

                interval_predictions[
                    "covered_80"
                ].mean() * 100
            ),

            "mean_interval_width": float(

                interval_predictions[
                    "interval_width_80"
                ].mean()
            )
        }

    summary["total_benchmark_seconds"] = (
        time.perf_counter() - start
    )

    # =============================================
    # DISPLAY RESULTS
    # =============================================

    print("\n" + "=" * 85)
    print("OVERALL MODEL LEADERBOARD")
    print("=" * 85)

    if leaderboard.empty:

        print(
            "No common rank-eligible series "
            "across all selected models."
        )

    else:

        print(

            leaderboard[[

                "overall_rank",

                "model",

                "series_evaluated",

                "mean_ranking_score",

                "mean_fold_metric_std",

                "pooled_wmape",

                "pooled_bias_pct",

                "champion_count",

                "total_execution_seconds"

            ]]

            .round(4)

            .to_string(index=False)
        )

    print("\n" + "=" * 85)
    print("DEMAND PATTERN COMPARISON")
    print("=" * 85)

    print(

        pattern_comparison

        .round(2)

        .to_string(index=False)
    )

    print("\n" + "=" * 85)
    print("CHAMPION MODEL PER SERIES")
    print("=" * 85)

    print(

        champions[[

            "unique_id",

            "synthetic_pattern",

            "demand_pattern",

            "model",

            "ranking_score",

            "ranking_metric_std",

            "wmape",

            "bias_pct"

        ]]

        .round(4)

        .to_string(index=False)
    )

    print("\n" + "=" * 85)
    print("CHRONOS-BOLT TINY PERFORMANCE")
    print("=" * 85)

    print(

        foundation_results[[

            "unique_id",

            "synthetic_pattern",

            "ranking_score",

            "ranking_metric_std",

            "wmape",

            "bias_pct",

            "rank",

            "total_execution_seconds"

        ]]

        .round(4)

        .to_string(index=False)
    )

    print("\n" + "=" * 85)
    print("PREDICTION INTERVAL PERFORMANCE")
    print("=" * 85)

    if interval_summary.empty:

        print(
            "No prediction intervals available."
        )

    else:

        print(

            interval_summary

            .round(4)

            .to_string(index=False)
        )

    if not result.failures.empty:

        print("\nMODEL FAILURES")

        print(
            result.failures.to_string(
                index=False
            )
        )

    if not result.skipped.empty:

        print("\nSKIPPED MODEL RUNS")

        print(
            result.skipped.to_string(
                index=False
            )
        )

    print("\n" + "=" * 85)
    print("BENCHMARK SUMMARY")
    print("=" * 85)

    print(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        )
    )

    # =============================================
    # EXPORT REPORTS
    # =============================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    reports = {

        "fold_results.csv":
            result.fold_results,

        "predictions.csv":
            result.predictions,

        "fold_definitions.csv":
            result.fold_definitions,

        "model_summary.csv":
            rankings,

        "leaderboard.csv":
            leaderboard,

        "champions.csv":
            champions,

        "demand_pattern_comparison.csv":
            pattern_comparison,

        "demand_diagnostics.csv":
            diagnostics,

        "foundation_model_results.csv":
            foundation_results,

        "interval_summary.csv":
            interval_summary,

        "interval_predictions.csv":
            interval_predictions,

        "failures.csv":
            result.failures,

        "skipped.csv":
            result.skipped
    }

    for filename, dataframe in reports.items():

        dataframe.to_csv(

            OUTPUT_DIR / filename,

            index=False
        )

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

    print(
        f"\nReports saved to: {OUTPUT_DIR}"
    )

    print(
        f"\nTotal benchmark time: "
        f"{time.perf_counter() - start:.4f}s"
    )

    print("\nBenchmark completed.")

    if (

        result.summary["failed_model_runs"] == 0

        and result.summary["skipped_model_runs"] == 0

        and result.summary["skipped_series"] == 0

    ):

        print(
            "All planned model runs "
            "completed successfully."
        )

    else:

        print(
            "Review failed or skipped runs "
            "before champion selection."
        )


if __name__ == "__main__":

    main()
