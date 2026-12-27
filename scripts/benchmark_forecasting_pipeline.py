
from pathlib import Path
import json
import time

# Import torch before numpy and pandas
# for Windows DLL compatibility.
import torch

import numpy as np
import pandas as pd

from src.forecasting.schemas import ForecastConfig

from src.forecasting.registry import ModelRegistry

from src.forecasting.backtesting import BacktestConfig

from src.forecasting.selection import SelectionConfig

from src.forecasting.pipeline import ForecastingPipeline

from src.forecasting.models.chronos import ChronosModelCache


DATA_PATH = Path(
    "data/sample_datasets/monthly_demand.csv"
)

OUTPUT_DIR = Path(
    "data/processed/full_forecasting_pipeline"
)


def print_section(title, dataframe=None):

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

    if dataframe is not None:

        if dataframe.empty:
            print("No records.")

        else:
            print(
                dataframe
                .round(4)
                .to_string(index=False)
            )


def progress_callback(stage, progress, message):

    print(
        f"[{progress * 100:6.1f}%] "
        f"{stage.upper():15s} | {message}"
    )


def calculate_interval_performance(predictions):

    records = []

    if predictions.empty:
        return pd.DataFrame()

    interval_levels = []

    for column in predictions.columns:

        if column.startswith("lower_"):

            level = column.replace("lower_", "")

            if f"upper_{level}" in predictions.columns:
                interval_levels.append(level)

    for level in interval_levels:

        lower_column = f"lower_{level}"
        upper_column = f"upper_{level}"

        valid = predictions.loc[

            predictions["actual"].notna()

            & predictions[lower_column].notna()

            & predictions[upper_column].notna()

        ].copy()

        if valid.empty:
            continue

        for (series_id, model), group in valid.groupby(
            ["unique_id", "model"]
        ):

            covered = (

                (group["actual"] >= group[lower_column])

                &

                (group["actual"] <= group[upper_column])
            )

            width = (
                group[upper_column]
                - group[lower_column]
            )

            records.append({

                "unique_id": series_id,

                "model": model,

                "nominal_coverage_pct": float(level),

                "observations": len(group),

                "covered_observations": int(
                    covered.sum()
                ),

                "empirical_coverage_pct": float(
                    covered.mean() * 100
                ),

                "mean_interval_width": float(
                    width.mean()
                )
            })

    return pd.DataFrame(records)


def validate_results(result, config, expected_series):

    print_section("PIPELINE INTEGRATION CHECKS")

    # 1. Successful pipeline

    assert result.summary["status"] == "success"

    print("[PASS] Pipeline execution")

    # 2. All eight SKUs selected

    assert len(
        result.selection.champions
    ) == expected_series

    print("[PASS] Complete champion coverage")

    # 3. All backtesting model runs completed

    expected_runs = (
        expected_series
        * len(config.models)
        * 3
    )

    assert (
        result.backtesting.summary[
            "successful_model_runs"
        ] == expected_runs
    )

    assert (
        result.backtesting.summary[
            "failed_model_runs"
        ] == 0
    )

    print("[PASS] Complete backtesting coverage")

    # 4. Complete model ranking

    assert len(
        result.selection.rankings
    ) == expected_series * len(config.models)

    print("[PASS] Complete model ranking")

    # 5. Independent holdout coverage

    assert len(
        result.holdout_metrics
    ) == expected_series

    assert len(
        result.holdout_predictions
    ) == expected_series * config.holdout_periods

    print("[PASS] Independent holdout coverage")

    # 6. Future forecast coverage

    assert len(
        result.future_forecasts
    ) == expected_series * config.horizon

    print("[PASS] Future forecast coverage")

    # 7. No pipeline failures

    assert result.failures.empty

    print("[PASS] No pipeline failures")

    # 8. Finite forecasts

    assert np.isfinite(
        result.future_forecasts[
            "prediction"
        ].to_numpy(dtype=float)
    ).all()

    print("[PASS] Finite forecast values")

    # 9. Nonnegative forecasts

    if config.non_negative:

        assert (
            result.future_forecasts[
                "prediction"
            ] >= 0
        ).all()

    print("[PASS] Nonnegative forecast constraint")

    # 10. Unique future forecast dates

    assert not result.future_forecasts.duplicated(
        subset=["unique_id", "ds"]
    ).any()

    print("[PASS] Unique future forecast dates")

    # 11. Independent holdout isolation

    for series_id, group in (
        result.holdout_predictions.groupby("unique_id")
    ):

        folds = result.backtesting.fold_definitions

        folds = folds.loc[
            folds["unique_id"] == series_id
        ]

        assert (
            folds["validation_end"].max()
            < group["ds"].min()
        )

    print("[PASS] Final holdout isolation")

    # 12. Future date isolation

    for series_id, group in (
        result.future_forecasts.groupby("unique_id")
    ):

        historical = (
            result.preprocessing.historical_data
        )

        historical = historical.loc[
            historical["unique_id"] == series_id
        ]

        assert (
            group["ds"].min()
            > historical["ds"].max()
        )

        assert (
            group["training_periods"]
            == len(historical)
        ).all()

    print("[PASS] Full history refit and date isolation")

    # 13. Selected champion consistency

    champion_map = (
        result.selection.champions
        .set_index("unique_id")["model"]
        .to_dict()
    )

    for dataframe in [

        result.holdout_predictions,

        result.future_forecasts

    ]:

        assert (

            dataframe["unique_id"].map(champion_map)

            == dataframe["model"]

        ).all()

    print("[PASS] Champion consistency")

    # 14. Foundation model interval validation

    chronos_forecasts = (
        result.future_forecasts.loc[

            result.future_forecasts["model"]
            == "chronos_bolt_tiny"
        ]
    )

    if not chronos_forecasts.empty:

        for column in chronos_forecasts.columns:

            if not column.startswith("lower_"):
                continue

            level = column.replace("lower_", "")

            upper_column = f"upper_{level}"

            lower = chronos_forecasts[
                column
            ].to_numpy(dtype=float)

            upper = chronos_forecasts[
                upper_column
            ].to_numpy(dtype=float)

            point = chronos_forecasts[
                "prediction"
            ].to_numpy(dtype=float)

            assert np.isfinite(lower).all()

            assert np.isfinite(upper).all()

            assert np.all(lower <= point)

            assert np.all(point <= upper)

        assert "lower_80" in chronos_forecasts.columns

        assert "upper_80" in chronos_forecasts.columns

        print("[PASS] Foundation prediction intervals")

    else:

        print(
            "[SKIP] Champion prediction intervals: "
            "Chronos was not selected."
        )

    # 15. Sparse demand champion recovery

    sparse_champions = result.selection.champions.loc[

        result.selection.champions["unique_id"].isin(
            ["SKU_005", "SKU_006"]
        )
    ]

    assert len(sparse_champions) == 2

    assert sparse_champions["fallback_used"].all()

    print("[PASS] Sparse demand champion recovery")

    # 16. Summary serialization

    json.dumps(
        result.summary,
        allow_nan=False
    )

    print("[PASS] Summary serialization")


def main():

    start = time.perf_counter()

    print_section("FULL FORECASTING PIPELINE BENCHMARK")

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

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

        confidence_levels=[80],

        non_negative=True
    )

    backtest_config = BacktestConfig(

        mode="rolling_origin",

        n_folds=3,

        validation_horizon=6,

        step_size=6,

        reserve_final_holdout=True
    )

    selection_config = SelectionConfig(

        aggregation="mean_fold",

        enable_metric_fallback=True
    )

    expected_series = data["sku"].nunique()

    print(f"Dataset: {DATA_PATH}")

    print(f"PyTorch version: {torch.__version__}")

    print(f"Total series: {expected_series}")

    print(f"Available models: {len(available_models)}")

    for model in available_models:
        print(f"  - {model.value}")

    print(
        f"Expected backtest runs: "
        f"{expected_series * len(available_models) * 3}"
    )

    ChronosModelCache.clear()

    pipeline = ForecastingPipeline()

    result = pipeline.run(

        data=data,

        forecast_config=forecast_config,

        backtest_config=backtest_config,

        selection_config=selection_config,

        progress_callback=progress_callback
    )

    validate_results(
        result,
        forecast_config,
        expected_series
    )

    # ==============================================
    # SYNTHETIC PATTERN MAPPING
    # ==============================================

    pattern_mapping = (

        data[["sku", "demand_pattern"]]

        .drop_duplicates()

        .rename(columns={

            "sku": "unique_id",

            "demand_pattern": "synthetic_pattern"
        })
    )

    champions = result.selection.champions.merge(

        pattern_mapping,

        on="unique_id",

        how="left"
    )

    champions = champions.merge(

        result.demand_diagnostics[[
            "unique_id",
            "demand_pattern",
            "adi",
            "cv2"
        ]],

        on="unique_id",

        how="left"
    )

    # ==============================================
    # SELECTION VS INDEPENDENT HOLDOUT
    # ==============================================

    comparison = champions[[

        "unique_id",

        "synthetic_pattern",

        "demand_pattern",

        "model",

        "selection_metric",

        "selection_aggregation",

        "selection_score",

        "fallback_used"

    ]].merge(

        result.holdout_metrics[[

            "unique_id",

            "model",

            "wmape",

            "mae",

            "bias_pct"

        ]],

        on=["unique_id", "model"],

        how="left"
    )

    comparison = comparison.rename(columns={

        "wmape": "holdout_wmape",

        "mae": "holdout_mae",

        "bias_pct": "holdout_bias_pct"
    })

    # ==============================================
    # PREDICTION INTERVAL PERFORMANCE
    # ==============================================

    interval_performance = (
        calculate_interval_performance(
            result.holdout_predictions
        )
    )

    # ==============================================
    # DISPLAY RESULTS
    # ==============================================

    print_section(

        "CHAMPION MODEL DISTRIBUTION",

        champions["model"]

        .value_counts()

        .rename_axis("model")

        .reset_index(name="champion_count")
    )

    print_section(

        "CHAMPION SELECTION VS INDEPENDENT HOLDOUT",

        comparison
    )

    print_section(

        "DEMAND DIAGNOSTICS",

        result.demand_diagnostics[[

            "unique_id",

            "demand_pattern",

            "adi",

            "cv2",

            "zero_demand_pct"
        ]]
    )

    print_section(

        "INDEPENDENT HOLDOUT PERFORMANCE",

        result.holdout_metrics[[

            "unique_id",

            "model",

            "mae",

            "rmse",

            "wmape",

            "mase",

            "bias",

            "bias_pct"
        ]]
    )

    print_section(

        "FUTURE FORECASTS",

        result.future_forecasts
    )

    print_section(

        "PREDICTION INTERVAL PERFORMANCE",

        interval_performance
    )

    print_section(

        "FORECAST QUALITY WARNINGS",

        result.quality_warnings
    )

    print_section(

        "SERIES EXECUTION STATUS",

        result.series_status
    )

    # ==============================================
    # BENCHMARK SUMMARY
    # ==============================================

    summary = {

        **result.summary,

        "available_models": len(available_models),

        "requested_folds": 3,

        "holdout_periods": (
            forecast_config.holdout_periods
        ),

        "forecast_horizon": (
            forecast_config.horizon
        ),

        "chronos_cache": (
            ChronosModelCache.cache_info()
        ),

        "baseline_reference_wmape": (
            8.565109115799196
        )
    }

    full_wmape = summary["holdout_pooled_wmape"]

    baseline_wmape = summary[
        "baseline_reference_wmape"
    ]

    if full_wmape is not None:

        summary["wmape_change_percentage_points"] = (
            full_wmape - baseline_wmape
        )

        summary["relative_wmape_improvement_pct"] = (

            (baseline_wmape - full_wmape)

            / baseline_wmape

            * 100
        )

    summary["total_benchmark_seconds"] = (
        time.perf_counter() - start
    )

    print_section("FULL PIPELINE SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        )
    )

    # ==============================================
    # EXPORT LOCAL REPORTS
    # ==============================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    reports = {

        "champions.csv":
            champions,

        "challengers.csv":
            result.selection.challengers,

        "model_rankings.csv":
            result.selection.rankings,

        "selection_vs_holdout.csv":
            comparison,

        "holdout_metrics.csv":
            result.holdout_metrics,

        "holdout_predictions.csv":
            result.holdout_predictions,

        "future_forecasts.csv":
            result.future_forecasts,

        "demand_diagnostics.csv":
            result.demand_diagnostics,

        "interval_performance.csv":
            interval_performance,

        "quality_warnings.csv":
            result.quality_warnings,

        "series_status.csv":
            result.series_status,

        "backtest_model_summary.csv":
            result.backtesting.model_summary,

        "backtest_fold_results.csv":
            result.backtesting.fold_results,

        "backtest_predictions.csv":
            result.backtesting.predictions,

        "failures.csv":
            result.failures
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

    print(f"\nReports saved to: {OUTPUT_DIR}")

    print(
        f"\nTotal benchmark time: "
        f"{time.perf_counter() - start:.4f}s"
    )

    print(
        "\nFull forecasting pipeline "
        "benchmark completed successfully."
    )


if __name__ == "__main__":

    main()
