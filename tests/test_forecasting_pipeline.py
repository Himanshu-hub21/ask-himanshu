
from pathlib import Path
import json
import time

import torch

import numpy as np
import pandas as pd

from src.forecasting.schemas import ForecastConfig

from src.forecasting.backtesting import (
    BacktestConfig
)

from src.forecasting.selection import (
    SelectionConfig
)

from src.forecasting.pipeline import (
    ForecastingPipeline,
    ForecastingResult
)


def expect_error(
    function,
    exception_type=ValueError
):

    try:

        function()

    except exception_type:

        return

    raise AssertionError(
        f"Expected {exception_type.__name__}."
    )


def create_dataset(
    values,
    series_id="SKU_001"
):

    return pd.DataFrame({

        "sku": series_id,

        "date": pd.date_range(

            "2021-01-01",

            periods=len(values),

            freq="MS"
        ),

        "demand": values
    })


def main():

    print("=" * 75)

    print("UNIFIED FORECASTING PIPELINE TEST")

    print("=" * 75)

    start = time.perf_counter()

    pipeline = ForecastingPipeline()

    forecast_config = ForecastConfig(

        date_column="date",

        target_column="demand",

        id_column="sku",

        frequency="MS",

        horizon=6,

        holdout_periods=6,

        ranking_metric="wmape",

        models=[

            "naive",

            "seasonal_naive",

            "recursive_6ma"
        ],

        confidence_levels=[80]
    )

    backtest_config = BacktestConfig(

        mode="rolling_origin",

        n_folds=3,

        validation_horizon=6,

        step_size=6,

        reserve_final_holdout=True
    )

    selection_config = SelectionConfig()

    data = create_dataset(

        np.arange(

            100,

            160,

            dtype=float
        )
    )

    progress_events = []

    def progress_callback(
        stage,
        progress,
        message
    ):

        progress_events.append({

            "stage": stage,

            "progress": progress,

            "message": message
        })

    result = pipeline.run(

        data=data,

        forecast_config=forecast_config,

        backtest_config=backtest_config,

        selection_config=selection_config,

        progress_callback=progress_callback
    )

    # 1. Pipeline result type

    assert isinstance(
        result,
        ForecastingResult
    )

    print("[PASS] Pipeline result type")

    # 2. Successful execution

    assert (
        result.summary["status"]
        == "success"
    )

    assert result.failures.empty

    print("[PASS] Successful pipeline execution")

    # 3. Preprocessing integration

    assert len(
        result.preprocessing.historical_data
    ) == 60

    assert len(
        result.preprocessing.training_data
    ) == 54

    assert len(
        result.preprocessing.holdout_data
    ) == 6

    print("[PASS] Preprocessing integration")

    # 4. Demand diagnostics

    assert len(
        result.demand_diagnostics
    ) == 1

    assert (
        result.demand_diagnostics.iloc[0][
            "total_periods"
        ] == 54
    )

    print("[PASS] Demand diagnostics integration")

    # 5. Backtesting integration

    assert len(
        result.backtesting.fold_results
    ) == 9

    assert len(
        result.backtesting.predictions
    ) == 54

    print("[PASS] Backtesting integration")

    # 6. Champion selection

    assert len(
        result.selection.champions
    ) == 1

    assert (
        result.selection.champions.iloc[0][
            "model"
        ] == "naive"
    )

    print("[PASS] Champion selection integration")

    # 7. Challenger selection

    assert len(
        result.selection.challengers
    ) == 1

    print("[PASS] Challenger selection integration")

    # 8. Independent holdout evaluation

    assert len(
        result.holdout_metrics
    ) == 1

    assert len(
        result.holdout_predictions
    ) == 6

    assert (
        result.holdout_metrics.iloc[0][
            "training_periods"
        ] == 54
    )

    print("[PASS] Independent holdout evaluation")

    # 9. Holdout forecast correctness

    np.testing.assert_allclose(

        result.holdout_predictions[
            "prediction"
        ].to_numpy(),

        np.full(6, 153.0)
    )

    print("[PASS] Holdout forecast correctness")

    # 10. Holdout metric correctness

    assert np.isclose(

        result.holdout_metrics.iloc[0][
            "mae"
        ],

        3.5
    )

    assert np.isclose(

        result.holdout_metrics.iloc[0][
            "bias"
        ],

        -3.5
    )

    print("[PASS] Holdout metric correctness")

    # 11. Future forecast generation

    assert len(
        result.future_forecasts
    ) == 6

    print("[PASS] Future forecast generation")

    # 12. Full history refit

    assert (

        result.future_forecasts[
            "training_periods"
        ] == 60

    ).all()

    np.testing.assert_allclose(

        result.future_forecasts[
            "prediction"
        ].to_numpy(),

        np.full(6, 159.0)
    )

    print("[PASS] Full history refit")

    # 13. Future date correctness

    expected_dates = pd.date_range(

        "2026-01-01",

        periods=6,

        freq="MS"
    )

    assert pd.DatetimeIndex(

        result.future_forecasts["ds"]

    ).equals(expected_dates)

    print("[PASS] Future date correctness")

    # 14. Holdout isolation

    assert (

        result.backtesting.fold_definitions[
            "validation_end"
        ].max()

        < result.holdout_predictions[
            "ds"
        ].min()
    )

    print("[PASS] Final holdout isolation")

    # 15. Holdout modification must not
    # affect champion selection.

    modified = data.copy()

    modified.loc[
        modified.index >= 54,
        "demand"
    ] = 10000.0

    modified_result = pipeline.run(

        modified,

        forecast_config,

        backtest_config
    )

    assert (

        result.selection.champions.iloc[0][
            "model"
        ]

        == modified_result.selection.champions.iloc[0][
            "model"
        ]
    )

    pd.testing.assert_frame_equal(

        result.backtesting.predictions,

        modified_result.backtesting.predictions
    )

    print("[PASS] Champion selection leakage prevention")

    # 16. Holdout predictions must remain unchanged.

    np.testing.assert_allclose(

        result.holdout_predictions[
            "prediction"
        ],

        modified_result.holdout_predictions[
            "prediction"
        ]
    )

    print("[PASS] Holdout prediction leakage prevention")

    # 17. Future forecast must incorporate
    # newly available historical actuals.

    np.testing.assert_allclose(

        modified_result.future_forecasts[
            "prediction"
        ],

        np.full(6, 10000.0)
    )

    print("[PASS] Updated history incorporation")

    # 18. Progress callback

    assert len(progress_events) > 0

    assert (
        progress_events[-1]["progress"]
        == 1.0
    )

    assert (
        progress_events[-1]["stage"]
        == "completed"
    )

    progress_values = [

        event["progress"]

        for event in progress_events
    ]

    assert progress_values == sorted(
        progress_values
    )

    print("[PASS] Progress callback")

    # 19. Single holdout mode rejection

    expect_error(

        lambda: pipeline.run(

            data,

            forecast_config,

            BacktestConfig(
                mode="single_holdout"
            )
        )
    )

    print("[PASS] Single holdout mode rejection")

    # 20. Final holdout reservation enforcement

    expect_error(

        lambda: pipeline.run(

            data,

            forecast_config,

            BacktestConfig(
                reserve_final_holdout=False
            )
        )
    )

    print("[PASS] Holdout reservation enforcement")

    # 21. Multiple series

    multiple = pd.concat([

        data,

        create_dataset(

            np.arange(
                200,
                260,
                dtype=float
            ),

            "SKU_002"
        )

    ], ignore_index=True)

    multiple_result = pipeline.run(

        multiple,

        forecast_config,

        backtest_config
    )

    assert len(
        multiple_result.selection.champions
    ) == 2

    assert len(
        multiple_result.future_forecasts
    ) == 12

    print("[PASS] Multiple series execution")

    # 22. All-zero demand metric fallback

    zero_data = create_dataset(
        np.zeros(60)
    )

    zero_result = pipeline.run(

        zero_data,

        forecast_config,

        backtest_config
    )

    assert len(
        zero_result.selection.champions
    ) == 1

    assert (

        zero_result.selection.champions.iloc[0][
            "selection_metric"
        ] == "mae"
    )

    assert (

        zero_result.future_forecasts[
            "prediction"
        ] == 0

    ).all()

    print("[PASS] All-zero demand fallback")

    # 23. Quality warning generation

    assert (

        zero_result.quality_warnings[
            "code"
        ] == "METRIC_FALLBACK"

    ).any()

    assert (

        zero_result.quality_warnings[
            "code"
        ] == "UNDEFINED_HOLDOUT_WMAPE"

    ).any()

    print("[PASS] Forecast quality warnings")

    # 24. Missing holdout actual handling

    missing_data = data.copy()

    missing_data.loc[
        56,
        "demand"
    ] = np.nan

    missing_config = ForecastConfig.model_validate({

        **forecast_config.model_dump(),

        "missing_strategy": "zero"
    })

    missing_result = pipeline.run(

        missing_data,

        missing_config,

        backtest_config
    )

    assert (

        missing_result.holdout_metrics.iloc[0][
            "observations"
        ] == 5
    )

    assert (

        missing_result.holdout_predictions[
            "actual"
        ].isna().sum() == 1
    )

    print("[PASS] Missing holdout actual handling")

    # 25. Unselected series handling

    unselected_result = pipeline.run(

        zero_data,

        forecast_config,

        backtest_config,

        SelectionConfig(
            enable_metric_fallback=False
        )
    )

    assert (
        unselected_result.selection.champions.empty
    )

    assert (
        unselected_result.future_forecasts.empty
    )

    assert (

        unselected_result.series_status.iloc[0][
            "status"
        ] == "unselected"
    )

    print("[PASS] Unselected series handling")

    # 26. Resource protection

    expect_error(

        lambda: pipeline.run(

            data,

            forecast_config,

            BacktestConfig(
                max_model_runs=2
            )
        )
    )

    print("[PASS] Resource protection")

    # 27. Original DataFrame preservation

    original = data.copy(deep=True)

    pipeline.run(

        data,

        forecast_config,

        backtest_config
    )

    pd.testing.assert_frame_equal(

        data,

        original
    )

    print("[PASS] Original DataFrame preservation")

    # 28. Summary serialization

    assert json.dumps(

        result.summary,

        allow_nan=False
    )

    assert json.dumps(

        zero_result.summary,

        allow_nan=False
    )

    print("[PASS] Summary serialization")

    # 29. Future model eligibility recheck

    # Croston can be selected on nonnegative
    # training data but cannot refit if newly
    # available actuals contain negative values.

    negative_refit = data.copy()

    negative_refit.loc[
        59,
        "demand"
    ] = -10.0

    croston_config = ForecastConfig.model_validate({

        **forecast_config.model_dump(),

        "models": ["croston"],

        "non_negative": False
    })

    # Test the final forecasting stage directly,
    # because preprocessing may reject some
    # configurations before model selection.

    historical = pd.DataFrame({

        "unique_id": "SKU_001",

        "ds": negative_refit["date"],

        "y": negative_refit["demand"]
    })

    future_dates = pd.DataFrame({

        "unique_id": "SKU_001",

        "ds": pd.date_range(

            "2026-01-01",

            periods=6,

            freq="MS"
        )
    })

    expect_error(

        lambda: pipeline.forecast_future(

            "SKU_001",

            "croston",

            historical,

            future_dates,

            croston_config
        )
    )

    print("[PASS] Future model eligibility recheck")

    # =============================================
    # MONTHLY DATASET INTEGRATION
    # =============================================

    sample = pd.read_csv(

        "data/sample_datasets/monthly_demand.csv"
    )

    sample_result = pipeline.run(

        sample,

        forecast_config,

        backtest_config
    )

    # 30. Complete monthly dataset execution

    assert (

        sample_result.summary[
            "total_series"
        ] == 8
    )

    assert len(
        sample_result.selection.champions
    ) == 8

    assert len(
        sample_result.holdout_metrics
    ) == 8

    assert len(
        sample_result.future_forecasts
    ) == 48

    assert sample_result.failures.empty

    print("[PASS] Monthly dataset integration")

    # 31. Complete forecast coverage

    assert (

        sample_result.future_forecasts

        .groupby("unique_id")

        .size() == 6

    ).all()

    assert not (

        sample_result.future_forecasts

        .duplicated(
            subset=["unique_id", "ds"]
        )

        .any()
    )

    assert np.isfinite(

        sample_result.future_forecasts[
            "prediction"
        ].to_numpy()

    ).all()

    print("[PASS] Complete future forecast coverage")

    # 32. Selected champion consistency

    champion_map = (

        sample_result.selection.champions

        .set_index("unique_id")["model"]

        .to_dict()
    )

    for _, row in (

        sample_result.future_forecasts
        .iterrows()
    ):

        assert (

            row["model"]

            == champion_map[row["unique_id"]]
        )

    print("[PASS] Selected champion consistency")

    # =============================================
    # DISPLAY REPORTS
    # =============================================

    print("\n" + "=" * 75)

    print("SELECTED CHAMPIONS")

    print("=" * 75)

    print(

        sample_result.selection.champions[[

            "unique_id",

            "model",

            "selection_metric",

            "selection_aggregation",

            "selection_score",

            "fallback_used"
        ]]

        .round(4)

        .to_string(index=False)
    )

    print("\n" + "=" * 75)

    print("INDEPENDENT HOLDOUT PERFORMANCE")

    print("=" * 75)

    print(

        sample_result.holdout_metrics[[

            "unique_id",

            "model",

            "mae",

            "rmse",

            "wmape",

            "mase",

            "bias",

            "bias_pct"
        ]]

        .round(4)

        .to_string(index=False)
    )

    print("\n" + "=" * 75)

    print("FUTURE FORECASTS")

    print("=" * 75)

    print(

        sample_result.future_forecasts

        .round(4)

        .to_string(index=False)
    )

    print("\n" + "=" * 75)

    print("SERIES EXECUTION STATUS")

    print("=" * 75)

    print(

        sample_result.series_status

        .to_string(index=False)
    )

    print("\n" + "=" * 75)

    print("FORECAST QUALITY WARNINGS")

    print("=" * 75)

    if sample_result.quality_warnings.empty:

        print("No quality warnings.")

    else:

        print(

            sample_result.quality_warnings

            .to_string(index=False)
        )

    print("\n" + "=" * 75)

    print("PIPELINE SUMMARY")

    print("=" * 75)

    print(

        json.dumps(

            sample_result.summary,

            indent=2,

            allow_nan=False
        )
    )

    # =============================================
    # EXPORT LOCAL TEST REPORTS
    # =============================================

    output_dir = Path(

        "data/processed/forecasting_pipeline"
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    reports = {

        "champions.csv":

            sample_result.selection.champions,

        "challengers.csv":

            sample_result.selection.challengers,

        "holdout_metrics.csv":

            sample_result.holdout_metrics,

        "holdout_predictions.csv":

            sample_result.holdout_predictions,

        "future_forecasts.csv":

            sample_result.future_forecasts,

        "demand_diagnostics.csv":

            sample_result.demand_diagnostics,

        "series_status.csv":

            sample_result.series_status,

        "quality_warnings.csv":

            sample_result.quality_warnings,

        "failures.csv":

            sample_result.failures
    }

    for filename, dataframe in reports.items():

        dataframe.to_csv(

            output_dir / filename,

            index=False
        )

    with open(

        output_dir / "pipeline_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            sample_result.summary,

            file,

            indent=2,

            allow_nan=False
        )

    print(

        f"\nReports saved to: {output_dir}"
    )

    print(

        f"\nTotal test time: "

        f"{time.perf_counter() - start:.4f}s"
    )

    print(

        "\nAll 32 forecasting pipeline tests passed."
    )


if __name__ == "__main__":

    main()
