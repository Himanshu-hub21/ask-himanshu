
from pathlib import Path
import json
import time

import torch

import numpy as np
import pandas as pd

from src.forecasting.schemas import (
    ForecastConfig
)

from src.forecasting.preprocessing import (
    ForecastPreprocessor
)

from src.forecasting.backtesting import (
    BacktestEngine,
    BacktestConfig,
    BacktestMode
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


def create_history(
    values,
    series_id="SKU_001"
):

    return pd.DataFrame({

        "unique_id": series_id,

        "ds": pd.date_range(
            "2021-01-01",
            periods=len(values),
            freq="MS"
        ),

        "y": values
    })


def main():

    print("=" * 75)
    print("ROLLING-ORIGIN BACKTESTING TEST")
    print("=" * 75)

    start = time.perf_counter()

    engine = BacktestEngine()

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
        ]
    )

    backtest_config = BacktestConfig(

        mode="rolling_origin",

        n_folds=3,

        validation_horizon=6,

        step_size=6,

        minimum_training_periods=12,

        reserve_final_holdout=True
    )

    history = create_history(
        np.arange(
            100,
            160,
            dtype=float
        )
    )

    # 1. Default backtesting configuration

    default = BacktestConfig()

    assert default.n_folds == 3

    assert (
        default.mode
        == BacktestMode.ROLLING_ORIGIN
    )

    assert default.reserve_final_holdout

    print("[PASS] Default configuration")

    # 2. Invalid configuration

    for invalid in [0, -1, 21, True]:

        expect_error(
            lambda: BacktestConfig(
                n_folds=invalid
            )
        )

    expect_error(
        lambda: BacktestConfig(
            validation_horizon=0
        )
    )

    expect_error(
        lambda: BacktestConfig(
            step_size=0
        )
    )

    print("[PASS] Configuration validation")

    # 3. Rolling-origin fold generation

    folds = engine.generate_folds(
        60,
        forecast_config,
        backtest_config
    )

    assert len(folds) == 3

    assert [
        fold.training_periods
        for fold in folds
    ] == [36, 42, 48]

    assert [
        fold.validation_end
        for fold in folds
    ] == [42, 48, 54]

    print("[PASS] Rolling-origin fold generation")

    # 4. Final holdout isolation

    assert all(

        fold.validation_end <= 54

        for fold in folds
    )

    print("[PASS] Final holdout isolation")

    # 5. Single holdout generation

    single_config = BacktestConfig(
        mode="single_holdout"
    )

    single = engine.generate_folds(
        60,
        forecast_config,
        single_config
    )

    assert len(single) == 1

    assert single[0].train_end == 54

    assert single[0].validation_end == 60

    print("[PASS] Single holdout generation")

    # 6. Rolling origin without reserved holdout

    unrestricted = BacktestConfig(

        n_folds=3,

        reserve_final_holdout=False
    )

    folds = engine.generate_folds(
        60,
        forecast_config,
        unrestricted
    )

    assert folds[-1].validation_end == 60

    print("[PASS] Optional holdout reservation")

    # 7. Custom step size

    overlapping = BacktestConfig(

        n_folds=3,

        validation_horizon=6,

        step_size=3
    )

    folds = engine.generate_folds(
        60,
        forecast_config,
        overlapping
    )

    assert [
        fold.train_end
        for fold in folds
    ] == [42, 45, 48]

    print("[PASS] Custom step size")

    # 8. Insufficient history

    expect_error(
        lambda: engine.generate_folds(
            24,
            forecast_config,
            backtest_config
        )
    )

    print("[PASS] Insufficient history detection")

    # 9. Basic model execution

    result = engine.run(
        history,
        forecast_config,
        backtest_config
    )

    assert len(result.fold_results) == 9

    assert len(result.predictions) == 54

    assert len(result.model_summary) == 3

    assert result.failures.empty

    assert result.skipped.empty

    print("[PASS] Basic model execution")

    # 10. Naive forecast correctness

    naive = result.predictions.loc[

        (
            result.predictions["model"]
            == "naive"
        )

        & (
            result.predictions["fold_id"]
            == 1
        )
    ]

    np.testing.assert_allclose(
        naive["prediction"].to_numpy(),
        np.full(6, 135.0)
    )

    print("[PASS] Naive forecast correctness")

    # 11. Recursive 6MA leakage prevention

    recursive = result.predictions.loc[

        (
            result.predictions["model"]
            == "recursive_6ma"
        )

        & (
            result.predictions["fold_id"]
            == 1
        )
    ]

    expected_first = np.mean(
        np.arange(130, 136)
    )

    expected_second = np.mean(
        [131, 132, 133, 134, 135, expected_first]
    )

    assert np.isclose(

        recursive["prediction"].iloc[0],

        expected_first
    )

    assert np.isclose(

        recursive["prediction"].iloc[1],

        expected_second
    )

    print("[PASS] Recursive 6MA leakage prevention")

    # 12. Chronological validation boundaries

    assert (

        result.fold_definitions["training_end"]

        < result.fold_definitions["validation_start"]

    ).all()

    print("[PASS] Chronological boundaries")

    # 13. Final holdout changes must not affect
    # rolling-origin model selection.

    modified = history.copy()

    modified.loc[
        modified.index >= 54,
        "y"
    ] = 999999.0

    modified_result = engine.run(

        modified,

        forecast_config,

        backtest_config
    )

    pd.testing.assert_frame_equal(

        result.predictions,

        modified_result.predictions
    )

    print("[PASS] Final holdout leakage prevention")

    # 14. Fold-specific imputation

    interpolation_config = (
        ForecastConfig.model_validate({

            **forecast_config.model_dump(),

            "missing_strategy": "interpolate"
        })
    )

    values, count = engine.impute_training(

        [10, np.nan, 30],

        interpolation_config
    )

    np.testing.assert_allclose(
        values,
        [10, 20, 30]
    )

    assert count == 1

    print("[PASS] Fold-specific interpolation")

    # 15. Restore original missing values

    imputed_history = history.copy()

    imputed_history["is_missing_actual"] = False

    imputed_history["is_imputed"] = False

    imputed_history.loc[
        35,
        "is_missing_actual"
    ] = True

    imputed_history.loc[
        35,
        "is_imputed"
    ] = True

    imputed_history.loc[
        35,
        "y"
    ] = 999999.0

    restored = engine.prepare_history(

        imputed_history,

        forecast_config
    )

    assert pd.isna(
        restored.loc[35, "y"]
    )

    print("[PASS] Original missing-value restoration")

    # 16. Prevent interpolation across fold boundary

    boundary_result = engine.run(

        imputed_history,

        interpolation_config,

        backtest_config
    )

    skipped_first = boundary_result.skipped.loc[

        boundary_result.skipped["fold_id"] == 1
    ]

    assert len(skipped_first) == 3

    assert (
        skipped_first["stage"]
        == "imputation"
    ).all()

    assert not (

        boundary_result.model_summary[
            "rank_eligible"
        ]

    ).any()

    print("[PASS] Imputation boundary leakage prevention")

    # 17. Missing validation actuals

    missing_actual = history.copy()

    missing_actual.loc[38, "y"] = np.nan

    zero_config = ForecastConfig.model_validate({

        **forecast_config.model_dump(),

        "missing_strategy": "zero"
    })

    missing_result = engine.run(

        missing_actual,

        zero_config,

        backtest_config
    )

    first_fold = missing_result.fold_results.loc[

        missing_result.fold_results["fold_id"] == 1
    ]

    assert (
        first_fold["observations"] == 5
    ).all()

    missing_predictions = (

        missing_result.predictions.loc[

            ~missing_result.predictions[
                "actual_observed"
            ]
        ]
    )

    assert len(missing_predictions) == 3

    assert (
        missing_predictions["actual"]
        .isna()
        .all()
    )

    print("[PASS] Missing validation actual handling")

    # 18. All-missing training history

    expect_error(

        lambda: engine.impute_training(

            [np.nan, np.nan],

            zero_config
        )
    )

    print("[PASS] All-missing training rejection")

    # 19. Multiple series

    multiple = pd.concat([

        history,

        create_history(

            np.arange(
                200,
                260,
                dtype=float
            ),

            "SKU_002"
        )

    ], ignore_index=True)

    multiple_result = engine.run(

        multiple,

        forecast_config,

        backtest_config
    )

    assert len(
        multiple_result.fold_results
    ) == 18

    assert len(
        multiple_result.model_summary
    ) == 6

    print("[PASS] Multiple series execution")

    # 20. Complete model coverage

    assert result.model_summary[
        "rank_eligible"
    ].all()

    assert (

        result.model_summary[
            "completed_folds"
        ] == 3

    ).all()

    print("[PASS] Complete model coverage")

    # 21. Aggregated ranking score

    naive_folds = result.fold_results.loc[

        result.fold_results["model"] == "naive"
    ]

    naive_summary = result.model_summary.loc[

        result.model_summary["model"] == "naive"
    ].iloc[0]

    assert np.isclose(

        naive_summary["ranking_score"],

        naive_folds["wmape"].mean()
    )

    print("[PASS] Ranking score aggregation")

    # 22. Pooled WMAPE

    expected_wmape = (

        naive_folds["absolute_error_sum"].sum()

        / naive_folds["absolute_actual_sum"].sum()

        * 100
    )

    assert np.isclose(

        naive_summary["wmape"],

        expected_wmape
    )

    print("[PASS] Pooled WMAPE aggregation")

    # 23. Undefined ranking metric

    zero_history = create_history(
        np.zeros(60)
    )

    zero_result = engine.run(

        zero_history,

        forecast_config,

        backtest_config
    )

    assert len(zero_result.fold_results) == 9

    assert not (

        zero_result.model_summary[
            "rank_eligible"
        ]

    ).any()

    print("[PASS] Undefined WMAPE handling")

    # 24. Unimplemented model handling

    unavailable_config = (
        ForecastConfig.model_validate({

            **forecast_config.model_dump(),

            "models": [
                "naive",
                "chronos_bolt_mini"
            ]
        })
    )

    unavailable_result = engine.run(

        history,

        unavailable_config,

        backtest_config
    )

    assert len(
        unavailable_result.fold_results
    ) == 3

    assert len(
        unavailable_result.skipped
    ) == 3

    print("[PASS] Unimplemented model handling")

    # 25. Negative demand eligibility

    negative_config = (
        ForecastConfig.model_validate({

            **forecast_config.model_dump(),

            "models": [
                "naive",
                "croston",
                "tsb"
            ],

            "non_negative": False
        })
    )

    negative_history = create_history(
        np.arange(-60, 0, dtype=float)
    )

    negative_result = engine.run(

        negative_history,

        negative_config,

        backtest_config
    )

    assert len(
        negative_result.fold_results
    ) == 3

    assert len(
        negative_result.skipped
    ) == 6

    print("[PASS] Negative demand eligibility")

    # 26. Resource protection

    limited = BacktestConfig(

        n_folds=3,

        max_model_runs=5
    )

    expect_error(
        lambda: engine.run(

            history,

            forecast_config,

            limited
        )
    )

    print("[PASS] Resource protection")

    # 27. Duplicate dates

    duplicated = pd.concat([

        history,

        history.iloc[[0]]

    ], ignore_index=True)

    expect_error(
        lambda: engine.run(

            duplicated,

            forecast_config,

            backtest_config
        )
    )

    print("[PASS] Duplicate date detection")

    # 28. Irregular time series

    irregular = history.drop(
        index=10
    )

    expect_error(
        lambda: engine.run(

            irregular,

            forecast_config,

            backtest_config
        )
    )

    print("[PASS] Irregular frequency detection")

    # 29. Original DataFrame preservation

    original = history.copy(
        deep=True
    )

    engine.run(

        history,

        forecast_config,

        backtest_config
    )

    pd.testing.assert_frame_equal(

        history,

        original
    )

    print("[PASS] Original DataFrame preservation")

    # 30. Summary serialization

    serialized = json.dumps(

        result.summary,

        allow_nan=False
    )

    assert serialized

    print("[PASS] Summary serialization")

    # =============================================
    # MONTHLY DATASET INTEGRATION
    # =============================================

    sample = pd.read_csv(
        "data/sample_datasets/monthly_demand.csv"
    )

    prepared = ForecastPreprocessor().preprocess(

        sample,

        forecast_config
    )

    sample_result = engine.run(

        prepared.historical_data,

        forecast_config,

        backtest_config
    )

    assert len(
        sample_result.fold_results
    ) == 72

    assert len(
        sample_result.predictions
    ) == 432

    assert len(
        sample_result.model_summary
    ) == 24

    assert sample_result.failures.empty

    assert sample_result.skipped.empty

    print("[PASS] Monthly dataset integration")

    # =============================================
    # REPORTS
    # =============================================

    print("\n" + "=" * 75)
    print("BACKTEST FOLD DEFINITIONS")
    print("=" * 75)

    print(

        result.fold_definitions

        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("MODEL PERFORMANCE SUMMARY")
    print("=" * 75)

    print(

        result.model_summary[[

            "unique_id",

            "model",

            "completed_folds",

            "ranking_score",

            "ranking_metric_std",

            "wmape",

            "mae",

            "bias",

            "rank_eligible"
        ]]

        .round(4)

        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("MONTHLY DATASET BACKTEST SUMMARY")
    print("=" * 75)

    print(

        json.dumps(

            sample_result.summary,

            indent=2,

            allow_nan=False
        )
    )

    output_dir = Path(

        "data/processed/backtesting"
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    reports = {

        "fold_results.csv": (
            sample_result.fold_results
        ),

        "predictions.csv": (
            sample_result.predictions
        ),

        "model_summary.csv": (
            sample_result.model_summary
        ),

        "fold_definitions.csv": (
            sample_result.fold_definitions
        ),

        "failures.csv": (
            sample_result.failures
        ),

        "skipped.csv": (
            sample_result.skipped
        )
    }

    for filename, dataframe in reports.items():

        dataframe.to_csv(

            output_dir / filename,

            index=False
        )

    with open(

        output_dir / "backtest_summary.json",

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

        "\nAll 31 backtesting tests passed."
    )


if __name__ == "__main__":

    main()
