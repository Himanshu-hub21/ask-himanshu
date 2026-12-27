
import json

import numpy as np
import pandas as pd

from src.forecasting.schemas import ForecastConfig

from src.forecasting.preprocessing import (
    ForecastPreprocessor
)


def generate_data(periods=36):

    return pd.DataFrame({
        "date": pd.date_range(
            "2023-01-01",
            periods=periods,
            freq="MS"
        ),
        "target": np.arange(
            100,
            100 + periods
        ).astype(float)
    })


def expect_error(
    processor,
    df,
    config
):

    try:

        processor.preprocess(df, config)

    except ValueError:

        return

    raise AssertionError(
        "Expected preprocessing failure."
    )


def main():

    processor = ForecastPreprocessor()

    config = ForecastConfig()

    print("=" * 65)
    print("FORECAST PREPROCESSING TEST")
    print("=" * 65)

    # 1. Standard preprocessing

    df = generate_data()

    result = processor.preprocess(
        df,
        config
    )

    assert len(result.historical_data) == 36
    assert len(result.training_data) == 30
    assert len(result.holdout_data) == 6
    assert len(result.future_dates) == 6

    print("\n[PASS] Standard preprocessing")

    # 2. Column mapping

    df = generate_data().rename(
        columns={
            "date": "shipment_date",
            "target": "volume"
        }
    )

    result = processor.preprocess(
        df,
        ForecastConfig(
            date_column="shipment_date",
            target_column="volume"
        )
    )

    assert {
        "unique_id", "ds", "y"
    }.issubset(
        result.historical_data.columns
    )

    print("[PASS] Custom column mapping")

    # 3. Chronological sorting

    df = generate_data().sample(
        frac=1,
        random_state=42
    )

    result = processor.preprocess(
        df,
        config
    )

    assert result.historical_data[
        "ds"
    ].is_monotonic_increasing

    print("[PASS] Chronological sorting")

    # 4. Duplicate sum

    df = generate_data()

    df = pd.concat(
        [df, df.iloc[[0]]],
        ignore_index=True
    )

    result = processor.preprocess(
        df,
        ForecastConfig(
            duplicate_strategy="sum"
        )
    )

    assert result.historical_data.iloc[0][
        "y"
    ] == 200

    assert result.summary[
        "duplicates_removed"
    ] == 1

    print("[PASS] Duplicate sum aggregation")

    # 5. Duplicate mean

    result = processor.preprocess(
        df,
        ForecastConfig(
            duplicate_strategy="mean"
        )
    )

    assert result.historical_data.iloc[0][
        "y"
    ] == 100

    print("[PASS] Duplicate mean aggregation")

    # 6. Missing period regularization

    df = generate_data().drop(index=5)

    result = processor.preprocess(
        df,
        ForecastConfig(
            missing_strategy="forward_fill"
        )
    )

    assert len(result.historical_data) == 36

    assert result.summary[
        "inserted_periods"
    ] == 1

    assert result.historical_data.iloc[5][
        "y"
    ] == 104

    print("[PASS] Missing period regularization")

    # 7. Zero imputation

    df = generate_data()

    df.loc[5, "target"] = np.nan

    result = processor.preprocess(
        df,
        ForecastConfig(
            missing_strategy="zero"
        )
    )

    assert result.training_data.iloc[5][
        "y"
    ] == 0

    print("[PASS] Zero imputation")

    # 8. Forward-fill imputation

    result = processor.preprocess(
        df,
        ForecastConfig(
            missing_strategy="forward_fill"
        )
    )

    assert result.training_data.iloc[5][
        "y"
    ] == 104

    print("[PASS] Forward-fill imputation")

    # 9. Linear interpolation

    result = processor.preprocess(
        df,
        ForecastConfig(
            missing_strategy="interpolate"
        )
    )

    assert result.training_data.iloc[5][
        "y"
    ] == 105

    print("[PASS] Linear interpolation")

    # 10. Chronological holdout split

    df = generate_data()

    result = processor.preprocess(
        df,
        config
    )

    assert (
        result.training_data["ds"].max()
        < result.holdout_data["ds"].min()
    )

    assert result.training_data.iloc[-1][
        "y"
    ] == 129

    assert result.holdout_data.iloc[0][
        "y"
    ] == 130

    print("[PASS] Chronological holdout split")

    # 11. Missing holdout actual preservation

    df = generate_data()

    df.loc[32, "target"] = np.nan

    result = processor.preprocess(
        df,
        ForecastConfig(
            missing_strategy="forward_fill"
        )
    )

    assert result.holdout_data[
        "y"
    ].isna().sum() == 1

    assert result.historical_data[
        "y"
    ].isna().sum() == 0

    assert result.summary[
        "missing_holdout_actuals"
    ] == 1

    print("[PASS] Holdout actual preservation")

    # 12. Data leakage prevention

    df = generate_data()

    df.loc[29, "target"] = np.nan
    df.loc[30, "target"] = 100000

    result = processor.preprocess(
        df,
        ForecastConfig(
            missing_strategy="forward_fill"
        )
    )

    assert result.training_data.iloc[-1][
        "y"
    ] == 128

    # Interpolation must not use the first
    # holdout observation to fill training.

    expect_error(
        processor,
        df,
        ForecastConfig(
            missing_strategy="interpolate"
        )
    )

    print("[PASS] Data leakage prevention")

    # 13. Multiple time series

    df_a = generate_data()
    df_a["product"] = "Product_A"

    df_b = generate_data()
    df_b["product"] = "Product_B"
    df_b["target"] += 1000

    df = pd.concat(
        [df_a, df_b],
        ignore_index=True
    )

    result = processor.preprocess(
        df,
        ForecastConfig(
            id_column="product"
        )
    )

    assert result.summary["total_series"] == 2

    assert len(result.training_data) == 60
    assert len(result.holdout_data) == 12
    assert len(result.future_dates) == 12

    print("[PASS] Multiple time series")

    # 14. Future date generation

    df = generate_data()

    result = processor.preprocess(
        df,
        config
    )

    expected_dates = pd.date_range(
        "2026-01-01",
        periods=6,
        freq="MS"
    )

    assert pd.DatetimeIndex(
        result.future_dates["ds"]
    ).equals(expected_dates)

    print("[PASS] Future date generation")

    # 15. Original dataset preservation

    df = generate_data()

    original = df.copy(deep=True)

    processor.preprocess(df, config)

    pd.testing.assert_frame_equal(
        df,
        original
    )

    print("[PASS] Original dataset preservation")

    # 16. Model eligibility

    result = processor.preprocess(
        df,
        config
    )

    eligibility = result.model_eligibility[
        "series_1"
    ]

    assert eligibility[
        "recursive_6ma"
    ]["eligible"]

    assert eligibility[
        "recursive_6ma"
    ]["required_history"] == 6

    print("[PASS] Model eligibility")

    # 17. Unresolved missing values

    df = generate_data()

    df.loc[0, "target"] = np.nan

    expect_error(
        processor,
        df,
        ForecastConfig(
            missing_strategy="forward_fill"
        )
    )

    print("[PASS] Unresolved missing values")

    # 18. Entire holdout missing

    df = generate_data()

    df.loc[30:, "target"] = np.nan

    expect_error(
        processor,
        df,
        ForecastConfig(
            missing_strategy="forward_fill"
        )
    )

    print("[PASS] Empty holdout actuals detection")

    # 19. Invalid dataset handling

    expect_error(
        processor,
        pd.DataFrame(),
        config
    )

    print("[PASS] Invalid dataset handling")

    # 20. Structured preprocessing summary

    result = processor.preprocess(
        generate_data(),
        config
    )

    assert json.dumps(result.summary)

    print("[PASS] Summary serialization")

    print("\nTraining data:")
    print(
        result.training_data.tail(6)
        .to_string(index=False)
    )

    print("\nHoldout data:")
    print(
        result.holdout_data
        .to_string(index=False)
    )

    print("\nFuture dates:")
    print(
        result.future_dates
        .to_string(index=False)
    )

    print("\nPreprocessing summary:")

    print(
        json.dumps(
            result.summary,
            indent=2
        )
    )

    print("\nAll preprocessing tests passed.")


if __name__ == "__main__":
    main()
