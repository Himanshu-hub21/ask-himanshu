
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.forecasting.schemas import ForecastConfig

from src.forecasting.validation import (
    ForecastDataValidator
)

from src.forecasting.preprocessing import (
    ForecastPreprocessor
)


DATA_DIR = Path("data/sample_datasets")


def test_clean_dataset(
    filename,
    frequency,
    horizon,
    holdout,
    expected_series,
    expected_rows,
    id_column="sku"
):

    start = time.perf_counter()

    df = pd.read_csv(
        DATA_DIR / filename
    )

    config = ForecastConfig(
        date_column="date",
        target_column="demand",
        id_column=id_column,
        frequency=frequency,
        horizon=horizon,
        holdout_periods=holdout
    )

    validator = ForecastDataValidator()

    report = validator.validate(
        df,
        config
    )

    assert report.is_valid, report.errors

    processor = ForecastPreprocessor()

    result = processor.preprocess(
        df,
        config
    )

    assert result.summary[
        "total_series"
    ] == expected_series

    assert len(
        result.historical_data
    ) == expected_rows

    assert len(
        result.training_data
    ) == (
        expected_rows
        - expected_series * holdout
    )

    assert len(
        result.holdout_data
    ) == expected_series * holdout

    assert len(
        result.future_dates
    ) == expected_series * horizon

    assert np.isfinite(
        result.training_data["y"]
    ).all()

    for series_id in (
        result.training_data["unique_id"].unique()
    ):

        train = result.training_data[
            result.training_data["unique_id"]
            == series_id
        ]

        test = result.holdout_data[
            result.holdout_data["unique_id"]
            == series_id
        ]

        future = result.future_dates[
            result.future_dates["unique_id"]
            == series_id
        ]

        assert train["ds"].max() < test["ds"].min()

        assert test["ds"].max() < future["ds"].min()

        assert not train["ds"].duplicated().any()

        assert len(future) == horizon

    elapsed = time.perf_counter() - start

    print(f"\n[PASS] {filename}")

    print(f"Series: {expected_series}")
    print(f"Historical: {expected_rows}")
    print(f"Training: {len(result.training_data)}")
    print(f"Holdout: {len(result.holdout_data)}")
    print(f"Future: {len(result.future_dates)}")
    print(f"Time: {elapsed:.3f}s")


def test_data_quality():

    df = pd.read_csv(
        DATA_DIR / "data_quality_challenges.csv"
    )

    validator = ForecastDataValidator()

    strict_config = ForecastConfig(
        date_column="date",
        target_column="demand",
        id_column="sku"
    )

    report = validator.validate(
        df,
        strict_config
    )

    assert not report.is_valid

    print("\n[PASS] Strict data quality rejection")

    repair_config = ForecastConfig(
        date_column="date",
        target_column="demand",
        id_column="sku",
        duplicate_strategy="mean",
        missing_strategy="zero"
    )

    processor = ForecastPreprocessor()

    result = processor.preprocess(
        df,
        repair_config
    )

    assert result.summary[
        "duplicates_removed"
    ] == 5

    assert result.summary[
        "inserted_periods"
    ] == 5

    assert result.summary[
        "historical_imputed_values"
    ] == 10

    assert len(
        result.historical_data
    ) == 480

    assert result.training_data[
        "y"
    ].notna().all()

    assert result.historical_data[
        "y"
    ].notna().all()

    assert not result.holdout_data[
        "is_imputed"
    ].any()

    print("[PASS] Configured data quality repair")

    print(
        "Duplicates removed:",
        result.summary["duplicates_removed"]
    )

    print(
        "Periods inserted:",
        result.summary["inserted_periods"]
    )

    print(
        "Historical values imputed:",
        result.summary["historical_imputed_values"]
    )


def main():

    print("=" * 65)
    print("FORECASTING FRAMEWORK INTEGRATION TEST")
    print("=" * 65)

    start = time.perf_counter()

    test_clean_dataset(
        filename="monthly_demand.csv",
        frequency="MS",
        horizon=6,
        holdout=6,
        expected_series=8,
        expected_rows=480
    )

    test_clean_dataset(
        filename="weekly_demand.csv",
        frequency="W-MON",
        horizon=12,
        holdout=12,
        expected_series=8,
        expected_rows=1248
    )

    test_clean_dataset(
        filename="daily_demand.csv",
        frequency="D",
        horizon=30,
        holdout=30,
        expected_series=8,
        expected_rows=5840
    )

    test_clean_dataset(
        filename="single_series.csv",
        frequency="MS",
        horizon=6,
        holdout=6,
        expected_series=1,
        expected_rows=60,
        id_column=None
    )

    test_data_quality()

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 65)
    print("All framework integration tests passed.")
    print(f"Total execution time: {elapsed:.3f}s")
    print("=" * 65)


if __name__ == "__main__":
    main()
