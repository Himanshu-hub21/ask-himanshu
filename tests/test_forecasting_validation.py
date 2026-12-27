
import numpy as np
import pandas as pd

from src.forecasting.schemas import ForecastConfig

from src.forecasting.validation import (
    ForecastDataValidator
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


def has_error(report, code):

    return any(
        issue.code == code
        for issue in report.errors
    )


def has_warning(report, code):

    return any(
        issue.code == code
        for issue in report.warnings
    )


def main():

    validator = ForecastDataValidator()

    config = ForecastConfig()

    print("=" * 65)
    print("FORECAST DATA VALIDATION TEST")
    print("=" * 65)

    # 1. Valid dataset

    df = generate_data()

    report = validator.validate(df, config)

    assert report.is_valid
    assert report.summary["total_rows"] == 36
    assert report.summary["total_series"] == 1

    print("\n[PASS] Valid dataset")

    # 2. Empty dataset

    report = validator.validate(
        pd.DataFrame(),
        config
    )

    assert not report.is_valid
    assert has_error(report, "EMPTY_DATASET")

    print("[PASS] Empty dataset detection")

    # 3. Missing columns

    df = generate_data().drop(
        columns=["target"]
    )

    report = validator.validate(df, config)

    assert has_error(report, "MISSING_COLUMNS")

    print("[PASS] Required column validation")

    # 4. Invalid timestamps

    df = generate_data()

    df["date"] = df["date"].astype(str)

    df.loc[0, "date"] = "invalid-date"

    report = validator.validate(df, config)

    assert has_error(report, "INVALID_DATES")

    print("[PASS] Invalid timestamp detection")

    # 5. Non-numeric targets

    df = generate_data()

    df["target"] = df["target"].astype(object)

    df.loc[0, "target"] = "invalid"

    report = validator.validate(df, config)

    assert has_error(
        report,
        "NON_NUMERIC_TARGET"
    )

    print("[PASS] Non-numeric target detection")

    # 6. Infinite targets

    df = generate_data()

    df.loc[0, "target"] = np.inf

    report = validator.validate(df, config)

    assert has_error(
        report,
        "INFINITE_TARGET"
    )

    print("[PASS] Infinite target detection")

    # 7. Missing targets

    df = generate_data()

    df.loc[5, "target"] = np.nan

    report = validator.validate(df, config)

    assert has_error(report, "MISSING_TARGET")

    print("[PASS] Missing target detection")

    # 8. Configured missing-value handling

    report = validator.validate(
        df,
        ForecastConfig(
            missing_strategy="forward_fill"
        )
    )

    assert report.is_valid
    assert has_warning(report, "MISSING_TARGET")

    print("[PASS] Missing-value policy")

    # 9. Duplicate observations

    df = generate_data()

    df = pd.concat(
        [df, df.iloc[[0]]],
        ignore_index=True
    )

    report = validator.validate(df, config)

    assert has_error(
        report,
        "DUPLICATE_OBSERVATIONS"
    )

    print("[PASS] Duplicate observation detection")

    # 10. Duplicate aggregation policy

    report = validator.validate(
        df,
        ForecastConfig(
            duplicate_strategy="sum"
        )
    )

    assert report.is_valid

    assert has_warning(
        report,
        "DUPLICATE_OBSERVATIONS"
    )

    print("[PASS] Duplicate aggregation policy")

    # 11. Missing historical periods

    df = generate_data().drop(index=5)

    report = validator.validate(df, config)

    assert has_error(report, "MISSING_PERIODS")

    print("[PASS] Missing period detection")

    # 12. Frequency mismatch

    df = generate_data()

    df["date"] = (
        df["date"] + pd.Timedelta(days=5)
    )

    report = validator.validate(df, config)

    assert has_error(
        report,
        "FREQUENCY_MISMATCH"
    )

    print("[PASS] Frequency alignment validation")

    # 13. Negative demand warning

    df = generate_data()

    df.loc[5, "target"] = -10

    report = validator.validate(df, config)

    assert report.is_valid

    assert has_warning(
        report,
        "NEGATIVE_TARGET"
    )

    print("[PASS] Negative demand detection")

    # 14. Insufficient training history

    df = generate_data(periods=10)

    report = validator.validate(
        df,
        ForecastConfig(
            holdout_periods=6,
            models=["recursive_6ma"]
        )
    )

    assert has_error(
        report,
        "NO_ELIGIBLE_MODELS"
    )

    print("[PASS] Minimum history validation")

    # 15. Partial model eligibility

    report = validator.validate(
        df,
        ForecastConfig(
            holdout_periods=6,
            models=[
                "naive",
                "recursive_6ma"
            ]
        )
    )

    assert report.is_valid

    eligibility = report.model_eligibility[
        "series_1"
    ]

    assert eligibility["naive"]["eligible"]

    assert not eligibility[
        "recursive_6ma"
    ]["eligible"]

    print("[PASS] Partial model eligibility")

    # 16. Multiple time series

    df_a = generate_data()
    df_a["product"] = "Product_A"

    df_b = generate_data()
    df_b["product"] = "Product_B"

    df = pd.concat(
        [df_a, df_b],
        ignore_index=True
    )

    report = validator.validate(
        df,
        ForecastConfig(
            id_column="product"
        )
    )

    assert report.is_valid
    assert report.summary["total_series"] == 2

    print("[PASS] Multiple time series")

    # 17. Resource limits

    report = validator.validate(
        df,
        ForecastConfig(
            id_column="product",
            max_series=1
        )
    )

    assert has_error(
        report,
        "SERIES_LIMIT_EXCEEDED"
    )

    report = validator.validate(
        df,
        ForecastConfig(max_rows=10)
    )

    assert has_error(
        report,
        "ROW_LIMIT_EXCEEDED"
    )

    print("[PASS] Resource limit validation")

    # 18. Original dataset remains unchanged

    df = generate_data()

    original = df.copy(deep=True)

    validator.validate(df, config)

    pd.testing.assert_frame_equal(
        df,
        original
    )

    print("[PASS] Original dataset preservation")

    # 19. Unimplemented model handling
    # Chronos-Bolt Mini is not implemented yet.

    report = validator.validate(
        df,
        ForecastConfig(
            models=["chronos_bolt_mini"]
        )
    )

    assert has_warning(
        report,
        "MODEL_NOT_IMPLEMENTED"
    )

    assert not report.is_valid

    assert has_error(
        report,
        "NO_ELIGIBLE_MODELS"
    )

    print("[PASS] Unimplemented model handling")

    # 20. Structured report serialization

    report = validator.validate(df, config)

    assert report.model_dump_json()

    print("[PASS] Validation report serialization")

    # =====================================================
    # CHRONOS FOUNDATION MODEL VALIDATION
    # =====================================================

    # 21. Chronos-Bolt Tiny eligibility

    df = generate_data(periods=36)

    chronos_config = ForecastConfig(
        models=["chronos_bolt_tiny"],
        horizon=6,
        holdout_periods=6
    )

    report = validator.validate(
        df,
        chronos_config
    )

    assert report.is_valid

    eligibility = report.model_eligibility[
        "series_1"
    ]["chronos_bolt_tiny"]

    assert eligibility["eligible"]

    assert eligibility["required_history"] == 8

    assert eligibility["available_history"] == 30

    assert not has_warning(
        report,
        "MODEL_NOT_IMPLEMENTED"
    )

    print("[PASS] Chronos-Bolt Tiny eligibility")

    # 22. Chronos minimum history boundary
    # Exactly 8 training observations are allowed.

    df = generate_data(periods=14)

    report = validator.validate(
        df,
        chronos_config
    )

    assert report.is_valid

    eligibility = report.model_eligibility[
        "series_1"
    ]["chronos_bolt_tiny"]

    assert eligibility["eligible"]

    assert eligibility["available_history"] == 8

    # Seven training observations are insufficient.

    df = generate_data(periods=13)

    report = validator.validate(
        df,
        chronos_config
    )

    assert not report.is_valid

    assert has_error(
        report,
        "NO_ELIGIBLE_MODELS"
    )

    eligibility = report.model_eligibility[
        "series_1"
    ]["chronos_bolt_tiny"]

    assert not eligibility["eligible"]

    assert eligibility["available_history"] == 7

    print("[PASS] Chronos minimum history boundary")

    # 23. Chronos forecast horizon boundary
    # 64 periods are allowed; 65 are not.

    df = generate_data(periods=100)

    report = validator.validate(
        df,
        ForecastConfig(
            models=["chronos_bolt_tiny"],
            horizon=64,
            holdout_periods=6
        )
    )

    assert report.is_valid

    assert report.model_eligibility[
        "series_1"
    ]["chronos_bolt_tiny"]["eligible"]

    report = validator.validate(
        df,
        ForecastConfig(
            models=["chronos_bolt_tiny"],
            horizon=65,
            holdout_periods=6
        )
    )

    assert not report.is_valid

    assert has_error(
        report,
        "NO_ELIGIBLE_MODELS"
    )

    assert has_warning(
        report,
        "MODEL_INELIGIBLE"
    )

    assert not report.model_eligibility[
        "series_1"
    ]["chronos_bolt_tiny"]["eligible"]

    print("[PASS] Chronos forecast horizon boundary")

    # 24. Chronos holdout length boundary
    # 64 periods are allowed; 65 are not.

    report = validator.validate(
        df,
        ForecastConfig(
            models=["chronos_bolt_tiny"],
            horizon=6,
            holdout_periods=64
        )
    )

    assert report.is_valid

    assert report.model_eligibility[
        "series_1"
    ]["chronos_bolt_tiny"]["eligible"]

    report = validator.validate(
        df,
        ForecastConfig(
            models=["chronos_bolt_tiny"],
            horizon=6,
            holdout_periods=65
        )
    )

    assert not report.is_valid

    assert has_error(
        report,
        "NO_ELIGIBLE_MODELS"
    )

    assert has_warning(
        report,
        "MODEL_INELIGIBLE"
    )

    assert not report.model_eligibility[
        "series_1"
    ]["chronos_bolt_tiny"]["eligible"]

    print("[PASS] Chronos holdout length boundary")

    # 25. Mixed model eligibility
    # Chronos restrictions must not invalidate
    # otherwise eligible traditional models.

    report = validator.validate(
        df,
        ForecastConfig(
            models=[
                "naive",
                "auto_ets",
                "chronos_bolt_tiny"
            ],
            horizon=100,
            holdout_periods=6
        )
    )

    assert report.is_valid

    eligibility = report.model_eligibility[
        "series_1"
    ]

    assert eligibility["naive"]["eligible"]

    assert eligibility["auto_ets"]["eligible"]

    assert not eligibility[
        "chronos_bolt_tiny"
    ]["eligible"]

    assert has_warning(
        report,
        "MODEL_INELIGIBLE"
    )

    assert not has_error(
        report,
        "NO_ELIGIBLE_MODELS"
    )

    print("[PASS] Mixed foundation and traditional eligibility")

    # 26. Available and upcoming foundation models

    df = generate_data(periods=36)

    report = validator.validate(
        df,
        ForecastConfig(
            models=[
                "chronos_bolt_tiny",
                "chronos_bolt_mini"
            ],
            horizon=6,
            holdout_periods=6
        )
    )

    assert report.is_valid

    eligibility = report.model_eligibility[
        "series_1"
    ]

    assert eligibility[
        "chronos_bolt_tiny"
    ]["eligible"]

    assert not eligibility[
        "chronos_bolt_mini"
    ]["eligible"]

    assert has_warning(
        report,
        "MODEL_NOT_IMPLEMENTED"
    )

    print("[PASS] Available and upcoming foundation models")

    # =====================================================
    # FINAL VALIDATION REPORT
    # =====================================================

    report = validator.validate(
        generate_data(),
        ForecastConfig(
            models=[
                "naive",
                "seasonal_naive",
                "recursive_6ma",
                "auto_ets",
                "auto_arima",
                "croston",
                "tsb",
                "chronos_bolt_tiny"
            ]
        )
    )

    assert report.is_valid

    assert all(
        item["eligible"]
        for item in report.model_eligibility[
            "series_1"
        ].values()
    )

    print("\n" + "=" * 65)
    print("SAMPLE VALIDATION REPORT")
    print("=" * 65)

    print(
        report.model_dump_json(
            indent=2
        )
    )

    print("\nAll 26 forecasting validation tests passed.")


if __name__ == "__main__":
    main()
