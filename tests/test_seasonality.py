
from pathlib import Path
import json
import time

# Preserve compatibility with the existing
# forecasting registry and Chronos imports.
import torch

import numpy as np
import pandas as pd

from src.analytics.seasonality import (
    SeasonalityAnalyzer
)

from src.analytics.demand_pattern import (
    DemandPatternClassifier
)

from src.forecasting.schemas import (
    ForecastConfig
)

from src.forecasting.preprocessing import (
    ForecastPreprocessor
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


def main():

    print("=" * 75)
    print("SEASONALITY AND TREND ANALYSIS TEST")
    print("=" * 75)

    start = time.perf_counter()

    analyzer = SeasonalityAnalyzer()

    rng = np.random.default_rng(42)

    periods = 72

    t = np.arange(
        periods,
        dtype=float
    )

    seasonal = (
        100
        + 30 * np.sin(
            2 * np.pi * t / 12
        )
    )

    increasing = (
        100 + 2 * t
    )

    decreasing = (
        250 - 2 * t
    )

    trend_seasonal = (
        100
        + 2 * t
        + 30 * np.sin(
            2 * np.pi * t / 12
        )
        + rng.normal(
            0,
            1,
            periods
        )
    )

    constant = np.full(
        periods,
        100.0
    )

    noise = rng.normal(
        100,
        10,
        periods
    )

    # 1. Constant demand

    result = analyzer.analyze(
        constant,
        12
    )

    assert result.is_constant
    assert result.trend_strength == 0.0
    assert result.seasonal_strength == 0.0
    assert result.trend_direction == "stable"
    assert result.has_seasonality is False

    print("[PASS] Constant demand")

    # 2. All-zero demand

    result = analyzer.analyze(
        np.zeros(72),
        12
    )

    assert result.is_constant
    assert result.has_trend is False
    assert result.has_seasonality is False

    print("[PASS] All-zero demand")

    # 3. Pure seasonal demand

    result = analyzer.analyze(
        seasonal,
        12
    )

    assert result.decomposition_available
    assert result.seasonal_strength > 0.90
    assert result.has_seasonality

    print("[PASS] Seasonal demand")

    # 4. Increasing trend

    result = analyzer.analyze(
        increasing,
        12
    )

    assert result.trend_strength > 0.90
    assert result.trend_direction == "increasing"
    assert result.trend_slope > 0

    print("[PASS] Increasing trend")

    # 5. Decreasing trend

    result = analyzer.analyze(
        decreasing,
        12
    )

    assert result.trend_strength > 0.90
    assert result.trend_direction == "decreasing"
    assert result.trend_slope < 0

    print("[PASS] Decreasing trend")

    # 6. Trend and seasonality

    result = analyzer.analyze(
        trend_seasonal,
        12
    )

    assert result.has_trend
    assert result.has_seasonality

    assert (
        result.trend_direction
        == "increasing"
    )

    print("[PASS] Combined trend and seasonality")

    # 7. Strength bounds

    for history in [
        constant,
        seasonal,
        increasing,
        decreasing,
        trend_seasonal,
        noise
    ]:

        result = analyzer.analyze(
            history,
            12
        )

        assert (
            0 <= result.trend_strength <= 1
        )

        assert (
            0 <= result.seasonal_strength <= 1
        )

    print("[PASS] Strength metric bounds")

    # 8. Strength labels

    assert (
        analyzer.strength_label(0.0)
        == "weak"
    )

    assert (
        analyzer.strength_label(0.30)
        == "moderate"
    )

    assert (
        analyzer.strength_label(0.60)
        == "strong"
    )

    assert (
        analyzer.strength_label(0.80)
        == "very_strong"
    )

    assert (
        analyzer.strength_label(None)
        == "unavailable"
    )

    print("[PASS] Strength interpretation")

    # 9. Insufficient STL history

    result = analyzer.analyze(
        np.arange(18),
        12
    )

    assert not result.decomposition_available
    assert result.seasonal_strength is None
    assert result.has_seasonality is None
    assert len(result.warnings) > 0

    print("[PASS] Insufficient STL history")

    # 10. Short history

    result = analyzer.analyze(
        [10, 20, 30],
        12
    )

    assert not result.decomposition_available
    assert result.trend_strength is None
    assert result.adf_pvalue is None

    print("[PASS] Short history handling")

    # 11. Nonseasonal configuration

    result = analyzer.analyze(
        increasing,
        1
    )

    assert not result.decomposition_available
    assert result.has_seasonality is False
    assert result.trend_direction == "increasing"

    print("[PASS] Nonseasonal configuration")

    # 12. Seasonal autocorrelation

    result = analyzer.analyze(
        seasonal,
        12
    )

    assert (
        result.seasonal_autocorrelation
        is not None
    )

    assert (
        result.seasonal_autocorrelation
        > 0.70
    )

    print("[PASS] Seasonal autocorrelation")

    # 13. Constant autocorrelation

    result = analyzer.analyze(
        constant,
        12
    )

    assert (
        result.lag_1_autocorrelation
        is None
    )

    assert (
        result.seasonal_autocorrelation
        is None
    )

    print("[PASS] Constant autocorrelation handling")

    # 14. ADF on stationary synthetic noise

    stationary = (
        np.random.default_rng(123)
        .normal(100, 10, 240)
    )

    result = analyzer.analyze(
        stationary,
        12
    )

    assert result.adf_pvalue is not None
    assert 0 <= result.adf_pvalue <= 1
    assert result.adf_reject_unit_root is True

    print("[PASS] ADF stationarity assessment")

    # 15. ADF on constant demand

    result = analyzer.analyze(
        constant,
        12
    )

    assert result.adf_pvalue is None

    assert (
        result.stationarity_status
        == "constant"
    )

    print("[PASS] Constant ADF handling")

    # 16. STL reconstruction

    components = analyzer.decompose(
        trend_seasonal,
        12
    )

    reconstructed = (
        components["trend"]
        + components["seasonal"]
        + components["residual"]
    )

    np.testing.assert_allclose(
        reconstructed.to_numpy(),
        trend_seasonal,
        rtol=1e-10,
        atol=1e-10
    )

    print("[PASS] STL component reconstruction")

    # 17. Constant STL decomposition

    components = analyzer.decompose(
        constant,
        12
    )

    np.testing.assert_array_equal(
        components["trend"],
        constant
    )

    assert (
        components["seasonal"] == 0
    ).all()

    assert (
        components["residual"] == 0
    ).all()

    print("[PASS] Constant STL decomposition")

    # 18. Invalid historical values

    expect_error(
        lambda: analyzer.analyze(
            [10, np.nan, 20],
            12
        )
    )

    expect_error(
        lambda: analyzer.analyze(
            [10, np.inf, 20],
            12
        )
    )

    print("[PASS] Invalid history detection")

    # 19. Empty and multidimensional history

    expect_error(
        lambda: analyzer.analyze([], 12)
    )

    expect_error(
        lambda: analyzer.analyze(
            [[1, 2], [3, 4]],
            12
        )
    )

    print("[PASS] History dimension validation")

    # 20. Invalid season length

    for invalid in [
        0,
        -1,
        1.5,
        True,
        367
    ]:

        expect_error(
            lambda: analyzer.analyze(
                seasonal,
                invalid
            )
        )

    print("[PASS] Season length validation")

    # 21. Signed time series

    result = analyzer.analyze(
        seasonal - 100,
        12
    )

    assert result.decomposition_available
    assert result.has_seasonality

    print("[PASS] Signed series analysis")

    # 22. Original history preservation

    original = trend_seasonal.copy()

    analyzer.analyze(
        trend_seasonal,
        12
    )

    np.testing.assert_array_equal(
        original,
        trend_seasonal
    )

    print("[PASS] Original history preservation")

    # 23. JSON serialization

    for history in [
        constant,
        seasonal,
        increasing,
        trend_seasonal,
        [10, 20, 30]
    ]:

        result = analyzer.analyze(
            history,
            12
        )

        serialized = json.dumps(
            result.to_dict(),
            allow_nan=False
        )

        assert serialized

    print("[PASS] JSON serialization")

    # 24. Model recommendations

    result = analyzer.analyze(
        seasonal,
        12
    )

    assert (
        "seasonal_naive"
        in result.recommended_models
    )

    assert (
        "chronos_bolt_tiny"
        in result.recommended_models
    )

    print("[PASS] Model recommendations")

    # 25. Multiple series analysis

    histories = {
        "SKU_CONSTANT": constant,
        "SKU_TREND": increasing,
        "SKU_SEASONAL": seasonal,
        "SKU_TREND_SEASONAL": trend_seasonal
    }

    frames = []

    for series_id, history in histories.items():

        frames.append(
            pd.DataFrame({
                "unique_id": series_id,
                "ds": pd.date_range(
                    "2020-01-01",
                    periods=len(history),
                    freq="MS"
                ),
                "y": history
            })
        )

    df = pd.concat(
        frames,
        ignore_index=True
    )

    original_df = df.copy(deep=True)

    classified = analyzer.analyze_dataframe(
        df,
        season_length=12
    )

    assert len(classified) == 4

    print("[PASS] Multiple series analysis")

    # 26. Chronological sorting

    shuffled = df.sample(
        frac=1,
        random_state=42
    )

    shuffled_result = (
        analyzer.analyze_dataframe(
            shuffled,
            season_length=12
        )
    )

    pd.testing.assert_frame_equal(
        classified.sort_values(
            "unique_id"
        ).reset_index(drop=True),
        shuffled_result.sort_values(
            "unique_id"
        ).reset_index(drop=True)
    )

    print("[PASS] Chronological sorting")

    # 27. DataFrame preservation

    pd.testing.assert_frame_equal(
        df,
        original_df
    )

    print("[PASS] Original DataFrame preservation")

    # 28. Duplicate observation detection

    duplicate_df = pd.concat(
        [df, df.iloc[[0]]],
        ignore_index=True
    )

    expect_error(
        lambda: analyzer.analyze_dataframe(
            duplicate_df,
            season_length=12
        )
    )

    print("[PASS] Duplicate observation detection")

    # 29. Custom column mapping

    custom = df.rename(columns={
        "unique_id": "sku",
        "ds": "date",
        "y": "demand"
    })

    custom_result = analyzer.analyze_dataframe(
        custom,
        season_length=12,
        id_column="sku",
        date_column="date",
        target_column="demand"
    )

    assert len(custom_result) == 4

    print("[PASS] Custom column mapping")

    # 30. Integration with monthly sample data

    data_path = Path(
        "data/sample_datasets/monthly_demand.csv"
    )

    sample = pd.read_csv(
        data_path
    )

    config = ForecastConfig(
        date_column="date",
        target_column="demand",
        id_column="sku",
        frequency="MS",
        horizon=6,
        holdout_periods=6
    )

    prepared = ForecastPreprocessor().preprocess(
        sample,
        config
    )

    # Analyze training history only.
    # Holdout observations must not influence
    # forecasting model selection diagnostics.

    training_data = (
        prepared.training_data
    )

    demand_results = (
        DemandPatternClassifier
        .classify_dataframe(
            training_data
        )
    )

    seasonal_results = (
        analyzer.analyze_dataframe(
            training_data,
            season_length=config.season_length
        )
    )

    combined = demand_results.merge(
        seasonal_results,
        on="unique_id",
        how="inner",
        suffixes=(
            "_demand",
            "_seasonality"
        ),
        validate="one_to_one"
    )

    assert len(combined) == 8

    assert (
        combined["total_periods_demand"]
        == 54
    ).all()

    assert (
        combined["total_periods_seasonality"]
        == 54
    ).all()

    print("[PASS] Monthly dataset integration")

    # =========================================
    # PRINT DIAGNOSTIC RESULTS
    # =========================================

    print("\n" + "=" * 75)
    print("SYNTHETIC SEASONALITY SUMMARY")
    print("=" * 75)

    print(
        classified[[
            "unique_id",
            "trend_strength",
            "seasonal_strength",
            "trend_direction",
            "has_seasonality",
            "adf_pvalue"
        ]]
        .round(4)
        .to_string(index=False)
    )

    patterns = (
        sample.groupby("sku")["demand_pattern"]
        .first()
        .to_dict()
    )

    combined["synthetic_pattern"] = (
        combined["unique_id"].map(patterns)
    )

    print("\n" + "=" * 75)
    print("COMBINED MONTHLY DEMAND DIAGNOSTICS")
    print("=" * 75)

    print(
        combined[[
            "unique_id",
            "synthetic_pattern",
            "demand_pattern",
            "adi",
            "cv2",
            "trend_strength",
            "seasonal_strength",
            "trend_direction",
            "has_seasonality"
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("SAMPLE SEASONALITY REPORT")
    print("=" * 75)

    print(
        json.dumps(
            analyzer.analyze(
                trend_seasonal,
                12
            ).to_dict(),
            indent=2,
            allow_nan=False
        )
    )

    output_dir = Path(
        "data/processed/time_series_diagnostics"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    demand_results.to_csv(
        output_dir / "demand_patterns.csv",
        index=False
    )

    seasonal_results.to_csv(
        output_dir / "seasonality_results.csv",
        index=False
    )

    combined.to_csv(
        output_dir / "combined_diagnostics.csv",
        index=False
    )

    print(
        f"\nReports saved to: {output_dir}"
    )

    print(
        f"\nTotal test time: "
        f"{time.perf_counter() - start:.4f}s"
    )

    print(
        "\nAll 30 seasonality tests passed."
    )


if __name__ == "__main__":
    main()
