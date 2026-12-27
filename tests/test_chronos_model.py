
import time

# Must precede NumPy and Pandas on Windows.
import torch

import numpy as np

from src.forecasting.models.chronos import (
    ChronosBoltTinyModel,
    ChronosModelCache
)


def expect_error(function):

    try:
        function()

    except ValueError:
        return

    raise AssertionError(
        "Expected ValueError."
    )


def main():

    print("=" * 65)
    print("CHRONOS MODEL WRAPPER TEST")
    print("=" * 65)

    start = time.perf_counter()

    ChronosModelCache.clear()

    t = np.arange(60)

    history = (
        100
        + 2 * t
        + 20 * np.sin(
            2 * np.pi * t / 12
        )
    ).astype(float)

    original_history = history.copy()

    # 1. Lazy loading

    model = ChronosBoltTinyModel(
        season_length=12,
        confidence_levels=[50, 80]
    )

    assert (
        ChronosModelCache.cache_info()[
            "loaded_models"
        ] == 0
    )

    print("[PASS] Lazy model loading")

    # 2. First forecast

    result = model.forecast(
        history,
        horizon=6
    )

    assert result.model_name == (
        "chronos_bolt_tiny"
    )

    assert result.predictions.shape == (6,)

    assert np.isfinite(
        result.predictions
    ).all()

    print("[PASS] Point forecast")

    print(
        "Predictions:",
        np.round(result.predictions, 4)
    )

    # 3. Cache creation

    assert (
        ChronosModelCache.cache_info()[
            "loaded_models"
        ] == 1
    )

    assert not result.metadata["cache_hit"]

    print("[PASS] Model cache creation")

    # 4. Prediction intervals

    assert set(
        result.intervals
    ) == {50, 80}

    for level, bounds in (
        result.intervals.items()
    ):

        lower = bounds["lower"]

        upper = bounds["upper"]

        assert lower.shape == (6,)

        assert upper.shape == (6,)

        assert np.isfinite(lower).all()

        assert np.isfinite(upper).all()

        assert np.all(
            lower <= result.predictions
        )

        assert np.all(
            result.predictions <= upper
        )

    print("[PASS] Prediction intervals")

    # 5. Nested prediction intervals

    assert np.all(
        result.intervals[80]["lower"]
        <= result.intervals[50]["lower"]
    )

    assert np.all(
        result.intervals[80]["upper"]
        >= result.intervals[50]["upper"]
    )

    print("[PASS] Nested intervals")

    # 6. Cache reuse

    second = model.forecast(
        history,
        horizon=6
    )

    assert second.metadata["cache_hit"]

    assert (
        second.metadata[
            "model_loading_seconds"
        ] == 0
    )

    print("[PASS] Cached inference")

    # 7. Reproducibility

    np.testing.assert_allclose(
        result.predictions,
        second.predictions,
        rtol=1e-5,
        atol=1e-5
    )

    print("[PASS] Forecast reproducibility")

    # 8. Independent model instances

    another_model = ChronosBoltTinyModel()

    another = another_model.forecast(
        history,
        horizon=3
    )

    assert another.metadata["cache_hit"]

    assert another.predictions.shape == (3,)

    assert set(
        another.intervals
    ) == {80}

    print("[PASS] Shared model cache")

    # 9. Non-negative forecasts

    negative_history = np.full(
        24,
        -100.0
    )

    clipped = model.forecast(
        negative_history,
        horizon=3
    )

    assert np.all(
        clipped.predictions >= 0
    )

    for bounds in clipped.intervals.values():

        assert np.all(
            bounds["lower"] >= 0
        )

        assert np.all(
            bounds["upper"] >= 0
        )

    print("[PASS] Non-negative clipping")

    # 10. Negative forecast support

    signed_model = ChronosBoltTinyModel(
        non_negative=False
    )

    signed = signed_model.forecast(
        negative_history,
        horizon=3
    )

    assert np.isfinite(
        signed.predictions
    ).all()

    assert np.any(
        signed.predictions < 0
    )

    print("[PASS] Negative forecast support")

    # 11. Minimum history

    expect_error(
        lambda: model.forecast(
            [10, 20, 30],
            horizon=3
        )
    )

    print("[PASS] Minimum history validation")

    # 12. Horizon validation

    expect_error(
        lambda: model.forecast(
            history,
            horizon=0
        )
    )

    expect_error(
        lambda: model.forecast(
            history,
            horizon=65
        )
    )

    print("[PASS] Horizon validation")

    # 13. Invalid history

    expect_error(
        lambda: model.forecast(
            [np.nan] * 12,
            horizon=3
        )
    )

    print("[PASS] Invalid history validation")

    # 14. Invalid confidence level

    expect_error(
        lambda: ChronosBoltTinyModel(
            confidence_levels=[95]
        )
    )

    print("[PASS] Confidence level validation")

    # 15. Input preservation

    np.testing.assert_array_equal(
        history,
        original_history
    )

    print("[PASS] Original history preservation")

    # 16. Execution metadata

    required_metadata = [
        "model_id",
        "device",
        "dtype",
        "cache_hit",
        "model_loading_seconds",
        "inference_seconds",
        "context_length",
        "context_truncated",
        "quantile_levels",
        "point_forecast",
        "warning_count"
    ]

    for key in required_metadata:

        assert key in result.metadata

    print("[PASS] Execution metadata")

    # 17. Maximum native horizon

    long_forecast = model.forecast(
        history,
        horizon=64
    )

    assert (
        long_forecast.predictions.shape
        == (64,)
    )

    assert np.isfinite(
        long_forecast.predictions
    ).all()

    print("[PASS] Maximum native horizon")

    # 18. Previous result preservation

    assert result.predictions.shape == (6,)

    assert (
        result.intervals[80]["lower"].shape
        == (6,)
    )

    print("[PASS] Previous result preservation")

    print("\n" + "=" * 65)
    print("PERFORMANCE SUMMARY")
    print("=" * 65)

    print(
        "Initial model loading:",
        round(
            result.metadata[
                "model_loading_seconds"
            ],
            4
        ),
        "seconds"
    )

    print(
        "First inference:",
        round(
            result.metadata[
                "inference_seconds"
            ],
            4
        ),
        "seconds"
    )

    print(
        "Cached inference:",
        round(
            second.metadata[
                "inference_seconds"
            ],
            4
        ),
        "seconds"
    )

    print(
        "64-period inference:",
        round(
            long_forecast.metadata[
                "inference_seconds"
            ],
            4
        ),
        "seconds"
    )

    print(
        "Cache:",
        ChronosModelCache.cache_info()
    )

    print(
        f"Total test time: "
        f"{time.perf_counter() - start:.3f}s"
    )

    print(
        "\nAll Chronos model wrapper tests passed."
    )


if __name__ == "__main__":
    main()
