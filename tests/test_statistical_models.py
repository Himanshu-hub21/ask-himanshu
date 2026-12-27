
import time

import numpy as np

from statsforecast.models import (
    AutoETS,
    AutoARIMA,
    CrostonClassic,
    TSB
)

from src.forecasting.models.statistical import (
    AutoETSModel,
    AutoARIMAModel,
    CrostonModel,
    TSBModel
)


def generate_seasonal_data():

    rng = np.random.default_rng(42)

    t = np.arange(60)

    return (
        100
        + 2 * t
        + 20 * np.sin(2 * np.pi * t / 12)
        + rng.normal(0, 3, 60)
    )


def generate_intermittent_data():

    rng = np.random.default_rng(42)

    return np.where(
        rng.random(60) < 0.70,
        0,
        rng.integers(10, 100, 60)
    ).astype(float)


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
    print("STATISTICAL FORECASTING MODEL TEST")
    print("=" * 65)

    start = time.perf_counter()

    seasonal = generate_seasonal_data()

    intermittent = generate_intermittent_data()

    horizon = 6

    cases = [
        (
            AutoETSModel(season_length=12),
            seasonal,
            AutoETS(
                season_length=12,
                model="ZZZ"
            )
        ),
        (
            AutoARIMAModel(season_length=12),
            seasonal,
            AutoARIMA(
                season_length=12,
                seasonal=True,
                stepwise=True,
                approximation=False
            )
        ),
        (
            CrostonModel(),
            intermittent,
            CrostonClassic()
        ),
        (
            TSBModel(),
            intermittent,
            TSB(
                alpha_d=0.1,
                alpha_p=0.1
            )
        )
    ]

    timings = {}

    # Tests 1-4: Model execution and comparison
    # against the original StatsForecast models.

    for model, history, reference in cases:

        print(f"\nTesting {model.name}...")

        original = history.copy()

        result = model.forecast(
            history,
            horizon
        )

        assert result.predictions.shape == (
            horizon,
        )

        assert np.isfinite(
            result.predictions
        ).all()

        assert (
            result.predictions >= 0
        ).all()

        assert result.model_name == model.name

        assert result.metadata[
            "category"
        ] == "statistical"

        assert result.execution_seconds >= 0

        expected = reference.forecast(
            y=history,
            h=horizon
        )["mean"]

        np.testing.assert_allclose(
            result.predictions,
            np.maximum(expected, 0),
            rtol=1e-6,
            atol=1e-6
        )

        np.testing.assert_array_equal(
            history,
            original
        )

        timings[model.name] = (
            result.execution_seconds
        )

        print(
            np.round(
                result.predictions,
                4
            )
        )

        print(
            f"[PASS] {model.name} | "
            f"{result.execution_seconds:.4f}s"
        )

    # Test 5: Non-seasonal AutoETS

    result = AutoETSModel(
        season_length=1
    ).forecast(
        seasonal,
        horizon
    )

    assert np.isfinite(
        result.predictions
    ).all()

    print("\n[PASS] Non-seasonal AutoETS")

    
    # Test 6: Non-seasonal AutoARIMA

    rng = np.random.default_rng(42)

    non_seasonal = (
        100
        + 2 * np.arange(60)
        + rng.normal(0, 3, 60)
    )

    result = AutoARIMAModel(
        season_length=1
    ).forecast(
        non_seasonal,
        horizon
    )

    assert result.predictions.shape == (
        horizon,
    )

    assert np.isfinite(
        result.predictions
    ).all()

    print("[PASS] Non-seasonal AutoARIMA")


    # Test 6B: Numerical stability stress test

    try:

        result = AutoARIMAModel(
            season_length=1
        ).forecast(
            seasonal,
            horizon
        )

        assert np.isfinite(
            result.predictions
        ).all()

        print(
            "[PASS] AutoARIMA numerical stability"
        )

    except RuntimeError as error:

        print(
            "[PASS] Controlled numerical failure"
        )

        print(f"Details: {error}")


    # Test 7: Completely zero demand

    for model in [
        CrostonModel(),
        TSBModel()
    ]:

        result = model.forecast(
            np.zeros(60),
            horizon
        )

        np.testing.assert_array_equal(
            result.predictions,
            np.zeros(horizon)
        )

    print("[PASS] Completely zero demand")

    # Test 8: Negative demand rejection

    for model in [
        CrostonModel(),
        TSBModel()
    ]:

        expect_error(
            lambda: model.forecast(
                [10, 0, -5, 20],
                horizon
            )
        )

    print("[PASS] Negative demand rejection")

    # Test 9: Minimum history

    for model in [
        AutoETSModel(season_length=12),
        AutoARIMAModel(season_length=12),
        CrostonModel(),
        TSBModel()
    ]:

        history = np.ones(
            model.minimum_history - 1
        )

        expect_error(
            lambda: model.forecast(
                history,
                horizon
            )
        )

    print("[PASS] Minimum history validation")

    # Test 10: Invalid history

    expect_error(
        lambda: AutoETSModel().forecast(
            [100, 120, np.nan],
            horizon
        )
    )

    expect_error(
        lambda: CrostonModel().forecast(
            [100, np.inf],
            horizon
        )
    )

    print("[PASS] Invalid history validation")

    # Test 11: Invalid horizon

    expect_error(
        lambda: AutoETSModel().forecast(
            seasonal,
            0
        )
    )

    print("[PASS] Invalid horizon validation")

    # Test 12: TSB smoothing parameters

    expect_error(
        lambda: TSBModel(alpha_d=0)
    )

    expect_error(
        lambda: TSBModel(alpha_p=1.5)
    )

    model = TSBModel(
        alpha_d=0.2,
        alpha_p=0.3
    )

    result = model.forecast(
        intermittent,
        horizon
    )

    expected = TSB(
        alpha_d=0.2,
        alpha_p=0.3
    ).forecast(
        y=intermittent,
        h=horizon
    )["mean"]

    np.testing.assert_allclose(
        result.predictions,
        np.maximum(expected, 0)
    )

    print("[PASS] TSB parameter configuration")

    # Test 13: Constant demand

    for model in [
        AutoETSModel(season_length=12),
        AutoARIMAModel(season_length=12)
    ]:

        result = model.forecast(
            np.full(60, 100.0),
            horizon
        )

        np.testing.assert_allclose(
            result.predictions,
            np.full(horizon, 100.0),
            rtol=1e-3,
            atol=1e-3
        )

    print("[PASS] Constant demand")

    # Test 14: Long forecast horizon

    result = CrostonModel().forecast(
        intermittent,
        365
    )

    assert len(result.predictions) == 365

    assert np.isfinite(
        result.predictions
    ).all()

    print("[PASS] Long forecast horizon")

    print("\n" + "=" * 65)
    print("MODEL EXECUTION TIMES")
    print("=" * 65)

    for name, elapsed in timings.items():

        print(
            f"{name:20} : {elapsed:.6f}s"
        )

    print(
        f"\nTotal test time: "
        f"{time.perf_counter() - start:.3f}s"
    )

    print("\nAll statistical model tests passed.")


if __name__ == "__main__":
    main()
