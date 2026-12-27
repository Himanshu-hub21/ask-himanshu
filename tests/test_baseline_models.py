
import numpy as np

from src.forecasting.models.baseline import (
    NaiveModel,
    SeasonalNaiveModel,
    Recursive6MAModel
)


def expect_error(
    model,
    history,
    horizon
):

    try:

        model.forecast(
            history,
            horizon
        )

    except ValueError:

        return

    raise AssertionError(
        "Expected forecasting failure."
    )


def main():

    print("=" * 65)
    print("BASELINE FORECASTING MODEL TEST")
    print("=" * 65)

    # 1. Naive forecast

    history = [100, 120, 140]

    result = NaiveModel().forecast(
        history,
        horizon=6
    )

    np.testing.assert_allclose(
        result.predictions,
        [140] * 6
    )

    print("\n[PASS] Naive forecasting")

    # 2. Seasonal Naive

    model = SeasonalNaiveModel(
        season_length=4
    )

    result = model.forecast(
        [10, 20, 30, 40, 50, 60, 70, 80],
        horizon=4
    )

    np.testing.assert_allclose(
        result.predictions,
        [50, 60, 70, 80]
    )

    print("[PASS] Seasonal Naive forecasting")

    # 3. Seasonal Naive multiple cycles

    result = model.forecast(
        [10, 20, 30, 40],
        horizon=10
    )

    np.testing.assert_allclose(
        result.predictions,
        [10, 20, 30, 40,
         10, 20, 30, 40,
         10, 20]
    )

    print("[PASS] Seasonal Naive multiple cycles")

    # 4. Recursive 6MA

    history = [
        100, 120, 140,
        160, 180, 200
    ]

    model = Recursive6MAModel()

    result = model.forecast(
        history,
        horizon=6
    )

    assert np.isclose(
        result.predictions[0],
        150.0
    )

    assert np.isclose(
        result.predictions[1],
        158.33333333333334
    )

    assert np.isclose(
        result.predictions[2],
        164.72222222222223
    )

    print("[PASS] Recursive 6MA forecasting")

    print("\nRecursive 6MA predictions:")

    for index, prediction in enumerate(
        result.predictions,
        start=1
    ):

        print(
            f"Period {index}: "
            f"{prediction:.6f}"
        )

    # 5. Independent recursive calculation

    reference = history.copy()

    expected = []

    for _ in range(24):

        prediction = (
            sum(reference[-6:]) / 6
        )

        expected.append(prediction)

        reference.append(prediction)

    result = model.forecast(
        history,
        horizon=24
    )

    np.testing.assert_allclose(
        result.predictions,
        expected
    )

    print("\n[PASS] Recursive 6MA reference comparison")

    # 6. Constant demand

    result = model.forecast(
        [100] * 12,
        horizon=24
    )

    np.testing.assert_allclose(
        result.predictions,
        [100] * 24
    )

    print("[PASS] Constant demand")

    # 7. Zero demand

    result = model.forecast(
        [0] * 12,
        horizon=12
    )

    np.testing.assert_allclose(
        result.predictions,
        [0] * 12
    )

    print("[PASS] Zero demand")

    # 8. Only last six observations matter

    result = model.forecast(
        [999, 888] + history,
        horizon=6
    )

    expected = model.forecast(
        history,
        horizon=6
    )

    np.testing.assert_allclose(
        result.predictions,
        expected.predictions
    )

    print("[PASS] Fixed six-period window")

    # 9. Minimum history validation

    expect_error(
        NaiveModel(),
        [],
        6
    )

    expect_error(
        Recursive6MAModel(),
        [1, 2, 3, 4, 5],
        6
    )

    expect_error(
        SeasonalNaiveModel(
            season_length=12
        ),
        [1] * 11,
        6
    )

    print("[PASS] Minimum history validation")

    # 10. Invalid horizon

    for horizon in [0, -1, 2.5, True]:

        expect_error(
            NaiveModel(),
            [100],
            horizon
        )

    print("[PASS] Invalid horizon validation")

    # 11. Invalid historical values

    for values in [
        [100, np.nan],
        [100, np.inf],
        [[100, 120]]
    ]:

        expect_error(
            NaiveModel(),
            values,
            6
        )

    print("[PASS] Invalid history validation")

    # 12. Non-negative forecast clipping

    result = NaiveModel(
        non_negative=True
    ).forecast(
        [-10, -20],
        horizon=3
    )

    np.testing.assert_allclose(
        result.predictions,
        [0, 0, 0]
    )

    print("[PASS] Non-negative clipping")

    # 13. Negative forecast support

    result = NaiveModel(
        non_negative=False
    ).forecast(
        [-10, -20],
        horizon=3
    )

    np.testing.assert_allclose(
        result.predictions,
        [-20, -20, -20]
    )

    print("[PASS] Negative forecast support")

    # 14. Recursive clipping consistency

    history_negative = [
        -60, 0, 0, 0, 0, 0
    ]

    result = Recursive6MAModel(
        non_negative=True
    ).forecast(
        history_negative,
        horizon=6
    )

    np.testing.assert_allclose(
        result.predictions,
        [0] * 6
    )

    print("[PASS] Recursive clipping consistency")

    # 15. Input preservation

    history = np.array(
        [100, 120, 140, 160, 180, 200],
        dtype=float
    )

    original = history.copy()

    model.forecast(
        history,
        horizon=24
    )

    np.testing.assert_array_equal(
        history,
        original
    )

    print("[PASS] Original history preservation")

    # 16. Forecast output contract

    result = model.forecast(
        history,
        horizon=6
    )

    assert result.model_name == "recursive_6ma"

    assert result.predictions.shape == (6,)

    assert result.execution_seconds >= 0

    assert result.metadata["horizon"] == 6

    assert result.metadata["history_length"] == 6

    assert result.intervals == {}

    print("[PASS] Forecast output contract")

    # 17. Long forecast horizon

    result = model.forecast(
        history,
        horizon=365
    )

    assert len(result.predictions) == 365

    assert np.isfinite(
        result.predictions
    ).all()

    print("[PASS] Long forecast horizon")

    print("\n365-period forecast execution time:")

    print(
        f"{result.execution_seconds:.6f}s"
    )

    print("\nAll baseline model tests passed.")


if __name__ == "__main__":
    main()
