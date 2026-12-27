
import numpy as np

from src.forecasting.metrics import ForecastMetrics


def expect_error(function):

    try:
        function()

    except ValueError:
        return

    raise AssertionError("Expected ValueError.")


def main():

    print("=" * 65)
    print("FORECASTING METRICS TEST")
    print("=" * 65)

    calculate = ForecastMetrics.calculate

    # 1. MAE

    result = calculate(
        [100, 200, 300],
        [110, 180, 330]
    )

    assert np.isclose(result["mae"], 20)

    print("[PASS] MAE")

    # 2. RMSE

    expected = np.sqrt(
        (100 + 400 + 900) / 3
    )

    assert np.isclose(
        result["rmse"], expected
    )

    print("[PASS] RMSE")

    # 3. MAPE

    assert np.isclose(result["mape"], 10)

    print("[PASS] MAPE")

    # 4. WMAPE

    assert np.isclose(result["wmape"], 10)

    print("[PASS] WMAPE")

    # 5. Bias

    assert np.isclose(
        result["bias"], 20 / 3
    )

    assert np.isclose(
        result["bias_pct"], 20 / 600 * 100
    )

    print("[PASS] Bias")

    # 6. MASE

    result = calculate(
        [100, 200, 300],
        [110, 180, 330],
        training_history=[10, 20, 30, 40],
        season_length=1
    )

    assert np.isclose(result["mase"], 2)

    print("[PASS] MASE")

    # 7. Seasonal MASE

    result = calculate(
        [100, 200],
        [110, 190],
        training_history=[
            10, 20, 30, 40,
            20, 30, 40, 50
        ],
        season_length=4
    )

    assert np.isclose(result["mase"], 1)

    print("[PASS] Seasonal MASE")

    # 8. Perfect forecast

    result = calculate(
        [100, 200],
        [100, 200]
    )

    for metric in [
        "mae", "rmse", "mape",
        "wmape", "bias"
    ]:
        assert result[metric] == 0

    print("[PASS] Perfect forecast")

    # 9. Intermittent demand

    result = calculate(
        [0, 100, 0, 200],
        [10, 90, 20, 180]
    )

    assert np.isclose(result["mape"], 10)

    assert np.isclose(result["wmape"], 20)

    assert result["mape_observations"] == 2

    print("[PASS] Intermittent demand")

    # 10. Completely zero demand

    result = calculate(
        [0, 0, 0],
        [10, 0, 20]
    )

    assert np.isnan(result["wmape"])
    assert np.isnan(result["mape"])
    assert result["mae"] == 10

    print("[PASS] Completely zero demand")

    # 11. Missing holdout actuals

    result = calculate(
        [100, np.nan, 200],
        [110, 999, 180]
    )

    assert result["observations"] == 2

    assert np.isclose(result["mae"], 15)

    print("[PASS] Missing holdout actuals")

    # 12. Constant training history

    result = calculate(
        [100, 100],
        [110, 110],
        training_history=[100] * 12
    )

    assert np.isnan(result["mase"])

    print("[PASS] Undefined MASE")

    # 13. Negative actuals

    result = calculate(
        [-100, 100],
        [-90, 110]
    )

    assert np.isclose(result["wmape"], 10)

    print("[PASS] Negative actuals")

    # 14. Invalid shapes

    expect_error(
        lambda: calculate([100], [100, 200])
    )

    expect_error(
        lambda: calculate([[100]], [[100]])
    )

    print("[PASS] Invalid shapes")

    # 15. Invalid predictions

    expect_error(
        lambda: calculate([100], [np.nan])
    )

    expect_error(
        lambda: calculate([100], [np.inf])
    )

    print("[PASS] Invalid predictions")

    # 16. Missing actuals

    expect_error(
        lambda: calculate([np.nan], [100])
    )

    print("[PASS] No observed actuals")

    print("\nAll forecasting metrics tests passed.")


if __name__ == "__main__":
    main()
