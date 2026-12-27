
import time
import numpy as np
import pandas as pd
import statsforecast
import numba

from statsforecast import StatsForecast

from statsforecast.models import (
    Naive,
    SeasonalNaive,
    AutoETS,
    AutoARIMA,
    CrostonClassic,
    TSB
)


def generate_data():

    rng = np.random.default_rng(42)

    periods = 60

    dates = pd.date_range(
        start="2021-01-01",
        periods=periods,
        freq="MS"
    )

    trend = np.arange(periods) * 2

    seasonality = 20 * np.sin(
        2 * np.pi * np.arange(periods) / 12
    )

    noise = rng.normal(0, 3, periods)

    values = 100 + trend + seasonality + noise

    return pd.DataFrame({
        "unique_id": "shipment_volume",
        "ds": dates,
        "y": values
    })


def main():

    print("=" * 65)
    print("STATSFORECAST DEPENDENCY TEST")
    print("=" * 65)

    print(f"StatsForecast : {statsforecast.__version__}")
    print(f"Numba         : {numba.__version__}")
    print(f"NumPy         : {np.__version__}")
    print(f"Pandas        : {pd.__version__}")

    df = generate_data()

    horizon = 6

    assert len(df) == 60

    print("\n[PASS] Time-series dataset generation")

    models = [
        Naive(),
        SeasonalNaive(season_length=12),
        AutoETS(season_length=12),
        AutoARIMA(season_length=12)
    ]

    timings = {}

    for model in models:

        model_name = type(model).__name__

        print(f"\nTesting {model_name}...")

        sf = StatsForecast(
            models=[model],
            freq="MS",
            n_jobs=1
        )

        start = time.perf_counter()

        forecast = sf.forecast(
            df=df,
            h=horizon
        )

        elapsed = time.perf_counter() - start

        timings[model_name] = elapsed

        assert len(forecast) == horizon

        assert model_name in forecast.columns

        assert np.isfinite(
            forecast[model_name]
        ).all()

        expected_dates = pd.date_range(
            start=df["ds"].max()
            + pd.offsets.MonthBegin(1),
            periods=horizon,
            freq="MS"
        )

        assert pd.DatetimeIndex(
            forecast["ds"]
        ).equals(expected_dates)

        print(forecast.to_string(index=False))

        print(
            f"[PASS] {model_name} | "
            f"Time: {elapsed:.3f}s"
        )

    # Intermittent demand dataset

    intermittent_df = df.copy()

    rng = np.random.default_rng(42)

    intermittent_df["y"] = np.where(
        rng.random(len(df)) < 0.70,
        0,
        rng.integers(10, 100, len(df))
    ).astype(float)

    intermittent_models = [
        CrostonClassic(),
        TSB(alpha_d=0.1, alpha_p=0.1)
    ]

    for model in intermittent_models:

        model_name = type(model).__name__

        print(f"\nTesting {model_name}...")

        sf = StatsForecast(
            models=[model],
            freq="MS",
            n_jobs=1
        )

        start = time.perf_counter()

        forecast = sf.forecast(
            df=intermittent_df,
            h=horizon
        )

        elapsed = time.perf_counter() - start

        timings[model_name] = elapsed

        assert len(forecast) == horizon

        assert np.isfinite(
            forecast[model_name]
        ).all()

        assert (
            forecast[model_name] >= 0
        ).all()

        print(forecast.to_string(index=False))

        print(
            f"[PASS] {model_name} | "
            f"Time: {elapsed:.3f}s"
        )

    print("\n" + "=" * 65)
    print("MODEL EXECUTION TIMES")
    print("=" * 65)

    for name, elapsed in timings.items():

        print(f"{name:20} : {elapsed:.3f}s")

    print("\nAll StatsForecast tests passed.")


if __name__ == "__main__":
    main()
