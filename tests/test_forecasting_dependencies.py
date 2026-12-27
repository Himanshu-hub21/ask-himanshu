
import numpy as np
import pandas as pd
import scipy
import statsmodels
import plotly
import plotly.graph_objects as go
import openpyxl

from io import BytesIO
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller


def main():

    print("=" * 60)
    print("FORECASTING DEPENDENCY TEST")
    print("=" * 60)

    print("\nInstalled versions:")

    libraries = {
        "NumPy": np.__version__,
        "Pandas": pd.__version__,
        "SciPy": scipy.__version__,
        "Statsmodels": statsmodels.__version__,
        "Plotly": plotly.__version__,
        "OpenPyXL": openpyxl.__version__,
    }

    for name, version in libraries.items():
        print(f"{name:15} : {version}")

    # Generate synthetic time-series data
    rng = np.random.default_rng(42)

    dates = pd.date_range(
        start="2023-01-01",
        periods=36,
        freq="MS"
    )

    trend = np.arange(36) * 2

    seasonality = 20 * np.sin(
        2 * np.pi * np.arange(36) / 12
    )

    noise = rng.normal(0, 3, 36)

    values = 100 + trend + seasonality + noise

    df = pd.DataFrame({
        "date": dates,
        "target": values
    })

    assert len(df) == 36
    print("\n[PASS] Synthetic time-series generation")

    # Test STL decomposition
    stl = STL(
        df["target"],
        period=12,
        robust=True
    ).fit()

    assert len(stl.trend) == len(df)
    assert np.isfinite(stl.trend).all()

    print("[PASS] STL decomposition")

    # Test autocorrelation
    acf_values = acf(
        df["target"],
        nlags=12
    )

    assert len(acf_values) == 13

    print("[PASS] Autocorrelation calculation")

    # Test stationarity
    adf_result = adfuller(
    df["target"],
    result_object=False
    )

    assert np.isfinite(adf_result[0])

    print("[PASS] ADF stationarity test")

    # Test Plotly
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["target"],
            mode="lines",
            name="Actual"
        )
    )

    assert len(fig.data) == 1
    assert fig.to_json()

    print("[PASS] Plotly chart creation")

    # Test Excel writing and reading in memory
    buffer = BytesIO()

    df.to_excel(
        buffer,
        index=False,
        engine="openpyxl"
    )

    buffer.seek(0)

    restored_df = pd.read_excel(
        buffer,
        engine="openpyxl"
    )

    assert restored_df.shape == df.shape

    assert np.allclose(
        restored_df["target"],
        df["target"]
    )

    print("[PASS] Excel read/write")

    print("\nAll forecasting dependency tests passed.")


if __name__ == "__main__":
    main()

