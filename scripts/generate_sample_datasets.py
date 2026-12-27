
from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_DIR = Path("data/sample_datasets")

RANDOM_SEED = 42

DEMAND_PATTERNS = [
    "stable",
    "trend",
    "seasonal",
    "trend_seasonal",
    "intermittent",
    "lumpy",
    "outliers",
    "structural_change"
]


def generate_demand(
    pattern,
    periods,
    season_length,
    rng
):

    t = np.arange(periods)

    noise = rng.normal(0, 8, periods)

    seasonal = 30 * np.sin(
        2 * np.pi * t / season_length
    )

    trend = 100 * t / max(periods - 1, 1)

    if pattern == "stable":

        demand = 150 + noise

    elif pattern == "trend":

        demand = 100 + trend + noise

    elif pattern == "seasonal":

        demand = 150 + seasonal + noise

    elif pattern == "trend_seasonal":

        demand = (
            100
            + trend
            + seasonal
            + noise
        )

    elif pattern == "intermittent":

        occurrence = rng.random(periods) < 0.30

        order_size = rng.integers(
            20, 60, periods
        )

        demand = np.where(
            occurrence,
            order_size,
            0
        )

    elif pattern == "lumpy":

        occurrence = rng.random(periods) < 0.25

        order_size = rng.lognormal(
            mean=4.0,
            sigma=1.0,
            size=periods
        )

        demand = np.where(
            occurrence,
            order_size,
            0
        )

    elif pattern == "outliers":

        demand = 150 + noise

        outlier_count = max(
            1,
            int(periods * 0.04)
        )

        indices = rng.choice(
            periods,
            size=outlier_count,
            replace=False
        )

        demand[indices] *= rng.choice(
            [0.2, 3.0],
            size=outlier_count
        )

    elif pattern == "structural_change":

        demand = 100 + noise

        demand[periods // 2:] += 100

    else:

        raise ValueError(
            f"Unknown demand pattern: {pattern}"
        )

    return np.maximum(
        np.round(demand),
        0
    ).astype(int)


def generate_dataset(
    start_date,
    periods,
    frequency,
    season_length,
    seed=RANDOM_SEED
):

    rng = np.random.default_rng(seed)

    dates = pd.date_range(
        start=start_date,
        periods=periods,
        freq=frequency
    )

    frames = []

    for index, pattern in enumerate(
        DEMAND_PATTERNS,
        start=1
    ):

        demand = generate_demand(
            pattern=pattern,
            periods=periods,
            season_length=season_length,
            rng=rng
        )

        frame = pd.DataFrame({
            "date": dates,
            "sku": f"SKU_{index:03d}",
            "demand": demand,
            "demand_pattern": pattern
        })

        frames.append(frame)

    return pd.concat(
        frames,
        ignore_index=True
    )


def create_data_quality_dataset(df):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    data = df.copy()

    data["demand"] = (
        data["demand"].astype(float)
    )

    # Introduce missing target values.

    missing_indices = rng.choice(
        data.index,
        size=5,
        replace=False
    )

    data.loc[
        missing_indices,
        "demand"
    ] = np.nan

    # Remove internal historical periods.

    internal_indices = data.groupby(
        "sku"
    ).apply(
        lambda group: group.iloc[1:-1].index.tolist()
    )

    candidates = [
        index
        for indices in internal_indices
        for index in indices
        if index not in missing_indices
    ]

    gap_indices = rng.choice(
        candidates,
        size=5,
        replace=False
    )

    data = data.drop(
        index=gap_indices
    )

    # Introduce duplicate observations.

    duplicate_rows = data[
        data["demand"].notna()
    ].sample(
        n=5,
        random_state=RANDOM_SEED
    )

    data = pd.concat(
        [data, duplicate_rows],
        ignore_index=True
    )

    # Shuffle to test chronological sorting.

    return data.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)


def save_dataset(df, filename):

    path = OUTPUT_DIR / filename

    df.to_csv(
        path,
        index=False,
        date_format="%Y-%m-%d"
    )

    series_count = (
        df["sku"].nunique()
        if "sku" in df.columns
        else 1
    )

    print(f"\nCreated: {path}")
    print(f"Rows: {len(df)}")
    print(f"Series: {series_count}")

    print(
        f"Date range: "
        f"{df['date'].min().date()} to "
        f"{df['date'].max().date()}"
    )

    print(
        f"Missing targets: "
        f"{df['demand'].isna().sum()}"
    )

    return path


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("SUPPLY CHAIN SAMPLE DATASET GENERATOR")
    print("=" * 65)

    monthly = generate_dataset(
        start_date="2021-01-01",
        periods=60,
        frequency="MS",
        season_length=12
    )

    weekly = generate_dataset(
        start_date="2023-01-02",
        periods=156,
        frequency="W-MON",
        season_length=52
    )

    daily = generate_dataset(
        start_date="2024-01-01",
        periods=730,
        frequency="D",
        season_length=7
    )

    single = monthly[
        monthly["demand_pattern"]
        == "trend_seasonal"
    ][["date", "demand"]].copy()

    quality = create_data_quality_dataset(
        monthly
    )

    save_dataset(
        monthly,
        "monthly_demand.csv"
    )

    save_dataset(
        weekly,
        "weekly_demand.csv"
    )

    save_dataset(
        daily,
        "daily_demand.csv"
    )

    save_dataset(
        single,
        "single_series.csv"
    )

    save_dataset(
        quality,
        "data_quality_challenges.csv"
    )

    print("\n" + "=" * 65)
    print("All sample datasets generated.")
    print("=" * 65)


if __name__ == "__main__":
    main()
