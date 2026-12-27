
from pydantic import ValidationError

from src.forecasting.schemas import (
    ForecastConfig,
    Frequency,
    ModelName,
    RankingMetric
)


def expect_validation_error(**kwargs):

    try:

        ForecastConfig(**kwargs)

    except ValidationError:

        return

    raise AssertionError(
        f"Expected validation failure: {kwargs}"
    )


def main():

    print("=" * 60)
    print("FORECAST CONFIGURATION TEST")
    print("=" * 60)

    # Test 1: Default configuration

    config = ForecastConfig()

    assert config.horizon == 6
    assert config.holdout_periods == 6
    assert config.frequency == Frequency.MONTHLY
    assert config.season_length == 12
    assert config.ranking_metric == RankingMetric.WMAPE

    assert ModelName.RECURSIVE_6MA in config.models

    print("\n[PASS] Default configuration")

    # Test 2: Custom configuration

    custom = ForecastConfig(
        date_column="shipment_date",
        target_column="shipment_volume",
        id_column="destination_hub",
        frequency="D",
        horizon=30,
        holdout_periods=14,
        ranking_metric="mae",
        models=[
            "naive",
            "recursive_6ma",
            "auto_ets"
        ]
    )

    assert custom.horizon == 30
    assert custom.season_length == 7
    assert custom.id_column == "destination_hub"

    print("[PASS] Custom configuration")

    # Test 3: Frequency-based seasonality

    expected_seasons = {
        "D": 7,
        "W-MON": 52,
        "MS": 12,
        "QS": 4,
        "YS": 1
    }

    for frequency, expected in expected_seasons.items():

        config = ForecastConfig(
            frequency=frequency
        )

        assert config.season_length == expected

    print("[PASS] Automatic season length")

    # Test 4: Custom seasonality

    config = ForecastConfig(
        frequency="D",
        season_length=30
    )

    assert config.season_length == 30

    print("[PASS] Custom season length")

    # Test 5: Invalid forecast parameters

    expect_validation_error(horizon=0)
    expect_validation_error(horizon=366)
    expect_validation_error(holdout_periods=0)
    expect_validation_error(season_length=0)

    print("[PASS] Invalid parameter handling")

    # Test 6: Invalid column mapping

    expect_validation_error(
        date_column="date",
        target_column="date"
    )

    expect_validation_error(
        target_column="volume",
        id_column="volume"
    )

    print("[PASS] Column mapping validation")

    # Test 7: Model selection

    expect_validation_error(models=[])

    expect_validation_error(
        models=["naive", "naive"]
    )

    expect_validation_error(
        models=["unknown_model"]
    )

    print("[PASS] Model selection validation")

    # Test 8: Invalid frequency and metric

    expect_validation_error(frequency="invalid")
    expect_validation_error(ranking_metric="invalid")

    print("[PASS] Frequency and metric validation")

    # Test 9: Confidence levels

    config = ForecastConfig(
        confidence_levels=[95, 80]
    )

    assert config.confidence_levels == [80, 95]

    expect_validation_error(
        confidence_levels=[100]
    )

    expect_validation_error(
        confidence_levels=[95, 95]
    )

    print("[PASS] Confidence level validation")

    # Test 10: Resource limits

    expect_validation_error(max_series=0)
    expect_validation_error(max_rows=100001)

    print("[PASS] Resource limit validation")

    # Test 11: JSON serialization

    config = ForecastConfig()

    json_config = config.model_dump_json(
        indent=2
    )

    restored = ForecastConfig.model_validate_json(
        json_config
    )

    assert restored == config

    print("[PASS] JSON serialization")

    print("\nDefault forecasting configuration:")
    print(json_config)

    print("\nAll forecasting schema tests passed.")


if __name__ == "__main__":
    main()
