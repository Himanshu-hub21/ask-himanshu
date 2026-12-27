
from enum import Enum
from typing import Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)


class Frequency(str, Enum):

    DAILY = "D"
    WEEKLY = "W-MON"
    MONTHLY = "MS"
    QUARTERLY = "QS"
    YEARLY = "YS"


class RankingMetric(str, Enum):

    MAE = "mae"
    MAPE = "mape"
    WMAPE = "wmape"
    RMSE = "rmse"
    MASE = "mase"


class ModelName(str, Enum):

    NAIVE = "naive"
    SEASONAL_NAIVE = "seasonal_naive"
    RECURSIVE_6MA = "recursive_6ma"

    AUTO_ETS = "auto_ets"
    AUTO_ARIMA = "auto_arima"

    CROSTON = "croston"
    TSB = "tsb"

    CHRONOS_BOLT_TINY = "chronos_bolt_tiny"
    CHRONOS_BOLT_MINI = "chronos_bolt_mini"

    LIGHTGBM = "lightgbm"
    IBM_TTM = "ibm_ttm"
    TIMESFM = "timesfm"


class MissingStrategy(str, Enum):

    ERROR = "error"
    ZERO = "zero"
    FORWARD_FILL = "forward_fill"
    INTERPOLATE = "interpolate"


class DuplicateStrategy(str, Enum):

    ERROR = "error"
    SUM = "sum"
    MEAN = "mean"


DEFAULT_SEASON_LENGTHS = {
    Frequency.DAILY: 7,
    Frequency.WEEKLY: 52,
    Frequency.MONTHLY: 12,
    Frequency.QUARTERLY: 4,
    Frequency.YEARLY: 1
}


class ForecastConfig(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    # Input column mapping

    date_column: str = Field(
        default="date",
        min_length=1
    )

    target_column: str = Field(
        default="target",
        min_length=1
    )

    id_column: Optional[str] = Field(
        default=None,
        min_length=1
    )

    # Forecasting parameters

    frequency: Frequency = Frequency.MONTHLY

    horizon: int = Field(
        default=6,
        ge=1,
        le=365
    )

    holdout_periods: int = Field(
        default=6,
        ge=1,
        le=365
    )

    season_length: Optional[int] = Field(
        default=None,
        ge=1,
        le=366
    )

    ranking_metric: RankingMetric = (
        RankingMetric.WMAPE
    )

    models: list[ModelName] = Field(
        default_factory=lambda: [
            ModelName.NAIVE,
            ModelName.SEASONAL_NAIVE,
            ModelName.RECURSIVE_6MA,
            ModelName.AUTO_ETS
        ],
        min_length=1
    )

    # Data preprocessing

    missing_strategy: MissingStrategy = (
        MissingStrategy.ERROR
    )

    duplicate_strategy: DuplicateStrategy = (
        DuplicateStrategy.ERROR
    )

    # Forecast post-processing

    non_negative: bool = True

    confidence_levels: list[int] = Field(
        default_factory=lambda: [80, 95],
        max_length=5
    )

    # Initial resource limits

    max_series: int = Field(
        default=20,
        ge=1,
        le=100
    )

    max_rows: int = Field(
        default=50000,
        ge=1,
        le=100000
    )

    @model_validator(mode="after")
    def validate_configuration(self):

        columns = [
            self.date_column,
            self.target_column
        ]

        if self.id_column is not None:
            columns.append(self.id_column)

        if len(columns) != len(set(columns)):
            raise ValueError(
                "Date, target and ID columns "
                "must be different."
            )

        if len(self.models) != len(set(self.models)):
            raise ValueError(
                "Duplicate models are not allowed."
            )

        if self.season_length is None:

            self.season_length = (
                DEFAULT_SEASON_LENGTHS[
                    self.frequency
                ]
            )

        for level in self.confidence_levels:

            if not 1 <= level <= 99:
                raise ValueError(
                    "Confidence levels must "
                    "be between 1 and 99."
                )

        if len(self.confidence_levels) != len(
            set(self.confidence_levels)
        ):
            raise ValueError(
                "Duplicate confidence levels "
                "are not allowed."
            )

        self.confidence_levels = sorted(
            self.confidence_levels
        )

        return self

