
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from numbers import Integral
import time
import warnings
import numpy as np


@dataclass
class ForecastResult:

    model_name: str

    predictions: np.ndarray

    execution_seconds: float

    intervals: dict = field(
        default_factory=dict
    )

    metadata: dict = field(
        default_factory=dict
    )


class BaseForecastModel(ABC):

    name = "base"

    category = "base"

    supports_intervals = False

    def __init__(
        self,
        season_length: int = 1,
        non_negative: bool = True
    ):

        if (
            isinstance(season_length, bool)
            or not isinstance(season_length, Integral)
            or season_length < 1
        ):

            raise ValueError(
                "Season length must be a positive integer."
            )

        self.season_length = int(season_length)

        self.non_negative = non_negative

    @property
    @abstractmethod
    def minimum_history(self) -> int:

        pass

    def validate_history(
        self,
        history
    ) -> np.ndarray:

        values = np.asarray(
            history,
            dtype=np.float64
        )

        if values.ndim != 1:

            raise ValueError(
                "Historical values must be "
                "one-dimensional."
            )

        if len(values) < self.minimum_history:

            raise ValueError(
                f"{self.name} requires at least "
                f"{self.minimum_history} observations. "
                f"Received {len(values)}."
            )

        if not np.isfinite(values).all():

            raise ValueError(
                "Historical values contain "
                "NaN or infinite values."
            )

        return values.copy()

    @staticmethod
    def validate_horizon(
        horizon: int
    ) -> int:

        if (
            isinstance(horizon, bool)
            or not isinstance(horizon, Integral)
            or horizon < 1
        ):

            raise ValueError(
                "Forecast horizon must be "
                "a positive integer."
            )

        return int(horizon)

    def postprocess_predictions(
        self,
        predictions,
        horizon
    ) -> np.ndarray:

        predictions = np.asarray(
            predictions,
            dtype=np.float64
        )

        if predictions.shape != (horizon,):

            raise ValueError(
                f"{self.name} returned an "
                "invalid forecast shape."
            )

        if not np.isfinite(predictions).all():

            raise ValueError(
                f"{self.name} generated "
                "non-finite predictions."
            )

        if self.non_negative:

            predictions = np.maximum(
                predictions,
                0.0
            )

        return predictions

    @abstractmethod
    def _forecast(
        self,
        history: np.ndarray,
        horizon: int
    ) -> np.ndarray:

        pass


    def forecast(
        self,
        history,
        horizon: int
    ) -> ForecastResult:

        horizon = self.validate_horizon(horizon)

        history = self.validate_history(history)

        self._execution_metadata = {
            "retry_used": False,
            "attempt_count": 1
        }

        start = time.perf_counter()

        with warnings.catch_warnings(record=True) as captured:

            warnings.simplefilter("always")

            predictions = self._forecast(
                history,
                horizon
            )

            predictions = self.postprocess_predictions(
                predictions,
                horizon
            )

        elapsed = time.perf_counter() - start

        warning_messages = list(dict.fromkeys(
            str(item.message)
            for item in captured
        ))

        return ForecastResult(
            model_name=self.name,
            predictions=predictions,
            execution_seconds=elapsed,
            metadata={
                "category": self.category,
                "history_length": len(history),
                "horizon": horizon,
                "season_length": self.season_length,
                "non_negative": self.non_negative,
                "warning_count": len(captured),
                "warnings": warning_messages,
                **self._execution_metadata
            }
        )
