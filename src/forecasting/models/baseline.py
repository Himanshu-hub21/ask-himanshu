
from collections import deque

import numpy as np

from src.forecasting.models.base import (
    BaseForecastModel
)


class NaiveModel(BaseForecastModel):

    name = "naive"

    category = "baseline"

    @property
    def minimum_history(self) -> int:

        return 1

    def _forecast(
        self,
        history: np.ndarray,
        horizon: int
    ) -> np.ndarray:

        return np.full(
            horizon,
            history[-1],
            dtype=np.float64
        )


class SeasonalNaiveModel(BaseForecastModel):

    name = "seasonal_naive"

    category = "baseline"

    @property
    def minimum_history(self) -> int:

        return self.season_length

    def _forecast(
        self,
        history: np.ndarray,
        horizon: int
    ) -> np.ndarray:

        last_season = history[
            -self.season_length:
        ]

        return np.resize(
            last_season,
            horizon
        ).astype(np.float64)


class Recursive6MAModel(BaseForecastModel):

    name = "recursive_6ma"

    category = "baseline"

    window_size = 6

    @property
    def minimum_history(self) -> int:

        return self.window_size

    def _forecast(
        self,
        history: np.ndarray,
        horizon: int
    ) -> np.ndarray:

        window = deque(
            history[-self.window_size:],
            maxlen=self.window_size
        )

        predictions = np.empty(
            horizon,
            dtype=np.float64
        )

        for step in range(horizon):

            prediction = float(
                np.mean(window)
            )

            if self.non_negative:

                prediction = max(
                    prediction,
                    0.0
                )

            predictions[step] = prediction

            # The predicted value becomes part
            # of the next moving-average window.

            window.append(prediction)

        return predictions
