import logging
logger = logging.getLogger(__name__)

from abc import abstractmethod

import numpy as np

from statsforecast.models import (
    AutoETS,
    AutoARIMA,
    CrostonClassic,
    TSB
)

from src.forecasting.models.base import (
    BaseForecastModel
)


class StatisticalForecastModel(BaseForecastModel):

    category = "statistical"

    supports_intervals = False

    @abstractmethod
    def _build_model(self):

        pass

    def _forecast(
        self,
        history: np.ndarray,
        horizon: int
    ) -> np.ndarray:

        model = self._build_model()

        result = model.forecast(
            y=history,
            h=horizon
        )

        if "mean" not in result:

            raise ValueError(
                f"{self.name} did not return "
                "point forecasts."
            )

        return np.asarray(
            result["mean"],
            dtype=np.float64
        )


class AutoETSModel(StatisticalForecastModel):

    name = "auto_ets"

    @property
    def minimum_history(self) -> int:

        return max(
            3,
            2 * self.season_length
        )

    def _build_model(self):

        return AutoETS(
            season_length=self.season_length,
            model="ZZZ"
        )



class AutoARIMAModel(StatisticalForecastModel):

    name = "auto_arima"

    @property
    def minimum_history(self) -> int:

        return max(
            10,
            2 * self.season_length
        )

    def _build_model(self):

        return AutoARIMA(
            season_length=self.season_length,
            seasonal=self.season_length > 1,
            stepwise=True,
            approximation=False
        )

    def _build_retry_model(self):

        return AutoARIMA(
            season_length=self.season_length,
            seasonal=self.season_length > 1,

            # Reduce model search complexity
            max_p=1,
            max_q=1,
            max_P=1,
            max_Q=1,
            max_order=3,

            start_p=0,
            start_q=0,
            start_P=0,
            start_Q=0,

            stepwise=True,
            approximation=True
        )

    def _forecast(
        self,
        history: np.ndarray,
        horizon: int
    ) -> np.ndarray:

        try:

            predictions = super()._forecast(
                history,
                horizon
            )

            if not np.isfinite(predictions).all():

                raise FloatingPointError(
                    "AutoARIMA generated "
                    "non-finite predictions."
                )

            return predictions

        except (
            np.linalg.LinAlgError,
            FloatingPointError
        ) as primary_error:

            self._execution_metadata.update({
                "retry_used": True,
                "attempt_count": 2,
                "retry_reason": str(primary_error),
                "estimation_strategy": "constrained"
            })
                        
            logger.warning(
                "AutoARIMA numerical failure: %s. "
                "Retrying with constrained parameters.",
                primary_error
            )

            try:

                model = self._build_retry_model()

                result = model.forecast(
                    y=history,
                    h=horizon
                )

                predictions = np.asarray(
                    result["mean"],
                    dtype=np.float64
                )

                if not np.isfinite(
                    predictions
                ).all():

                    raise FloatingPointError(
                        "AutoARIMA retry generated "
                        "non-finite predictions."
                    )

                return predictions

            except (
                np.linalg.LinAlgError,
                FloatingPointError
            ) as retry_error:

                raise RuntimeError(
                    "AutoARIMA failed during both "
                    "standard and constrained "
                    "model estimation."
                ) from retry_error


class IntermittentDemandModel(
    StatisticalForecastModel
):

    @property
    def minimum_history(self) -> int:

        return 2

    def validate_history(
        self,
        history
    ) -> np.ndarray:

        values = super().validate_history(
            history
        )

        if (values < 0).any():

            raise ValueError(
                f"{self.name} requires "
                "non-negative historical demand."
            )

        return values

    def _forecast(
        self,
        history: np.ndarray,
        horizon: int
    ) -> np.ndarray:

        # Handle completely zero demand explicitly.

        if np.all(history == 0):

            return np.zeros(
                horizon,
                dtype=np.float64
            )

        return super()._forecast(
            history,
            horizon
        )


class CrostonModel(IntermittentDemandModel):

    name = "croston"

    def _build_model(self):

        return CrostonClassic()


class TSBModel(IntermittentDemandModel):

    name = "tsb"

    def __init__(
        self,
        season_length: int = 1,
        non_negative: bool = True,
        alpha_d: float = 0.1,
        alpha_p: float = 0.1
    ):

        super().__init__(
            season_length=season_length,
            non_negative=non_negative
        )

        if not 0 < alpha_d <= 1:

            raise ValueError(
                "alpha_d must be between 0 and 1, "
                "excluding zero."
            )

        if not 0 < alpha_p <= 1:

            raise ValueError(
                "alpha_p must be between 0 and 1, "
                "excluding zero."
            )

        self.alpha_d = float(alpha_d)

        self.alpha_p = float(alpha_p)

    def _build_model(self):

        return TSB(
            alpha_d=self.alpha_d,
            alpha_p=self.alpha_p
        )
