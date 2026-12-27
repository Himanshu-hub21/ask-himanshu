
import numpy as np


class ForecastMetrics:

    @staticmethod
    def prepare_arrays(actual, predicted):

        actual = np.asarray(
            actual, dtype=np.float64
        )

        predicted = np.asarray(
            predicted, dtype=np.float64
        )

        if actual.ndim != 1 or predicted.ndim != 1:
            raise ValueError(
                "Inputs must be one-dimensional."
            )

        if actual.shape != predicted.shape:
            raise ValueError(
                "Actual and predicted shapes must match."
            )

        if not np.isfinite(predicted).all():
            raise ValueError(
                "Predictions must be finite."
            )

        if np.isinf(actual).any():
            raise ValueError(
                "Actuals cannot contain infinity."
            )

        # Exclude missing holdout actuals.
        mask = ~np.isnan(actual)

        if not mask.any():
            raise ValueError(
                "No observed actuals available."
            )

        return actual[mask], predicted[mask]

    @staticmethod
    def safe_divide(numerator, denominator):

        if denominator == 0:
            return float("nan")

        return float(numerator / denominator)

    @classmethod
    def calculate(
        cls,
        actual,
        predicted,
        training_history=None,
        season_length=1
    ):

        actual, predicted = cls.prepare_arrays(
            actual,
            predicted
        )

        # Positive error means overforecasting.
        error = predicted - actual

        absolute_error = np.abs(error)

        mae = float(np.mean(absolute_error))

        rmse = float(
            np.sqrt(np.mean(error ** 2))
        )

        non_zero = actual != 0

        if non_zero.any():

            mape = float(
                np.mean(
                    absolute_error[non_zero]
                    / np.abs(actual[non_zero])
                ) * 100
            )

        else:
            mape = float("nan")

        wmape = cls.safe_divide(
            np.sum(absolute_error) * 100,
            np.sum(np.abs(actual))
        )

        bias = float(np.mean(error))

        bias_pct = cls.safe_divide(
            np.sum(error) * 100,
            np.sum(np.abs(actual))
        )

        mase = float("nan")

        if training_history is not None:

            history = np.asarray(
                training_history,
                dtype=np.float64
            )

            if history.ndim != 1:
                raise ValueError(
                    "Training history must be 1D."
                )

            if not np.isfinite(history).all():
                raise ValueError(
                    "Training history must be finite."
                )

            if (
                isinstance(season_length, bool)
                or not isinstance(
                    season_length, (int, np.integer)
                )
                or season_length < 1
            ):
                raise ValueError(
                    "Invalid season length."
                )

            if len(history) > season_length:

                scale = np.mean(
                    np.abs(
                        history[season_length:]
                        - history[:-season_length]
                    )
                )

                mase = cls.safe_divide(
                    mae,
                    scale
                )

        return {
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "wmape": wmape,
            "mase": mase,
            "bias": bias,
            "bias_pct": bias_pct,
            "observations": len(actual),
            "mape_observations": int(non_zero.sum()),
            "absolute_error_sum": float(
                np.sum(absolute_error)
            ),
            "absolute_actual_sum": float(
                np.sum(np.abs(actual))
            )
        }
