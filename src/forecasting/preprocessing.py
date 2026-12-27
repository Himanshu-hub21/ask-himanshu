
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.forecasting.schemas import (
    ForecastConfig,
    MissingStrategy,
    DuplicateStrategy,
    ModelName
)

from src.forecasting.validation import (
    ForecastDataValidator,
    ValidationReport
)


@dataclass
class PreprocessingResult:

    historical_data: pd.DataFrame
    training_data: pd.DataFrame
    holdout_data: pd.DataFrame
    future_dates: pd.DataFrame
    validation_report: ValidationReport
    summary: dict
    model_eligibility: dict


class ForecastPreprocessor:

    def __init__(self):

        self.validator = ForecastDataValidator()

    @staticmethod
    def standardize_columns(
        df: pd.DataFrame,
        config: ForecastConfig
    ) -> pd.DataFrame:

        data = pd.DataFrame({
            "ds": pd.to_datetime(
                df[config.date_column],
                errors="raise"
            ),
            "y": pd.to_numeric(
                df[config.target_column],
                errors="raise"
            ).astype(float)
        })

        if config.id_column is None:

            data["unique_id"] = "series_1"

        else:

            data["unique_id"] = (
                df[config.id_column]
                .astype(str)
                .str.strip()
            )

        data = data[
            ["unique_id", "ds", "y"]
        ]

        return data.sort_values(
            ["unique_id", "ds"]
        ).reset_index(drop=True)

    @staticmethod
    def handle_duplicates(
        data: pd.DataFrame,
        config: ForecastConfig
    ) -> pd.DataFrame:

        keys = ["unique_id", "ds"]

        if not data.duplicated(keys).any():

            return data.copy()

        if (
            config.duplicate_strategy
            == DuplicateStrategy.ERROR
        ):

            raise ValueError(
                "Duplicate observations detected."
            )

        grouped = data.groupby(
            keys,
            as_index=False,
            sort=True
        )["y"]

        if (
            config.duplicate_strategy
            == DuplicateStrategy.SUM
        ):

            # Preserve missing values when every
            # observation in a group is missing.
            return grouped.sum(min_count=1)

        if (
            config.duplicate_strategy
            == DuplicateStrategy.MEAN
        ):

            return grouped.mean()

        raise ValueError(
            "Unsupported duplicate strategy."
        )

    @staticmethod
    def regularize_series(
        group: pd.DataFrame,
        frequency: str
    ) -> pd.DataFrame:

        series_id = str(
            group["unique_id"].iloc[0]
        )

        group = group.sort_values("ds")

        dates = pd.date_range(
            start=group["ds"].min(),
            end=group["ds"].max(),
            freq=frequency
        )

        original_dates = pd.DatetimeIndex(
            group["ds"]
        )

        regularized = (
            group.set_index("ds")[["y"]]
            .reindex(dates)
            .rename_axis("ds")
            .reset_index()
        )

        regularized["unique_id"] = series_id

        regularized["is_inserted_period"] = (
            ~regularized["ds"].isin(
                original_dates
            )
        )

        regularized["is_missing_actual"] = (
            regularized["y"].isna()
        )

        return regularized[
            [
                "unique_id",
                "ds",
                "y",
                "is_inserted_period",
                "is_missing_actual"
            ]
        ]

    @staticmethod
    def impute_history(
        data: pd.DataFrame,
        strategy: MissingStrategy
    ) -> pd.DataFrame:

        result = data.copy()

        original_missing = result["y"].isna()

        if original_missing.any():

            if strategy == MissingStrategy.ERROR:

                raise ValueError(
                    "Missing historical values "
                    "are not allowed."
                )

            elif strategy == MissingStrategy.ZERO:

                result["y"] = (
                    result["y"].fillna(0.0)
                )

            elif (
                strategy
                == MissingStrategy.FORWARD_FILL
            ):

                result["y"] = (
                    result["y"].ffill()
                )

            elif (
                strategy
                == MissingStrategy.INTERPOLATE
            ):

                # Interpolate within the available
                # historical partition only.
                result["y"] = (
                    result["y"].interpolate(
                        method="linear",
                        limit_area="inside"
                    )
                )

            else:

                raise ValueError(
                    "Unsupported missing strategy."
                )

        if result["y"].isna().any():

            raise ValueError(
                "Missing values remain after "
                "preprocessing. Check leading or "
                "trailing missing observations."
            )

        if not np.isfinite(
            result["y"].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Non-finite values remain "
                "after preprocessing."
            )

        result["is_imputed"] = (
            original_missing
            & result["y"].notna()
        )

        return result

    @staticmethod
    def split_series(
        data: pd.DataFrame,
        holdout_periods: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:

        data = data.sort_values(
            "ds"
        ).reset_index(drop=True)

        if len(data) <= holdout_periods:

            raise ValueError(
                "Insufficient observations for "
                "the configured holdout period."
            )

        training = data.iloc[
            :-holdout_periods
        ].copy()

        holdout = data.iloc[
            -holdout_periods:
        ].copy()

        return training, holdout

    @staticmethod
    def generate_future_dates(
        series_id: str,
        last_date: pd.Timestamp,
        config: ForecastConfig
    ) -> pd.DataFrame:

        offset = pd.tseries.frequencies.to_offset(
            config.frequency.value
        )

        dates = pd.date_range(
            start=last_date + offset,
            periods=config.horizon,
            freq=config.frequency.value
        )

        return pd.DataFrame({
            "unique_id": series_id,
            "ds": dates
        })

    def check_model_eligibility(
        self,
        training: pd.DataFrame,
        config: ForecastConfig
    ) -> dict:

        eligibility = {}

        available_history = len(training)

        for model in config.models:
            
            minimum = (
                self.validator.minimum_history(
                    model,
                    config.season_length
                )
            )

            if minimum is None:

                eligibility[model.value] = {
                    "eligible": False,
                    "reason": "Model not implemented."
                }

                continue

            eligible = (
                available_history >= minimum
            )

            reason = (
                None if eligible
                else "Insufficient training history."
            )

            if model in {
                ModelName.CROSTON,
                ModelName.TSB
            }:

                if (training["y"] < 0).any():

                    eligible = False

                    reason = (
                        "Negative demand is not "
                        "supported by this model."
                    )

            if model == ModelName.CHRONOS_BOLT_TINY:
                if config.horizon > 64 or config.holdout_periods > 64:
                    eligible = False
                    reason = (
                        "Chronos-Bolt Tiny supports a maximum forecast "
                        "horizon and holdout length of 64 periods."
                    )

            eligibility[model.value] = {
                "eligible": eligible,
                "required_history": minimum,
                "available_history": available_history,
                "reason": reason
            }

        return eligibility

    def preprocess(
        self,
        df: pd.DataFrame,
        config: ForecastConfig
    ) -> PreprocessingResult:

        # 1. Validate original data

        report = self.validator.validate(
            df,
            config
        )

        if not report.is_valid:

            messages = [
                f"{issue.code}: {issue.message}"
                for issue in report.errors
            ]

            raise ValueError(
                "Dataset validation failed:\n"
                + "\n".join(messages)
            )

        # 2. Standardize columns

        data = self.standardize_columns(
            df,
            config
        )

        original_rows = len(data)

        # 3. Handle duplicate observations

        data = self.handle_duplicates(
            data,
            config
        )

        duplicates_removed = (
            original_rows - len(data)
        )

        historical_frames = []
        training_frames = []
        holdout_frames = []
        future_frames = []

        model_eligibility = {}
        series_statistics = {}

        # 4. Process each series independently

        for series_id, group in data.groupby(
            "unique_id",
            sort=True
        ):

            series_id = str(series_id)

            regularized = self.regularize_series(
                group,
                config.frequency.value
            )

            # 5. Split BEFORE imputation

            training_raw, holdout = (
                self.split_series(
                    regularized,
                    config.holdout_periods
                )
            )

            # 6. Impute training only

            training = self.impute_history(
                training_raw,
                config.missing_strategy
            )

            # Holdout actuals are never imputed.
            holdout["is_imputed"] = False

            valid_holdout = int(
                holdout["y"].notna().sum()
            )

            if valid_holdout == 0:

                raise ValueError(
                    f"Series {series_id} has no "
                    "observed holdout actuals."
                )

            # 7. Prepare full history for future
            # forecasting AFTER model selection.

            historical = self.impute_history(
                regularized,
                config.missing_strategy
            )

            # 8. Recheck model eligibility

            eligibility = (
                self.check_model_eligibility(
                    training,
                    config
                )
            )

            if not any(
                item["eligible"]
                for item in eligibility.values()
            ):

                raise ValueError(
                    f"No eligible models for "
                    f"series {series_id}."
                )

            model_eligibility[
                series_id
            ] = eligibility

            # 9. Generate future forecast dates

            future = self.generate_future_dates(
                series_id,
                historical["ds"].max(),
                config
            )

            # 10. Collect statistics

            series_statistics[series_id] = {
                "historical_rows": len(historical),
                "training_rows": len(training),
                "holdout_rows": len(holdout),
                "valid_holdout_actuals": valid_holdout,
                "missing_holdout_actuals": (
                    len(holdout) - valid_holdout
                ),
                "inserted_periods": int(
                    regularized[
                        "is_inserted_period"
                    ].sum()
                ),
                "training_imputed_values": int(
                    training["is_imputed"].sum()
                ),
                "historical_imputed_values": int(
                    historical["is_imputed"].sum()
                ),
                "forecast_start": str(
                    future["ds"].min().date()
                ),
                "forecast_end": str(
                    future["ds"].max().date()
                )
            }

            historical_frames.append(historical)
            training_frames.append(training)
            holdout_frames.append(holdout)
            future_frames.append(future)

        # 11. Combine all time series

        historical_data = pd.concat(
            historical_frames,
            ignore_index=True
        )

        training_data = pd.concat(
            training_frames,
            ignore_index=True
        )

        holdout_data = pd.concat(
            holdout_frames,
            ignore_index=True
        )

        future_dates = pd.concat(
            future_frames,
            ignore_index=True
        )

        summary = {
            "original_rows": original_rows,
            "duplicates_removed": duplicates_removed,
            "historical_rows": len(historical_data),
            "training_rows": len(training_data),
            "holdout_rows": len(holdout_data),
            "future_rows": len(future_dates),
            "total_series": int(
                historical_data["unique_id"].nunique()
            ),
            "inserted_periods": int(
                historical_data[
                    "is_inserted_period"
                ].sum()
            ),
            "training_imputed_values": int(
                training_data["is_imputed"].sum()
            ),
            "historical_imputed_values": int(
                historical_data["is_imputed"].sum()
            ),
            "missing_holdout_actuals": int(
                holdout_data["y"].isna().sum()
            ),
            "frequency": config.frequency.value,
            "horizon": config.horizon,
            "holdout_periods": config.holdout_periods,
            "series_statistics": series_statistics
        }

        return PreprocessingResult(
            historical_data=historical_data,
            training_data=training_data,
            holdout_data=holdout_data,
            future_dates=future_dates,
            validation_report=report,
            summary=summary,
            model_eligibility=model_eligibility
        )
