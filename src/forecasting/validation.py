
import numpy as np
import pandas as pd

from pydantic import BaseModel, Field

from src.forecasting.schemas import (
    ForecastConfig,
    ModelName,
    MissingStrategy,
    DuplicateStrategy
)


class ValidationIssue(BaseModel):

    code: str
    message: str
    affected_rows: int = 0
    series_id: str | None = None


class ValidationReport(BaseModel):

    is_valid: bool = True

    errors: list[ValidationIssue] = Field(
        default_factory=list
    )

    warnings: list[ValidationIssue] = Field(
        default_factory=list
    )

    summary: dict = Field(
        default_factory=dict
    )

    model_eligibility: dict = Field(
        default_factory=dict
    )

    def add_error(
        self,
        code,
        message,
        affected_rows=0,
        series_id=None
    ):

        self.errors.append(
            ValidationIssue(
                code=code,
                message=message,
                affected_rows=affected_rows,
                series_id=series_id
            )
        )

        self.is_valid = False

    def add_warning(
        self,
        code,
        message,
        affected_rows=0,
        series_id=None
    ):

        self.warnings.append(
            ValidationIssue(
                code=code,
                message=message,
                affected_rows=affected_rows,
                series_id=series_id
            )
        )


class ForecastDataValidator:

    @staticmethod
    def minimum_history(
        model: ModelName,
        season_length: int
    ):

        requirements = {
            ModelName.NAIVE: 1,
            ModelName.RECURSIVE_6MA: 6,
            ModelName.SEASONAL_NAIVE: season_length,
            ModelName.AUTO_ETS: max(
                3, 2 * season_length
            ),
            ModelName.AUTO_ARIMA: max(
                10, 2 * season_length
            ),
            ModelName.CROSTON: 2,
            ModelName.TSB: 2,
            ModelName.CHRONOS_BOLT_TINY: 8
        }

        # Unimplemented models have no validated
        # eligibility requirements yet.
        return requirements.get(model)

    def validate(
        self,
        df: pd.DataFrame,
        config: ForecastConfig
    ) -> ValidationReport:

        report = ValidationReport()

        # 1. Dataset structure

        if not isinstance(df, pd.DataFrame):

            report.add_error(
                "INVALID_DATA_TYPE",
                "Input must be a Pandas DataFrame."
            )

            return report

        if df.empty:

            report.add_error(
                "EMPTY_DATASET",
                "The uploaded dataset is empty."
            )

            return report

        report.summary["total_rows"] = len(df)

        if len(df) > config.max_rows:

            report.add_error(
                "ROW_LIMIT_EXCEEDED",
                f"Dataset contains {len(df)} rows. "
                f"Maximum allowed: {config.max_rows}."
            )

            return report

        if df.columns.duplicated().any():

            report.add_error(
                "DUPLICATE_COLUMN_NAMES",
                "Dataset contains duplicate column names."
            )

            return report

        # 2. Required columns

        required_columns = [
            config.date_column,
            config.target_column
        ]

        if config.id_column is not None:
            required_columns.append(
                config.id_column
            )

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:

            report.add_error(
                "MISSING_COLUMNS",
                f"Missing required columns: "
                f"{missing_columns}"
            )

            return report

        # Work on a copy to preserve original data.

        data = df[required_columns].copy()

        # 3. Series identifiers

        if config.id_column is None:

            data["__series_id__"] = "series_1"

        else:

            raw_ids = data[config.id_column]

            invalid_ids = (
                raw_ids.isna()
                | raw_ids.astype(str).str.strip().eq("")
            )

            if invalid_ids.any():

                report.add_error(
                    "INVALID_SERIES_ID",
                    "Series identifiers cannot be "
                    "missing or empty.",
                    int(invalid_ids.sum())
                )

                return report

            data["__series_id__"] = (
                raw_ids.astype(str).str.strip()
            )

        total_series = int(
            data["__series_id__"].nunique()
        )

        report.summary["total_series"] = (
            total_series
        )

        if total_series > config.max_series:

            report.add_error(
                "SERIES_LIMIT_EXCEEDED",
                f"Dataset contains {total_series} series. "
                f"Maximum allowed: {config.max_series}."
            )

            return report

        # 4. Timestamp validation

        data["__date__"] = pd.to_datetime(
            data[config.date_column],
            errors="coerce"
        )

        invalid_dates = data["__date__"].isna()

        if invalid_dates.any():

            report.add_error(
                "INVALID_DATES",
                "Dataset contains missing or "
                "unparseable timestamps.",
                int(invalid_dates.sum())
            )

            return report

        if not pd.api.types.is_datetime64_any_dtype(
            data["__date__"]
        ):

            report.add_error(
                "UNSUPPORTED_DATETIME_FORMAT",
                "Use consistent timezone-naive dates."
            )

            return report

        if data["__date__"].dt.tz is not None:

            report.add_error(
                "TIMEZONE_NOT_SUPPORTED",
                "Convert timestamps to timezone-naive "
                "dates before uploading."
            )

            return report

        if (
            data["__date__"]
            != data["__date__"].dt.normalize()
        ).any():

            report.add_error(
                "INTRADAY_NOT_SUPPORTED",
                "Only date-level timestamps are "
                "supported in the initial version."
            )

            return report

        # 5. Target validation

        original_target = data[config.target_column]

        data["__target__"] = pd.to_numeric(
            original_target,
            errors="coerce"
        )

        invalid_numeric = (
            original_target.notna()
            & data["__target__"].isna()
        )

        if invalid_numeric.any():

            report.add_error(
                "NON_NUMERIC_TARGET",
                "Target contains non-numeric values.",
                int(invalid_numeric.sum())
            )

        infinite_values = np.isinf(
            data["__target__"].to_numpy(
                dtype=float,
                na_value=np.nan
            )
        )

        if infinite_values.any():

            report.add_error(
                "INFINITE_TARGET",
                "Target contains infinite values.",
                int(infinite_values.sum())
            )

        missing_targets = int(
            data["__target__"].isna().sum()
        )

        report.summary["missing_targets"] = (
            missing_targets
        )

        if missing_targets > 0:

            if (
                config.missing_strategy
                == MissingStrategy.ERROR
            ):

                report.add_error(
                    "MISSING_TARGET",
                    "Target contains missing values.",
                    missing_targets
                )

            else:

                report.add_warning(
                    "MISSING_TARGET",
                    "Missing targets require "
                    "configured preprocessing.",
                    missing_targets
                )

        negative_values = int(
            (data["__target__"] < 0).sum()
        )

        report.summary["negative_values"] = (
            negative_values
        )

        if negative_values > 0:

            report.add_warning(
                "NEGATIVE_TARGET",
                "Negative historical values detected. "
                "Verify whether they are valid.",
                negative_values
            )

        # 6. Duplicate observations

        duplicates = data.duplicated(
            subset=[
                "__series_id__",
                "__date__"
            ],
            keep=False
        )

        duplicate_count = int(
            duplicates.sum()
        )

        report.summary["duplicate_rows"] = (
            duplicate_count
        )

        if duplicate_count > 0:

            if (
                config.duplicate_strategy
                == DuplicateStrategy.ERROR
            ):

                report.add_error(
                    "DUPLICATE_OBSERVATIONS",
                    "Repeated series-date combinations "
                    "were detected.",
                    duplicate_count
                )

            else:

                report.add_warning(
                    "DUPLICATE_OBSERVATIONS",
                    "Duplicate observations require "
                    "configured aggregation.",
                    duplicate_count
                )

        if not report.is_valid:
            return report

        # 7. Frequency and historical coverage

        frequency = config.frequency.value

        offset = pd.tseries.frequencies.to_offset(
            frequency
        )

        total_missing_periods = 0
        series_statistics = {}

        for series_id, group in data.groupby(
            "__series_id__",
            sort=False
        ):

            series_id = str(series_id)

            dates = pd.DatetimeIndex(
                group["__date__"]
                .drop_duplicates()
                .sort_values()
            )

            misaligned = [
                date for date in dates
                if not offset.is_on_offset(date)
            ]

            if misaligned:

                report.add_error(
                    "FREQUENCY_MISMATCH",
                    f"Timestamps do not align with "
                    f"frequency {frequency}.",
                    len(misaligned),
                    series_id
                )

                continue

            # Estimate calendar size before constructing
            # the complete date range.

            span_days = (
                dates[-1] - dates[0]
            ).days

            if span_days > config.max_rows * 366:

                report.add_error(
                    "DATE_RANGE_TOO_LARGE",
                    "Historical date range is too large.",
                    series_id=series_id
                )

                continue

            expected_dates = pd.date_range(
                start=dates[0],
                end=dates[-1],
                freq=frequency
            )

            if len(expected_dates) > config.max_rows:

                report.add_error(
                    "EXPANDED_ROW_LIMIT_EXCEEDED",
                    "Regularized series exceeds "
                    "the configured row limit.",
                    series_id=series_id
                )

                continue

            missing_dates = expected_dates.difference(
                dates
            )

            missing_count = len(missing_dates)

            total_missing_periods += missing_count

            if missing_count > 0:

                if (
                    config.missing_strategy
                    == MissingStrategy.ERROR
                ):

                    report.add_error(
                        "MISSING_PERIODS",
                        f"{missing_count} historical "
                        "periods are missing.",
                        missing_count,
                        series_id
                    )

                else:

                    report.add_warning(
                        "MISSING_PERIODS",
                        f"{missing_count} historical "
                        "periods require preprocessing.",
                        missing_count,
                        series_id
                    )

            observations = len(dates)

            # Preliminary history assessment.
            # Final eligibility is checked again
            # after preprocessing.

            regularized_count = len(expected_dates)

            training_count = max(
                0,
                regularized_count
                - config.holdout_periods
            )

            series_statistics[series_id] = {
                "observations": observations,
                "regularized_observations": (
                    regularized_count
                ),
                "missing_periods": missing_count,
                "estimated_training_observations": (
                    training_count
                ),
                "start_date": str(dates[0].date()),
                "end_date": str(dates[-1].date())
            }

            # 8. Model-specific eligibility

            eligibility = {}

            has_eligible_model = False

            for model in config.models:

                minimum = self.minimum_history(
                    model,
                    config.season_length
                )

                if minimum is None:

                    eligibility[model.value] = {
                        "eligible": False,
                        "reason": (
                            "Model is not implemented yet."
                        )
                    }

                    report.add_warning(
                        "MODEL_NOT_IMPLEMENTED",
                        f"{model.value} is not "
                        "implemented yet.",
                        series_id=series_id
                    )

                    continue

                eligible = (
                    training_count >= minimum
                )

                # Intermittent demand models require
                # non-negative historical observations.

                if model in {
                    ModelName.CROSTON,
                    ModelName.TSB
                }:

                    if (
                        group["__target__"] < 0
                    ).any():

                        eligible = False
                
                if model == ModelName.CHRONOS_BOLT_TINY:
                    if (
                        config.horizon > 64
                        or config.holdout_periods > 64
                    ):
                        eligible = False

                eligibility[model.value] = {
                    "eligible": eligible,
                    "required_history": minimum,
                    "available_history": training_count
                }

                if eligible:

                    has_eligible_model = True

                else:

                    report.add_warning(
                        "MODEL_INELIGIBLE",
                        f"{model.value} does not meet "
                        "the initial model requirements.",
                        series_id=series_id
                    )

            report.model_eligibility[
                series_id
            ] = eligibility

            if not has_eligible_model:

                report.add_error(
                    "NO_ELIGIBLE_MODELS",
                    "No selected model is eligible "
                    "for this time series.",
                    series_id=series_id
                )

        # 9. Final dataset summary

        report.summary["missing_periods"] = (
            total_missing_periods
        )

        report.summary["series_statistics"] = (
            series_statistics
        )

        expanded_rows = sum(
            stats["regularized_observations"]
            for stats in series_statistics.values()
        )

        report.summary["regularized_rows"] = (
            expanded_rows
        )

        if expanded_rows > config.max_rows:

            report.add_error(
                "EXPANDED_ROW_LIMIT_EXCEEDED",
                "Total regularized dataset exceeds "
                "the configured row limit."
            )

        report.summary["error_count"] = len(
            report.errors
        )

        report.summary["warning_count"] = len(
            report.warnings
        )

        return report
