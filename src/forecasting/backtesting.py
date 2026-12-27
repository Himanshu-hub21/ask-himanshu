
from dataclasses import dataclass, field
from numbers import Integral
from enum import Enum
import time
import warnings

# Torch must be imported before NumPy/Pandas
# in our current Windows environment.
import torch

import numpy as np
import pandas as pd

from src.forecasting.schemas import (
    ForecastConfig
)

from src.forecasting.registry import (
    ModelRegistry
)

from src.forecasting.metrics import (
    ForecastMetrics
)


class BacktestMode(str, Enum):

    SINGLE_HOLDOUT = "single_holdout"
    ROLLING_ORIGIN = "rolling_origin"


@dataclass(frozen=True)
class BacktestConfig:

    mode: BacktestMode = (
        BacktestMode.ROLLING_ORIGIN
    )

    n_folds: int = 3

    validation_horizon: int | None = None

    step_size: int | None = None

    minimum_training_periods: int = 12

    reserve_final_holdout: bool = True

    max_model_runs: int = 1000

    def __post_init__(self):

        object.__setattr__(
            self,
            "mode",
            BacktestMode(self.mode)
        )

        for name in [
            "n_folds",
            "minimum_training_periods",
            "max_model_runs"
        ]:

            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < 1
            ):

                raise ValueError(
                    f"{name} must be a "
                    f"positive integer."
                )

        if self.n_folds > 20:

            raise ValueError(
                "Maximum supported folds is 20."
            )

        for name in [
            "validation_horizon",
            "step_size"
        ]:

            value = getattr(self, name)

            if value is not None:

                if (
                    isinstance(value, bool)
                    or not isinstance(value, Integral)
                    or value < 1
                ):

                    raise ValueError(
                        f"{name} must be a "
                        f"positive integer."
                    )

        if not isinstance(
            self.reserve_final_holdout,
            bool
        ):

            raise ValueError(
                "reserve_final_holdout "
                "must be boolean."
            )


@dataclass(frozen=True)
class BacktestFold:

    fold_id: int

    train_start: int
    train_end: int

    validation_start: int
    validation_end: int

    @property
    def training_periods(self) -> int:

        return (
            self.train_end
            - self.train_start
        )

    @property
    def validation_periods(self) -> int:

        return (
            self.validation_end
            - self.validation_start
        )


@dataclass
class BacktestResult:

    fold_results: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    predictions: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    model_summary: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    failures: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    skipped: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    fold_definitions: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    summary: dict = field(
        default_factory=dict
    )


class BacktestEngine:

    def __init__(self):

        self.registry = ModelRegistry()

    # =================================================
    # GENERATE EXPANDING WINDOW FOLDS
    # =================================================

    @staticmethod
    def generate_folds(
        total_periods: int,
        forecast_config: ForecastConfig,
        backtest_config: BacktestConfig
    ) -> list[BacktestFold]:

        if (
            isinstance(total_periods, bool)
            or not isinstance(
                total_periods,
                Integral
            )
            or total_periods < 1
        ):

            raise ValueError(
                "total_periods must be "
                "a positive integer."
            )

        if (
            backtest_config.mode
            == BacktestMode.SINGLE_HOLDOUT
        ):

            horizon = (
                forecast_config.holdout_periods
            )

            train_end = (
                total_periods - horizon
            )

            if (
                train_end
                < backtest_config
                .minimum_training_periods
            ):

                raise ValueError(
                    "Insufficient training history "
                    "for single holdout."
                )

            return [

                BacktestFold(
                    fold_id=1,
                    train_start=0,
                    train_end=train_end,
                    validation_start=train_end,
                    validation_end=total_periods
                )
            ]

        horizon = (
            backtest_config.validation_horizon
            or forecast_config.horizon
        )

        step_size = (
            backtest_config.step_size
            or horizon
        )

        selection_end = total_periods

        if (
            backtest_config.reserve_final_holdout
        ):

            selection_end -= (
                forecast_config.holdout_periods
            )

        first_validation_start = (

            selection_end

            - horizon

            - (
                backtest_config.n_folds - 1
            ) * step_size
        )

        if (
            first_validation_start
            < backtest_config
            .minimum_training_periods
        ):

            raise ValueError(
                "Insufficient history for the "
                "requested number of folds, "
                "validation horizon and "
                "minimum training periods."
            )

        folds = []

        for index in range(
            backtest_config.n_folds
        ):

            validation_start = (

                first_validation_start

                + index * step_size
            )

            validation_end = (
                validation_start + horizon
            )

            folds.append(

                BacktestFold(
                    fold_id=index + 1,
                    train_start=0,
                    train_end=validation_start,
                    validation_start=(
                        validation_start
                    ),
                    validation_end=(
                        validation_end
                    )
                )
            )

        return folds

    # =================================================
    # RECOVER ORIGINAL OBSERVATIONS
    # =================================================

    @staticmethod
    def prepare_history(
        historical_data: pd.DataFrame,
        forecast_config: ForecastConfig
    ) -> pd.DataFrame:

        if not isinstance(
            historical_data,
            pd.DataFrame
        ):

            raise TypeError(
                "Historical data must be "
                "a Pandas DataFrame."
            )

        if historical_data.empty:

            raise ValueError(
                "Historical data cannot be empty."
            )

        required_columns = {
            "unique_id",
            "ds",
            "y"
        }

        missing_columns = (

            required_columns

            - set(historical_data.columns)
        )

        if missing_columns:

            raise ValueError(
                f"Missing required columns: "
                f"{sorted(missing_columns)}"
            )

        working = historical_data.copy(
            deep=True
        )

        if working["unique_id"].isna().any():

            raise ValueError(
                "Series identifiers cannot "
                "be missing."
            )

        working["ds"] = pd.to_datetime(
            working["ds"],
            errors="raise"
        )

        if working["ds"].isna().any():

            raise ValueError(
                "Dates cannot be missing."
            )

        working["y"] = pd.to_numeric(
            working["y"],
            errors="raise"
        ).astype(float)

        # Restore missing observations before
        # splitting the historical windows.
        #
        # This prevents leakage from values
        # imputed using later observations.

        for column in [
            "is_missing_actual",
            "is_inserted_period",
            "is_imputed"
        ]:

            if column in working.columns:

                mask = (
                    working[column]
                    .fillna(False)
                    .astype(bool)
                )

                working.loc[mask, "y"] = np.nan

        if np.isinf(
            working["y"].to_numpy()
        ).any():

            raise ValueError(
                "History contains infinite values."
            )

        if working.duplicated(
            subset=["unique_id", "ds"]
        ).any():

            raise ValueError(
                "Duplicate series-date "
                "observations detected."
            )

        working = working.sort_values(
            ["unique_id", "ds"]
        ).reset_index(drop=True)

        # Backtesting requires a regularized
        # time series for each identifier.

        for series_id, group in working.groupby(
            "unique_id",
            sort=False
        ):

            expected_dates = pd.date_range(
                start=group["ds"].iloc[0],
                end=group["ds"].iloc[-1],
                freq=forecast_config.frequency.value
            )

            actual_dates = pd.DatetimeIndex(
                group["ds"]
            )

            if not actual_dates.equals(
                expected_dates
            ):

                raise ValueError(
                    f"Series {series_id} is not "
                    f"regularly spaced."
                )

        return working

    # =================================================
    # FOLD-SPECIFIC MISSING VALUE TREATMENT
    # =================================================

    @staticmethod
    def impute_training(
        history,
        forecast_config: ForecastConfig
    ) -> tuple[np.ndarray, int]:

        values = pd.Series(
            np.asarray(
                history,
                dtype=float
            )
        ).copy()

        missing_count = int(
            values.isna().sum()
        )

        if values.notna().sum() == 0:

            raise ValueError(
                "Training window has no "
                "observed actuals."
            )

        if missing_count == 0:

            result = values.to_numpy(
                dtype=float
            )

            if not np.isfinite(result).all():

                raise ValueError(
                    "Non-finite training values."
                )

            return result, 0

        strategy = (
            forecast_config
            .missing_strategy.value
        )

        if strategy == "error":

            raise ValueError(
                "Missing training observations."
            )

        elif strategy == "zero":

            values = values.fillna(0.0)

        elif strategy == "forward_fill":

            values = values.ffill()

        elif strategy == "interpolate":

            values = values.interpolate(
                method="linear",
                limit_area="inside"
            )

        else:

            raise ValueError(
                f"Unsupported missing strategy: "
                f"{strategy}"
            )

        result = values.to_numpy(
            dtype=float
        )

        if not np.isfinite(result).all():

            raise ValueError(
                "Training window contains "
                "unresolved missing values."
            )

        return result, missing_count

    # =================================================
    # MODEL ELIGIBILITY
    # =================================================

    def check_eligibility(
        self,
        model_name,
        history,
        horizon,
        forecast_config
    ) -> tuple[bool, str | None]:

        spec = self.registry.get_spec(
            model_name
        )

        if not spec.available:

            return (
                False,
                "Model is not implemented."
            )

        model_value = spec.name.value

        if model_value == "chronos_bolt_tiny":

            if horizon > 64:

                return (
                    False,
                    "Chronos-Bolt Tiny supports "
                    "a maximum horizon of 64."
                )

        if model_value in [
            "croston",
            "tsb"
        ]:

            if np.any(history < 0):

                return (
                    False,
                    "Intermittent demand models "
                    "require non-negative history."
                )

        model = spec.model_class(
            season_length=(
                forecast_config.season_length
            ),
            non_negative=(
                forecast_config.non_negative
            )
        )

        if len(history) < model.minimum_history:

            return (

                False,

                f"Requires at least "
                f"{model.minimum_history} "
                f"training observations."
            )

        return True, None

    # =================================================
    # AGGREGATE MODEL PERFORMANCE
    # =================================================

    @staticmethod
    def aggregate_results(
        fold_results: pd.DataFrame,
        fold_definitions: pd.DataFrame,
        forecast_config: ForecastConfig
    ) -> pd.DataFrame:

        if fold_results.empty:

            return pd.DataFrame()

        expected_folds = (

            fold_definitions
            .groupby("unique_id")["fold_id"]
            .nunique()
            .to_dict()
        )

        records = []

        metric_name = (
            forecast_config.ranking_metric.value
        )

        for (
            series_id,
            model_name
        ), group in fold_results.groupby(
            ["unique_id", "model"],
            sort=False
        ):

            observations = int(
                group["observations"].sum()
            )

            absolute_error_sum = float(
                group["absolute_error_sum"].sum()
            )

            absolute_actual_sum = float(
                group["absolute_actual_sum"].sum()
            )

            squared_error_sum = float(
                (
                    group["rmse"] ** 2
                    * group["observations"]
                ).sum()
            )

            signed_error_sum = float(
                (
                    group["bias"]
                    * group["observations"]
                ).sum()
            )

            completed_folds = int(
                group["fold_id"].nunique()
            )

            required_folds = int(
                expected_folds[series_id]
            )

            metric_values = (
                group[metric_name]
                .to_numpy(dtype=float)
            )

            finite_metrics = np.isfinite(
                metric_values
            )

            complete = bool(
                completed_folds == required_folds
            )

            all_metrics_defined = bool(
                finite_metrics.all()
            )

            # Only fully evaluated models with
            # defined fold ranking metrics are
            # eligible for champion selection.

            rank_eligible = bool(
                complete
                and all_metrics_defined
            )

            ranking_score = (

                float(np.mean(metric_values))

                if rank_eligible

                else np.nan
            )

            metric_std = (

                float(np.std(
                    metric_values,
                    ddof=0
                ))

                if all_metrics_defined

                else np.nan
            )

            records.append({

                "unique_id": series_id,

                "model": model_name,

                "completed_folds": (
                    completed_folds
                ),

                "required_folds": (
                    required_folds
                ),

                "complete": complete,

                "rank_eligible": rank_eligible,

                "ranking_metric": metric_name,

                "ranking_score": ranking_score,

                "ranking_metric_std": metric_std,

                "observations": observations,

                "mae": (
                    absolute_error_sum
                    / observations
                ),

                "rmse": float(
                    np.sqrt(
                        squared_error_sum
                        / observations
                    )
                ),

                "wmape": (

                    absolute_error_sum

                    / absolute_actual_sum

                    * 100

                    if absolute_actual_sum > 0

                    else np.nan
                ),

                "mean_fold_mape": float(
                    group["mape"].mean()
                ),

                "mean_fold_mase": float(
                    group["mase"].mean()
                ),

                "bias": (
                    signed_error_sum
                    / observations
                ),

                "bias_pct": (

                    signed_error_sum

                    / absolute_actual_sum

                    * 100

                    if absolute_actual_sum > 0

                    else np.nan
                ),

                "absolute_error_sum": (
                    absolute_error_sum
                ),

                "absolute_actual_sum": (
                    absolute_actual_sum
                ),

                "total_execution_seconds": float(
                    group["execution_seconds"]
                    .sum()
                ),

                "mean_execution_seconds": float(
                    group["execution_seconds"]
                    .mean()
                ),

                "retry_count": int(
                    group["retry_used"].sum()
                ),

                "warning_count": int(
                    group["warning_count"].sum()
                )
            })

        return pd.DataFrame(records)

    # =================================================
    # EXECUTE BACKTEST
    # =================================================

    def run(
        self,
        historical_data: pd.DataFrame,
        forecast_config: ForecastConfig,
        backtest_config: BacktestConfig | None = None
    ) -> BacktestResult:

        if backtest_config is None:

            backtest_config = BacktestConfig()

        start = time.perf_counter()

        history = self.prepare_history(
            historical_data,
            forecast_config
        )

        fold_records = []

        prediction_records = []

        failure_records = []

        skipped_records = []

        definition_records = []

        series_plans = []

        # =============================================
        # PREPARE EXECUTION PLAN
        # =============================================

        for series_id, group in history.groupby(
            "unique_id",
            sort=False
        ):

            group = group.reset_index(
                drop=True
            )

            try:

                folds = self.generate_folds(
                    len(group),
                    forecast_config,
                    backtest_config
                )

            except ValueError as error:

                skipped_records.append({

                    "unique_id": series_id,

                    "fold_id": None,

                    "model": None,

                    "stage": "fold_generation",

                    "reason": str(error)
                })

                continue

            series_plans.append(
                (series_id, group, folds)
            )

        planned_runs = sum(

            len(folds)
            * len(forecast_config.models)

            for _, _, folds in series_plans
        )

        if (
            planned_runs
            > backtest_config.max_model_runs
        ):

            raise ValueError(
                f"Planned model runs: "
                f"{planned_runs}. "
                f"Maximum allowed: "
                f"{backtest_config.max_model_runs}."
            )

        # =============================================
        # EXECUTE EACH SERIES AND FOLD
        # =============================================

        for (
            series_id,
            group,
            folds
        ) in series_plans:

            for fold in folds:

                training = group.iloc[
                    fold.train_start:
                    fold.train_end
                ]

                validation = group.iloc[
                    fold.validation_start:
                    fold.validation_end
                ]

                definition_records.append({

                    "unique_id": series_id,

                    "fold_id": fold.fold_id,

                    "training_start": (
                        training["ds"].iloc[0]
                    ),

                    "training_end": (
                        training["ds"].iloc[-1]
                    ),

                    "validation_start": (
                        validation["ds"].iloc[0]
                    ),

                    "validation_end": (
                        validation["ds"].iloc[-1]
                    ),

                    "training_periods": (
                        fold.training_periods
                    ),

                    "validation_periods": (
                        fold.validation_periods
                    )
                })

                actual = validation[
                    "y"
                ].to_numpy(dtype=float)

                if not np.isfinite(actual).any():

                    for model_name in (
                        forecast_config.models
                    ):

                        skipped_records.append({

                            "unique_id": series_id,

                            "fold_id": fold.fold_id,

                            "model": model_name.value,

                            "stage": "validation",

                            "reason": (
                                "No observed "
                                "validation actuals."
                            )
                        })

                    continue

                try:

                    (
                        training_values,
                        imputed_count
                    ) = self.impute_training(
                        training["y"].to_numpy(),
                        forecast_config
                    )

                except ValueError as error:

                    for model_name in (
                        forecast_config.models
                    ):

                        skipped_records.append({

                            "unique_id": series_id,

                            "fold_id": fold.fold_id,

                            "model": model_name.value,

                            "stage": "imputation",

                            "reason": str(error)
                        })

                    continue

                # =====================================
                # EVALUATE SELECTED MODELS
                # =====================================

                for model_name in (
                    forecast_config.models
                ):

                    model_value = model_name.value

                    model_start = (
                        time.perf_counter()
                    )

                    try:

                        eligible, reason = (
                            self.check_eligibility(
                                model_name,
                                training_values,
                                len(validation),
                                forecast_config
                            )
                        )

                        if not eligible:

                            skipped_records.append({

                                "unique_id": series_id,

                                "fold_id": fold.fold_id,

                                "model": model_value,

                                "stage": "eligibility",

                                "reason": reason
                            })

                            continue

                        # Configure the model using
                        # the actual validation horizon.

                        fold_config = (
                            forecast_config.model_copy(
                                update={

                                    "horizon": (
                                        len(validation)
                                    ),

                                    "holdout_periods": (
                                        len(validation)
                                    )
                                }
                            )
                        )

                        with warnings.catch_warnings(
                            record=True
                        ) as captured:

                            warnings.simplefilter(
                                "always"
                            )

                            model = (
                                self.registry
                                .create_model(
                                    model_name,
                                    fold_config
                                )
                            )

                            forecast = model.forecast(
                                training_values,
                                len(validation)
                            )

                        metrics = (
                            ForecastMetrics.calculate(

                                actual=actual,

                                predicted=(
                                    forecast.predictions
                                ),

                                training_history=(
                                    training_values
                                ),

                                season_length=(
                                    forecast_config
                                    .season_length
                                )
                            )
                        )

                        elapsed = (

                            time.perf_counter()

                            - model_start
                        )

                        metadata = (
                            forecast.metadata
                        )

                        warning_messages = list(

                            dict.fromkeys(

                                [
                                    str(item.message)
                                    for item in captured
                                ]

                                + metadata.get(
                                    "warnings",
                                    []
                                )
                            )
                        )

                        fold_record = {

                            "unique_id": series_id,

                            "fold_id": fold.fold_id,

                            "model": model_value,

                            "training_periods": (
                                len(training_values)
                            ),

                            "validation_periods": (
                                len(validation)
                            ),

                            "imputed_training_values": (
                                imputed_count
                            ),

                            "execution_seconds": (
                                elapsed
                            ),

                            "retry_used": bool(
                                metadata.get(
                                    "retry_used",
                                    False
                                )
                            ),

                            "warning_count": (

                                len(captured)

                                + metadata.get(
                                    "warning_count",
                                    0
                                )
                            ),

                            "warnings": (
                                warning_messages
                            ),

                            **metrics
                        }

                        model_predictions = []

                        for index in range(
                            len(validation)
                        ):

                            observed = bool(
                                np.isfinite(
                                    actual[index]
                                )
                            )

                            predicted_value = float(
                                forecast.predictions[
                                    index
                                ]
                            )

                            record = {

                                "unique_id": series_id,

                                "fold_id": fold.fold_id,

                                "model": model_value,

                                "ds": (
                                    validation["ds"]
                                    .iloc[index]
                                ),

                                "horizon_step": (
                                    index + 1
                                ),

                                "actual": (

                                    float(actual[index])

                                    if observed

                                    else np.nan
                                ),

                                "prediction": (
                                    predicted_value
                                ),

                                "actual_observed": (
                                    observed
                                ),

                                "error": (

                                    predicted_value

                                    - actual[index]

                                    if observed

                                    else np.nan
                                )
                            }

                            # Preserve available
                            # model-native intervals.

                            for level, bounds in (
                                forecast.intervals.items()
                            ):

                                record[
                                    f"lower_{level}"
                                ] = float(
                                    bounds["lower"][index]
                                )

                                record[
                                    f"upper_{level}"
                                ] = float(
                                    bounds["upper"][index]
                                )

                            model_predictions.append(
                                record
                            )

                        # Commit results only after
                        # the entire evaluation succeeds.

                        fold_records.append(
                            fold_record
                        )

                        prediction_records.extend(
                            model_predictions
                        )

                    except Exception as error:

                        failure_records.append({

                            "unique_id": series_id,

                            "fold_id": fold.fold_id,

                            "model": model_value,

                            "stage": "model_evaluation",

                            "error_type": (
                                type(error).__name__
                            ),

                            "reason": str(error)
                        })

        # =============================================
        # BUILD RESULT TABLES
        # =============================================

        fold_results = pd.DataFrame(
            fold_records
        )

        predictions = pd.DataFrame(
            prediction_records
        )

        failures = pd.DataFrame(
            failure_records
        )

        skipped = pd.DataFrame(
            skipped_records
        )

        fold_definitions = pd.DataFrame(
            definition_records
        )

        model_summary = self.aggregate_results(
            fold_results,
            fold_definitions,
            forecast_config
        )

        summary = {

            "mode": backtest_config.mode.value,

            "total_series": int(
                history["unique_id"].nunique()
            ),

            "series_with_folds": len(
                series_plans
            ),

            "requested_folds": (

                1

                if backtest_config.mode
                == BacktestMode.SINGLE_HOLDOUT

                else backtest_config.n_folds
            ),

            "planned_model_runs": planned_runs,

            "successful_model_runs": len(
                fold_results
            ),

            "failed_model_runs": len(
                failures
            ),

            "skipped_model_runs": sum(

                record["model"] is not None

                for record in skipped_records
            ),

            "skipped_series": sum(

                record["stage"]
                == "fold_generation"

                for record in skipped_records
            ),

            "prediction_rows": len(
                predictions
            ),

            "final_holdout_reserved": bool(

                backtest_config.mode
                == BacktestMode.ROLLING_ORIGIN

                and backtest_config
                .reserve_final_holdout
            ),

            "ranking_metric": (
                forecast_config.ranking_metric.value
            ),

            "ranking_aggregation": (
                "mean_of_fold_metrics"
            ),

            "execution_seconds": (
                time.perf_counter() - start
            )
        }

        return BacktestResult(

            fold_results=fold_results,

            predictions=predictions,

            model_summary=model_summary,

            failures=failures,

            skipped=skipped,

            fold_definitions=fold_definitions,

            summary=summary
        )
