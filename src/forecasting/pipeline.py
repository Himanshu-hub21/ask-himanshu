
from dataclasses import dataclass, field
from typing import Callable
import time
import warnings

# Windows DLL compatibility
import torch

import numpy as np
import pandas as pd

from src.forecasting.schemas import ForecastConfig
from src.forecasting.preprocessing import (
    ForecastPreprocessor,
    PreprocessingResult
)
from src.forecasting.registry import ModelRegistry
from src.forecasting.metrics import ForecastMetrics


from src.forecasting.backtesting import (
    BacktestEngine,
    BacktestConfig,
    BacktestMode,
    BacktestResult
)

from src.forecasting.selection import (
    ChampionSelector,
    SelectionConfig,
    SelectionResult
)

from src.analytics.demand_pattern import (
    DemandPatternClassifier
)

from src.analytics.seasonality import SeasonalityAnalyzer


@dataclass
class ForecastingResult:

    preprocessing: PreprocessingResult

    backtesting: BacktestResult

    selection: SelectionResult

    demand_diagnostics: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    seasonality_diagnostics: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    holdout_metrics: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    holdout_predictions: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    future_forecasts: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    series_status: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    failures: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    quality_warnings: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    summary: dict = field(
        default_factory=dict
    )


class ForecastingPipeline:

    def __init__(self):

        self.preprocessor = ForecastPreprocessor()

        self.registry = ModelRegistry()

        self.backtest_engine = BacktestEngine()

        self.selector = ChampionSelector()

        self.demand_classifier = (
            DemandPatternClassifier()
        )

    # =================================================
    # PROGRESS REPORTING
    # =================================================

    @staticmethod
    def notify(
        callback,
        stage,
        progress,
        message
    ):

        if callback is not None:

            callback(
                stage,
                progress,
                message
            )

    # =================================================
    # VALIDATE PIPELINE CONFIGURATION
    # =================================================

    @staticmethod
    def validate_configuration(
        backtest_config
    ):

        if (
            backtest_config.mode
            != BacktestMode.ROLLING_ORIGIN
        ):

            raise ValueError(
                "The unified pipeline requires "
                "rolling-origin backtesting."
            )

        if not (
            backtest_config.reserve_final_holdout
        ):

            raise ValueError(
                "The final holdout must be "
                "reserved for independent evaluation."
            )

    # =================================================
    # EXTRACT SERIES
    # =================================================

    @staticmethod
    def get_series(
        dataframe,
        series_id
    ):

        return (

            dataframe.loc[
                dataframe["unique_id"] == series_id
            ]

            .sort_values("ds")

            .reset_index(drop=True)
        )

    # =================================================
    # VALIDATE MODEL ELIGIBILITY
    # =================================================

    def validate_model_eligibility(
        self,
        model_name,
        history,
        horizon,
        forecast_config
    ):

        eligible, reason = (
            self.backtest_engine.check_eligibility(
                model_name,
                history,
                horizon,
                forecast_config
            )
        )

        if not eligible:

            raise ValueError(reason)

    # =================================================
    # EXECUTE INDIVIDUAL MODEL
    # =================================================

    def execute_model(
        self,
        model_name,
        history,
        horizon,
        forecast_config
    ):

        history = np.asarray(
            history,
            dtype=float
        )

        self.validate_model_eligibility(
            model_name,
            history,
            horizon,
            forecast_config
        )

        model_config = (
            forecast_config.model_copy(
                update={
                    "horizon": horizon,
                    "holdout_periods": horizon
                }
            )
        )

        start = time.perf_counter()

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            model = self.registry.create_model(
                model_name,
                model_config
            )

            result = model.forecast(
                history,
                horizon
            )

        elapsed = (
            time.perf_counter() - start
        )

        warning_messages = list(

            dict.fromkeys(

                [
                    str(item.message)
                    for item in captured
                ]

                + result.metadata.get(
                    "warnings",
                    []
                )
            )
        )

        metadata = {

            **result.metadata,

            "total_execution_seconds": elapsed,

            "warnings": warning_messages,

            "warning_count": (
                len(captured)
                + result.metadata.get(
                    "warning_count",
                    0
                )
            )
        }

        return result, metadata

    # =================================================
    # VALIDATE PREDICTION INTERVALS
    # =================================================

    @staticmethod
    def validate_intervals(
        forecast,
        horizon
    ):

        for level, bounds in (
            forecast.intervals.items()
        ):

            lower = np.asarray(
                bounds["lower"],
                dtype=float
            )

            upper = np.asarray(
                bounds["upper"],
                dtype=float
            )

            if (
                lower.shape != (horizon,)
                or upper.shape != (horizon,)
            ):

                raise ValueError(
                    f"Invalid interval shape "
                    f"for confidence level {level}."
                )

            if (
                not np.isfinite(lower).all()
                or not np.isfinite(upper).all()
            ):

                raise ValueError(
                    "Non-finite prediction "
                    "interval bounds."
                )

            if np.any(lower > upper):

                raise ValueError(
                    "Invalid prediction "
                    "interval ordering."
                )

    # =================================================
    # CREATE PREDICTION RECORDS
    # =================================================

    @classmethod
    def build_prediction_records(
        cls,
        series_id,
        model_name,
        dates,
        forecast,
        actual=None
    ):

        dates = list(dates)

        predictions = np.asarray(
            forecast.predictions,
            dtype=float
        )

        horizon = len(dates)

        if predictions.shape != (horizon,):

            raise ValueError(
                "Prediction length does not "
                "match the supplied dates."
            )

        if not np.isfinite(predictions).all():

            raise ValueError(
                "Forecast contains non-finite values."
            )

        cls.validate_intervals(
            forecast,
            horizon
        )

        if actual is not None:

            actual = np.asarray(
                actual,
                dtype=float
            )

            if actual.shape != (horizon,):

                raise ValueError(
                    "Actual values do not match "
                    "the forecast horizon."
                )

        records = []

        for index, date in enumerate(dates):

            predicted = float(
                predictions[index]
            )

            record = {

                "unique_id": series_id,

                "model": model_name,

                "ds": pd.Timestamp(date),

                "horizon_step": index + 1,

                "prediction": predicted
            }

            if actual is not None:

                observed = bool(
                    np.isfinite(actual[index])
                )

                record.update({

                    "actual": (

                        float(actual[index])

                        if observed

                        else np.nan
                    ),

                    "actual_observed": observed,

                    "error": (

                        predicted - actual[index]

                        if observed

                        else np.nan
                    ),

                    "absolute_error": (

                        abs(
                            predicted - actual[index]
                        )

                        if observed

                        else np.nan
                    )
                })

            for level, bounds in (
                forecast.intervals.items()
            ):

                lower = float(
                    bounds["lower"][index]
                )

                upper = float(
                    bounds["upper"][index]
                )

                record[
                    f"lower_{level}"
                ] = lower

                record[
                    f"upper_{level}"
                ] = upper

                if actual is not None:

                    record[
                        f"covered_{level}"
                    ] = (

                        bool(
                            lower
                            <= actual[index]
                            <= upper
                        )

                        if observed

                        else None
                    )

            records.append(record)

        return records

    # =================================================
    # CALCULATE INTERVAL PERFORMANCE
    # =================================================

    @staticmethod
    def calculate_interval_metrics(
        actual,
        forecast
    ):

        actual = np.asarray(
            actual,
            dtype=float
        )

        observed = np.isfinite(actual)

        metrics = {}

        for level, bounds in (
            forecast.intervals.items()
        ):

            lower = np.asarray(
                bounds["lower"],
                dtype=float
            )[observed]

            upper = np.asarray(
                bounds["upper"],
                dtype=float
            )[observed]

            observed_actual = actual[observed]

            if len(observed_actual) == 0:

                continue

            covered = (

                (observed_actual >= lower)

                & (observed_actual <= upper)
            )

            metrics.update({

                f"coverage_{level}_pct": float(
                    covered.mean() * 100
                ),

                f"mean_interval_width_{level}": float(
                    np.mean(upper - lower)
                ),

                f"interval_observations_{level}": int(
                    len(observed_actual)
                )
            })

        return metrics

    # =================================================
    # INDEPENDENT HOLDOUT EVALUATION
    # =================================================

    def evaluate_holdout(
        self,
        series_id,
        model_name,
        training,
        holdout,
        forecast_config
    ):

        history = training["y"].to_numpy(
            dtype=float
        )

        actual = holdout["y"].to_numpy(
            dtype=float
        )

        horizon = len(holdout)

        forecast, metadata = (
            self.execute_model(
                model_name,
                history,
                horizon,
                forecast_config
            )
        )

        predictions = (
            self.build_prediction_records(
                series_id=series_id,
                model_name=model_name,
                dates=holdout["ds"],
                forecast=forecast,
                actual=actual
            )
        )

        metrics = ForecastMetrics.calculate(

            actual=actual,

            predicted=forecast.predictions,

            training_history=history,

            season_length=(
                forecast_config.season_length
            )
        )

        interval_metrics = (
            self.calculate_interval_metrics(
                actual,
                forecast
            )
        )

        record = {

            "unique_id": series_id,

            "model": model_name,

            "training_periods": len(history),

            "holdout_periods": horizon,

            "execution_seconds": (
                metadata["total_execution_seconds"]
            ),

            "retry_used": bool(
                metadata.get(
                    "retry_used",
                    False
                )
            ),

            "warning_count": (
                metadata["warning_count"]
            ),

            "warnings": metadata["warnings"],

            **metrics,

            **interval_metrics
        }

        return record, predictions

    # =================================================
    # REFIT AND GENERATE FUTURE FORECAST
    # =================================================

    def forecast_future(
        self,
        series_id,
        model_name,
        historical,
        future_dates,
        forecast_config
    ):

        history = historical["y"].to_numpy(
            dtype=float
        )

        horizon = len(future_dates)

        if horizon != forecast_config.horizon:

            raise ValueError(
                "Future dates do not match "
                "the configured forecast horizon."
            )

        if not (
            future_dates["ds"].iloc[0]
            > historical["ds"].iloc[-1]
        ):

            raise ValueError(
                "Future forecast dates overlap "
                "historical observations."
            )

        forecast, metadata = (
            self.execute_model(
                model_name,
                history,
                horizon,
                forecast_config
            )
        )

        records = self.build_prediction_records(

            series_id=series_id,

            model_name=model_name,

            dates=future_dates["ds"],

            forecast=forecast
        )

        for record in records:

            record["training_periods"] = len(
                history
            )

        return records, metadata

    # =================================================
    # FORECAST QUALITY WARNINGS
    # =================================================

    @staticmethod
    def generate_quality_warnings(
        series_id,
        champion,
        holdout_metrics=None
    ):

        records = []

        def add_warning(code, message):

            records.append({

                "unique_id": series_id,

                "model": champion["model"],

                "code": code,

                "message": message
            })

        if bool(champion["fallback_used"]):

            add_warning(

                "METRIC_FALLBACK",

                str(
                    champion["selection_reason"]
                )
            )

        if (

            champion["selection_metric"] == "wmape"

            and champion["selection_score"] >= 100

        ):

            add_warning(

                "HIGH_SELECTION_ERROR",

                "Selection WMAPE is at least 100%. "
                "The champion requires further review."
            )

        if holdout_metrics is not None:

            wmape = holdout_metrics.get(
                "wmape",
                np.nan
            )

            bias_pct = holdout_metrics.get(
                "bias_pct",
                np.nan
            )

            if not np.isfinite(wmape):

                add_warning(

                    "UNDEFINED_HOLDOUT_WMAPE",

                    "Holdout WMAPE is undefined. "
                    "Review MAE and actual demand."
                )

            elif wmape >= 100:

                add_warning(

                    "HIGH_HOLDOUT_ERROR",

                    "Independent holdout WMAPE "
                    "is at least 100%."
                )

            if (

                np.isfinite(bias_pct)

                and abs(bias_pct) >= 50

            ):

                add_warning(

                    "HIGH_FORECAST_BIAS",

                    "Absolute holdout bias percentage "
                    "is at least 50%."
                )

        return records

    # =================================================
    # BUILD OVERALL SUMMARY
    # =================================================

    @staticmethod
    def build_summary(
        prepared,
        backtesting,
        selection,
        holdout_metrics,
        future_forecasts,
        series_status,
        failures,
        quality_warnings,
        elapsed
    ):

        total_series = int(

            prepared.historical_data[
                "unique_id"
            ].nunique()
        )

        holdout_series = (

            int(
                holdout_metrics[
                    "unique_id"
                ].nunique()
            )

            if not holdout_metrics.empty

            else 0
        )

        forecasted_series = (

            int(
                future_forecasts[
                    "unique_id"
                ].nunique()
            )

            if not future_forecasts.empty

            else 0
        )

        pooled_wmape = None

        pooled_mae = None

        if not holdout_metrics.empty:

            absolute_error = float(

                holdout_metrics[
                    "absolute_error_sum"
                ].sum()
            )

            absolute_actual = float(

                holdout_metrics[
                    "absolute_actual_sum"
                ].sum()
            )

            observations = int(

                holdout_metrics[
                    "observations"
                ].sum()
            )

            if absolute_actual > 0:

                pooled_wmape = (

                    absolute_error

                    / absolute_actual

                    * 100
                )

            if observations > 0:

                pooled_mae = (

                    absolute_error

                    / observations
                )

        fully_successful = (

            int(

                (
                    series_status["status"]
                    == "success"
                ).sum()
            )

            if not series_status.empty

            else 0
        )

        if fully_successful == total_series:

            status = "success"

        elif (

            forecasted_series > 0

            or holdout_series > 0

        ):

            status = "partial_success"

        else:

            status = "failed"

        return {

            "status": status,

            "total_series": total_series,

            "selected_series": len(
                selection.champions
            ),

            "unselected_series": len(
                selection.unselected_series
            ),

            "holdout_evaluated_series": (
                holdout_series
            ),

            "forecasted_series": (
                forecasted_series
            ),

            "fully_successful_series": (
                fully_successful
            ),

            "future_prediction_rows": len(
                future_forecasts
            ),

            "backtest_model_runs": (
                backtesting.summary[
                    "successful_model_runs"
                ]
            ),

            "backtest_failed_runs": (
                backtesting.summary[
                    "failed_model_runs"
                ]
            ),

            "metric_fallback_series": (
                selection.summary[
                    "fallback_series"
                ]
            ),

            "pipeline_failures": len(
                failures
            ),

            "quality_warning_count": len(
                quality_warnings
            ),

            "holdout_pooled_wmape": (
                pooled_wmape
            ),

            "holdout_pooled_mae": (
                pooled_mae
            ),

            "final_holdout_reserved": True,

            "champion_model_counts": (
                selection.summary[
                    "champion_model_counts"
                ]
            ),

            "execution_seconds": elapsed
        }

    # =================================================
    # MAIN PIPELINE
    # =================================================

    def run(
        self,
        data: pd.DataFrame,
        forecast_config: ForecastConfig,
        backtest_config: BacktestConfig | None = None,
        selection_config: SelectionConfig | None = None,
        progress_callback: Callable | None = None
    ) -> ForecastingResult:

        start = time.perf_counter()

        if backtest_config is None:

            backtest_config = BacktestConfig()

        if selection_config is None:

            selection_config = SelectionConfig()

        self.validate_configuration(
            backtest_config
        )

        # =============================================
        # STAGE 1: PREPROCESSING
        # =============================================

        self.notify(

            progress_callback,

            "preprocessing",

            0.05,

            "Validating and preprocessing data."
        )

        prepared = self.preprocessor.preprocess(
            data,
            forecast_config
        )

        series_ids = (

            prepared.historical_data[
                "unique_id"
            ]

            .drop_duplicates()

            .tolist()
        )

        # =============================================
        # STAGE 2: DEMAND DIAGNOSTICS
        # =============================================

        self.notify(

            progress_callback,

            "diagnostics",

            0.15,

            "Analyzing historical demand patterns."
        )

        demand_diagnostics = (
            self.demand_classifier
            .classify_dataframe(
                prepared.training_data
            )
        )


        # Seasonality =================================
        seasonality_diagnostics = (
            SeasonalityAnalyzer().analyze_dataframe(
                prepared.training_data,
                season_length=forecast_config.season_length
            )
        )


        # =============================================
        # STAGE 3: BACKTESTING
        # =============================================

        self.notify(

            progress_callback,

            "backtesting",

            0.25,

            "Evaluating forecasting models."
        )

        backtesting = self.backtest_engine.run(

            historical_data=(
                prepared.historical_data
            ),

            forecast_config=forecast_config,

            backtest_config=backtest_config
        )

        # =============================================
        # STAGE 4: CHAMPION SELECTION
        # =============================================

        self.notify(

            progress_callback,

            "selection",

            0.60,

            "Selecting champion models."
        )

        selection = self.selector.select(

            model_summary=(
                backtesting.model_summary
            ),

            config=selection_config,

            expected_series=series_ids
        )

        champion_map = {}

        if not selection.champions.empty:

            champion_map = {

                record["unique_id"]: record

                for record in (

                    selection.champions
                    .to_dict("records")
                )
            }

        holdout_metric_records = []

        holdout_prediction_records = []

        future_prediction_records = []

        failure_records = []

        quality_warning_records = []

        status_records = []

        # =============================================
        # STAGE 5: EVALUATE AND FORECAST
        # =============================================

        for index, series_id in enumerate(
            series_ids
        ):

            progress = (

                0.65

                + 0.30

                * index / len(series_ids)
            )

            self.notify(

                progress_callback,

                "forecasting",

                progress,

                f"Processing series {series_id}."
            )

            champion = champion_map.get(
                series_id
            )

            if champion is None:

                status_records.append({

                    "unique_id": series_id,

                    "model": None,

                    "status": "unselected",

                    "holdout_success": False,

                    "future_success": False
                })

                continue

            model_name = champion["model"]

            training = self.get_series(

                prepared.training_data,

                series_id
            )

            holdout = self.get_series(

                prepared.holdout_data,

                series_id
            )

            historical = self.get_series(

                prepared.historical_data,

                series_id
            )

            future_dates = self.get_series(

                prepared.future_dates,

                series_id
            )

            holdout_success = False

            future_success = False

            holdout_record = None

            # =========================================
            # INDEPENDENT HOLDOUT
            # =========================================

            try:

                (
                    holdout_record,
                    predictions
                ) = self.evaluate_holdout(

                    series_id,

                    model_name,

                    training,

                    holdout,

                    forecast_config
                )

                holdout_metric_records.append(
                    holdout_record
                )

                holdout_prediction_records.extend(
                    predictions
                )

                holdout_success = True

            except Exception as error:

                failure_records.append({

                    "unique_id": series_id,

                    "model": model_name,

                    "stage": "holdout_evaluation",

                    "error_type": (
                        type(error).__name__
                    ),

                    "reason": str(error)
                })

            # =========================================
            # FULL HISTORY REFIT
            # =========================================

            try:

                (
                    predictions,
                    metadata
                ) = self.forecast_future(

                    series_id,

                    model_name,

                    historical,

                    future_dates,

                    forecast_config
                )

                future_prediction_records.extend(
                    predictions
                )

                future_success = True

            except Exception as error:

                failure_records.append({

                    "unique_id": series_id,

                    "model": model_name,

                    "stage": "future_forecasting",

                    "error_type": (
                        type(error).__name__
                    ),

                    "reason": str(error)
                })

            # =========================================
            # QUALITY WARNINGS
            # =========================================

            quality_warning_records.extend(

                self.generate_quality_warnings(

                    series_id,

                    champion,

                    holdout_record
                )
            )

            if (

                holdout_success

                and future_success

            ):

                status = "success"

            elif (

                holdout_success

                or future_success

            ):

                status = "partial_success"

            else:

                status = "failed"

            status_records.append({

                "unique_id": series_id,

                "model": model_name,

                "status": status,

                "holdout_success": (
                    holdout_success
                ),

                "future_success": (
                    future_success
                )
            })

        # =============================================
        # STAGE 6: CONSOLIDATE RESULTS
        # =============================================

        holdout_metrics = pd.DataFrame(
            holdout_metric_records
        )

        holdout_predictions = pd.DataFrame(
            holdout_prediction_records
        )

        future_forecasts = pd.DataFrame(
            future_prediction_records
        )

        series_status = pd.DataFrame(
            status_records
        )

        failures = pd.DataFrame(

            failure_records,

            columns=[

                "unique_id",

                "model",

                "stage",

                "error_type",

                "reason"
            ]
        )

        quality_warnings = pd.DataFrame(

            quality_warning_records,

            columns=[

                "unique_id",

                "model",

                "code",

                "message"
            ]
        )

        summary = self.build_summary(

            prepared,

            backtesting,

            selection,

            holdout_metrics,

            future_forecasts,

            series_status,

            failures,

            quality_warnings,

            time.perf_counter() - start
        )

        self.notify(

            progress_callback,

            "completed",

            1.0,

            "Forecasting pipeline completed."
        )

        return ForecastingResult(

            preprocessing=prepared,

            backtesting=backtesting,

            selection=selection,

            demand_diagnostics=(
                demand_diagnostics
            ),

            seasonality_diagnostics=(
                seasonality_diagnostics
            ),

            holdout_metrics=holdout_metrics,

            holdout_predictions=(
                holdout_predictions
            ),

            future_forecasts=future_forecasts,

            series_status=series_status,

            failures=failures,

            quality_warnings=quality_warnings,

            summary=summary
        )
