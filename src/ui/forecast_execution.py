
"""
Ask Himanshu â€” Forecasting execution interface.

Responsibilities:
- Execute validated forecasting experiments
- Display pipeline progress
- Manage execution state
- Prevent stale result usage
- Store results in the current session
- Handle execution failures
- Display preliminary execution summaries
"""

import hashlib
import logging
import threading
import time

from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from src.ui.safe_display import safe_dataframe

from src.forecasting.schemas import ForecastConfig

from src.forecasting.backtesting import BacktestConfig

from src.forecasting.selection import SelectionConfig

from src.forecasting.pipeline import (
    ForecastingPipeline,
    ForecastingResult,
)

from src.ui.components import (
    section_header,
    metric_cards,
    format_number,
)


logger = logging.getLogger(__name__)


# ==========================================================
# CONFIGURATION
# ==========================================================

MAX_CONCURRENT_FORECAST_RUNS = 1


EXECUTION_DEFAULTS = {
    "studio_execution_status": "idle",
    "studio_execution_error": None,
    "studio_execution_seconds": None,
    "studio_execution_timestamp": None,
    "studio_execution_fingerprint": None,
    "studio_execution_progress": [],
    "studio_forecast_result": None,
    "studio_forecast_run_count": 0,
}


STAGE_LABELS = {
    "preprocessing": "Dataset preprocessing",
    "diagnostics": "Demand and seasonality diagnostics",
    "backtesting": "Rolling-origin backtesting",
    "selection": "Champion model selection",
    "forecasting": "Holdout evaluation and future forecasts",
    "completed": "Pipeline completed",
}


# ==========================================================
# SHARED EXECUTION RESOURCE
# ==========================================================

@st.cache_resource(show_spinner=False)
def get_execution_lock():
    """
    Limit concurrent forecasting experiments
    within the current application process.

    Uploaded datasets and forecast results
    are not stored in this shared cache.
    """

    return threading.BoundedSemaphore(
        MAX_CONCURRENT_FORECAST_RUNS
    )


# ==========================================================
# SESSION STATE
# ==========================================================

def initialize_execution_state() -> None:
    """Initialize session-isolated execution state."""

    for key, value in EXECUTION_DEFAULTS.items():

        if key not in st.session_state:

            st.session_state[key] = (
                value.copy()
                if isinstance(value, list)
                else value
            )


def reset_execution_state() -> None:
    """Clear execution results without removing data."""

    for key, value in EXECUTION_DEFAULTS.items():

        if key == "studio_forecast_run_count":

            continue

        st.session_state[key] = (
            value.copy()
            if isinstance(value, list)
            else value
        )


def get_experiment_fingerprint(
    forecast_config: ForecastConfig,
    backtest_config: BacktestConfig,
    selection_config: SelectionConfig,
) -> str:
    """Identify the current forecasting experiment."""

    dataset_hash = st.session_state.get(
        "studio_dataset_hash"
    )

    payload = "|".join(
        [
            str(dataset_hash),
            forecast_config.model_dump_json(),
            repr(backtest_config),
            repr(selection_config),
        ]
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def get_current_result(
    fingerprint: str,
) -> ForecastingResult | None:
    """Return results only for the current experiment."""

    if (
        st.session_state.get(
            "studio_execution_fingerprint"
        )
        != fingerprint
    ):

        return None

    result = st.session_state.get(
        "studio_forecast_result"
    )

    if not isinstance(
        result,
        ForecastingResult,
    ):

        return None

    return result


# ==========================================================
# EXECUTION SUMMARY
# ==========================================================

def render_experiment_summary(
    dataframe: pd.DataFrame,
    forecast_config: ForecastConfig,
    backtest_config: BacktestConfig,
) -> None:
    """Display the experiment before execution."""

    if forecast_config.id_column is None:

        total_series = 1

    else:

        total_series = int(
            dataframe[
                forecast_config.id_column
            ].nunique(dropna=True)
        )

    maximum_runs = (
        total_series
        * len(forecast_config.models)
        * backtest_config.n_folds
    )

    metric_cards(
        [
            {
                "label": "Time series",
                "value": total_series,
            },
            {
                "label": "Candidate models",
                "value": len(
                    forecast_config.models
                ),
            },
            {
                "label": "Maximum backtest runs",
                "value": maximum_runs,
            },
            {
                "label": "Forecast horizon",
                "value": (
                    f"{forecast_config.horizon} periods"
                ),
            },
        ],
        columns=4,
    )

    with st.expander(
        "Review experiment parameters"
    ):

        st.markdown(
            "**Selected models**"
        )

        st.write(
            ", ".join(
                model.value
                for model in forecast_config.models
            )
        )

        st.markdown(
            "**Forecasting parameters**"
        )

        st.json(
            {
                "frequency":
                    forecast_config.frequency.value,
                "forecast_horizon":
                    forecast_config.horizon,
                "final_holdout":
                    forecast_config.holdout_periods,
                "season_length":
                    forecast_config.season_length,
                "ranking_metric":
                    forecast_config.ranking_metric.value,
                "validation_folds":
                    backtest_config.n_folds,
                "validation_horizon":
                    backtest_config.validation_horizon,
                "step_size":
                    backtest_config.step_size,
                "confidence_levels":
                    forecast_config.confidence_levels,
                "final_holdout_reserved":
                    backtest_config.reserve_final_holdout,
            }
        )

    st.caption(
        "The actual number of model executions "
        "depends on series history and model eligibility."
    )


# ==========================================================
# PIPELINE EXECUTION
# ==========================================================

def execute_forecasting_pipeline(
    dataframe: pd.DataFrame,
    forecast_config: ForecastConfig,
    backtest_config: BacktestConfig,
    selection_config: SelectionConfig,
    fingerprint: str,
) -> ForecastingResult | None:
    """Execute one validated forecasting experiment."""

    execution_lock = get_execution_lock()

    acquired = execution_lock.acquire(
        blocking=False
    )

    if not acquired:

        st.warning(
            "Another forecasting experiment is "
            "currently running. Please try again "
            "after it finishes."
        )

        return None

    started_at = time.perf_counter()

    progress_events = []

    progress_value = 0.0

    try:

        reset_execution_state()

        st.session_state[
            "studio_execution_status"
        ] = "running"

        st.session_state[
            "studio_execution_fingerprint"
        ] = fingerprint

        progress_bar = st.progress(
            0.0,
            text="Initializing forecasting pipeline...",
        )

        status_placeholder = st.empty()

        elapsed_placeholder = st.empty()

        with st.status(
            "Running forecasting experiment...",
            expanded=True,
        ) as execution_status:

            event_placeholder = st.empty()

            def progress_callback(
                stage: str,
                progress: float,
                message: str,
            ) -> None:
                """Receive progress from the backend."""

                nonlocal progress_value

                progress = max(
                    0.0,
                    min(1.0, float(progress)),
                )

                progress_value = max(
                    progress_value,
                    progress,
                )

                elapsed = (
                    time.perf_counter()
                    - started_at
                )

                stage_name = STAGE_LABELS.get(
                    stage,
                    str(stage)
                    .replace("_", " ")
                    .title(),
                )

                progress_bar.progress(
                    progress_value,
                    text=(
                        f"{progress_value:.0%} â€” "
                        f"{stage_name}"
                    ),
                )

                status_placeholder.caption(
                    message
                )

                elapsed_placeholder.caption(
                    f"Elapsed time: {elapsed:.2f} seconds"
                )

                progress_events.append(
                    {
                        "stage": stage,
                        "message": str(message),
                        "progress": progress_value,
                        "elapsed_seconds": elapsed,
                    }
                )

                st.session_state[
                    "studio_execution_progress"
                ] = progress_events.copy()

                with event_placeholder.container():

                    for event in progress_events[-8:]:

                        st.text(
                            f"[{event['elapsed_seconds']:.2f}s] "
                            f"{event['message']}"
                        )

            # Instantiate a fresh pipeline per execution.
            # The foundation model's existing internal
            # cache continues to reuse pretrained weights.

            pipeline = ForecastingPipeline()

            result = pipeline.run(
                data=dataframe.copy(deep=True),
                forecast_config=forecast_config,
                backtest_config=backtest_config,
                selection_config=selection_config,
                progress_callback=progress_callback,
            )

            if not isinstance(
                result,
                ForecastingResult,
            ):

                raise TypeError(
                    "Unexpected forecasting result type."
                )

            elapsed_seconds = (
                time.perf_counter()
                - started_at
            )

            backend_status = result.summary.get(
                "status",
                "unknown",
            )

            st.session_state[
                "studio_forecast_result"
            ] = result

            st.session_state[
                "studio_execution_status"
            ] = backend_status

            st.session_state[
                "studio_execution_seconds"
            ] = elapsed_seconds

            st.session_state[
                "studio_execution_timestamp"
            ] = datetime.now(
                timezone.utc
            ).isoformat()

            st.session_state[
                "studio_execution_fingerprint"
            ] = fingerprint

            st.session_state[
                "studio_forecast_run_count"
            ] += 1

            progress_bar.progress(
                1.0,
                text="Pipeline execution finished.",
            )

            elapsed_placeholder.caption(
                f"Total execution time: "
                f"{elapsed_seconds:.2f} seconds"
            )

            if backend_status == "success":

                execution_status.update(
                    label="Forecasting completed successfully",
                    state="complete",
                    expanded=False,
                )

            elif backend_status == "partial_success":

                execution_status.update(
                    label="Forecasting completed with issues",
                    state="complete",
                    expanded=True,
                )

            else:

                execution_status.update(
                    label="Forecasting did not complete successfully",
                    state="error",
                    expanded=True,
                )

            return result

    except Exception as error:

        elapsed_seconds = (
            time.perf_counter()
            - started_at
        )

        logger.error(
            "Forecast execution failed: %s",
            type(error).__name__,
        )

        st.session_state[
            "studio_execution_status"
        ] = "error"

        st.session_state[
            "studio_execution_error"
        ] = (
            "The forecasting pipeline could not "
            "complete this experiment."
        )

        st.session_state[
            "studio_execution_seconds"
        ] = elapsed_seconds

        st.session_state[
            "studio_forecast_result"
        ] = None

        st.session_state[
            "studio_execution_fingerprint"
        ] = fingerprint

        st.error(
            "Forecast execution failed. Review the "
            "dataset, preprocessing policies and "
            "model configuration before retrying."
        )

        st.caption(
            f"Error type: {type(error).__name__}"
        )

        return None

    finally:

        if (
            st.session_state.get(
                "studio_execution_status"
            )
            == "running"
        ):

            st.session_state[
                "studio_execution_status"
            ] = "interrupted"

        execution_lock.release()


# ==========================================================
# EXECUTION RESULT SUMMARY
# ==========================================================

def render_execution_summary(
    result: ForecastingResult,
) -> None:
    """Display preliminary forecasting results."""

    summary = result.summary

    status = summary.get(
        "status",
        "unknown",
    )

    st.subheader(
        "Execution summary"
    )

    if status == "success":

        st.success(
            "Forecasting experiment completed successfully."
        )

    elif status == "partial_success":

        st.warning(
            "Forecasting completed partially. "
            "Some time series or forecasting "
            "stages encountered issues."
        )

    else:

        st.error(
            "The forecasting experiment did not "
            "produce a fully successful result."
        )

    metric_cards(
        [
            {
                "label": "Total series",
                "value": summary.get(
                    "total_series", 0
                ),
            },
            {
                "label": "Selected champions",
                "value": summary.get(
                    "selected_series", 0
                ),
            },
            {
                "label": "Forecasted series",
                "value": summary.get(
                    "forecasted_series", 0
                ),
            },
            {
                "label": "Future predictions",
                "value": summary.get(
                    "future_prediction_rows", 0
                ),
            },
        ],
        columns=4,
    )

    metric_cards(
        [
            {
                "label": "Holdout WMAPE",
                "value": format_number(
                    summary.get(
                        "holdout_pooled_wmape"
                    ),
                    decimals=2,
                    suffix="%",
                ),
            },
            {
                "label": "Holdout MAE",
                "value": format_number(
                    summary.get(
                        "holdout_pooled_mae"
                    ),
                    decimals=2,
                ),
            },
            {
                "label": "Execution time",
                "value": format_number(
                    st.session_state.get(
                        "studio_execution_seconds"
                    ),
                    decimals=2,
                    suffix=" s",
                ),
            },
            {
                "label": "Quality warnings",
                "value": summary.get(
                    "quality_warning_count", 0
                ),
            },
        ],
        columns=4,
    )

    # ------------------------------------------------------
    # EXECUTION DETAILS
    # ------------------------------------------------------

    with st.expander(
        "Detailed execution statistics"
    ):

        st.json(summary)

    if not result.series_status.empty:

        with st.expander(
            "Time series execution status"
        ):

            safe_dataframe(
                result.series_status,
                use_container_width=True,
                hide_index=True,
            )

    if not result.quality_warnings.empty:

        with st.expander(
            f"Quality warnings "
            f"({len(result.quality_warnings)})"
        ):

            safe_dataframe(
                result.quality_warnings,
                use_container_width=True,
                hide_index=True,
            )

    if not result.failures.empty:

        with st.expander(
            f"Pipeline failures "
            f"({len(result.failures)})",
            expanded=True,
        ):

            safe_dataframe(
                result.failures[
                    [
                        column
                        for column in (
                            "unique_id",
                            "model",
                            "stage",
                            "error_type",
                        )
                        if column in result.failures.columns
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    if not result.backtesting.failures.empty:

        with st.expander(
            "Backtesting model failures"
        ):

            failures = result.backtesting.failures

            safe_dataframe(
                failures[
                    [
                        column
                        for column in (
                            "unique_id",
                            "fold_id",
                            "model",
                            "stage",
                            "error_type",
                        )
                        if column in failures.columns
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    # ------------------------------------------------------
    # CHAMPION PREVIEW
    # ------------------------------------------------------

    if not result.selection.champions.empty:

        st.markdown(
            "**Selected champion models**"
        )

        champions = (
            result.selection.champions
        )

        display_columns = [
            column
            for column in [
                "unique_id",
                "model",
                "selection_metric",
                "selection_score",
                "selection_aggregation",
                "fallback_used",
            ]
            if column in champions.columns
        ]

        safe_dataframe(
            champions[display_columns],
            use_container_width=True,
            hide_index=True,
        )

    # ------------------------------------------------------
    # FUTURE FORECAST PREVIEW
    # ------------------------------------------------------

    if not result.future_forecasts.empty:

        st.markdown(
            "**Future forecast preview**"
        )

        safe_dataframe(
            result.future_forecasts.head(20),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            f"Showing "
            f"{min(20, len(result.future_forecasts))} "
            f"of {len(result.future_forecasts):,} "
            "future predictions."
        )

    # ------------------------------------------------------
    # PROGRESS HISTORY
    # ------------------------------------------------------

    events = st.session_state.get(
        "studio_execution_progress",
        [],
    )

    if events:

        with st.expander(
            "Execution progress history"
        ):

            safe_dataframe(
                pd.DataFrame(events),
                use_container_width=True,
                hide_index=True,
            )


# ==========================================================
# MAIN EXECUTION INTERFACE
# ==========================================================

def render_forecast_execution(
    dataframe: pd.DataFrame,
    forecast_config: ForecastConfig,
    backtest_config: BacktestConfig,
    selection_config: SelectionConfig,
) -> ForecastingResult | None:
    """Render execution controls and return valid results."""

    initialize_execution_state()

    section_header(
        "5. Forecast execution",
        (
            "Execute the validated forecasting "
            "experiment and generate future forecasts."
        ),
    )

    fingerprint = get_experiment_fingerprint(
        forecast_config,
        backtest_config,
        selection_config,
    )

    previous_fingerprint = (
        st.session_state.get(
            "studio_execution_fingerprint"
        )
    )

    if previous_fingerprint != fingerprint:

        reset_execution_state()

    # Confirm the model configuration was validated.

    validated_fingerprint = (
        st.session_state.get(
            "studio_model_config_fingerprint"
        )
    )

    validation_report = st.session_state.get(
        "studio_model_validation_report"
    )

    if (
        validated_fingerprint != fingerprint
        or validation_report is None
        or not validation_report.is_valid
    ):

        st.warning(
            "Validate the complete forecasting "
            "experiment before execution."
        )

        return None

    render_experiment_summary(
        dataframe,
        forecast_config,
        backtest_config,
    )

    existing_result = get_current_result(
        fingerprint
    )

    if existing_result is not None:

        st.caption(
            "Results from the current validated "
            "experiment are available."
        )

    st.info(
        "Execution time depends on dataset size, "
        "selected models and validation folds. "
        "Foundation model initialization may "
        "increase the first-run execution time."
    )

    left, right = st.columns([3, 1])

    with left:

        run_clicked = st.button(
            (
                "Run forecasting pipeline"
                if existing_result is None
                else "Run experiment again"
            ),
            type="primary",
            use_container_width=True,
            icon=":material/play_arrow:",
            key="studio_run_forecast",
        )

    with right:

        st.button(
            "Clear results",
            use_container_width=True,
            icon=":material/delete:",
            disabled=(
                existing_result is None
                and st.session_state.get(
                    "studio_execution_status"
                ) == "idle"
            ),
            on_click=reset_execution_state,
            key="studio_clear_results",
        )

    if run_clicked:

        execute_forecasting_pipeline(
            dataframe=dataframe,
            forecast_config=forecast_config,
            backtest_config=backtest_config,
            selection_config=selection_config,
            fingerprint=fingerprint,
        )

    result = get_current_result(
        fingerprint
    )

    if result is not None:

        st.divider()

        render_execution_summary(result)

        return result

    execution_status = st.session_state.get(
        "studio_execution_status"
    )

    if execution_status == "error":

        st.warning(
            "The previous execution failed. "
            "You can revise the configuration "
            "or retry the experiment."
        )

    elif execution_status == "interrupted":

        st.warning(
            "The previous execution was interrupted."
        )

    return None

