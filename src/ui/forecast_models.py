
"""
Ask Himanshu â€” Forecasting model configuration.

Responsibilities:
- Forecasting model selection
- Model catalog presentation
- Prediction interval configuration
- Rolling-origin backtesting configuration
- Champion selection policies
- Computational workload estimation
- Final configuration validation
"""

import hashlib
import logging

import pandas as pd
import streamlit as st
from src.ui.safe_display import safe_dataframe

from src.forecasting.schemas import (
    ForecastConfig,
    ModelName,
)

from src.forecasting.registry import (
    ModelRegistry,
)

from src.forecasting.backtesting import (
    BacktestConfig,
    BacktestMode,
)

from src.forecasting.selection import (
    SelectionConfig,
    SelectionAggregation,
)

from src.forecasting.validation import (
    ForecastDataValidator,
)

from src.ui.components import (
    section_header,
    metric_cards,
)


logger = logging.getLogger(__name__)


# ==========================================================
# CONFIGURATION
# ==========================================================

MAX_MODEL_RUNS = 1000

DEFAULT_MODELS = [
    ModelName.NAIVE,
    ModelName.SEASONAL_NAIVE,
    ModelName.RECURSIVE_6MA,
    ModelName.AUTO_ETS,
]

CATEGORY_LABELS = {
    "baseline": "Baseline models",
    "statistical": "Statistical models",
    "foundation": "Foundation models",
}

AGGREGATION_LABELS = {
    SelectionAggregation.MEAN_FOLD:
        "Mean of validation fold metrics",

    SelectionAggregation.POOLED:
        "Pooled validation metrics",
}


# ==========================================================
# STATE MANAGEMENT
# ==========================================================

def invalidate_model_configuration() -> None:
    """Clear final configuration and stale results."""

    for key in (
        "studio_final_forecast_config",
        "studio_backtest_config",
        "studio_selection_config",
        "studio_model_validation_report",
        "studio_model_config_fingerprint",
        "studio_forecast_result",
    ):

        st.session_state[key] = None


def configuration_fingerprint(
    forecast_config,
    backtest_config,
    selection_config,
) -> str:
    """Fingerprint the complete forecasting experiment."""

    payload = "|".join(
        [
            str(
                st.session_state.get(
                    "studio_dataset_hash"
                )
            ),
            forecast_config.model_dump_json(),
            repr(backtest_config),
            repr(selection_config),
        ]
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def select_models(
    prefix: str,
    available_models: list,
    selected_models: list,
) -> None:
    """Update model selection widget states."""

    selected = set(selected_models)

    for model in available_models:

        st.session_state[
            f"{prefix}_model_{model.value}"
        ] = model in selected


# ==========================================================
# HISTORY ESTIMATION
# ==========================================================

def estimate_history(
    dataframe: pd.DataFrame,
    config: ForecastConfig,
) -> dict:
    """Estimate regularized history length per series."""

    if config.id_column is None:

        groups = [
            ("series_1", dataframe)
        ]

    else:

        groups = dataframe.groupby(
            config.id_column,
            sort=False,
            dropna=True,
        )

    history_lengths = {}

    for series_id, group in groups:

        dates = pd.to_datetime(
            group[config.date_column],
            errors="coerce",
        ).dropna()

        if dates.empty:

            continue

        periods = pd.date_range(
            start=dates.min(),
            end=dates.max(),
            freq=config.frequency.value,
        )

        history_lengths[str(series_id)] = len(
            periods
        )

    return history_lengths


def estimate_workload(
    history_lengths: dict,
    forecast_config: ForecastConfig,
    backtest_config: BacktestConfig,
) -> dict:
    """Estimate planned runs and earliest training size."""

    validation_horizon = (
        backtest_config.validation_horizon
        or forecast_config.horizon
    )

    step_size = (
        backtest_config.step_size
        or validation_horizon
    )

    records = []

    for series_id, total_periods in (
        history_lengths.items()
    ):

        selection_periods = (
            total_periods
            - forecast_config.holdout_periods
        )

        first_training_periods = (
            selection_periods
            - validation_horizon
            - (
                backtest_config.n_folds - 1
            ) * step_size
        )

        eligible = (
            first_training_periods
            >= backtest_config.minimum_training_periods
        )

        records.append(
            {
                "Series": series_id,
                "Historical periods": total_periods,
                "Selection periods": selection_periods,
                "Earliest training periods":
                    first_training_periods,
                "Final holdout":
                    forecast_config.holdout_periods,
                "Backtesting feasible": eligible,
            }
        )

    eligible_series = sum(
        row["Backtesting feasible"]
        for row in records
    )

    planned_runs = (
        eligible_series
        * len(forecast_config.models)
        * backtest_config.n_folds
    )

    return {
        "total_series": len(history_lengths),
        "eligible_series": eligible_series,
        "ineligible_series": (
            len(history_lengths)
            - eligible_series
        ),
        "planned_runs": planned_runs,
        "maximum_final_runs": (
            eligible_series * 2
        ),
        "history_report": pd.DataFrame(
            records
        ),
    }


# ==========================================================
# MODEL SELECTION
# ==========================================================

def render_model_selection(
    base_config: ForecastConfig,
    prefix: str,
) -> list[ModelName]:
    """Render the available forecasting model catalog."""

    registry = ModelRegistry()

    specs = registry.list_models(
        available_only=True
    )

    available_models = [
        spec.name for spec in specs
    ]

    catalog = registry.get_model_catalog(
        base_config,
        available_only=True,
    )

    catalog_lookup = {
        ModelName(item["name"]): item
        for item in catalog
    }

    for model in available_models:

        key = f"{prefix}_model_{model.value}"

        if key not in st.session_state:

            st.session_state[key] = (
                model in DEFAULT_MODELS
            )

    st.subheader("Forecasting models")

    st.caption(
        "Select candidate models to evaluate "
        "for each time series."
    )

    left, middle, right = st.columns(3)

    with left:

        st.button(
            "Select all models",
            use_container_width=True,
            key=f"{prefix}_all",
            on_click=select_models,
            args=(
                prefix,
                available_models,
                available_models,
            ),
        )

    with middle:

        st.button(
            "Recommended defaults",
            use_container_width=True,
            key=f"{prefix}_defaults",
            on_click=select_models,
            args=(
                prefix,
                available_models,
                DEFAULT_MODELS,
            ),
        )

    with right:

        st.button(
            "Clear selection",
            use_container_width=True,
            key=f"{prefix}_clear",
            on_click=select_models,
            args=(
                prefix,
                available_models,
                [],
            ),
        )

    selected_models = []

    for category, label in (
        CATEGORY_LABELS.items()
    ):

        category_specs = [
            spec
            for spec in specs
            if spec.category == category
        ]

        if not category_specs:

            continue

        st.markdown(f"**{label}**")

        columns = st.columns(2)

        for index, spec in enumerate(
            category_specs
        ):

            details = catalog_lookup[
                spec.name
            ]

            with columns[index % 2]:

                with st.container(
                    border=True
                ):

                    selected = st.checkbox(
                        spec.display_name,
                        key=(
                            f"{prefix}_model_"
                            f"{spec.name.value}"
                        ),
                    )

                    st.caption(
                        spec.description
                    )

                    minimum_history = details.get(
                        "minimum_history"
                    )

                    if minimum_history is not None:

                        st.caption(
                            "Minimum history: "
                            f"{minimum_history} periods"
                        )

                    if spec.recommended_for:

                        st.caption(
                            "Suitable for: "
                            + ", ".join(
                                spec.recommended_for
                            )
                        )

                    if spec.supports_intervals:

                        st.caption(
                            "Supports prediction intervals"
                        )

                    if (
                        spec.name
                        == ModelName.CHRONOS_BOLT_TINY
                    ):

                        st.caption(
                            "CPU foundation model. "
                            "Maximum prediction horizon: "
                            "64 periods."
                        )

                    if selected:

                        selected_models.append(
                            spec.name
                        )

    if not selected_models:

        st.warning(
            "Select at least one forecasting model."
        )

    if (
        ModelName.CHRONOS_BOLT_TINY
        in selected_models
    ):

        st.info(
            "Chronos-Bolt Tiny loads its pretrained "
            "weights on first use. The initial run "
            "may take longer than subsequent runs."
        )

    return selected_models


# ==========================================================
# PREDICTION INTERVALS
# ==========================================================

def render_interval_configuration(
    selected_models: list,
    prefix: str,
) -> list[int]:
    """Configure supported prediction intervals."""

    st.subheader("Prediction intervals")

    if (
        ModelName.CHRONOS_BOLT_TINY
        not in selected_models
    ):

        st.caption(
            "The selected models currently provide "
            "point forecasts only."
        )

        return []

    enabled = st.checkbox(
        "Generate prediction intervals",
        value=True,
        key=f"{prefix}_interval_enabled",
    )

    if not enabled:

        return []

    confidence_levels = st.multiselect(
        "Confidence levels",
        options=[50, 60, 70, 80],
        default=[80],
        format_func=lambda value: (
            f"{value}%"
        ),
        key=f"{prefix}_confidence_levels",
    )

    st.caption(
        "The current Chronos-Bolt implementation "
        "supports intervals up to 80%. These are "
        "model-based prediction intervals, not "
        "guaranteed coverage levels."
    )

    return sorted(
        confidence_levels
    )


# ==========================================================
# BACKTESTING CONFIGURATION
# ==========================================================

def render_backtest_configuration(
    base_config: ForecastConfig,
    prefix: str,
) -> BacktestConfig:
    """Render rolling-origin backtesting parameters."""

    st.subheader(
        "Rolling-origin backtesting"
    )

    st.caption(
        "Models are evaluated across expanding "
        "historical training windows. The final "
        "holdout is reserved for independent "
        "champion evaluation."
    )

    left, right = st.columns(2)

    with left:

        n_folds = st.number_input(
            "Number of validation folds",
            min_value=1,
            max_value=10,
            value=3,
            step=1,
            key=f"{prefix}_folds",
        )

        validation_horizon = st.number_input(
            "Validation horizon",
            min_value=1,
            max_value=365,
            value=int(base_config.horizon),
            step=1,
            key=f"{prefix}_validation_horizon",
        )

    with right:

        step_size = st.number_input(
            "Step size between folds",
            min_value=1,
            max_value=365,
            value=int(base_config.horizon),
            step=1,
            key=f"{prefix}_step_size",
        )

        minimum_training_periods = st.number_input(
            "Minimum training periods",
            min_value=1,
            max_value=10000,
            value=12,
            step=1,
            key=f"{prefix}_minimum_training",
        )

    if step_size < validation_horizon:

        st.warning(
            "Validation windows overlap. Some "
            "actual observations may contribute "
            "to multiple fold metrics."
        )

    st.caption(
        "Final holdout reservation: Enabled"
    )

    return BacktestConfig(
        mode=BacktestMode.ROLLING_ORIGIN,
        n_folds=int(n_folds),
        validation_horizon=int(
            validation_horizon
        ),
        step_size=int(step_size),
        minimum_training_periods=int(
            minimum_training_periods
        ),
        reserve_final_holdout=True,
        max_model_runs=MAX_MODEL_RUNS,
    )


# ==========================================================
# CHAMPION SELECTION
# ==========================================================

def render_selection_configuration(
    base_config: ForecastConfig,
    prefix: str,
) -> SelectionConfig:
    """Configure champion selection methodology."""

    st.subheader(
        "Champion selection"
    )

    left, right = st.columns(2)

    with left:

        aggregation = st.selectbox(
            "Ranking aggregation",
            options=list(
                AGGREGATION_LABELS
            ),
            format_func=lambda value: (
                AGGREGATION_LABELS[value]
            ),
            key=f"{prefix}_aggregation",
        )

    with right:

        enable_fallback = st.checkbox(
            "Enable metric fallback",
            value=True,
            key=f"{prefix}_metric_fallback",
            help=(
                "Allows a common alternative "
                "ranking metric when the requested "
                "metric is undefined."
            ),
        )

    st.caption(
        "Requested ranking metric: "
        + base_config.ranking_metric.value.upper()
    )

    if (
        aggregation
        == SelectionAggregation.POOLED
        and base_config.ranking_metric.value.lower()
        not in {"mae", "wmape", "rmse"}
    ):

        st.warning(
            "Pooled aggregation is directly "
            "supported for MAE, WMAPE and RMSE. "
            "Other metrics may require fallback."
        )

    st.caption(
        "One champion is selected per time series. "
        "Only models with complete comparable "
        "validation results are eligible."
    )

    return SelectionConfig(
        aggregation=aggregation,
        enable_metric_fallback=enable_fallback,
        tie_tolerance=1e-8,
    )


# ==========================================================
# WORKLOAD REPORT
# ==========================================================

def render_workload_report(
    workload: dict,
    forecast_config: ForecastConfig,
    backtest_config: BacktestConfig,
) -> None:
    """Display estimated forecasting workload."""

    st.subheader(
        "Estimated computational workload"
    )

    metric_cards(
        [
            {
                "label": "Time series",
                "value": workload["total_series"],
            },
            {
                "label": "Candidate models",
                "value": len(
                    forecast_config.models
                ),
            },
            {
                "label": "Validation folds",
                "value": backtest_config.n_folds,
            },
            {
                "label": "Planned backtest runs",
                "value": workload["planned_runs"],
            },
        ],
        columns=4,
    )

    st.caption(
        "Maximum additional champion evaluations "
        "and final refits: "
        f"{workload['maximum_final_runs']}"
    )

    if workload["ineligible_series"]:

        st.warning(
            f"{workload['ineligible_series']} "
            "series have insufficient history "
            "for the requested backtesting windows."
        )

    if workload["planned_runs"] > MAX_MODEL_RUNS:

        st.error(
            "The estimated workload exceeds "
            f"the limit of {MAX_MODEL_RUNS:,} "
            "backtesting runs."
        )

    with st.expander(
        "Per-series history assessment"
    ):

        safe_dataframe(
            workload["history_report"],
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "This estimate does not account for "
        "individual model eligibility, numerical "
        "failures or missing validation actuals."
    )


# ==========================================================
# MAIN MODEL CONFIGURATION
# ==========================================================

def render_forecast_models(
    dataframe: pd.DataFrame,
    base_config: ForecastConfig,
) -> tuple | None:
    """Render and validate the complete experiment."""

    section_header(
        "4. Model selection and backtesting",
        (
            "Configure candidate models, validation "
            "windows and champion selection."
        ),
    )

    dataset_hash = str(
        st.session_state.get(
            "studio_dataset_hash",
            "unknown",
        )
    )

    base_fingerprint = hashlib.sha256(
        base_config.model_dump_json().encode(
            "utf-8"
        )
    ).hexdigest()

    prefix = (
        f"studio_models_{dataset_hash[:12]}_"
        f"{base_fingerprint[:12]}"
    )

    selected_models = render_model_selection(
        base_config,
        prefix,
    )

    st.divider()

    confidence_levels = (
        render_interval_configuration(
            selected_models,
            prefix,
        )
    )

    st.divider()

    backtest_config = (
        render_backtest_configuration(
            base_config,
            prefix,
        )
    )

    st.divider()

    selection_config = (
        render_selection_configuration(
            base_config,
            prefix,
        )
    )

    if not selected_models:

        invalidate_model_configuration()

        return None

    # Reconstruct using Pydantic validation.
    # model_copy(update=...) would bypass validation.

    try:

        config_payload = (
            base_config.model_dump()
        )

        config_payload.update(
            {
                "models": selected_models,
                "confidence_levels":
                    confidence_levels,
            }
        )

        final_config = ForecastConfig(
            **config_payload
        )

    except Exception as error:

        invalidate_model_configuration()

        st.error(
            f"Invalid model configuration: {error}"
        )

        return None

    fingerprint = configuration_fingerprint(
        final_config,
        backtest_config,
        selection_config,
    )

    if (
        st.session_state.get(
            "studio_model_config_fingerprint"
        )
        != fingerprint
    ):

        invalidate_model_configuration()

    blocking_errors = []

    # Chronos supports a maximum of 64 periods
    # for all forecasting stages.

    if (
        ModelName.CHRONOS_BOLT_TINY
        in selected_models
    ):

        if max(
            final_config.horizon,
            final_config.holdout_periods,
            backtest_config.validation_horizon,
        ) > 64:

            blocking_errors.append(
                "Chronos-Bolt Tiny supports a "
                "maximum horizon of 64 periods. "
                "Reduce the forecast, holdout "
                "or validation horizon, or "
                "deselect Chronos."
            )

    try:

        history_lengths = estimate_history(
            dataframe,
            final_config,
        )

        workload = estimate_workload(
            history_lengths,
            final_config,
            backtest_config,
        )

    except Exception as error:

        invalidate_model_configuration()

        logger.error(
            "Workload estimation failed: %s",
            type(error).__name__,
        )

        st.error(
            "Unable to estimate historical "
            "training windows."
        )

        return None

    st.divider()

    render_workload_report(
        workload,
        final_config,
        backtest_config,
    )

    if workload["eligible_series"] == 0:

        blocking_errors.append(
            "No time series has sufficient "
            "history for the requested folds."
        )

    if (
        workload["planned_runs"]
        > MAX_MODEL_RUNS
    ):

        blocking_errors.append(
            "Reduce the number of models, "
            "series or validation folds."
        )

    if blocking_errors:

        invalidate_model_configuration()

        for message in blocking_errors:

            st.error(message)

        return None

    # ------------------------------------------------------
    # FINAL VALIDATION
    # ------------------------------------------------------

    st.divider()

    st.subheader(
        "Validate forecasting experiment"
    )

    with st.expander(
        "Complete experiment configuration"
    ):

        st.markdown(
            "**Forecast configuration**"
        )

        st.json(
            final_config.model_dump(
                mode="json"
            )
        )

        st.markdown(
            "**Backtesting configuration**"
        )

        st.json(
            {
                "mode":
                    backtest_config.mode.value,
                "n_folds":
                    backtest_config.n_folds,
                "validation_horizon":
                    backtest_config.validation_horizon,
                "step_size":
                    backtest_config.step_size,
                "minimum_training_periods":
                    backtest_config.minimum_training_periods,
                "reserve_final_holdout":
                    backtest_config.reserve_final_holdout,
                "max_model_runs":
                    backtest_config.max_model_runs,
            }
        )

        st.markdown(
            "**Champion selection configuration**"
        )

        st.json(
            {
                "aggregation":
                    selection_config.aggregation.value,
                "enable_metric_fallback":
                    selection_config.enable_metric_fallback,
                "tie_tolerance":
                    selection_config.tie_tolerance,
            }
        )

    if st.button(
        "Validate forecasting experiment",
        type="primary",
        use_container_width=True,
        icon=":material/fact_check:",
        key=f"{prefix}_validate_experiment",
    ):

        invalidate_model_configuration()

        try:

            with st.spinner(
                "Validating selected models "
                "and forecasting configuration..."
            ):

                validator = ForecastDataValidator()

                report = validator.validate(
                    dataframe,
                    final_config,
                )

            st.session_state[
                "studio_model_validation_report"
            ] = report

            st.session_state[
                "studio_model_config_fingerprint"
            ] = fingerprint

            if report.is_valid:

                st.session_state[
                    "studio_final_forecast_config"
                ] = final_config

                st.session_state[
                    "studio_backtest_config"
                ] = backtest_config

                st.session_state[
                    "studio_selection_config"
                ] = selection_config

        except Exception as error:

            logger.error(
                "Experiment validation failed: %s",
                type(error).__name__,
            )

            st.error(
                "Unable to validate the "
                "forecasting experiment."
            )

            return None

    report = st.session_state.get(
        "studio_model_validation_report"
    )

    if report is None:

        st.info(
            "Validate the complete experiment "
            "before proceeding to execution."
        )

        return None

    for issue in report.errors:

        st.error(
            f"{issue.code}: {issue.message}"
        )

    for issue in report.warnings:

        st.warning(
            f"{issue.code}: {issue.message}"
        )

    if not report.is_valid:

        return None

    st.success(
        "Forecasting experiment validated "
        "successfully."
    )

    return (
        final_config,
        backtest_config,
        selection_config,
    )

