
"""
Forecast configuration interface for Ask Himanshu.

Responsibilities:
- Dataset column mapping
- Forecast frequency and horizon
- Season length configuration
- Preprocessing policies
- ForecastConfig construction
- Backend dataset validation
- Configuration state management
"""

import hashlib
import logging

import pandas as pd
import streamlit as st

from src.forecasting.schemas import (
    ForecastConfig,
    Frequency,
    RankingMetric,
    ModelName,
    MissingStrategy,
    DuplicateStrategy,
    DEFAULT_SEASON_LENGTHS,
)

from src.forecasting.validation import (
    ForecastDataValidator,
)

from src.ui.components import (
    metric_cards,
    section_header,
)


logger = logging.getLogger(__name__)


FREQUENCY_LABELS = {
    Frequency.DAILY: "Daily",
    Frequency.WEEKLY: "Weekly (Monday)",
    Frequency.MONTHLY: "Monthly",
    Frequency.QUARTERLY: "Quarterly",
    Frequency.YEARLY: "Yearly",
}


MISSING_LABELS = {
    MissingStrategy.ERROR: "Raise validation error",
    MissingStrategy.ZERO: "Fill with zero",
    MissingStrategy.FORWARD_FILL: "Forward fill",
    MissingStrategy.INTERPOLATE: "Linear interpolation",
}


DUPLICATE_LABELS = {
    DuplicateStrategy.ERROR: "Raise validation error",
    DuplicateStrategy.SUM: "Aggregate using sum",
    DuplicateStrategy.MEAN: "Aggregate using mean",
}


DEFAULT_MODELS = [
    ModelName.NAIVE,
    ModelName.SEASONAL_NAIVE,
    ModelName.RECURSIVE_6MA,
    ModelName.AUTO_ETS,
]


# ==========================================================
# COLUMN DETECTION
# ==========================================================

def suggest_column(
    columns: list[str],
    candidates: list[str],
) -> str | None:
    """Find a column using case-insensitive exact matching."""

    lookup = {
        str(column).strip().lower(): column
        for column in columns
    }

    for candidate in candidates:

        if candidate.lower() in lookup:

            return lookup[candidate.lower()]

    return None


def suggest_date_column(
    dataframe: pd.DataFrame,
) -> str:
    """Suggest a likely date column."""

    columns = dataframe.columns.tolist()

    preferred = suggest_column(
        columns,
        [
            "date",
            "ds",
            "timestamp",
            "datetime",
            "period",
            "month",
            "week",
            "order_date",
            "transaction_date",
        ],
    )

    if preferred is not None:

        return preferred

    for column in columns:

        if pd.api.types.is_datetime64_any_dtype(
            dataframe[column]
        ):

            return column

    return columns[0]


def suggest_target_column(
    dataframe: pd.DataFrame,
    date_column: str,
) -> str | None:
    """Suggest a likely forecasting target."""

    columns = [
        column
        for column in dataframe.columns
        if column != date_column
    ]

    preferred = suggest_column(
        columns,
        [
            "demand",
            "target",
            "y",
            "sales",
            "quantity",
            "volume",
            "units",
            "value",
        ],
    )

    if preferred is not None:

        return preferred

    numeric_columns = [
        column
        for column in columns
        if pd.api.types.is_numeric_dtype(
            dataframe[column]
        )
    ]

    if numeric_columns:

        return numeric_columns[0]

    return columns[0] if columns else None


def suggest_id_column(
    dataframe: pd.DataFrame,
    excluded_columns: list[str],
) -> str | None:
    """Suggest an optional time series identifier."""

    columns = [
        column
        for column in dataframe.columns
        if column not in excluded_columns
    ]

    return suggest_column(
        columns,
        [
            "unique_id",
            "sku",
            "sku_id",
            "product_id",
            "item_id",
            "series_id",
            "location_id",
            "warehouse_id",
            "id",
        ],
    )


# ==========================================================
# FREQUENCY DETECTION
# ==========================================================

def suggest_frequency(
    dataframe: pd.DataFrame,
    date_column: str,
    id_column: str | None,
) -> Frequency:
    """Suggest frequency from observed date spacing."""

    try:

        if id_column is not None:

            sample = next(
                iter(
                    dataframe.groupby(
                        id_column,
                        sort=False,
                        dropna=True,
                    )
                )
            )[1]

        else:

            sample = dataframe

        if pd.api.types.is_numeric_dtype(
            sample[date_column]
        ):

            return Frequency.MONTHLY

        dates = (
            pd.to_datetime(
                sample[date_column],
                errors="coerce",
            )
            .dropna()
            .drop_duplicates()
            .sort_values()
        )

        if len(dates) < 3:

            return Frequency.MONTHLY

        inferred = pd.infer_freq(dates)

        if inferred:

            inferred = inferred.upper()

            if inferred == "D":

                return Frequency.DAILY

            if inferred.startswith("W"):

                return Frequency.WEEKLY

            if inferred in {
                "M",
                "MS",
                "ME",
            }:

                return Frequency.MONTHLY

            if inferred.startswith(
                ("Q", "QE", "QS")
            ):

                return Frequency.QUARTERLY

            if inferred.startswith(
                ("A", "Y", "YE", "YS", "AS")
            ):

                return Frequency.YEARLY

        differences = (
            dates.diff()
            .dropna()
            .dt.total_seconds()
            / 86400
        )

        median_days = float(
            differences.median()
        )

        if 0.9 <= median_days <= 1.1:

            return Frequency.DAILY

        if 6 <= median_days <= 8:

            return Frequency.WEEKLY

        if 27 <= median_days <= 32:

            return Frequency.MONTHLY

        if 85 <= median_days <= 95:

            return Frequency.QUARTERLY

        if 360 <= median_days <= 370:

            return Frequency.YEARLY

    except Exception:

        pass

    return Frequency.MONTHLY


# ==========================================================
# CONFIGURATION STATE
# ==========================================================

def configuration_fingerprint(
    config: ForecastConfig,
) -> str:
    """Generate a deterministic configuration identifier."""

    payload = config.model_dump_json()

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def invalidate_execution_results() -> None:
    """Invalidate results when configuration changes."""

    for key in (
        "studio_forecast_result",
        "studio_backtest_config",
        "studio_selection_config",
    ):

        st.session_state[key] = None


def clear_validation_state() -> None:
    """Clear previously validated configuration."""

    st.session_state[
        "studio_validation_report"
    ] = None

    st.session_state[
        "studio_validation_fingerprint"
    ] = None

    st.session_state[
        "studio_validation_dataset_hash"
    ] = None


def save_configuration(
    config: ForecastConfig,
) -> None:
    """Save the current forecasting configuration."""

    new_fingerprint = configuration_fingerprint(
        config
    )

    previous_config = st.session_state.get(
        "studio_forecast_config"
    )

    previous_fingerprint = (
        configuration_fingerprint(previous_config)
        if isinstance(
            previous_config,
            ForecastConfig,
        )
        else None
    )

    if new_fingerprint != previous_fingerprint:

        invalidate_execution_results()

        clear_validation_state()

    st.session_state[
        "studio_forecast_config"
    ] = config


# ==========================================================
# VALIDATION REPORT
# ==========================================================

def render_validation_report(
    report,
) -> None:
    """Display backend validation results."""

    if report.is_valid:

        st.success(
            "Dataset validation passed."
        )

    else:

        st.error(
            "Dataset validation failed. "
            "Resolve the following issues "
            "before running forecasting."
        )

    metric_cards(
        [
            {
                "label": "Validation errors",
                "value": len(report.errors),
            },
            {
                "label": "Validation warnings",
                "value": len(report.warnings),
            },
            {
                "label": "Validation status",
                "value": (
                    "Passed"
                    if report.is_valid
                    else "Failed"
                ),
            },
        ],
        columns=3,
    )

    for issue in report.errors:

        st.error(
            f"{issue.code}: {issue.message}"
        )

    for issue in report.warnings:

        st.warning(
            f"{issue.code}: {issue.message}"
        )

    if report.summary:

        with st.expander(
            "Detailed validation summary"
        ):

            st.json(report.summary)

    if report.model_eligibility:

        with st.expander(
            "Preliminary model eligibility"
        ):

            st.json(
                report.model_eligibility
            )

        st.caption(
            "Final model eligibility is evaluated "
            "again during preprocessing and "
            "backtesting."
        )


# ==========================================================
# MAIN CONFIGURATION INTERFACE
# ==========================================================

def render_forecast_configuration(
    dataframe: pd.DataFrame,
) -> ForecastConfig | None:
    """Render configuration and return a validated config."""

    section_header(
        "3. Forecast configuration",
        (
            "Configure column mapping, forecasting "
            "parameters and preprocessing policies."
        ),
    )

    columns = dataframe.columns.tolist()

    if len(columns) < 2:

        st.error(
            "At least two columns are required: "
            "a date column and a target column."
        )

        return None

    dataset_hash = st.session_state.get(
        "studio_dataset_hash",
        "unknown",
    ) or "unknown"

    prefix = f"forecast_cfg_{dataset_hash[:16]}"

    # ------------------------------------------------------
    # COLUMN MAPPING
    # ------------------------------------------------------

    st.subheader("Column mapping")

    left, middle, right = st.columns(3)

    default_date = suggest_date_column(
        dataframe
    )

    with left:

        date_column = st.selectbox(
            "Date column",
            options=columns,
            index=columns.index(default_date),
            key=f"{prefix}_date",
        )

    target_options = [
        column
        for column in columns
        if column != date_column
    ]

    default_target = suggest_target_column(
        dataframe,
        date_column,
    )

    mapping_key = hashlib.sha256(
        date_column.encode("utf-8")
    ).hexdigest()[:10]

    with middle:

        target_column = st.selectbox(
            "Target column",
            options=target_options,
            index=(
                target_options.index(default_target)
                if default_target in target_options
                else 0
            ),
            key=f"{prefix}_target_{mapping_key}",
        )

    id_options = [
        None,
        *[
            column
            for column in columns
            if column not in {
                date_column,
                target_column,
            }
        ],
    ]

    default_id = suggest_id_column(
        dataframe,
        [
            date_column,
            target_column,
        ],
    )

    id_mapping_key = hashlib.sha256(
        repr(
            (date_column, target_column)
        ).encode("utf-8")
    ).hexdigest()[:10]

    with right:

        id_column = st.selectbox(
            "Series identifier",
            options=id_options,
            index=id_options.index(default_id),
            format_func=lambda value: (
                "Single time series"
                if value is None
                else value
            ),
            key=f"{prefix}_id_{id_mapping_key}",
        )

    if id_column is None:

        series_count = 1

    else:

        series_count = int(
            dataframe[id_column].nunique(
                dropna=True
            )
        )

    st.caption(
        f"Detected time series: {series_count:,}"
    )

    # ------------------------------------------------------
    # FORECAST PARAMETERS
    # ------------------------------------------------------

    st.divider()

    st.subheader("Forecast parameters")

    default_frequency = suggest_frequency(
        dataframe,
        date_column,
        id_column,
    )

    frequencies = list(FREQUENCY_LABELS)

    left, middle, right = st.columns(3)

    with left:

        frequency = st.selectbox(
            "Forecast frequency",
            options=frequencies,
            index=frequencies.index(
                default_frequency
            ),
            format_func=lambda value: (
                FREQUENCY_LABELS[value]
            ),
            key=f"{prefix}_frequency_{id_mapping_key}",
        )

    with middle:

        horizon = st.number_input(
            "Forecast horizon",
            min_value=1,
            max_value=365,
            value=6,
            step=1,
            help=(
                "Number of future periods "
                "to forecast."
            ),
            key=f"{prefix}_horizon",
        )

    with right:

        holdout_periods = st.number_input(
            "Final holdout periods",
            min_value=1,
            max_value=365,
            value=6,
            step=1,
            help=(
                "Recent observations reserved "
                "for independent evaluation."
            ),
            key=f"{prefix}_holdout",
        )

    left, middle, right = st.columns(3)

    with left:

        season_length = st.number_input(
            "Season length",
            min_value=1,
            max_value=366,
            value=int(
                DEFAULT_SEASON_LENGTHS[frequency]
            ),
            step=1,
            help=(
                "Number of observations "
                "in one seasonal cycle."
            ),
            key=(
                f"{prefix}_season_"
                f"{frequency.value}"
            ),
        )

    with middle:

        metrics = list(RankingMetric)

        ranking_metric = st.selectbox(
            "Ranking metric",
            options=metrics,
            index=metrics.index(
                RankingMetric.WMAPE
            ),
            format_func=lambda value: (
                value.value.upper()
            ),
            key=f"{prefix}_metric",
        )

    with right:

        max_series = st.number_input(
            "Maximum time series",
            min_value=1,
            max_value=20,
            value=20,
            step=1,
            help=(
                "Resource limit for the "
                "current forecasting experiment."
            ),
            key=f"{prefix}_max_series",
        )

    st.caption(
        "Frequency detection is a suggestion. "
        "Confirm that timestamps follow the "
        "selected frequency and calendar alignment."
    )

    # ------------------------------------------------------
    # PREPROCESSING POLICIES
    # ------------------------------------------------------

    st.divider()

    st.subheader("Preprocessing policies")

    left, right = st.columns(2)

    with left:

        missing_strategy = st.selectbox(
            "Missing target values and periods",
            options=list(MISSING_LABELS),
            format_func=lambda value: (
                MISSING_LABELS[value]
            ),
            key=f"{prefix}_missing",
        )

    with right:

        duplicate_strategy = st.selectbox(
            "Duplicate series timestamps",
            options=list(DUPLICATE_LABELS),
            format_func=lambda value: (
                DUPLICATE_LABELS[value]
            ),
            key=f"{prefix}_duplicates",
        )

    non_negative = st.checkbox(
        "Enforce non-negative forecasts",
        value=True,
        help=(
            "Recommended for demand, sales "
            "and shipment volumes."
        ),
        key=f"{prefix}_nonnegative",
    )

    if missing_strategy == MissingStrategy.ZERO:

        st.warning(
            "Zero filling assumes missing demand "
            "represents zero demand. Use this only "
            "when the business interpretation "
            "supports that assumption."
        )

    if missing_strategy == MissingStrategy.INTERPOLATE:

        st.caption(
            "Interpolation uses historical training "
            "observations. Missing holdout actuals "
            "are not imputed for evaluation."
        )

    # ------------------------------------------------------
    # BUILD CONFIGURATION
    # ------------------------------------------------------

    try:

        config = ForecastConfig(
            date_column=date_column,
            target_column=target_column,
            id_column=id_column,
            frequency=frequency,
            horizon=int(horizon),
            holdout_periods=int(
                holdout_periods
            ),
            season_length=int(season_length),
            ranking_metric=ranking_metric,
            models=DEFAULT_MODELS.copy(),
            missing_strategy=missing_strategy,
            duplicate_strategy=duplicate_strategy,
            non_negative=non_negative,
            confidence_levels=[80],
            max_series=int(max_series),
            max_rows=50000,
        )

    except Exception as error:

        clear_validation_state()

        invalidate_execution_results()

        st.session_state[
            "studio_forecast_config"
        ] = None

        st.error(
            f"Invalid forecast configuration: {error}"
        )

        return None

    save_configuration(config)

    fingerprint = configuration_fingerprint(
        config
    )

    # ------------------------------------------------------
    # CONFIGURATION SUMMARY
    # ------------------------------------------------------

    with st.expander(
        "View forecast configuration"
    ):

        st.json(
            config.model_dump(mode="json")
        )

    st.divider()

    st.subheader("Validate configuration")

    st.caption(
        "Validation checks data types, timestamps, "
        "frequency alignment, missing periods, "
        "duplicate observations and preliminary "
        "model eligibility."
    )

    if st.button(
        "Validate dataset and configuration",
        type="primary",
        icon=":material/fact_check:",
        use_container_width=True,
        key=f"{prefix}_validate",
    ):

        clear_validation_state()

        invalidate_execution_results()

        try:

            with st.spinner(
                "Validating time series dataset..."
            ):

                validator = ForecastDataValidator()

                report = validator.validate(
                    dataframe,
                    config,
                )

            st.session_state[
                "studio_validation_report"
            ] = report

            st.session_state[
                "studio_validation_fingerprint"
            ] = fingerprint

            st.session_state[
                "studio_validation_dataset_hash"
            ] = dataset_hash

        except Exception as error:

            logger.error(
                "Forecast validation failed: %s",
                type(error).__name__,
            )

            st.error(
                "Unable to validate the dataset. "
                "Check the selected columns "
                "and configuration."
            )

            return None

    report = st.session_state.get(
        "studio_validation_report"
    )

    validated_fingerprint = (
        st.session_state.get(
            "studio_validation_fingerprint"
        )
    )

    validated_dataset_hash = (
        st.session_state.get(
            "studio_validation_dataset_hash"
        )
    )

    if (
        report is not None
        and validated_fingerprint == fingerprint
        and validated_dataset_hash == dataset_hash
    ):

        render_validation_report(report)

        if report.is_valid:

            return config

        return None

    st.info(
        "Validate the current configuration "
        "before proceeding to model selection."
    )

    return None
