
"""
Ask Himanshu — Forecasting Results Dashboard.

Interactive visualization of forecasting experiments.

Features:
- Historical and future forecast visualization
- Prediction intervals
- Champion and challenger comparison
- Independent holdout accuracy
- Demand pattern diagnostics
- Seasonality and trend analysis
- Rolling-origin backtesting analysis
- Forecast quality and failure reporting
"""

import logging

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.forecasting.pipeline import ForecastingResult
from src.forecasting.schemas import ForecastConfig

from src.analytics.seasonality import (
    SeasonalityAnalyzer,
)

from src.ui.components import (
    section_header,
    metric_cards,
    format_number,
    format_percentage,
    empty_state,
    render_dataframe,
)

from src.ui.charts import (
    forecast_chart,
    model_comparison_chart,
    demand_distribution_chart,
    demand_classification_chart,
    decomposition_chart,
    forecast_error_chart,
)

from src.ui.theme import (
    style_plotly_figure,
    get_plotly_config,
    get_model_color,
)


logger = logging.getLogger(__name__)


# ==========================================================
# CONFIGURATION
# ==========================================================

METRIC_LABELS = {
    "wmape": "WMAPE (%)",
    "mae": "MAE",
    "mape": "MAPE (%)",
    "rmse": "RMSE",
    "mase": "MASE",
    "bias": "Bias",
    "bias_pct": "Bias (%)",
}


MODEL_LABELS = {
    "naive": "Naive",
    "seasonal_naive": "Seasonal Naive",
    "recursive_6ma": "Recursive 6MA",
    "auto_ets": "AutoETS",
    "auto_arima": "AutoARIMA",
    "croston": "Croston",
    "tsb": "TSB",
    "chronos_bolt_tiny": "Chronos-Bolt Tiny",
}


# ==========================================================
# GENERAL UTILITIES
# ==========================================================

def model_label(value) -> str:
    """Return a human-readable model name."""

    if hasattr(value, "value"):

        value = value.value

    value = str(value)

    return MODEL_LABELS.get(
        value,
        value.replace("_", " ").title(),
    )


def filter_series(
    dataframe: pd.DataFrame,
    series_id: str,
) -> pd.DataFrame:
    """Filter a report to the selected series."""

    if (
        dataframe.empty
        or "unique_id" not in dataframe.columns
    ):

        return dataframe.iloc[0:0].copy()

    filtered = dataframe.loc[
        dataframe["unique_id"].astype(str)
        == str(series_id)
    ].copy()

    if "ds" in filtered.columns:

        filtered = filtered.sort_values("ds")

    return filtered


def get_series_ids(
    result: ForecastingResult,
) -> list[str]:
    """Get all series, including failed series."""

    historical = (
        result.preprocessing.historical_data
    )

    if (
        historical.empty
        or "unique_id" not in historical.columns
    ):

        return []

    return sorted(
        historical["unique_id"]
        .astype(str)
        .unique()
        .tolist()
    )


def display_table(
    dataframe: pd.DataFrame,
    columns: list[str] | None = None,
    height: int = 350,
) -> None:
    """Display a report with readable model labels."""

    if dataframe.empty:

        st.info("No records available.")

        return

    display = dataframe.copy()

    if columns is not None:

        display = display[
            [
                column
                for column in columns
                if column in display.columns
            ]
        ]

    if "model" in display.columns:

        display["model"] = (
            display["model"].map(model_label)
        )

    render_dataframe(
        display,
        height=height,
    )


def display_chart(figure, key: str) -> None:
    """Render a Plotly chart using shared settings."""

    st.plotly_chart(
        figure,
        use_container_width=True,
        config=get_plotly_config(),
        key=key,
    )


def first_record(
    dataframe: pd.DataFrame,
) -> dict:
    """Return the first report record safely."""

    if dataframe.empty:

        return {}

    return dataframe.iloc[0].to_dict()


# ==========================================================
# EXECUTIVE SUMMARY
# ==========================================================

def render_dashboard_summary(
    result: ForecastingResult,
) -> None:
    """Render high-level experiment results."""

    summary = result.summary

    metric_cards(
        [
            {
                "label": "Holdout WMAPE",
                "value": format_percentage(
                    summary.get(
                        "holdout_pooled_wmape"
                    )
                ),
            },
            {
                "label": "Holdout MAE",
                "value": format_number(
                    summary.get(
                        "holdout_pooled_mae"
                    )
                ),
            },
            {
                "label": "Forecasted series",
                "value": (
                    f"{summary.get('forecasted_series', 0)}"
                    f" / {summary.get('total_series', 0)}"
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

    st.caption(
        "Holdout accuracy is calculated using "
        "independent observations excluded from "
        "champion model selection."
    )


# ==========================================================
# FORECAST VISUALIZATION
# ==========================================================

def render_forecast_tab(
    result: ForecastingResult,
    series_id: str,
    prefix: str,
) -> None:
    """Render historical and future forecast charts."""

    champion = first_record(
        filter_series(
            result.selection.champions,
            series_id,
        )
    )

    metrics = first_record(
        filter_series(
            result.holdout_metrics,
            series_id,
        )
    )

    future = filter_series(
        result.future_forecasts,
        series_id,
    )

    historical = filter_series(
        result.preprocessing.historical_data,
        series_id,
    )

    holdout = filter_series(
        result.holdout_predictions,
        series_id,
    )

    metric_cards(
        [
            {
                "label": "Champion model",
                "value": (
                    model_label(champion["model"])
                    if "model" in champion
                    else "N/A"
                ),
            },
            {
                "label": "Historical periods",
                "value": len(historical),
            },
            {
                "label": "Holdout WMAPE",
                "value": format_percentage(
                    metrics.get("wmape")
                ),
            },
            {
                "label": "Forecast periods",
                "value": len(future),
            },
        ],
        columns=4,
    )

    show_intervals = st.checkbox(
        "Show prediction intervals",
        value=True,
        key=f"{prefix}_show_intervals",
    )

    figure = forecast_chart(
        historical_data=(
            result.preprocessing.historical_data
        ),
        holdout_predictions=(
            result.holdout_predictions
        ),
        future_forecasts=(
            result.future_forecasts
        ),
        series_id=series_id,
        show_intervals=show_intervals,
        height=520,
    )

    display_chart(
        figure,
        f"{prefix}_forecast_chart",
    )

    if future.empty:

        st.warning(
            "No future forecast was generated "
            "for this series. Review the quality report."
        )

    else:

        st.subheader("Future forecast values")

        display_table(
            future,
            height=300,
        )

    if not holdout.empty:

        with st.expander(
            "Independent holdout predictions"
        ):

            display_table(holdout)

    st.caption(
        "Future forecasts are generated after "
        "refitting the selected champion using "
        "the available historical data."
    )


# ==========================================================
# MODEL RANKINGS
# ==========================================================

def render_champion_distribution(
    result: ForecastingResult,
    prefix: str,
) -> None:
    """Display champion model distribution."""

    champions = result.selection.champions

    if (
        champions.empty
        or "model" not in champions.columns
    ):

        st.info(
            "No champion models were selected."
        )

        return

    distribution = (
        champions["model"]
        .astype(str)
        .value_counts()
        .rename_axis("model")
        .reset_index(name="series_count")
    )

    distribution["model_label"] = (
        distribution["model"].map(model_label)
    )

    colors = [
        get_model_color(model)
        for model in distribution["model"]
    ]

    figure = go.Figure(
        data=[
            go.Pie(
                labels=distribution["model_label"],
                values=distribution["series_count"],
                hole=0.55,
                marker={"colors": colors},
                textinfo="label+percent",
            )
        ]
    )

    figure = style_plotly_figure(
        figure,
        height=380,
    )

    display_chart(
        figure,
        f"{prefix}_champion_distribution",
    )


def render_model_rankings_tab(
    result: ForecastingResult,
    series_id: str,
    prefix: str,
) -> None:
    """Render candidate model rankings."""

    rankings = filter_series(
        result.selection.rankings,
        series_id,
    )

    champion = first_record(
        filter_series(
            result.selection.champions,
            series_id,
        )
    )

    challenger = first_record(
        filter_series(
            result.selection.challengers,
            series_id,
        )
    )

    metric_cards(
        [
            {
                "label": "Champion",
                "value": (
                    model_label(champion["model"])
                    if "model" in champion
                    else "N/A"
                ),
            },
            {
                "label": "Challenger",
                "value": (
                    model_label(challenger["model"])
                    if "model" in challenger
                    else "N/A"
                ),
            },
            {
                "label": "Ranking metric",
                "value": str(
                    champion.get(
                        "selection_metric", "N/A"
                    )
                ).upper(),
            },
            {
                "label": "Eligible candidates",
                "value": len(rankings),
            },
        ],
        columns=4,
    )

    if champion.get("fallback_used", False):

        st.warning(
            "The requested ranking metric was "
            "undefined or unavailable. A common "
            "alternative metric was used."
        )

    if rankings.empty:

        empty_state(
            title="No comparable model rankings",
            description=(
                "The selected series did not "
                "produce eligible validation results."
            ),
        )

    else:

        figure = model_comparison_chart(
            rankings=result.selection.rankings,
            series_id=series_id,
            height=420,
        )

        display_chart(
            figure,
            f"{prefix}_model_comparison",
        )

        if "selection_rank" in rankings.columns:

            rankings = rankings.sort_values(
                "selection_rank"
            )

        display_table(
            rankings,
            columns=[
                "selection_rank",
                "model",
                "selection_metric",
                "selection_score",
                "selection_aggregation",
                "completed_folds",
                "ranking_metric_std",
                "bias",
                "total_execution_seconds",
                "is_champion",
                "is_challenger",
                "fallback_used",
            ],
        )

    st.divider()

    st.subheader(
        "Champion distribution across all series"
    )

    render_champion_distribution(
        result,
        prefix,
    )

    with st.expander(
        "All selected champions"
    ):

        display_table(
            result.selection.champions
        )

    with st.expander(
        "All selected challengers"
    ):

        display_table(
            result.selection.challengers
        )


# ==========================================================
# ACCURACY ANALYSIS
# ==========================================================

def render_accuracy_tab(
    result: ForecastingResult,
    series_id: str,
    prefix: str,
) -> None:
    """Render independent holdout accuracy metrics."""

    metrics = first_record(
        filter_series(
            result.holdout_metrics,
            series_id,
        )
    )

    if not metrics:

        empty_state(
            title="No holdout metrics available",
            description=(
                "Independent evaluation was not "
                "completed for this series."
            ),
        )

        return

    metric_cards(
        [
            {
                "label": "WMAPE",
                "value": format_percentage(
                    metrics.get("wmape")
                ),
            },
            {
                "label": "MAE",
                "value": format_number(
                    metrics.get("mae")
                ),
            },
            {
                "label": "RMSE",
                "value": format_number(
                    metrics.get("rmse")
                ),
            },
            {
                "label": "MAPE",
                "value": format_percentage(
                    metrics.get("mape")
                ),
            },
        ],
        columns=4,
    )

    metric_cards(
        [
            {
                "label": "MASE",
                "value": format_number(
                    metrics.get("mase")
                ),
            },
            {
                "label": "Mean bias",
                "value": format_number(
                    metrics.get("bias")
                ),
            },
            {
                "label": "Percentage bias",
                "value": format_percentage(
                    metrics.get("bias_pct")
                ),
            },
            {
                "label": "Observed actuals",
                "value": metrics.get(
                    "observations", 0
                ),
            },
        ],
        columns=4,
    )

    st.caption(
        "Positive bias indicates overforecasting. "
        "Negative bias indicates underforecasting."
    )

    figure = forecast_error_chart(
        holdout_predictions=(
            result.holdout_predictions
        ),
        series_id=series_id,
        height=380,
    )

    display_chart(
        figure,
        f"{prefix}_forecast_errors",
    )

    # Prediction interval evaluation.

    interval_records = []

    for key, value in metrics.items():

        if (
            key.startswith("coverage_")
            and key.endswith("_pct")
        ):

            level = key[
                len("coverage_"):-len("_pct")
            ]

            interval_records.append(
                {
                    "Nominal coverage": f"{level}%",
                    "Observed coverage (%)": value,
                    "Mean interval width": metrics.get(
                        f"mean_interval_width_{level}"
                    ),
                    "Observed points": metrics.get(
                        f"interval_observations_{level}"
                    ),
                }
            )

    if interval_records:

        st.subheader(
            "Prediction interval evaluation"
        )

        display_table(
            pd.DataFrame(interval_records),
            height=220,
        )

        st.caption(
            "Observed coverage is the percentage "
            "of available holdout actuals within "
            "the prediction interval. Small holdout "
            "samples may produce unstable estimates."
        )

    st.divider()

    st.subheader(
        "Accuracy across all time series"
    )

    all_metrics = result.holdout_metrics.copy()

    available_metrics = [
        metric
        for metric in METRIC_LABELS
        if metric in all_metrics.columns
    ]

    if available_metrics:

        selected_metric = st.selectbox(
            "Accuracy metric",
            options=available_metrics,
            format_func=lambda value: (
                METRIC_LABELS[value]
            ),
            key=f"{prefix}_accuracy_metric",
        )

        plot_data = all_metrics.copy()

        plot_data[selected_metric] = pd.to_numeric(
            plot_data[selected_metric],
            errors="coerce",
        )

        plot_data = plot_data.loc[
            np.isfinite(
                plot_data[selected_metric]
            )
        ].copy()

        if not plot_data.empty:

            plot_data["unique_id"] = (
                plot_data["unique_id"].astype(str)
            )

            plot_data["model_label"] = (
                plot_data["model"].map(model_label)
            )

            figure = px.bar(
                plot_data.sort_values(
                    selected_metric
                ),
                x="unique_id",
                y=selected_metric,
                color="model_label",
                labels={
                    "unique_id": "Time series",
                    selected_metric:
                        METRIC_LABELS[selected_metric],
                    "model_label": "Champion model",
                },
            )

            figure = style_plotly_figure(
                figure,
                height=400,
            )

            display_chart(
                figure,
                f"{prefix}_accuracy_comparison",
            )

        else:

            st.info(
                "The selected metric is undefined "
                "for all available series."
            )

    display_table(
        all_metrics,
        columns=[
            "unique_id",
            "model",
            "wmape",
            "mae",
            "mape",
            "rmse",
            "mase",
            "bias",
            "bias_pct",
            "observations",
        ],
    )


# ==========================================================
# DEMAND DIAGNOSTICS
# ==========================================================

def render_demand_tab(
    result: ForecastingResult,
    series_id: str,
    prefix: str,
) -> None:
    """Render demand classification and diagnostics."""

    diagnostics = result.demand_diagnostics

    record = first_record(
        filter_series(
            diagnostics,
            series_id,
        )
    )

    if not record:

        empty_state(
            title="Demand diagnostics unavailable",
            description=(
                "No demand classification was "
                "generated for this series."
            ),
        )

        return

    metric_cards(
        [
            {
                "label": "Demand pattern",
                "value": str(
                    record.get(
                        "demand_pattern", "N/A"
                    )
                ).replace("_", " ").title(),
            },
            {
                "label": "ADI",
                "value": format_number(
                    record.get("adi")
                ),
            },
            {
                "label": "CV²",
                "value": format_number(
                    record.get("cv2")
                ),
            },
            {
                "label": "Zero-demand periods",
                "value": format_percentage(
                    record.get("zero_demand_pct")
                ),
            },
        ],
        columns=4,
    )

    metric_cards(
        [
            {
                "label": "Mean demand",
                "value": format_number(
                    record.get("mean_demand")
                ),
            },
            {
                "label": "Non-zero periods",
                "value": record.get(
                    "nonzero_periods", 0
                ),
            },
            {
                "label": "Longest zero run",
                "value": record.get(
                    "longest_zero_run", 0
                ),
            },
            {
                "label": "Trailing zero periods",
                "value": record.get(
                    "trailing_zero_periods", 0
                ),
            },
        ],
        columns=4,
    )

    if record.get("reason"):

        st.info(
            str(record["reason"])
        )

    recommendations = record.get(
        "recommended_models"
    )

    if isinstance(
        recommendations,
        (list, tuple, np.ndarray),
    ):

        if len(recommendations):

            st.markdown(
                "**Suggested candidate models**"
            )

            st.write(
                ", ".join(
                    model_label(model)
                    for model in recommendations
                )
            )

    left, right = st.columns(2)

    with left:

        st.subheader("Demand distribution")

        figure = demand_distribution_chart(
            diagnostics,
            height=380,
        )

        display_chart(
            figure,
            f"{prefix}_demand_distribution",
        )

    with right:

        st.subheader("ADI and CV² classification")

        figure = demand_classification_chart(
            diagnostics,
            height=380,
        )

        display_chart(
            figure,
            f"{prefix}_demand_classification",
        )

    with st.expander(
        "Understanding demand classification"
    ):

        st.markdown(
            """
**Average Demand Interval (ADI)** measures
the average number of periods between
non-zero demand observations.

**Squared Coefficient of Variation (CV²)**
measures variability in non-zero demand sizes.

| Demand pattern | ADI | CV² |
|---|---:|---:|
| Smooth | Below 1.32 | Below 0.49 |
| Erratic | Below 1.32 | At least 0.49 |
| Intermittent | At least 1.32 | Below 0.49 |
| Lumpy | At least 1.32 | At least 0.49 |
"""
        )

    st.subheader(
        "Demand diagnostics report"
    )

    display_table(diagnostics)

    st.caption(
        "Demand classifications are calculated "
        "from pre-holdout training history. "
        "They provide guidance rather than "
        "automatically determining the champion."
    )


# ==========================================================
# SEASONALITY AND TREND
# ==========================================================

def render_seasonality_tab(
    result: ForecastingResult,
    forecast_config: ForecastConfig,
    series_id: str,
    prefix: str,
) -> None:
    """Render seasonality and trend diagnostics."""

    diagnostics = (
        result.seasonality_diagnostics
    )

    record = first_record(
        filter_series(
            diagnostics,
            series_id,
        )
    )

    if not record:

        empty_state(
            title="Seasonality diagnostics unavailable",
            description=(
                "No seasonality report was "
                "generated for this series."
            ),
        )

        return

    metric_cards(
        [
            {
                "label": "Trend strength",
                "value": format_number(
                    record.get("trend_strength"),
                    decimals=3,
                ),
            },
            {
                "label": "Seasonal strength",
                "value": format_number(
                    record.get("seasonal_strength"),
                    decimals=3,
                ),
            },
            {
                "label": "Trend direction",
                "value": str(
                    record.get(
                        "trend_direction", "N/A"
                    )
                ).replace("_", " ").title(),
            },
            {
                "label": "Stationarity",
                "value": str(
                    record.get(
                        "stationarity_status", "N/A"
                    )
                ).replace("_", " ").title(),
            },
        ],
        columns=4,
    )

    metric_cards(
        [
            {
                "label": "ADF p-value",
                "value": format_number(
                    record.get("adf_pvalue"),
                    decimals=4,
                ),
            },
            {
                "label": "Seasonal autocorrelation",
                "value": format_number(
                    record.get(
                        "seasonal_autocorrelation"
                    ),
                    decimals=3,
                ),
            },
            {
                "label": "Dominant ACF lag",
                "value": format_number(
                    record.get("dominant_acf_lag"),
                    decimals=0,
                ),
            },
            {
                "label": "Trend change",
                "value": format_percentage(
                    record.get("trend_change_pct")
                ),
            },
        ],
        columns=4,
    )

    st.subheader(
        "STL decomposition"
    )

    training = filter_series(
        result.preprocessing.training_data,
        series_id,
    )

    if record.get(
        "decomposition_available", False
    ) and not training.empty:

        st.caption(
            "Decomposition uses training history "
            "only, excluding the final holdout."
        )

        # Explicit button avoids repeating STL
        # decomposition on every Streamlit rerun.

        decomposition_key = (
            f"{prefix}_decomposition"
        )

        if st.button(
            "Generate decomposition chart",
            key=f"{prefix}_generate_stl",
            icon=":material/analytics:",
        ):

            try:

                analyzer = SeasonalityAnalyzer()

                decomposition = analyzer.decompose(
                    history=training["y"].to_numpy(
                        dtype=float
                    ),
                    season_length=(
                        forecast_config.season_length
                    ),
                )

                st.session_state[
                    decomposition_key
                ] = decomposition

            except Exception as error:

                logger.error(
                    "STL decomposition failed: %s",
                    type(error).__name__,
                )

                st.warning(
                    "STL decomposition could not "
                    "be generated for this series."
                )

        decomposition = st.session_state.get(
            decomposition_key
        )

        if isinstance(
            decomposition,
            pd.DataFrame,
        ) and not decomposition.empty:

            figure = decomposition_chart(
                decomposition=decomposition,
                dates=training["ds"].tolist(),
                height=680,
            )

            display_chart(
                figure,
                f"{prefix}_stl_chart",
            )

    else:

        st.info(
            "STL decomposition is unavailable "
            "for this series and season length."
        )

    with st.expander(
        "Understanding seasonality diagnostics"
    ):

        st.markdown(
            """
- **Trend strength:** Strength of the
  long-term movement in the series.

- **Seasonal strength:** Strength of
  recurring seasonal behavior.

- **Autocorrelation:** Relationship between
  observations separated by a given lag.

- **ADF test:** Tests the null hypothesis
  that a unit root is present. A small
  p-value provides evidence against
  that null hypothesis.

These diagnostics support model selection
and exploratory analysis, but do not
guarantee forecasting accuracy.
"""
        )

    st.subheader(
        "Seasonality diagnostics report"
    )

    display_table(diagnostics)


# ==========================================================
# BACKTESTING ANALYSIS
# ==========================================================

def render_backtesting_tab(
    result: ForecastingResult,
    series_id: str,
    prefix: str,
) -> None:
    """Render rolling-origin backtesting results."""

    backtest = result.backtesting

    summary = backtest.summary

    metric_cards(
        [
            {
                "label": "Planned runs",
                "value": summary.get(
                    "planned_model_runs", 0
                ),
            },
            {
                "label": "Successful runs",
                "value": summary.get(
                    "successful_model_runs", 0
                ),
            },
            {
                "label": "Failed runs",
                "value": summary.get(
                    "failed_model_runs", 0
                ),
            },
            {
                "label": "Skipped runs",
                "value": summary.get(
                    "skipped_model_runs", 0
                ),
            },
        ],
        columns=4,
    )

    folds = filter_series(
        backtest.fold_definitions,
        series_id,
    )

    fold_results = filter_series(
        backtest.fold_results,
        series_id,
    )

    predictions = filter_series(
        backtest.predictions,
        series_id,
    )

    st.subheader(
        "Validation windows"
    )

    if not folds.empty:

        display_table(
            folds,
            columns=[
                "fold_id",
                "training_start",
                "training_end",
                "validation_start",
                "validation_end",
                "training_periods",
                "validation_periods",
            ],
            height=250,
        )

    else:

        st.info(
            "No validation windows are available."
        )

    if fold_results.empty:

        st.warning(
            "No successful backtesting runs "
            "are available for this series."
        )

        return

    st.subheader(
        "Performance across validation folds"
    )

    available_metrics = [
        metric
        for metric in (
            "wmape",
            "mae",
            "mape",
            "rmse",
            "mase",
            "bias",
        )
        if metric in fold_results.columns
    ]

    if available_metrics:

        metric = st.selectbox(
            "Backtesting metric",
            options=available_metrics,
            format_func=lambda value: (
                METRIC_LABELS[value]
            ),
            key=f"{prefix}_backtest_metric",
        )

        plot_data = fold_results.copy()

        plot_data[metric] = pd.to_numeric(
            plot_data[metric],
            errors="coerce",
        )

        plot_data = plot_data.loc[
            np.isfinite(plot_data[metric])
        ].copy()

        if not plot_data.empty:

            plot_data["model_label"] = (
                plot_data["model"].map(model_label)
            )

            plot_data = plot_data.sort_values(
                ["model", "fold_id"]
            )

            figure = px.line(
                plot_data,
                x="fold_id",
                y=metric,
                color="model_label",
                markers=True,
                labels={
                    "fold_id": "Validation fold",
                    metric: METRIC_LABELS[metric],
                    "model_label": "Model",
                },
            )

            figure.update_xaxes(
                dtick=1
            )

            figure = style_plotly_figure(
                figure,
                height=420,
            )

            display_chart(
                figure,
                f"{prefix}_fold_performance",
            )

        else:

            st.info(
                "The selected metric is undefined "
                "for the available validation folds."
            )

    # ------------------------------------------------------
    # INDIVIDUAL FOLD PREDICTIONS
    # ------------------------------------------------------

    if not predictions.empty:

        st.subheader(
            "Individual validation fold"
        )

        left, right = st.columns(2)

        available_folds = sorted(
            predictions["fold_id"]
            .dropna()
            .unique()
            .tolist()
        )

        with left:

            selected_fold = st.selectbox(
                "Validation fold",
                options=available_folds,
                key=f"{prefix}_selected_fold",
            )

        fold_predictions = predictions.loc[
            predictions["fold_id"]
            == selected_fold
        ].copy()

        available_models = sorted(
            fold_predictions["model"]
            .astype(str)
            .unique()
            .tolist()
        )

        with right:

            selected_models = st.multiselect(
                "Models to compare",
                options=available_models,
                default=available_models[:4],
                format_func=model_label,
                key=(
                    f"{prefix}_fold_models_"
                    f"{selected_fold}"
                ),
            )

        figure = go.Figure()

        actuals = (
            fold_predictions[
                ["ds", "actual"]
            ]
            .drop_duplicates(subset=["ds"])
            .sort_values("ds")
        )

        figure.add_trace(
            go.Scatter(
                x=actuals["ds"],
                y=actuals["actual"],
                name="Actual demand",
                mode="lines+markers",
                line={
                    "color": "#E2E8F0",
                    "width": 3,
                },
                connectgaps=False,
            )
        )

        for model in selected_models:

            model_predictions = (
                fold_predictions.loc[
                    fold_predictions["model"]
                    .astype(str) == model
                ].sort_values("ds")
            )

            figure.add_trace(
                go.Scatter(
                    x=model_predictions["ds"],
                    y=model_predictions["prediction"],
                    name=model_label(model),
                    mode="lines+markers",
                    line={
                        "color": get_model_color(
                            model
                        ),
                        "dash": "dash",
                    },
                )
            )

        figure.update_layout(
            xaxis_title="Date",
            yaxis_title="Demand",
        )

        figure = style_plotly_figure(
            figure,
            height=420,
        )

        display_chart(
            figure,
            f"{prefix}_fold_predictions",
        )

    with st.expander(
        "Detailed fold-level metrics"
    ):

        display_table(fold_results)

    with st.expander(
        "Aggregated backtesting results"
    ):

        display_table(
            filter_series(
                backtest.model_summary,
                series_id,
            )
        )

    st.caption(
        "These validation results are used "
        "for model selection. They are separate "
        "from the independent final holdout metrics."
    )


# ==========================================================
# FORECAST QUALITY
# ==========================================================

def render_quality_tab(
    result: ForecastingResult,
) -> None:
    """Render quality warnings and model failures."""

    summary = result.summary

    metric_cards(
        [
            {
                "label": "Quality warnings",
                "value": summary.get(
                    "quality_warning_count", 0
                ),
            },
            {
                "label": "Pipeline failures",
                "value": summary.get(
                    "pipeline_failures", 0
                ),
            },
            {
                "label": "Unselected series",
                "value": summary.get(
                    "unselected_series", 0
                ),
            },
            {
                "label": "Metric fallback series",
                "value": summary.get(
                    "metric_fallback_series", 0
                ),
            },
        ],
        columns=4,
    )

    st.subheader(
        "Time series execution status"
    )

    display_table(
        result.series_status
    )

    st.subheader(
        "Forecast quality warnings"
    )

    if result.quality_warnings.empty:

        st.success(
            "No forecast quality warnings "
            "were generated."
        )

    else:

        display_table(
            result.quality_warnings
        )

    st.subheader(
        "Pipeline failures"
    )

    if result.failures.empty:

        st.success(
            "No pipeline failures were recorded."
        )

    else:

        display_table(
            result.failures,
            columns=[
                "unique_id",
                "model",
                "stage",
                "error_type",
            ],
        )

    with st.expander(
        "Backtesting failures"
    ):

        display_table(
            result.backtesting.failures,
            columns=[
                "unique_id",
                "fold_id",
                "model",
                "stage",
                "error_type",
            ],
        )

    with st.expander(
        "Skipped model executions"
    ):

        display_table(
            result.backtesting.skipped
        )

    with st.expander(
        "Unselected time series"
    ):

        display_table(
            result.selection.unselected_series
        )

    with st.expander(
        "Preprocessing summary"
    ):

        st.json(
            result.preprocessing.summary
        )

    st.caption(
        "Quality warnings are advisory. "
        "They highlight potential forecasting "
        "issues requiring business review."
    )


# ==========================================================
# MAIN DASHBOARD
# ==========================================================

def render_forecast_dashboard(
    result: ForecastingResult,
    forecast_config: ForecastConfig,
) -> None:
    """Render the complete forecasting dashboard."""

    section_header(
        "6. Forecasting results",
        (
            "Explore forecasts, model performance, "
            "accuracy and time series diagnostics."
        ),
    )

    render_dashboard_summary(result)

    series_ids = get_series_ids(result)

    if not series_ids:

        empty_state(
            title="No time series available",
            description=(
                "The forecasting experiment "
                "did not produce usable historical data."
            ),
        )

        return

    run_count = st.session_state.get(
        "studio_forecast_run_count",
        0,
    )

    fingerprint = str(
        st.session_state.get(
            "studio_execution_fingerprint",
            "unknown",
        )
    )

    run_prefix = (
        f"dashboard_{run_count}_"
        f"{fingerprint[:12]}"
    )

    st.divider()

    series_id = st.selectbox(
        "Select time series",
        options=series_ids,
        key=f"{run_prefix}_series",
    )

    # Hash series identifiers for stable widget keys.

    import hashlib

    series_hash = hashlib.sha256(
        series_id.encode("utf-8")
    ).hexdigest()[:12]

    prefix = (
        f"{run_prefix}_{series_hash}"
    )

    # A horizontal selector is used instead of
    # st.tabs because Streamlit executes all tab
    # contents even when they are not visible.

    selected_view = st.radio(
        "Results view",
        options=[
            "Forecasts",
            "Model rankings",
            "Accuracy",
            "Demand diagnostics",
            "Seasonality",
            "Backtesting",
            "Quality report",
        ],
        horizontal=True,
        key=f"{run_prefix}_view",
    )

    st.divider()

    if selected_view == "Forecasts":

        render_forecast_tab(
            result,
            series_id,
            prefix,
        )

    elif selected_view == "Model rankings":

        render_model_rankings_tab(
            result,
            series_id,
            prefix,
        )

    elif selected_view == "Accuracy":

        render_accuracy_tab(
            result,
            series_id,
            prefix,
        )

    elif selected_view == "Demand diagnostics":

        render_demand_tab(
            result,
            series_id,
            prefix,
        )

    elif selected_view == "Seasonality":

        render_seasonality_tab(
            result,
            forecast_config,
            series_id,
            prefix,
        )

    elif selected_view == "Backtesting":

        render_backtesting_tab(
            result,
            series_id,
            prefix,
        )

    elif selected_view == "Quality report":

        render_quality_tab(result)

    st.divider()

    st.caption(
        "Forecasts are statistical estimates "
        "based on historical observations. "
        "Business decisions should also consider "
        "external events, operational constraints "
        "and domain knowledge."
    )
