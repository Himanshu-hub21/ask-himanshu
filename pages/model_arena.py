
"""
Ask Himanshu — Model Arena.

Interactive benchmarking of forecasting models.

Features:
- Comparable model leaderboards
- Accuracy metric selection
- Model filtering
- Execution reliability
- Computational efficiency
- Champion win-rate analysis
- CSV leaderboard download
- Shared Forecasting Studio integration

No additional forecasting execution is required.
"""

import logging

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.ui.model_pattern_analysis import render_model_pattern_analysis
from src.ui.model_comparison import render_head_to_head

from src.analytics.model_benchmark import (
    ModelBenchmarkAnalyzer,
)

from src.ui.session import (
    initialize_session_state,
    get_forecast_result,
)

from src.ui.components import (
    page_header,
    section_header,
    metric_cards,
    format_number,
    format_percentage,
    empty_state,
)

from src.ui.safe_display import safe_dataframe

from src.ui.theme import (
    style_plotly_figure,
    get_plotly_config,
    get_model_color,
)


logger = logging.getLogger(__name__)


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_LABELS = {
    "naive": "Naive",
    "seasonal_naive": "Seasonal Naive",
    "recursive_6ma": "Recursive 6MA",
    "auto_ets": "AutoETS",
    "auto_arima": "AutoARIMA",
    "croston": "Croston",
    "tsb": "TSB",
    "chronos_bolt_tiny": "Chronos-Bolt Tiny",
    "chronos_bolt_mini": "Chronos-Bolt Mini",
    "ibm_ttm": "IBM TTM",
    "timesfm": "TimesFM",
    "lightgbm": "LightGBM",
}

METRIC_LABELS = {
    "wmape": "Pooled WMAPE (%)",
    "mae": "MAE",
    "rmse": "RMSE",
    "mape": "MAPE (%)",
}

CATEGORY_COLORS = {
    "Baseline": "#64748B",
    "Statistical": "#3B82F6",
    "Foundation": "#8B5CF6",
    "Machine Learning": "#10B981",
    "Other": "#F59E0B",
}


# ==========================================================
# UTILITIES
# ==========================================================

def model_label(value) -> str:
    """Return readable model names."""

    value = str(
        getattr(value, "value", value)
    )

    return MODEL_LABELS.get(
        value,
        value.replace("_", " ").title(),
    )


def metric_value(value, metric) -> str:
    """Format accuracy metrics."""

    if metric in {"wmape", "mape"}:

        return format_percentage(value)

    return format_number(value)


def display_chart(
    figure,
    key: str,
    height: int = 420,
) -> None:

    figure = style_plotly_figure(
        figure,
        height=height,
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
        config=get_plotly_config(),
        key=key,
    )


def display_table(
    dataframe: pd.DataFrame,
    columns=None,
    height=350,
) -> None:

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

    safe_dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        height=height,
    )


def finite_rows(
    dataframe: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:

    if not set(columns).issubset(
        dataframe.columns
    ):

        return dataframe.iloc[0:0].copy()

    data = dataframe.copy()

    for column in columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

        data = data.loc[
            np.isfinite(data[column])
        ].copy()

    return data


def get_prediction_models(result) -> list[str]:

    predictions = result.backtesting.predictions

    if (
        predictions.empty
        or "model" not in predictions.columns
    ):

        return []

    return sorted(
        predictions["model"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


# ==========================================================
# EXPERIMENT SUMMARY
# ==========================================================

def render_experiment_summary(
    result,
    reliability: pd.DataFrame,
) -> None:

    summary = result.backtesting.summary

    successful = int(
        summary.get(
            "successful_model_runs", 0
        )
    )

    failed = int(
        summary.get(
            "failed_model_runs", 0
        )
    )

    attempted = successful + failed

    success_rate = (
        100 * successful / attempted
        if attempted > 0
        else np.nan
    )

    metric_cards(
        [
            {
                "label": "Recorded models",
                "value": len(reliability),
            },
            {
                "label": "Time series",
                "value": result.summary.get(
                    "total_series", 0
                ),
            },
            {
                "label": "Successful runs",
                "value": successful,
            },
            {
                "label": "Execution success",
                "value": format_percentage(
                    success_rate
                ),
            },
        ],
        columns=4,
    )

    completed_at = st.session_state.get(
        "forecast_completed_at"
    )

    if completed_at:

        st.caption(
            f"Current experiment completed: "
            f"{completed_at}"
        )

    st.caption(
        "Model Arena uses existing rolling-origin "
        "validation results. No forecasting models "
        "are executed on this page."
    )


# ==========================================================
# LEADERBOARD
# ==========================================================

def render_leaderboard(
    leaderboard: pd.DataFrame,
    metric: str,
    prefix: str,
) -> None:

    section_header(
        "Model leaderboard",
        (
            "Models ranked using identical "
            "validation observations."
        ),
    )

    ranked = finite_rows(
        leaderboard,
        ["ranking_score"],
    ).sort_values(
        ["ranking_score", "model"]
    )

    if ranked.empty:

        st.warning(
            "The selected models do not share "
            "comparable observations, or the "
            "selected metric is undefined."
        )

        display_table(leaderboard)

        return

    best = ranked.iloc[0]

    tied_best = ranked.loc[
        ranked["rank"] == best["rank"]
    ]

    best_label = (
        model_label(best["model"])
        if len(tied_best) == 1
        else f"{len(tied_best)} tied models"
    )

    metric_cards(
        [
            {
                "label": "Top-ranked model",
                "value": best_label,
            },
            {
                "label": METRIC_LABELS[metric],
                "value": metric_value(
                    best["ranking_score"],
                    metric,
                ),
            },
            {
                "label": "Comparable series",
                "value": int(
                    best["comparable_series"]
                ),
            },
            {
                "label": "Common observations",
                "value": int(
                    best["observations"]
                ),
            },
        ],
        columns=4,
    )

    ranked["model_label"] = (
        ranked["model"].map(model_label)
    )

    colors = [
        "#10B981"
        if rank == 1
        else get_model_color(model)
        for model, rank in zip(
            ranked["model"],
            ranked["rank"],
        )
    ]

    figure = go.Figure(
        go.Bar(
            x=ranked["ranking_score"],
            y=ranked["model_label"],
            orientation="h",
            marker_color=colors,
            text=[
                metric_value(value, metric)
                for value in ranked[
                    "ranking_score"
                ]
            ],
            textposition="auto",
            customdata=ranked[
                ["category", "observations"]
            ].to_numpy(),
            hovertemplate=(
                "%{y}<br>"
                "Score: %{x:.4f}<br>"
                "Category: %{customdata[0]}<br>"
                "Observations: %{customdata[1]}"
                "<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        xaxis_title=METRIC_LABELS[metric],
        yaxis_title=None,
    )

    figure.update_yaxes(
        autorange="reversed"
    )

    display_chart(
        figure,
        key=f"{prefix}_leaderboard_chart",
        height=max(
            350,
            42 * len(ranked) + 100,
        ),
    )

    st.caption(
        "Lower scores indicate better accuracy. "
        "These rankings are based on pooled "
        "validation observations and may differ "
        "from per-series champion selection."
    )

    display_table(
        leaderboard,
        columns=[
            "rank",
            "model",
            "category",
            "ranking_score",
            "wmape",
            "mae",
            "rmse",
            "mape",
            "bias",
            "observations",
            "comparable_series",
            "champion_wins",
            "win_rate_pct",
            "mean_execution_seconds",
            "success_rate_pct",
        ],
        height=380,
    )

    # Export a copy of the current leaderboard.

    csv_data = leaderboard.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        "Download leaderboard CSV",
        data=csv_data,
        file_name="model_arena_leaderboard.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
        key=f"{prefix}_leaderboard_download",
    )


# ==========================================================
# RELIABILITY
# ==========================================================

def render_reliability(
    reliability: pd.DataFrame,
    prefix: str,
) -> None:

    section_header(
        "Model reliability",
        (
            "Successful, failed and skipped "
            "validation executions."
        ),
    )

    if reliability.empty:

        empty_state(
            title="No execution records",
            description=(
                "Reliability information is "
                "unavailable for this experiment."
            ),
        )

        return

    successful = int(
        reliability["successful"].sum()
    )

    failed = int(
        reliability["failed"].sum()
    )

    skipped = int(
        reliability["skipped"].sum()
    )

    recorded = successful + failed + skipped

    completion_rate = (
        100 * successful / recorded
        if recorded > 0
        else np.nan
    )

    metric_cards(
        [
            {
                "label": "Successful",
                "value": successful,
            },
            {
                "label": "Failed",
                "value": failed,
            },
            {
                "label": "Skipped",
                "value": skipped,
            },
            {
                "label": "Completion rate",
                "value": format_percentage(
                    completion_rate
                ),
            },
        ],
        columns=4,
    )

    data = reliability.copy()

    data["model_label"] = (
        data["model"].map(model_label)
    )

    figure = go.Figure()

    for column, label, color in [
        (
            "successful",
            "Successful",
            "#10B981",
        ),
        (
            "failed",
            "Failed",
            "#EF4444",
        ),
        (
            "skipped",
            "Skipped",
            "#F59E0B",
        ),
    ]:

        figure.add_trace(
            go.Bar(
                x=data["model_label"],
                y=data[column],
                name=label,
                marker_color=color,
            )
        )

    figure.update_layout(
        barmode="stack",
        xaxis_title="Model",
        yaxis_title="Validation runs",
    )

    display_chart(
        figure,
        key=f"{prefix}_reliability_chart",
    )

    display_table(
        reliability,
        columns=[
            "model",
            "successful",
            "failed",
            "skipped",
            "attempted_runs",
            "recorded_runs",
            "success_rate_pct",
            "completion_rate_pct",
        ],
    )

    with st.expander(
        "Understanding reliability metrics"
    ):

        st.markdown(
            """
**Success rate**

Successful runs divided by attempted runs.

Skipped executions are excluded.

**Completion rate**

Successful runs divided by all recorded
runs, including skipped executions.

A model can have a 100% success rate
but a lower completion rate when it is
ineligible for some time series.
"""
        )


# ==========================================================
# COMPUTATIONAL EFFICIENCY
# ==========================================================

def render_efficiency(
    leaderboard: pd.DataFrame,
    metric: str,
    prefix: str,
) -> None:

    section_header(
        "Computational efficiency",
        (
            "Explore the trade-off between "
            "forecasting accuracy and runtime."
        ),
    )

    data = finite_rows(
        leaderboard,
        [
            "ranking_score",
            "mean_execution_seconds",
        ],
    )

    if data.empty:

        empty_state(
            title="Execution timings unavailable",
            description=(
                "Comparable accuracy and runtime "
                "measurements are required."
            ),
        )

        return

    data = data.loc[
        data["mean_execution_seconds"] >= 0
    ].copy()

    if data.empty:

        st.info("No valid execution timings.")

        return

    data["mean_execution_ms"] = (
        data["mean_execution_seconds"] * 1000
    )

    data["model_label"] = (
        data["model"].map(model_label)
    )

    fastest = data.sort_values(
        "mean_execution_seconds"
    ).iloc[0]

    most_accurate = data.sort_values(
        "ranking_score"
    ).iloc[0]

    metric_cards(
        [
            {
                "label": "Fastest model",
                "value": model_label(
                    fastest["model"]
                ),
            },
            {
                "label": "Mean runtime",
                "value": format_number(
                    fastest["mean_execution_ms"],
                    decimals=3,
                    suffix=" ms",
                ),
            },
            {
                "label": "Lowest-error model",
                "value": model_label(
                    most_accurate["model"]
                ),
            },
            {
                "label": "Lowest error",
                "value": metric_value(
                    most_accurate["ranking_score"],
                    metric,
                ),
            },
        ],
        columns=4,
    )

    can_use_log = bool(
        (
            data["mean_execution_ms"] > 0
        ).all()
    )

    use_log_scale = st.checkbox(
        "Use logarithmic runtime axis",
        value=can_use_log,
        disabled=not can_use_log,
        key=f"{prefix}_log_runtime",
    )

    figure = px.scatter(
        data,
        x="mean_execution_ms",
        y="ranking_score",
        color="category",
        text="model_label",
        color_discrete_map=CATEGORY_COLORS,
        log_x=(
            use_log_scale and can_use_log
        ),
        hover_name="model_label",
        hover_data=[
            "observations",
            "comparable_series",
        ],
        labels={
            "mean_execution_ms":
                "Mean execution time (ms)",
            "ranking_score":
                METRIC_LABELS[metric],
            "category": "Model category",
        },
    )

    figure.update_traces(
        marker={"size": 13},
        textposition="top center",
    )

    display_chart(
        figure,
        key=f"{prefix}_efficiency_scatter",
        height=480,
    )

    st.caption(
        "Models closer to the lower-left corner "
        "have lower errors and shorter runtimes. "
        "Runtime averages use all successful "
        "recorded folds for each model."
    )

    st.subheader(
        "Execution time comparison"
    )

    data = data.sort_values(
        "mean_execution_ms"
    )

    figure = px.bar(
        data,
        x="mean_execution_ms",
        y="model_label",
        color="category",
        orientation="h",
        color_discrete_map=CATEGORY_COLORS,
        labels={
            "mean_execution_ms":
                "Mean execution time (ms)",
            "model_label": "Model",
            "category": "Category",
        },
    )

    figure.update_yaxes(
        autorange="reversed"
    )

    display_chart(
        figure,
        key=f"{prefix}_runtime_bar",
    )

    display_table(
        data,
        columns=[
            "model",
            "category",
            "ranking_score",
            "mean_execution_ms",
            "mean_execution_seconds",
            "median_execution_seconds",
            "max_execution_seconds",
            "total_execution_seconds",
        ],
    )

    st.info(
        "Foundation-model timings may include "
        "initial model loading. Runtime results "
        "depend on hardware, training length "
        "and model cache state."
    )


# ==========================================================
# CHAMPION ANALYSIS
# ==========================================================

def render_champion_analysis(
    result,
    win_rates: pd.DataFrame,
    prefix: str,
) -> None:

    section_header(
        "Champion model analysis",
        (
            "Understand which models were selected "
            "across the forecasting experiment."
        ),
    )

    if win_rates.empty:

        empty_state(
            title="No champion rankings available",
            description=(
                "Complete a forecasting experiment "
                "with eligible model candidates."
            ),
        )

        return

    data = win_rates.copy()

    data["model_label"] = (
        data["model"].map(model_label)
    )

    data = data.sort_values(
        ["champion_wins", "model"],
        ascending=[False, True],
    )

    total_selected = int(
        result.summary.get(
            "selected_series", 0
        )
    )

    metric_cards(
        [
            {
                "label": "Selected series",
                "value": total_selected,
            },
            {
                "label": "Winning models",
                "value": int(
                    (
                        data["champion_wins"] > 0
                    ).sum()
                ),
            },
            {
                "label": "Most champion wins",
                "value": model_label(
                    data.iloc[0]["model"]
                ),
            },
        ],
        columns=3,
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Champion wins")

        figure = go.Figure(
            go.Bar(
                x=data["model_label"],
                y=data["champion_wins"],
                marker_color=[
                    get_model_color(model)
                    for model in data["model"]
                ],
                text=data["champion_wins"],
                textposition="auto",
            )
        )

        figure.update_layout(
            xaxis_title=None,
            yaxis_title="Series won",
        )

        display_chart(
            figure,
            key=f"{prefix}_champion_wins",
            height=380,
        )

    with right:

        st.subheader("Champion win rate")

        figure = go.Figure(
            go.Bar(
                x=data["model_label"],
                y=data["win_rate_pct"],
                marker_color=[
                    get_model_color(model)
                    for model in data["model"]
                ],
                text=[
                    format_percentage(value)
                    for value in data[
                        "win_rate_pct"
                    ]
                ],
                textposition="auto",
                customdata=data[
                    ["eligible_series"]
                ].to_numpy(),
                hovertemplate=(
                    "%{x}<br>"
                    "Win rate: %{y:.2f}%<br>"
                    "Eligible series: "
                    "%{customdata[0]}"
                    "<extra></extra>"
                ),
            )
        )

        figure.update_layout(
            xaxis_title=None,
            yaxis_title="Win rate (%)",
        )

        figure.update_yaxes(
            range=[0, 110]
        )

        display_chart(
            figure,
            key=f"{prefix}_champion_rates",
            height=380,
        )

    display_table(
        data,
        columns=[
            "model",
            "eligible_series",
            "champion_wins",
            "win_rate_pct",
        ],
    )

    st.caption(
        "Champion win rate is calculated using "
        "the number of series for which each "
        "model was eligible for selection."
    )

    st.subheader(
        "Champion selection by time series"
    )

    display_table(
        result.selection.champions,
        columns=[
            "unique_id",
            "model",
            "selection_metric",
            "selection_score",
            "selection_aggregation",
            "fallback_used",
            "accuracy_tie",
        ],
    )

    with st.expander(
        "Champion versus challenger"
    ):

        display_table(
            result.selection.challengers,
            columns=[
                "unique_id",
                "model",
                "selection_metric",
                "selection_score",
                "selection_rank",
            ],
        )


# ==========================================================
# PAGE INITIALIZATION
# ==========================================================

initialize_session_state()

page_header(
    title="Model Arena",
    description=(
        "Benchmark forecasting models across "
        "accuracy, reliability and computational "
        "efficiency."
    ),
    icon="🏆",
)

result = get_forecast_result()

if result is None:

    empty_state(
        title="No forecasting experiment available",
        description=(
            "Run an experiment in Forecasting Studio "
            "to compare model performance here."
        ),
    )

    if st.button(
        "Open Forecasting Studio",
        type="primary",
        icon=":material/monitoring:",
    ):

        st.switch_page(
            "pages/forecasting_studio.py"
        )

    st.stop()


analyzer = ModelBenchmarkAnalyzer()

run_id = st.session_state.get(
    "forecast_run_id",
    0,
)

prefix = f"arena_{run_id}"


try:

    reliability = (
        analyzer.build_reliability_report(
            result
        )
    )

    win_rates = (
        analyzer.build_win_rate_report(
            result
        )
    )

except Exception as error:

    logger.error(
        "Model Arena initialization failed: %s",
        type(error).__name__,
    )

    st.error(
        "Unable to initialize model benchmarking."
    )

    st.stop()


# ==========================================================
# SUMMARY AND NAVIGATION
# ==========================================================

st.success(
    "Forecasting experiment available."
)

render_experiment_summary(
    result,
    reliability,
)

st.divider()

selected_view = st.radio(
    "Analysis view",
    options=[
        "Leaderboard",
        "Reliability",
        "Efficiency",
        "Champion analysis",
        "Head-to-head",
        "Pattern and category analysis",
    ],
    horizontal=True,
    key=f"{prefix}_view",
)

st.divider()


# ==========================================================
# LEADERBOARD AND EFFICIENCY FILTERS
# ==========================================================

if selected_view in {
    "Leaderboard",
    "Efficiency",
}:

    available_models = get_prediction_models(
        result
    )

    if not available_models:

        st.warning(
            "No successful validation predictions "
            "are available for model comparison."
        )

        st.stop()

    left, right = st.columns([2, 1])

    with left:

        selected_models = st.multiselect(
            "Models to compare",
            options=available_models,
            default=available_models,
            format_func=model_label,
            key=f"{prefix}_models",
        )

    with right:

        ranking_metric = st.selectbox(
            "Ranking metric",
            options=list(
                METRIC_LABELS.keys()
            ),
            format_func=lambda value: (
                METRIC_LABELS[value]
            ),
            key=f"{prefix}_metric",
        )

    st.caption(
        "Changing the selected models may change "
        "the common comparison dataset and "
        "therefore the leaderboard scores."
    )

    if not selected_models:

        st.info(
            "Select at least one model."
        )

        st.stop()

    try:

        leaderboard = (
            analyzer.build_leaderboard(
                result=result,
                ranking_metric=ranking_metric,
                models=selected_models,
            )
        )

    except Exception as error:

        logger.error(
            "Leaderboard generation failed: %s",
            type(error).__name__,
        )

        st.error(
            "Unable to generate comparable "
            "model rankings."
        )

        st.stop()

    if selected_view == "Leaderboard":

        render_leaderboard(
            leaderboard,
            ranking_metric,
            prefix,
        )

    else:

        render_efficiency(
            leaderboard,
            ranking_metric,
            prefix,
        )


elif selected_view == "Reliability":

    render_reliability(
        reliability,
        prefix,
    )


elif selected_view == "Pattern and category analysis":

    render_model_pattern_analysis(
        result,
        prefix=f"{prefix}_patterns",
    )


elif selected_view == "Head-to-head":

    render_head_to_head(
        result,
        prefix=f"{prefix}_comparison",
    )


elif selected_view == "Champion analysis":

    render_champion_analysis(
        result,
        win_rates,
        prefix,
    )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.caption(
    "Benchmark results describe the current "
    "dataset and validation configuration. "
    "They do not establish that one model "
    "is universally superior."
)

if st.button(
    "Return to Forecasting Studio",
    key=f"{prefix}_return",
    icon=":material/arrow_back:",
):

    st.switch_page(
        "pages/forecasting_studio.py"
    )


