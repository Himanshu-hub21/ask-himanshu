
"""
Ask Himanshu — Demand-pattern and model-category analysis.

Analyze existing forecasting experiments without
executing additional forecasting models.
"""

import logging

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics.model_benchmark import (
    ModelBenchmarkAnalyzer,
)

from src.ui.components import (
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

from src.ui.model_comparison import model_label


logger = logging.getLogger(__name__)


# ==========================================================
# CONFIGURATION
# ==========================================================

METRICS = {
    "wmape": "WMAPE (%)",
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

PATTERN_ORDER = [
    "smooth",
    "erratic",
    "intermittent",
    "lumpy",
    "all_zero",
    "insufficient_history",
    "negative_demand",
    "unknown",
]

PATTERN_DESCRIPTIONS = {
    "smooth": (
        "Frequent demand with relatively stable "
        "non-zero demand quantities."
    ),
    "erratic": (
        "Frequent demand with highly variable "
        "non-zero demand quantities."
    ),
    "intermittent": (
        "Infrequent demand with relatively stable "
        "non-zero demand quantities."
    ),
    "lumpy": (
        "Infrequent demand with highly variable "
        "non-zero demand quantities."
    ),
    "all_zero": (
        "No non-zero demand observations."
    ),
    "insufficient_history": (
        "Insufficient observations for reliable "
        "demand classification."
    ),
    "negative_demand": (
        "Negative demand values prevent standard "
        "ADI and CV-squared classification."
    ),
    "unknown": (
        "Demand classification is unavailable."
    ),
}


# ==========================================================
# UTILITIES
# ==========================================================

def pattern_label(value):

    return str(value).replace(
        "_", " "
    ).title()


def format_score(value, metric):

    if metric in {"wmape", "mape"}:

        return format_percentage(value)

    return format_number(value)


def render_chart(
    figure,
    key,
    height=420,
):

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


def display_table(dataframe, height=350):

    if dataframe.empty:

        st.info("No records available.")

        return

    display = dataframe.copy()

    for column in [
        "model",
        "best_model",
    ]:

        if column in display.columns:

            display[column] = display[column].map(
                lambda value: (
                    model_label(value)
                    if pd.notna(value)
                    else None
                )
            )

    if "demand_pattern" in display.columns:

        display["demand_pattern"] = (
            display["demand_pattern"]
            .map(pattern_label)
        )

    safe_dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        height=height,
    )


def get_available_models(result):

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


def get_ordered_patterns(report):

    available = (
        report["demand_pattern"]
        .astype(str)
        .unique()
        .tolist()
    )

    ordered = [
        pattern
        for pattern in PATTERN_ORDER
        if pattern in available
    ]

    ordered.extend(
        sorted(
            set(available)
            - set(ordered)
        )
    )

    return ordered


def finite_metric_rows(report, metric):

    data = report.copy()

    data[metric] = pd.to_numeric(
        data[metric],
        errors="coerce",
    )

    return data.loc[
        np.isfinite(data[metric])
    ].copy()


def download_report(
    dataframe,
    filename,
    label,
    key,
):

    export = dataframe.copy()

    # Protect text columns against spreadsheet
    # formula interpretation.

    for column in export.columns:

        if (
            pd.api.types.is_object_dtype(
                export[column]
            )
            or pd.api.types.is_string_dtype(
                export[column]
            )
        ):

            export[column] = export[column].map(
                lambda value: (
                    "'" + value
                    if isinstance(value, str)
                    and value.lstrip().startswith(
                        ("=", "+", "-", "@")
                    )
                    else value
                )
            )

    st.download_button(
        label=label,
        data=export.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        on_click="ignore",
        key=key,
    )


# ==========================================================
# DEMAND PATTERN HEATMAP
# ==========================================================

def render_pattern_heatmap(
    report,
    metric,
    prefix,
):

    st.subheader(
        "Model performance heatmap"
    )

    patterns = get_ordered_patterns(
        report
    )

    matrix = report.pivot(
        index="model",
        columns="demand_pattern",
        values=metric,
    )

    matrix = matrix.reindex(
        columns=patterns
    )

    matrix = matrix.sort_index()

    coverage = report.pivot(
        index="model",
        columns="demand_pattern",
        values="series_count",
    ).reindex(
        index=matrix.index,
        columns=matrix.columns,
    )

    observations = report.pivot(
        index="model",
        columns="demand_pattern",
        values="observations",
    ).reindex(
        index=matrix.index,
        columns=matrix.columns,
    )

    values = matrix.to_numpy(
        dtype=float
    )

    finite = np.isfinite(values)

    if not finite.any():

        st.warning(
            "The selected metric is undefined "
            "for all available demand patterns."
        )

        return

    annotations = np.empty(
        values.shape,
        dtype=object,
    )

    for row in range(values.shape[0]):

        for column in range(values.shape[1]):

            value = values[row, column]

            annotations[row, column] = (
                format_score(value, metric)
                if np.isfinite(value)
                else "N/A"
            )

    customdata = np.stack(
        [
            coverage.to_numpy(dtype=float),
            observations.to_numpy(dtype=float),
        ],
        axis=-1,
    )

    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=[
                pattern_label(pattern)
                for pattern in matrix.columns
            ],
            y=[
                model_label(model)
                for model in matrix.index
            ],
            text=annotations,
            texttemplate="%{text}",
            colorscale=[
                [0.0, "#166534"],
                [0.25, "#3F6212"],
                [0.50, "#854D0E"],
                [0.75, "#9A3412"],
                [1.0, "#991B1B"],
            ],
            customdata=customdata,
            colorbar={
                "title": METRICS[metric],
            },
            hoverongaps=False,
            hovertemplate=(
                "Model: %{y}<br>"
                "Pattern: %{x}<br>"
                "Error: %{text}<br>"
                "Series: %{customdata[0]}<br>"
                "Observations: %{customdata[1]}"
                "<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        xaxis_title="Demand pattern",
        yaxis_title=None,
    )

    figure.update_yaxes(
        autorange="reversed"
    )

    render_chart(
        figure,
        key=f"{prefix}_heatmap",
        height=max(
            380,
            42 * len(matrix.index) + 120,
        ),
    )

    st.caption(
        "Green represents relatively lower error "
        "and red represents relatively higher error "
        "within this heatmap. Colors do not represent "
        "fixed business accuracy thresholds."
    )

    st.caption(
        "Hover over a cell to inspect its series "
        "and validation observation counts."
    )


# ==========================================================
# BEST MODEL BY DEMAND PATTERN
# ==========================================================

def build_pattern_winners(
    report,
    metric,
):

    valid = finite_metric_rows(
        report,
        metric,
    )

    records = []

    for pattern, group in valid.groupby(
        "demand_pattern"
    ):

        group = group.sort_values(
            [metric, "model"]
        )

        best = group.iloc[0]

        tied = group.loc[
            np.isclose(
                group[metric],
                best[metric],
                rtol=0,
                atol=1e-8,
            )
        ]

        records.append({
            "demand_pattern": pattern,
            "best_model": best["model"],
            "ranking_metric": metric,
            "ranking_score": best[metric],
            "series_count": best["series_count"],
            "observations": best["observations"],
            "compared_models": len(group),
            "tied_models": ", ".join(
                tied["model"].astype(str)
            ),
            "tie_count": len(tied),
        })

    return pd.DataFrame(records)


def render_pattern_winners(
    report,
    metric,
):

    st.subheader(
        "Best-performing model by demand pattern"
    )

    winners = build_pattern_winners(
        report,
        metric,
    )

    if winners.empty:

        st.info(
            "No demand-pattern winners are available "
            "for the selected metric."
        )

        return

    patterns = get_ordered_patterns(
        winners
    )

    columns = st.columns(
        min(3, len(patterns))
    )

    for index, pattern in enumerate(
        patterns
    ):

        record = winners.loc[
            winners["demand_pattern"]
            == pattern
        ].iloc[0]

        with columns[
            index % len(columns)
        ]:

            with st.container(border=True):

                st.caption(
                    pattern_label(pattern)
                )

                if record["tie_count"] > 1:

                    st.markdown(
                        "**Tied models**"
                    )

                    st.write(
                        record["tied_models"]
                    )

                else:

                    st.markdown(
                        f"**{model_label(record['best_model'])}**"
                    )

                st.metric(
                    METRICS[metric],
                    format_score(
                        record["ranking_score"],
                        metric,
                    ),
                )

                st.caption(
                    f"{int(record['series_count'])} "
                    "comparable series"
                )

                if record["series_count"] < 3:

                    st.caption(
                        "Limited sample size"
                    )

    st.caption(
        "Pattern-level winners describe the pooled "
        "validation results. They are not automatic "
        "recommendations for every individual SKU."
    )

    with st.expander(
        "Detailed pattern winner report"
    ):

        display_table(winners)


# ==========================================================
# DEMAND PATTERN COVERAGE
# ==========================================================

def render_pattern_coverage(
    result,
    report,
    prefix,
):

    st.subheader(
        "Demand-pattern coverage"
    )

    diagnostics = (
        result.demand_diagnostics
    )

    if diagnostics.empty:

        st.info(
            "Demand diagnostics are unavailable."
        )

        return

    total = (
        diagnostics.groupby(
            "demand_pattern",
            dropna=False,
        )["unique_id"]
        .nunique()
        .reset_index(
            name="total_series"
        )
    )

    comparable = (
        report.groupby(
            "demand_pattern"
        )["series_count"]
        .max()
        .reset_index(
            name="comparable_series"
        )
    )

    coverage = total.merge(
        comparable,
        on="demand_pattern",
        how="outer",
    )

    for column in [
        "total_series",
        "comparable_series",
    ]:

        coverage[column] = (
            coverage[column]
            .fillna(0)
            .astype(int)
        )

    coverage["coverage_pct"] = (
        100
        * coverage["comparable_series"]
        / coverage["total_series"].replace(
            0, np.nan
        )
    )

    coverage["pattern_label"] = (
        coverage["demand_pattern"]
        .map(pattern_label)
    )

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=coverage["pattern_label"],
            y=coverage["total_series"],
            name="Total classified series",
            marker_color="#64748B",
        )
    )

    figure.add_trace(
        go.Bar(
            x=coverage["pattern_label"],
            y=coverage["comparable_series"],
            name="Comparable series",
            marker_color="#3B82F6",
        )
    )

    figure.update_layout(
        barmode="group",
        xaxis_title="Demand pattern",
        yaxis_title="Number of series",
    )

    render_chart(
        figure,
        key=f"{prefix}_coverage",
        height=380,
    )

    display_table(
        coverage.drop(
            columns=["pattern_label"]
        ),
        height=250,
    )

    st.caption(
        "Comparable series contain common observed "
        "validation points for every selected model. "
        "This does not necessarily mean that every "
        "validation fold was completed."
    )


# ==========================================================
# INDIVIDUAL PATTERN ANALYSIS
# ==========================================================

def render_individual_pattern(
    report,
    metric,
    prefix,
):

    st.subheader(
        "Explore an individual demand pattern"
    )

    patterns = get_ordered_patterns(
        report
    )

    pattern = st.selectbox(
        "Demand pattern",
        options=patterns,
        format_func=pattern_label,
        key=f"{prefix}_pattern",
    )

    description = PATTERN_DESCRIPTIONS.get(
        pattern,
        "",
    )

    if description:

        st.caption(description)

    data = report.loc[
        report["demand_pattern"]
        == pattern
    ].copy()

    valid = finite_metric_rows(
        data,
        metric,
    ).sort_values(metric)

    if valid.empty:

        st.info(
            "The selected metric is undefined "
            "for this demand pattern."
        )

        display_table(data)

        return

    figure = go.Figure(
        go.Bar(
            x=valid[metric],
            y=valid["model"].map(
                model_label
            ),
            orientation="h",
            marker_color=[
                get_model_color(model)
                for model in valid["model"]
            ],
            text=[
                format_score(value, metric)
                for value in valid[metric]
            ],
            textposition="auto",
        )
    )

    figure.update_layout(
        xaxis_title=METRICS[metric],
        yaxis_title=None,
    )

    figure.update_yaxes(
        autorange="reversed"
    )

    render_chart(
        figure,
        key=f"{prefix}_individual_pattern",
    )

    display_table(
        data.sort_values(
            metric,
            na_position="last",
        )
    )


# ==========================================================
# DEMAND PATTERN PAGE
# ==========================================================

def render_demand_pattern_analysis(
    result,
    analyzer,
    models,
    metric,
    prefix,
):

    report = (
        analyzer.build_demand_pattern_report(
            result=result,
            models=models,
        )
    )

    if report.empty:

        empty_state(
            title="No comparable demand-pattern results",
            description=(
                "Try selecting fewer models or "
                "review the validation coverage."
            ),
        )

        return

    metric_cards(
        [
            {
                "label": "Demand patterns",
                "value": report[
                    "demand_pattern"
                ].nunique(),
            },
            {
                "label": "Compared models",
                "value": report[
                    "model"
                ].nunique(),
            },
            {
                "label": "Comparable series",
                "value": int(
                    report.groupby(
                        "demand_pattern"
                    )["series_count"]
                    .max()
                    .sum()
                ),
            },
            {
                "label": "Ranking metric",
                "value": metric.upper(),
            },
        ],
        columns=4,
    )

    render_pattern_heatmap(
        report,
        metric,
        prefix,
    )

    render_pattern_winners(
        report,
        metric,
    )

    render_pattern_coverage(
        result,
        report,
        prefix,
    )

    render_individual_pattern(
        report,
        metric,
        prefix,
    )

    with st.expander(
        "Complete demand-pattern report"
    ):

        display_table(report)

    download_report(
        dataframe=report,
        filename="model_demand_pattern_analysis.csv",
        label="Download demand-pattern report",
        key=f"{prefix}_pattern_download",
    )

    st.caption(
        "Demand classifications are based on "
        "pre-holdout training history. "
        "They may change as new demand arrives."
    )


# ==========================================================
# MODEL CATEGORY ANALYSIS
# ==========================================================

def render_category_analysis(
    result,
    analyzer,
    models,
    metric,
    prefix,
):

    leaderboard = analyzer.build_leaderboard(
        result=result,
        ranking_metric=metric,
        models=models,
    )

    if leaderboard.empty:

        st.info(
            "No model-category results available."
        )

        return

    category_report = (
        analyzer.build_category_report(
            leaderboard
        )
    )

    valid = finite_metric_rows(
        leaderboard,
        "ranking_score",
    )

    if valid.empty:

        st.warning(
            "No comparable accuracy scores are "
            "available for the selected models."
        )

        display_table(category_report)

        return

    # Calculate the mean model score for the
    # currently selected ranking metric.

    category_scores = (
        valid.groupby("category")[
            "ranking_score"
        ]
        .agg(
            mean_model_score="mean",
            median_model_score="median",
            minimum_model_score="min",
            maximum_model_score="max",
        )
        .reset_index()
    )

    category_report = category_report.merge(
        category_scores,
        on="category",
        how="left",
        validate="one_to_one",
    )

    ranked_categories = finite_metric_rows(
        category_report,
        "mean_model_score",
    ).sort_values(
        "mean_model_score"
    )

    best_category = (
        ranked_categories.iloc[0]
    )

    metric_cards(
        [
            {
                "label": "Model categories",
                "value": len(category_report),
            },
            {
                "label": "Compared models",
                "value": len(valid),
            },
            {
                "label": "Lowest mean error category",
                "value": best_category[
                    "category"
                ],
            },
            {
                "label": "Mean model score",
                "value": format_score(
                    best_category[
                        "mean_model_score"
                    ],
                    metric,
                ),
            },
        ],
        columns=4,
    )

    st.subheader(
        "Mean accuracy by model category"
    )

    figure = go.Figure(
        go.Bar(
            x=ranked_categories["category"],
            y=ranked_categories[
                "mean_model_score"
            ],
            marker_color=[
                CATEGORY_COLORS.get(
                    category,
                    "#64748B",
                )
                for category in ranked_categories[
                    "category"
                ]
            ],
            text=[
                format_score(value, metric)
                for value in ranked_categories[
                    "mean_model_score"
                ]
            ],
            textposition="auto",
            customdata=ranked_categories[
                ["ranked_models"]
            ].to_numpy(),
            hovertemplate=(
                "Category: %{x}<br>"
                "Mean score: %{y:.4f}<br>"
                "Ranked models: %{customdata[0]}"
                "<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        xaxis_title="Model category",
        yaxis_title=(
            f"Mean model {METRICS[metric]}"
        ),
    )

    render_chart(
        figure,
        key=f"{prefix}_category_accuracy",
    )

    st.caption(
        "Category scores are arithmetic means "
        "of individual model scores. Each evaluated "
        "model receives equal weight."
    )

    # ------------------------------------------------------
    # INDIVIDUAL MODEL DISTRIBUTION
    # ------------------------------------------------------

    st.subheader(
        "Individual model performance"
    )

    valid["model_label"] = (
        valid["model"].map(model_label)
    )

    figure = px.strip(
        valid,
        x="category",
        y="ranking_score",
        color="category",
        hover_name="model_label",
        color_discrete_map=CATEGORY_COLORS,
        labels={
            "category": "Model category",
            "ranking_score": METRICS[metric],
        },
    )

    figure.update_traces(
        marker={
            "size": 12,
            "opacity": 0.85,
        }
    )

    render_chart(
        figure,
        key=f"{prefix}_category_distribution",
    )

    st.caption(
        "Each point represents one evaluated model, "
        "not an individual time series."
    )

    # ------------------------------------------------------
    # CATEGORY EXECUTION TIME
    # ------------------------------------------------------

    timings = finite_metric_rows(
        category_report,
        "mean_execution_seconds",
    )

    if not timings.empty:

        st.subheader(
            "Execution time by model category"
        )

        timings["mean_execution_ms"] = (
            timings["mean_execution_seconds"]
            * 1000
        )

        figure = px.bar(
            timings.sort_values(
                "mean_execution_ms"
            ),
            x="mean_execution_ms",
            y="category",
            orientation="h",
            color="category",
            color_discrete_map=CATEGORY_COLORS,
            labels={
                "mean_execution_ms":
                    "Mean model runtime (ms)",
                "category": "Model category",
            },
        )

        figure.update_yaxes(
            autorange="reversed"
        )

        render_chart(
            figure,
            key=f"{prefix}_category_runtime",
            height=350,
        )

    st.subheader(
        "Category comparison report"
    )

    display_table(category_report)

    with st.expander(
        "Individual model benchmark results"
    ):

        display_table(leaderboard)

    download_report(
        dataframe=category_report,
        filename="model_category_analysis.csv",
        label="Download category report",
        key=f"{prefix}_category_download",
    )

    st.info(
        "A category containing only one evaluated "
        "model cannot establish the performance "
        "of the entire model family. "
        "Category results also depend on which "
        "models are selected."
    )


# ==========================================================
# MAIN INTERFACE
# ==========================================================

def render_model_pattern_analysis(
    result,
    prefix="arena_patterns",
):

    section_header(
        "Demand-pattern and category analysis",
        (
            "Understand model performance across "
            "demand characteristics and model families."
        ),
    )

    analyzer = ModelBenchmarkAnalyzer()

    available_models = get_available_models(
        result
    )

    if not available_models:

        empty_state(
            title="No validation predictions available",
            description=(
                "Complete a forecasting experiment "
                "before exploring model performance."
            ),
        )

        return

    selected_view = st.radio(
        "Analysis type",
        options=[
            "Demand patterns",
            "Model categories",
        ],
        horizontal=True,
        key=f"{prefix}_analysis_type",
    )

    left, right = st.columns([2, 1])

    with left:

        selected_models = st.multiselect(
            "Models to include",
            options=available_models,
            default=available_models,
            format_func=model_label,
            key=f"{prefix}_models",
        )

    with right:

        metric = st.selectbox(
            "Comparison metric",
            options=list(METRICS),
            format_func=lambda value: METRICS[value],
            key=f"{prefix}_metric",
        )

    if not selected_models:

        st.info(
            "Select at least one model."
        )

        return

    st.caption(
        "Accuracy comparisons use common observed "
        "validation points across selected models. "
        "Changing the model selection may change "
        "the comparison dataset."
    )

    st.divider()

    try:

        if selected_view == "Demand patterns":

            render_demand_pattern_analysis(
                result=result,
                analyzer=analyzer,
                models=selected_models,
                metric=metric,
                prefix=f"{prefix}_demand",
            )

        else:

            render_category_analysis(
                result=result,
                analyzer=analyzer,
                models=selected_models,
                metric=metric,
                prefix=f"{prefix}_category",
            )

    except Exception as error:

        logger.error(
            "Pattern analysis failed: %s",
            type(error).__name__,
        )

        st.error(
            "Unable to generate the selected analysis."
        )

    st.divider()

    st.caption(
        "All accuracy comparisons on this page "
        "use backtesting results, not the "
        "independent final holdout."
    )
