
"""
Ask Himanshu — Head-to-head model comparison.
"""

import hashlib

import numpy as np
import pandas as pd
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
)


METRICS = {
    "wmape": "WMAPE (%)",
    "mae": "MAE",
    "rmse": "RMSE",
    "mape": "MAPE (%)",
}

COLOR_A = "#3B82F6"
COLOR_B = "#10B981"


def model_label(model):
    labels = {
        "naive": "Naive",
        "seasonal_naive": "Seasonal Naive",
        "recursive_6ma": "Recursive 6MA",
        "auto_ets": "AutoETS",
        "auto_arima": "AutoARIMA",
        "croston": "Croston",
        "tsb": "TSB",
        "chronos_bolt_tiny": "Chronos-Bolt Tiny",
    }

    return labels.get(
        model,
        str(model).replace("_", " ").title(),
    )


def render_chart(figure, key, height=420):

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


def format_score(value, metric):

    if metric in {"wmape", "mape"}:
        return format_percentage(value)

    return format_number(value)


def render_win_distribution(
    comparison,
    model_a,
    model_b,
    prefix,
):

    figure = go.Figure(
        go.Pie(
            labels=[
                model_label(model_a),
                model_label(model_b),
                "Ties",
                "Undefined",
            ],
            values=[
                comparison["wins_a"],
                comparison["wins_b"],
                comparison["ties"],
                comparison["undefined"],
            ],
            marker={
                "colors": [
                    COLOR_A,
                    COLOR_B,
                    "#64748B",
                    "#F59E0B",
                ]
            },
            hole=0.6,
            textinfo="label+value",
        )
    )

    render_chart(
        figure,
        f"{prefix}_wins",
        height=350,
    )


def render_series_comparison(
    report,
    model_a,
    model_b,
    metric,
    prefix,
):

    valid = report.loc[
        np.isfinite(report["score_a"])
        & np.isfinite(report["score_b"])
    ].copy()

    if valid.empty:

        st.info(
            "The selected metric is undefined "
            "for all comparable series."
        )

        return

    valid["unique_id"] = (
        valid["unique_id"].astype(str)
    )

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=valid["unique_id"],
            y=valid["score_a"],
            name=model_label(model_a),
            marker_color=COLOR_A,
        )
    )

    figure.add_trace(
        go.Bar(
            x=valid["unique_id"],
            y=valid["score_b"],
            name=model_label(model_b),
            marker_color=COLOR_B,
        )
    )

    figure.update_layout(
        barmode="group",
        xaxis_title="Time series",
        yaxis_title=METRICS[metric],
    )

    render_chart(
        figure,
        f"{prefix}_series_scores",
    )

    st.subheader("Relative error improvement")

    # Model A is the reference.
    # Positive improvement means Model B
    # has a lower error than Model A.

    reference = valid["score_a"].where(
        valid["score_a"] > 0,
        np.nan,
    )

    valid["improvement_pct"] = (
        100
        * (valid["score_a"] - valid["score_b"])
        / reference
    )

    improvement = valid.loc[
        np.isfinite(valid["improvement_pct"])
    ].sort_values("improvement_pct")

    if improvement.empty:

        st.info(
            "Relative improvement is undefined "
            "because the reference error is zero."
        )

        return

    figure = go.Figure(
        go.Bar(
            x=improvement["improvement_pct"],
            y=improvement["unique_id"],
            orientation="h",
            marker_color=[
                COLOR_B if value > 0
                else COLOR_A if value < 0
                else "#64748B"
                for value in improvement[
                    "improvement_pct"
                ]
            ],
            text=[
                f"{value:.2f}%"
                for value in improvement[
                    "improvement_pct"
                ]
            ],
            textposition="auto",
        )
    )

    figure.add_vline(
        x=0,
        line_dash="dash",
        line_color="#94A3B8",
    )

    figure.update_layout(
        xaxis_title="Model B improvement (%)",
        yaxis_title="Time series",
    )

    render_chart(
        figure,
        f"{prefix}_improvement",
    )

    st.caption(
        "Positive values favor Model B. "
        "Negative values favor Model A. "
        "Series with zero reference error "
        "are excluded from this chart."
    )


def render_paired_predictions(
    predictions,
    model_a,
    model_b,
    prefix,
):

    st.subheader("Paired validation forecasts")

    if predictions.empty:

        st.info(
            "No common validation predictions."
        )

        return

    series_options = sorted(
        predictions["unique_id"]
        .astype(str)
        .unique()
        .tolist()
    )

    selected_series = st.selectbox(
        "Select time series",
        options=series_options,
        key=f"{prefix}_series",
    )

    series_data = predictions.loc[
        predictions["unique_id"].astype(str)
        == selected_series
    ].copy()

    folds = sorted(
        series_data["fold_id"]
        .unique()
        .tolist()
    )

    series_hash = hashlib.sha256(
        selected_series.encode("utf-8")
    ).hexdigest()[:12]

    selected_fold = st.selectbox(
        "Validation fold",
        options=folds,
        key=f"{prefix}_{series_hash}_fold",
    )

    data = series_data.loc[
        series_data["fold_id"] == selected_fold
    ].sort_values("ds")

    actuals = data[
        ["ds", "actual"]
    ].drop_duplicates("ds")

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=actuals["ds"],
            y=actuals["actual"],
            name="Actual",
            mode="lines+markers",
            line={
                "color": "#E2E8F0",
                "width": 3,
            },
        )
    )

    for model, color in [
        (model_a, COLOR_A),
        (model_b, COLOR_B),
    ]:

        model_data = data.loc[
            data["model"] == model
        ]

        figure.add_trace(
            go.Scatter(
                x=model_data["ds"],
                y=model_data["prediction"],
                name=model_label(model),
                mode="lines+markers",
                line={
                    "color": color,
                    "dash": "dash",
                },
            )
        )

    figure.update_layout(
        xaxis_title="Validation date",
        yaxis_title="Demand",
    )

    render_chart(
        figure,
        f"{prefix}_paired_forecasts",
        height=460,
    )

    # Absolute error comparison.

    figure = go.Figure()

    for model, color in [
        (model_a, COLOR_A),
        (model_b, COLOR_B),
    ]:

        model_data = data.loc[
            data["model"] == model
        ].copy()

        absolute_error = (
            model_data["prediction"]
            - model_data["actual"]
        ).abs()

        figure.add_trace(
            go.Bar(
                x=model_data["ds"],
                y=absolute_error,
                name=model_label(model),
                marker_color=color,
            )
        )

    figure.update_layout(
        barmode="group",
        xaxis_title="Validation date",
        yaxis_title="Absolute error",
    )

    st.subheader("Period-level absolute errors")

    render_chart(
        figure,
        f"{prefix}_paired_errors",
        height=350,
    )

    with st.expander(
        "Detailed validation predictions"
    ):

        safe_dataframe(
            data[
                [
                    "ds",
                    "model",
                    "actual",
                    "prediction",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )


def render_head_to_head(
    result,
    prefix="arena_comparison",
):

    section_header(
        "Head-to-head comparison",
        (
            "Compare two forecasting models "
            "using identical validation observations."
        ),
    )

    analyzer = ModelBenchmarkAnalyzer()

    predictions = result.backtesting.predictions

    if (
        predictions.empty
        or "model" not in predictions.columns
    ):

        empty_state(
            title="No validation predictions",
            description=(
                "Run a forecasting experiment "
                "with at least two models."
            ),
        )

        return

    models = sorted(
        predictions["model"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if len(models) < 2:

        empty_state(
            title="Two models required",
            description=(
                "The current experiment contains "
                "fewer than two models with "
                "successful predictions."
            ),
        )

        return

    left, middle, right = st.columns(3)

    with left:

        model_a = st.selectbox(
            "Model A — Reference",
            options=models,
            format_func=model_label,
            key=f"{prefix}_model_a",
        )

    alternatives = [
        model
        for model in models
        if model != model_a
    ]

    with middle:

        model_b = st.selectbox(
            "Model B — Challenger",
            options=alternatives,
            format_func=model_label,
            key=f"{prefix}_model_b_{model_a}",
        )

    with right:

        metric = st.selectbox(
            "Comparison metric",
            options=list(METRICS),
            format_func=lambda value: METRICS[value],
            key=f"{prefix}_metric",
        )

    comparison = analyzer.compare_models(
        result=result,
        model_a=model_a,
        model_b=model_b,
        metric=metric,
    )

    report = comparison["comparison"]

    if report.empty:

        st.warning(
            "These models do not share any "
            "comparable validation observations."
        )

        return

    metric_cards(
        [
            {
                "label": "Comparable series",
                "value": comparison["compared_series"],
            },
            {
                "label": f"{model_label(model_a)} wins",
                "value": comparison["wins_a"],
            },
            {
                "label": f"{model_label(model_b)} wins",
                "value": comparison["wins_b"],
            },
            {
                "label": "Ties",
                "value": comparison["ties"],
            },
        ],
        columns=4,
    )

    if comparison["undefined"] > 0:

        st.warning(
            f"{comparison['undefined']} series "
            "have undefined comparison metrics."
        )

    if comparison["wins_a"] > comparison["wins_b"]:

        st.success(
            f"{model_label(model_a)} wins "
            "on more comparable time series."
        )

    elif comparison["wins_b"] > comparison["wins_a"]:

        st.success(
            f"{model_label(model_b)} wins "
            "on more comparable time series."
        )

    else:

        st.info(
            "Neither model wins on more series."
        )

    comparable = analyzer.get_comparable_predictions(
        predictions,
        models=[model_a, model_b],
    )

    metrics_a = analyzer.calculate_metrics(
        comparable.loc[
            comparable["model"] == model_a
        ]
    )

    metrics_b = analyzer.calculate_metrics(
        comparable.loc[
            comparable["model"] == model_b
        ]
    )

    score_a = metrics_a[metric]
    score_b = metrics_b[metric]

    relative_improvement = (
        100 * (score_a - score_b) / score_a
        if (
            np.isfinite(score_a)
            and np.isfinite(score_b)
            and score_a > 0
        )
        else np.nan
    )

    st.subheader("Pooled accuracy comparison")

    metric_cards(
        [
            {
                "label": model_label(model_a),
                "value": format_score(score_a, metric),
            },
            {
                "label": model_label(model_b),
                "value": format_score(score_b, metric),
            },
            {
                "label": "Model B improvement",
                "value": format_percentage(
                    relative_improvement
                ),
            },
            {
                "label": "Common observations",
                "value": metrics_a["observations"],
            },
        ],
        columns=4,
    )

    st.caption(
        "Pooled accuracy and per-series win counts "
        "measure different aspects of performance. "
        "A model may win on more series but still "
        "have a higher pooled error."
    )

    render_win_distribution(
        comparison,
        model_a,
        model_b,
        prefix,
    )

    render_series_comparison(
        report,
        model_a,
        model_b,
        metric,
        prefix,
    )

    render_paired_predictions(
        comparable,
        model_a,
        model_b,
        prefix,
    )

    st.subheader("Detailed comparison report")

    safe_dataframe(
        report,
        use_container_width=True,
        hide_index=True,
    )

    # Protect user-supplied series identifiers
    # from spreadsheet formula interpretation.

    export_report = report.copy()

    export_report["unique_id"] = (
        export_report["unique_id"]
        .astype(str)
        .map(
            lambda value: "'" + value
            if value.lstrip().startswith(
                ("=", "+", "-", "@")
            )
            else value
        )
    )

    st.download_button(
        "Download comparison CSV",
        data=export_report.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="model_head_to_head.csv",
        mime="text/csv",
        on_click="ignore",
        key=f"{prefix}_download",
    )

    st.caption(
        "Comparisons use common observed "
        "backtesting points, not independent "
        "final holdout results."
    )
