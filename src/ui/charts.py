
"""
Reusable Plotly visualizations for Ask Himanshu.
"""

import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots

from src.ui.theme import (
    COLORS,
    CHART_COLORS,
    get_model_color,
    get_demand_pattern_color,
    style_plotly_figure,
)


def select_series(
    dataframe: pd.DataFrame,
    series_id: str,
) -> pd.DataFrame:
    """Select and sort one time series."""

    if dataframe is None or dataframe.empty:
        return pd.DataFrame()

    if "unique_id" not in dataframe.columns:
        raise ValueError("Missing unique_id column.")

    result = dataframe.loc[
        dataframe["unique_id"].astype(str)
        == str(series_id)
    ].copy()

    if "ds" in result.columns:
        result = result.sort_values("ds")

    return result


def empty_figure(
    message: str = "No data available",
    height: int = 350,
) -> go.Figure:
    """Return an empty chart with a descriptive message."""

    figure = go.Figure()

    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"color": COLORS["text_secondary"]},
    )

    style_plotly_figure(
        figure,
        height=height,
        show_legend=False,
    )

    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)

    return figure


def add_prediction_intervals(
    figure: go.Figure,
    dataframe: pd.DataFrame,
    stage: str = "Future",
) -> None:
    """Add available prediction intervals."""

    if dataframe.empty:
        return

    levels = []

    for column in dataframe.columns:

        if column.startswith("lower_"):

            level = column.removeprefix("lower_")

            if level.isdigit():

                upper = f"upper_{level}"

                if upper in dataframe.columns:
                    levels.append(int(level))

    for level in sorted(set(levels), reverse=True):

        lower = f"lower_{level}"
        upper = f"upper_{level}"

        bounds = dataframe.dropna(
            subset=[lower, upper]
        )

        if bounds.empty:
            continue

        color = CHART_COLORS.get(
            f"interval_{level}",
            "rgba(96,165,250,0.15)",
        )

        figure.add_trace(
            go.Scatter(
                x=bounds["ds"],
                y=bounds[upper],
                mode="lines",
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
            )
        )

        figure.add_trace(
            go.Scatter(
                x=bounds["ds"],
                y=bounds[lower],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=color,
                name=f"{stage} {level}% interval",
                hoverinfo="skip",
            )
        )


def forecast_chart(
    historical_data: pd.DataFrame,
    holdout_predictions: pd.DataFrame,
    future_forecasts: pd.DataFrame,
    series_id: str,
    show_intervals: bool = True,
    height: int = 480,
) -> go.Figure:
    """Plot actuals, holdout predictions and future forecasts."""

    history = select_series(
        historical_data,
        series_id,
    )

    holdout = select_series(
        holdout_predictions,
        series_id,
    )

    future = select_series(
        future_forecasts,
        series_id,
    )

    if history.empty and future.empty and holdout.empty:
        return empty_figure(height=height)

    figure = go.Figure()

    if show_intervals:

        add_prediction_intervals(
            figure,
            holdout,
            stage="Holdout",
        )

        add_prediction_intervals(
            figure,
            future,
            stage="Future",
        )

    if not history.empty:

        actual = history["y"].copy()

        for flag in [
            "is_missing_actual",
            "is_inserted_period",
            "is_imputed",
        ]:

            if flag in history.columns:

                actual = actual.mask(
                    history[flag].fillna(False)
                )

        figure.add_trace(
            go.Scatter(
                x=history["ds"],
                y=actual,
                mode="lines",
                name="Historical actual",
                connectgaps=False,
                line={
                    "color": CHART_COLORS["actual"],
                    "width": 2,
                },
            )
        )

    if not holdout.empty:

        figure.add_trace(
            go.Scatter(
                x=holdout["ds"],
                y=holdout["prediction"],
                mode="lines+markers",
                name="Holdout prediction",
                line={
                    "color": CHART_COLORS["holdout"],
                    "dash": "dash",
                    "width": 2,
                },
            )
        )

        figure.add_vline(
            x=holdout["ds"].min(),
            line_dash="dot",
            line_color=CHART_COLORS["holdout"],
            opacity=0.6,
        )

    if not future.empty:

        figure.add_trace(
            go.Scatter(
                x=future["ds"],
                y=future["prediction"],
                mode="lines+markers",
                name="Future forecast",
                line={
                    "color": CHART_COLORS["forecast"],
                    "dash": "dash",
                    "width": 2.5,
                },
            )
        )

        figure.add_vline(
            x=future["ds"].min(),
            line_dash="dot",
            line_color=CHART_COLORS["forecast"],
            opacity=0.6,
        )

    style_plotly_figure(
        figure,
        height=height,
    )

    figure.update_layout(
        title=f"Forecast — {series_id}",
        hovermode="x unified",
        xaxis_title="Date",
        yaxis_title="Demand",
    )

    return figure


def model_comparison_chart(
    rankings: pd.DataFrame,
    series_id: str,
    height: int = 420,
) -> go.Figure:
    """Compare model selection scores for one series."""

    data = select_series(rankings, series_id)

    if data.empty:
        return empty_figure(height=height)

    data = data.sort_values(
        "selection_rank",
        ascending=False,
    )

    metric = str(
        data["selection_metric"].iloc[0]
    ).upper()

    colors = [
        CHART_COLORS["champion"]
        if champion
        else get_model_color(model)

        for model, champion in zip(
            data["model"],
            data["is_champion"],
        )
    ]

    figure = go.Figure(
        go.Bar(
            x=data["selection_score"],
            y=data["model"],
            orientation="h",
            marker_color=colors,
            text=data["selection_score"].round(3),
            textposition="auto",
            name=metric,
        )
    )

    style_plotly_figure(
        figure,
        height=height,
        show_legend=False,
    )

    figure.update_layout(
        title=f"Model comparison — {series_id}",
        xaxis_title=f"{metric} (lower is better)",
        yaxis_title="Model",
    )

    return figure


def demand_distribution_chart(
    diagnostics: pd.DataFrame,
    height: int = 350,
) -> go.Figure:
    """Plot the distribution of demand classifications."""

    if diagnostics is None or diagnostics.empty:
        return empty_figure(height=height)

    counts = (
        diagnostics["demand_pattern"]
        .value_counts()
    )

    figure = go.Figure(
        go.Pie(
            labels=counts.index.tolist(),
            values=counts.values.tolist(),
            hole=0.55,
            marker={
                "colors": [
                    get_demand_pattern_color(pattern)
                    for pattern in counts.index
                ]
            },
            textinfo="percent+label",
        )
    )

    style_plotly_figure(
        figure,
        height=height,
    )

    figure.update_layout(
        title="Demand pattern distribution",
    )

    return figure


def demand_classification_chart(
    diagnostics: pd.DataFrame,
    height: int = 420,
) -> go.Figure:
    """Visualize ADI and CV-squared demand classification."""

    if diagnostics is None or diagnostics.empty:
        return empty_figure(height=height)

    data = diagnostics.copy()

    data["adi"] = pd.to_numeric(
        data["adi"],
        errors="coerce",
    )

    data["cv2"] = pd.to_numeric(
        data["cv2"],
        errors="coerce",
    )

    data = data.replace(
        [float("inf"), float("-inf")],
        float("nan"),
    ).dropna(subset=["adi", "cv2"])

    if data.empty:
        return empty_figure(
            "No finite ADI and CV² values available.",
            height=height,
        )

    figure = go.Figure()

    for pattern, group in data.groupby("demand_pattern"):

        figure.add_trace(
            go.Scatter(
                x=group["adi"],
                y=group["cv2"],
                mode="markers",
                name=str(pattern),
                text=group["unique_id"],
                marker={
                    "size": 12,
                    "color": get_demand_pattern_color(
                        pattern
                    ),
                },
                hovertemplate=(
                    "Series: %{text}<br>"
                    "ADI: %{x:.3f}<br>"
                    "CV²: %{y:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    figure.add_vline(
        x=1.32,
        line_dash="dash",
        line_color=COLORS["text_secondary"],
    )

    figure.add_hline(
        y=0.49,
        line_dash="dash",
        line_color=COLORS["text_secondary"],
    )

    style_plotly_figure(
        figure,
        height=height,
    )

    figure.update_layout(
        title="Demand classification — ADI vs CV²",
        xaxis_title="Average Demand Interval",
        yaxis_title="Squared Coefficient of Variation",
    )

    return figure


def decomposition_chart(
    decomposition: pd.DataFrame,
    dates=None,
    height: int = 650,
) -> go.Figure:
    """Plot observed, trend, seasonal and residual components."""

    if decomposition is None or decomposition.empty:
        return empty_figure(height=height)

    components = [
        ("observed", "Observed", CHART_COLORS["actual"]),
        ("trend", "Trend", CHART_COLORS["trend"]),
        ("seasonal", "Seasonal", CHART_COLORS["seasonal"]),
        ("residual", "Residual", CHART_COLORS["residual"]),
    ]

    x = (
        dates
        if dates is not None
        else decomposition.index
    )

    if len(x) != len(decomposition):
        raise ValueError("Dates and decomposition length differ.")

    figure = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=[
            item[1] for item in components
        ],
    )

    for row, (column, label, color) in enumerate(
        components,
        start=1,
    ):

        figure.add_trace(
            go.Scatter(
                x=x,
                y=decomposition[column],
                mode="lines",
                name=label,
                line={
                    "color": color,
                    "width": 1.8,
                },
            ),
            row=row,
            col=1,
        )

    style_plotly_figure(
        figure,
        height=height,
        show_legend=False,
    )

    figure.update_yaxes(
        gridcolor=COLORS["border"],
    )

    return figure


def forecast_error_chart(
    holdout_predictions: pd.DataFrame,
    series_id: str,
    height: int = 350,
) -> go.Figure:
    """Plot signed forecast errors: prediction minus actual."""

    data = select_series(
        holdout_predictions,
        series_id,
    )

    if data.empty:
        return empty_figure(height=height)

    data = data.dropna(
        subset=["actual", "prediction"]
    ).copy()

    if data.empty:
        return empty_figure(height=height)

    data["error"] = (
        data["prediction"] - data["actual"]
    )

    colors = [
        CHART_COLORS["positive_error"]
        if error > 0
        else CHART_COLORS["negative_error"]

        for error in data["error"]
    ]

    figure = go.Figure(
        go.Bar(
            x=data["ds"],
            y=data["error"],
            marker_color=colors,
            name="Forecast error",
        )
    )

    figure.add_hline(
        y=0,
        line_color=COLORS["text_secondary"],
    )

    style_plotly_figure(
        figure,
        height=height,
        show_legend=False,
    )

    figure.update_layout(
        title=f"Holdout forecast errors — {series_id}",
        xaxis_title="Date",
        yaxis_title="Prediction − Actual",
    )

    return figure
