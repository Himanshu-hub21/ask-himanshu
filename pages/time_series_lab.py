
"""
Ask Himanshu — Time Series Lab.

Interactive exploratory time series analytics.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.ui.time_series_exports import render_time_series_exports
from src.ui.time_series_demand import render_time_series_demand
from src.ui.time_series_outliers import render_time_series_outliers
from src.ui.time_series_stationarity import render_time_series_stationarity
from src.ui.time_series_decomposition import render_time_series_decomposition

from src.ui.components import (
    page_header,
    section_header,
    metric_cards,
    format_number,
    format_percentage,
    empty_state,
)

from src.ui.theme import (
    style_plotly_figure,
    get_plotly_config,
)

from src.ui.safe_display import safe_dataframe

from src.ui.time_series_data import (
    render_dataset_selection,
    render_series_configuration,
    calculate_series_statistics,
)


# ==========================================================
# CHART UTILITIES
# ==========================================================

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


# ==========================================================
# SERIES SUMMARY
# ==========================================================

def render_series_summary(
    series,
    statistics,
):

    metric_cards(
        [
            {
                "label": "Observations",
                "value": statistics[
                    "observed_periods"
                ],
            },
            {
                "label": "Frequency",
                "value": statistics[
                    "frequency"
                ],
            },
            {
                "label": "Mean demand",
                "value": format_number(
                    statistics["mean"]
                ),
            },
            {
                "label": "Zero demand",
                "value": format_percentage(
                    statistics["zero_pct"]
                ),
            },
        ],
        columns=4,
    )

    metric_cards(
        [
            {
                "label": "Minimum",
                "value": format_number(
                    statistics["minimum"]
                ),
            },
            {
                "label": "Maximum",
                "value": format_number(
                    statistics["maximum"]
                ),
            },
            {
                "label": "Standard deviation",
                "value": format_number(
                    statistics["std"]
                ),
            },
            {
                "label": "Missing values",
                "value": statistics[
                    "missing_values"
                ],
            },
        ],
        columns=4,
    )

    st.caption(
        f"Series: {series['unique_id'].iloc[0]} | "
        f"From {statistics['start_date']:%d %b %Y} "
        f"to {statistics['end_date']:%d %b %Y}"
    )

    if statistics["missing_values"] > 0:

        st.warning(
            "Missing observations are present. "
            "They are preserved during "
            "exploratory analysis."
        )

    if statistics["negative_count"] > 0:

        st.warning(
            "Negative target values detected. "
            "Some demand classification methods "
            "may not be applicable."
        )

    if statistics["frequency"] == (
        "Irregular / missing periods"
    ):

        st.warning(
            "The time series is irregular or "
            "contains missing timestamps."
        )


# ==========================================================
# HISTORICAL SERIES CHART
# ==========================================================

def render_history(
    series,
    statistics,
):

    st.subheader(
        "Historical time series"
    )

    left, right = st.columns(2)

    with left:

        show_mean = st.checkbox(
            "Show mean",
            value=True,
            key="lab_show_mean",
        )

    with right:

        show_median = st.checkbox(
            "Show median",
            value=False,
            key="lab_show_median",
        )

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=series["ds"],
            y=series["y"],
            mode=(
                "lines+markers"
                if len(series) <= 200
                else "lines"
            ),
            name="Actual demand",
            line={
                "color": "#60A5FA",
                "width": 2,
            },
            marker={
                "size": 5,
            },
            connectgaps=False,
            hovertemplate=(
                "Date: %{x}<br>"
                "Value: %{y:.2f}"
                "<extra></extra>"
            ),
        )
    )

    if (
        show_mean
        and np.isfinite(
            statistics["mean"]
        )
    ):

        figure.add_hline(
            y=statistics["mean"],
            line_dash="dash",
            line_color="#10B981",
            annotation_text="Mean",
        )

    if (
        show_median
        and np.isfinite(
            statistics["median"]
        )
    ):

        figure.add_hline(
            y=statistics["median"],
            line_dash="dot",
            line_color="#F59E0B",
            annotation_text="Median",
        )

    figure.update_layout(
        xaxis_title="Date",
        yaxis_title="Target value",
    )

    figure.update_xaxes(
        rangeslider_visible=True
    )

    render_chart(
        figure,
        key="lab_history_chart",
        height=480,
    )

    st.caption(
        "Use the range slider to explore "
        "different historical periods. "
        "Statistics describe the entire "
        "selected series."
    )


# ==========================================================
# TARGET DISTRIBUTION
# ==========================================================

def render_distribution(
    series,
):

    values = series["y"].dropna()

    if values.empty:

        st.info(
            "No observed values are available."
        )

        return

    st.subheader(
        "Target distribution"
    )

    left, right = st.columns(2)

    with left:

        histogram = go.Figure(
            go.Histogram(
                x=values,
                nbinsx=min(
                    40,
                    max(
                        5,
                        int(
                            np.sqrt(
                                len(values)
                            )
                        ),
                    ),
                ),
                marker_color="#3B82F6",
                name="Observations",
            )
        )

        histogram.update_layout(
            xaxis_title="Target value",
            yaxis_title="Frequency",
        )

        render_chart(
            histogram,
            key="lab_histogram",
            height=350,
        )

    with right:

        boxplot = go.Figure(
            go.Box(
                y=values,
                name="Target",
                marker_color="#8B5CF6",
                boxpoints="outliers",
            )
        )

        boxplot.update_layout(
            yaxis_title="Target value",
        )

        render_chart(
            boxplot,
            key="lab_boxplot",
            height=350,
        )

    st.caption(
        "The box plot highlights potential "
        "extreme observations using its "
        "interquartile-range convention. "
        "Extreme values are not automatically "
        "classified as data errors."
    )


# ==========================================================
# DESCRIPTIVE STATISTICS
# ==========================================================

def render_statistics_table(
    statistics,
):

    st.subheader(
        "Descriptive statistics"
    )

    labels = {
        "total_periods": "Total records",
        "observed_periods": "Observed records",
        "missing_values": "Missing values",
        "start_date": "Start date",
        "end_date": "End date",
        "frequency": "Inferred frequency",
        "mean": "Mean",
        "median": "Median",
        "std": "Population standard deviation",
        "minimum": "Minimum",
        "maximum": "Maximum",
        "total": "Total",
        "zero_count": "Zero observations",
        "zero_pct": "Zero observations (%)",
        "negative_count": "Negative observations",
        "coefficient_of_variation":
            "Coefficient of variation",
        "q1": "25th percentile",
        "q3": "75th percentile",
    }

    records = []

    for key, value in statistics.items():

        if isinstance(
            value,
            pd.Timestamp,
        ):

            display = value.strftime(
                "%Y-%m-%d"
            )

        elif isinstance(
            value,
            (float, np.floating),
        ):

            display = format_number(
                value,
                decimals=4,
            )

        else:

            display = str(value)

        records.append({
            "Statistic": labels.get(
                key,
                key,
            ),
            "Value": display,
        })

    safe_dataframe(
        pd.DataFrame(records),
        use_container_width=True,
        hide_index=True,
        height=450,
    )


# ==========================================================
# PAGE INITIALIZATION
# ==========================================================

page_header(
    title="Time Series Lab",
    description=(
        "Explore historical data, understand "
        "demand behavior and diagnose time "
        "series characteristics."
    ),
    icon="📈",
)

st.caption(
    "Independent exploratory analysis. "
    "No forecasting experiment is required."
)

dataframe = render_dataset_selection()

if dataframe is None:

    empty_state(
        title="Choose a dataset to begin",
        description=(
            "Load a sample dataset, upload "
            "your own data or reuse a dataset "
            "from Forecasting Studio."
        ),
    )

    st.stop()

st.divider()

series = render_series_configuration(
    dataframe
)

if series is None:

    st.stop()

if series["y"].notna().sum() == 0:

    st.warning(
        "The selected series contains "
        "no observed target values."
    )

    st.stop()

statistics = calculate_series_statistics(
    series
)

st.divider()

section_header(
    "3. Time series analysis",
    "Explore the selected historical series.",
)

selected_view = st.radio(
    "Analysis view",
    options=[
        "Overview",
        "Decomposition",
        "Stationarity",
        "Outliers and rolling statistics",
        "Demand profile",
        "Analytical exports",
    ],
    horizontal=True,
    key="lab_analysis_view",
)

st.divider()

if selected_view == "Overview":

    render_series_summary(
        series,
        statistics,
    )

    render_history(
        series,
        statistics,
    )

    render_distribution(
        series,
    )

    render_statistics_table(
        statistics,
    )

    with st.expander(
        "Selected time series data"
    ):

        safe_dataframe(
            series,
            use_container_width=True,
            hide_index=True,
        )

elif selected_view == "Decomposition":

    render_time_series_decomposition(
        series=series,
        statistics=statistics,
    )

elif selected_view == "Stationarity":

    render_time_series_stationarity(
        series=series,
        statistics=statistics,
    )

elif selected_view == "Outliers and rolling statistics":

    render_time_series_outliers(
        series=series,
        statistics=statistics,
    )

elif selected_view == "Demand profile":

    render_time_series_demand(
        series=series,
        statistics=statistics,
    )

elif selected_view == "Analytical exports":

    render_time_series_exports(
        series=series,
        statistics=statistics,
    )

else:

    empty_state(
        title=selected_view,
        description=(
            "This analytical module will be "
            "enabled in the next development steps."
        ),
    )

st.divider()

st.caption(
    "Time Series Lab processes data within "
    "the application session. It does not "
    "send uploaded datasets to Pinecone "
    "or Groq."
)






