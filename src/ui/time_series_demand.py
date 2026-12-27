
"""
Ask Himanshu — Demand profiling.

Demand classification, zero-demand analysis,
demand intervals and model recommendations.
"""

from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.demand_pattern import (
    DemandPatternClassifier,
)

from src.ui.components import (
    section_header,
    metric_cards,
    format_number,
    format_percentage,
)

from src.ui.safe_display import safe_dataframe

from src.ui.theme import (
    style_plotly_figure,
    get_plotly_config,
)

from src.ui.model_comparison import model_label


MAX_OBSERVATIONS = 50_000

ADI_THRESHOLD = 1.32
CV2_THRESHOLD = 0.49

PATTERN_COLORS = {
    "smooth": "#10B981",
    "erratic": "#F59E0B",
    "intermittent": "#3B82F6",
    "lumpy": "#EF4444",
    "all_zero": "#94A3B8",
    "insufficient_history": "#94A3B8",
    "negative_demand": "#EF4444",
}

PATTERN_DESCRIPTIONS = {
    "smooth": (
        "Frequent demand with relatively "
        "stable nonzero quantities."
    ),
    "erratic": (
        "Frequent demand with highly "
        "variable quantities."
    ),
    "intermittent": (
        "Infrequent demand with relatively "
        "stable nonzero quantities."
    ),
    "lumpy": (
        "Infrequent demand with highly "
        "variable quantities."
    ),
    "all_zero": (
        "No positive demand was observed."
    ),
    "insufficient_history": (
        "Insufficient history or positive "
        "demand events for reliable classification."
    ),
    "negative_demand": (
        "Negative values are present. "
        "Standard demand classification "
        "may not be appropriate."
    ),
}


# ==========================================================
# HISTORY PREPARATION
# ==========================================================

def prepare_demand_history(
    series,
    missing_strategy="error",
):

    if not {"ds", "y"}.issubset(
        series.columns
    ):
        raise ValueError(
            "Date and target columns are required."
        )

    if missing_strategy not in {
        "error",
        "zero",
    }:
        raise ValueError(
            "Unsupported missing-value strategy."
        )

    data = (
        series.copy(deep=True)
        .sort_values("ds")
        .reset_index(drop=True)
    )

    if data.empty:
        raise ValueError(
            "The selected series is empty."
        )

    if len(data) > MAX_OBSERVATIONS:
        raise ValueError(
            f"Maximum observations: "
            f"{MAX_OBSERVATIONS:,}."
        )

    if (
        data["ds"].isna().any()
        or data["ds"].duplicated().any()
    ):
        raise ValueError(
            "Missing or duplicate timestamps detected."
        )

    if len(data) >= 3:

        frequency = pd.infer_freq(
            pd.DatetimeIndex(data["ds"])
        )

        if frequency is None:
            raise ValueError(
                "Demand profiling requires regularly "
                "spaced observations. Resolve missing "
                "timestamps before analysis."
            )

    numeric = pd.to_numeric(
        data["y"],
        errors="coerce",
    )

    invalid = (
        data["y"].notna()
        & numeric.isna()
    )

    if invalid.any():
        raise ValueError(
            "Non-numeric demand values detected."
        )

    data["y"] = numeric.astype(float)

    if np.isinf(data["y"]).any():
        raise ValueError(
            "Infinite demand values detected."
        )

    if data["y"].notna().sum() == 0:
        raise ValueError(
            "No observed demand values."
        )

    data["original_y"] = data["y"]

    data["is_imputed"] = data["y"].isna()

    if data["y"].isna().any():

        if missing_strategy == "error":
            raise ValueError(
                "Missing demand values detected. "
                "Resolve them or explicitly choose "
                "zero replacement."
            )

        data["y"] = data["y"].fillna(0)

    return data


# ==========================================================
# DEMAND CLASSIFICATION
# ==========================================================

def normalize_pattern(value):

    return str(
        getattr(value, "value", value)
    ).lower()


def classify_demand(data):

    classifier = DemandPatternClassifier()

    result = classifier.classify(
        data["y"].to_numpy(dtype=float)
    )

    return result


# ==========================================================
# ZERO-DEMAND STREAKS
# ==========================================================

def build_zero_demand_runs(data):

    records = []

    zero_mask = (
        data["y"].eq(0).to_numpy()
    )

    start = None

    for index, is_zero in enumerate(
        zero_mask
    ):

        if is_zero and start is None:
            start = index

        elif not is_zero and start is not None:

            records.append({
                "start_date": data.iloc[start]["ds"],
                "end_date": data.iloc[index - 1]["ds"],
                "zero_periods": index - start,
                "is_trailing": False,
                "imputed_periods": int(
                    data.iloc[start:index][
                        "is_imputed"
                    ].sum()
                ),
            })

            start = None

    if start is not None:

        records.append({
            "start_date": data.iloc[start]["ds"],
            "end_date": data.iloc[-1]["ds"],
            "zero_periods": len(data) - start,
            "is_trailing": True,
            "imputed_periods": int(
                data.iloc[start:][
                    "is_imputed"
                ].sum()
            ),
        })

    return pd.DataFrame(
        records,
        columns=[
            "start_date",
            "end_date",
            "zero_periods",
            "is_trailing",
            "imputed_periods",
        ],
    )


# ==========================================================
# DEMAND INTERVALS
# ==========================================================

def build_demand_intervals(data):

    positions = np.flatnonzero(
        data["y"].to_numpy() > 0
    )

    records = []

    for previous, current in zip(
        positions[:-1],
        positions[1:],
    ):

        records.append({
            "previous_demand_date": (
                data.iloc[previous]["ds"]
            ),
            "current_demand_date": (
                data.iloc[current]["ds"]
            ),
            "interval_periods": int(
                current - previous
            ),
            "current_demand": float(
                data.iloc[current]["y"]
            ),
        })

    return pd.DataFrame(
        records,
        columns=[
            "previous_demand_date",
            "current_demand_date",
            "interval_periods",
            "current_demand",
        ],
    )


# ==========================================================
# DEMAND PROFILE
# ==========================================================

def build_demand_profile(
    series,
    missing_strategy="error",
):

    data = prepare_demand_history(
        series,
        missing_strategy=missing_strategy,
    )

    classification = classify_demand(data)

    pattern = normalize_pattern(
        classification.demand_pattern
    )

    zero_runs = build_zero_demand_runs(data)

    intervals = build_demand_intervals(data)

    positive = data.loc[
        data["y"] > 0,
        "y",
    ]

    total_periods = len(data)

    positive_periods = int(
        data["y"].gt(0).sum()
    )

    zero_periods = int(
        data["y"].eq(0).sum()
    )

    negative_periods = int(
        data["y"].lt(0).sum()
    )

    summary = {
        "demand_pattern": pattern,
        "total_periods": total_periods,
        "positive_periods": positive_periods,
        "zero_periods": zero_periods,
        "negative_periods": negative_periods,
        "zero_demand_pct": (
            100 * zero_periods / total_periods
        ),
        "positive_demand_pct": (
            100 * positive_periods / total_periods
        ),
        "imputed_periods": int(
            data["is_imputed"].sum()
        ),
        "total_demand": float(
            data["y"].sum()
        ),
        "mean_demand": float(
            data["y"].mean()
        ),
        "median_demand": float(
            data["y"].median()
        ),
        "mean_positive_demand": (
            float(positive.mean())
            if not positive.empty
            else np.nan
        ),
        "median_positive_demand": (
            float(positive.median())
            if not positive.empty
            else np.nan
        ),
        "maximum_demand": float(
            data["y"].max()
        ),
        "minimum_demand": float(
            data["y"].min()
        ),
        "adi": classification.adi,
        "cv2": classification.cv2,
        "zero_run_count": len(zero_runs),
        "longest_zero_run": (
            int(zero_runs["zero_periods"].max())
            if not zero_runs.empty
            else 0
        ),
        "trailing_zero_periods": (
            int(
                zero_runs.loc[
                    zero_runs["is_trailing"],
                    "zero_periods",
                ].sum()
            )
            if not zero_runs.empty
            else 0
        ),
        "mean_completed_interval": (
            float(
                intervals["interval_periods"].mean()
            )
            if not intervals.empty
            else np.nan
        ),
        "maximum_completed_interval": (
            int(
                intervals["interval_periods"].max()
            )
            if not intervals.empty
            else np.nan
        ),
    }

    return {
        "data": data,
        "classification": classification,
        "summary": summary,
        "zero_runs": zero_runs,
        "intervals": intervals,
    }


# ==========================================================
# CHART UTILITIES
# ==========================================================

def render_chart(
    figure,
    key,
    height=400,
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
# ADI / CV2 CLASSIFICATION CHART
# ==========================================================

def build_classification_chart(
    adi,
    cv2,
):

    if (
        adi is None
        or cv2 is None
        or not np.isfinite(adi)
        or not np.isfinite(cv2)
        or adi < 1
        or cv2 < 0
    ):
        return None

    x_max = max(
        2.5,
        float(adi) * 1.25,
    )

    y_max = max(
        1.0,
        float(cv2) * 1.25,
    )

    figure = go.Figure()

    quadrants = [
        (
            1,
            ADI_THRESHOLD,
            0,
            CV2_THRESHOLD,
            "Smooth",
            "#10B981",
        ),
        (
            1,
            ADI_THRESHOLD,
            CV2_THRESHOLD,
            y_max,
            "Erratic",
            "#F59E0B",
        ),
        (
            ADI_THRESHOLD,
            x_max,
            0,
            CV2_THRESHOLD,
            "Intermittent",
            "#3B82F6",
        ),
        (
            ADI_THRESHOLD,
            x_max,
            CV2_THRESHOLD,
            y_max,
            "Lumpy",
            "#EF4444",
        ),
    ]

    for x0, x1, y0, y1, label, color in quadrants:

        figure.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            fillcolor=color,
            opacity=0.12,
            line_width=0,
            layer="below",
        )

        figure.add_annotation(
            x=(x0 + x1) / 2,
            y=(y0 + y1) / 2,
            text=label,
            showarrow=False,
            font={
                "color": color,
                "size": 12,
            },
        )

    figure.add_vline(
        x=ADI_THRESHOLD,
        line_dash="dash",
        line_color="#94A3B8",
    )

    figure.add_hline(
        y=CV2_THRESHOLD,
        line_dash="dash",
        line_color="#94A3B8",
    )

    figure.add_trace(
        go.Scatter(
            x=[adi],
            y=[cv2],
            mode="markers",
            name="Selected series",
            marker={
                "size": 16,
                "color": "#F8FAFC",
                "line": {
                    "color": "#3B82F6",
                    "width": 3,
                },
            },
            hovertemplate=(
                "ADI: %{x:.4f}<br>"
                "CV²: %{y:.4f}"
                "<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        xaxis_title="Average demand interval (ADI)",
        yaxis_title="Squared coefficient of variation",
        xaxis_range=[0.95, x_max],
        yaxis_range=[-0.03, y_max],
    )

    return figure


# ==========================================================
# DEMAND OCCURRENCE CHART
# ==========================================================

def build_demand_occurrence_chart(data):

    colors = np.where(
        data["y"] > 0,
        "#3B82F6",
        np.where(
            data["y"] == 0,
            "#64748B",
            "#EF4444",
        ),
    )

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=data["ds"],
            y=data["y"],
            marker_color=colors,
            name="Demand",
        )
    )

    zeros = data.loc[
        data["y"] == 0
    ]

    if not zeros.empty:

        figure.add_trace(
            go.Scatter(
                x=zeros["ds"],
                y=zeros["y"],
                mode="markers",
                name="Zero demand",
                marker={
                    "color": "#94A3B8",
                    "size": 6,
                    "symbol": "circle-open",
                },
            )
        )

    imputed = data.loc[
        data["is_imputed"]
    ]

    if not imputed.empty:

        figure.add_trace(
            go.Scatter(
                x=imputed["ds"],
                y=imputed["y"],
                mode="markers",
                name="Imputed demand",
                marker={
                    "color": "#F59E0B",
                    "size": 10,
                    "symbol": "x",
                },
            )
        )

    figure.update_layout(
        xaxis_title="Date",
        yaxis_title="Demand quantity",
    )

    return figure


# ==========================================================
# PROFILE SUMMARY
# ==========================================================

def render_profile_summary(profile):

    summary = profile["summary"]

    pattern = summary["demand_pattern"]

    section_header(
        "Demand classification"
    )

    metric_cards(
        [
            {
                "label": "Demand pattern",
                "value": pattern.replace(
                    "_", " "
                ).title(),
            },
            {
                "label": "ADI",
                "value": format_number(
                    summary["adi"],
                    decimals=4,
                ),
            },
            {
                "label": "CV²",
                "value": format_number(
                    summary["cv2"],
                    decimals=4,
                ),
            },
            {
                "label": "Zero demand",
                "value": format_percentage(
                    summary["zero_demand_pct"]
                ),
            },
        ],
        columns=4,
    )

    st.info(
        PATTERN_DESCRIPTIONS.get(
            pattern,
            "Demand classification completed.",
        )
    )

    if profile["classification"].reason:

        st.caption(
            str(
                profile["classification"].reason
            )
        )

    metric_cards(
        [
            {
                "label": "Total periods",
                "value": summary["total_periods"],
            },
            {
                "label": "Positive periods",
                "value": summary["positive_periods"],
            },
            {
                "label": "Total demand",
                "value": format_number(
                    summary["total_demand"]
                ),
            },
            {
                "label": "Mean positive demand",
                "value": format_number(
                    summary["mean_positive_demand"]
                ),
            },
        ],
        columns=4,
    )

    if summary["imputed_periods"]:

        st.warning(
            f"{summary['imputed_periods']} missing "
            "observations were explicitly replaced "
            "with zero. This can affect ADI, "
            "zero-demand streaks and classification."
        )

    if summary["negative_periods"]:

        st.warning(
            "Negative demand is present. "
            "Investigate returns, adjustments "
            "or data quality before applying "
            "intermittent-demand models."
        )


# ==========================================================
# CLASSIFICATION VISUALIZATION
# ==========================================================

def render_classification(
    profile,
    prefix,
):

    summary = profile["summary"]

    if summary["demand_pattern"] not in {
        "smooth",
        "erratic",
        "intermittent",
        "lumpy",
    }:

        st.info(
            "The standard four-quadrant "
            "classification is unavailable "
            "for this series."
        )

        return

    figure = build_classification_chart(
        summary["adi"],
        summary["cv2"],
    )

    if figure is not None:

        render_chart(
            figure,
            key=f"{prefix}_classification",
            height=440,
        )

    with st.expander(
        "Understanding ADI and CV²"
    ):

        st.latex(
            r"ADI=\frac{N}{N_{positive}}"
        )

        st.latex(
            r"CV^2="
            r"\left(\frac{\sigma_{positive}}"
            r"{\mu_{positive}}\right)^2"
        )

        st.markdown(
            """
| Demand pattern | ADI | CV² |
|---|---:|---:|
| Smooth | < 1.32 | < 0.49 |
| Erratic | < 1.32 | ≥ 0.49 |
| Intermittent | ≥ 1.32 | < 0.49 |
| Lumpy | ≥ 1.32 | ≥ 0.49 |
"""
        )

        st.caption(
            "The thresholds are diagnostic "
            "heuristics, not universal rules "
            "for model selection."
        )


# ==========================================================
# ZERO-DEMAND ANALYSIS
# ==========================================================

def render_zero_demand_analysis(
    profile,
    prefix,
):

    section_header(
        "Zero-demand analysis"
    )

    summary = profile["summary"]
    zero_runs = profile["zero_runs"]

    metric_cards(
        [
            {
                "label": "Zero-demand periods",
                "value": summary["zero_periods"],
            },
            {
                "label": "Zero-demand streaks",
                "value": summary["zero_run_count"],
            },
            {
                "label": "Longest zero streak",
                "value": summary["longest_zero_run"],
            },
            {
                "label": "Trailing zero periods",
                "value": summary["trailing_zero_periods"],
            },
        ],
        columns=4,
    )

    left, right = st.columns(2)

    with left:

        labels = [
            "Positive demand",
            "Zero demand",
            "Negative demand",
        ]

        values = [
            summary["positive_periods"],
            summary["zero_periods"],
            summary["negative_periods"],
        ]

        figure = go.Figure(
            go.Pie(
                labels=labels,
                values=values,
                hole=0.55,
                marker={
                    "colors": [
                        "#3B82F6",
                        "#64748B",
                        "#EF4444",
                    ]
                },
            )
        )

        figure.update_layout(
            title="Demand occurrence"
        )

        render_chart(
            figure,
            key=f"{prefix}_occurrence_pie",
            height=350,
        )

    with right:

        if zero_runs.empty:

            st.info(
                "No zero-demand streaks detected."
            )

        else:

            counts = (
                zero_runs["zero_periods"]
                .value_counts()
                .sort_index()
            )

            figure = go.Figure(
                go.Bar(
                    x=counts.index,
                    y=counts.values,
                    marker_color="#8B5CF6",
                )
            )

            figure.update_layout(
                title="Zero-demand streak lengths",
                xaxis_title="Consecutive zero periods",
                yaxis_title="Number of streaks",
            )

            render_chart(
                figure,
                key=f"{prefix}_zero_runs",
                height=350,
            )

    if not zero_runs.empty:

        with st.expander(
            "Zero-demand streak report"
        ):

            safe_dataframe(
                zero_runs,
                use_container_width=True,
                hide_index=True,
            )

    st.caption(
        "Trailing zero demand may indicate "
        "intermittency, stockouts or product "
        "obsolescence. Historical demand alone "
        "cannot establish the cause."
    )


# ==========================================================
# DEMAND INTERVAL ANALYSIS
# ==========================================================

def render_interval_analysis(
    profile,
    prefix,
):

    section_header(
        "Demand interval analysis"
    )

    intervals = profile["intervals"]
    summary = profile["summary"]

    if intervals.empty:

        st.info(
            "At least two positive demand events "
            "are required to calculate completed "
            "demand intervals."
        )

        return

    metric_cards(
        [
            {
                "label": "Completed intervals",
                "value": len(intervals),
            },
            {
                "label": "Mean completed interval",
                "value": format_number(
                    summary["mean_completed_interval"]
                ),
            },
            {
                "label": "Maximum interval",
                "value": format_number(
                    summary["maximum_completed_interval"],
                    decimals=0,
                ),
            },
        ],
        columns=3,
    )

    counts = (
        intervals["interval_periods"]
        .value_counts()
        .sort_index()
    )

    figure = go.Figure(
        go.Bar(
            x=counts.index,
            y=counts.values,
            marker_color="#3B82F6",
        )
    )

    figure.update_layout(
        title="Demand interval distribution",
        xaxis_title="Periods between positive demand",
        yaxis_title="Frequency",
    )

    render_chart(
        figure,
        key=f"{prefix}_interval_distribution",
    )

    st.caption(
        "Completed intervals measure the distance "
        "between consecutive positive demand events. "
        "Their average can differ from ADI because "
        "ADI includes the full observation horizon."
    )

    with st.expander(
        "Demand interval records"
    ):

        safe_dataframe(
            intervals,
            use_container_width=True,
            hide_index=True,
        )


# ==========================================================
# DEMAND SIZE DISTRIBUTION
# ==========================================================

def render_demand_distribution(
    profile,
    prefix,
):

    section_header(
        "Positive demand distribution"
    )

    positive = profile["data"].loc[
        profile["data"]["y"] > 0,
        "y",
    ]

    if positive.empty:

        st.info(
            "No positive demand values available."
        )

        return

    left, right = st.columns(2)

    with left:

        figure = go.Figure(
            go.Histogram(
                x=positive,
                nbinsx=25,
                marker_color="#3B82F6",
            )
        )

        figure.update_layout(
            title="Positive demand quantities",
            xaxis_title="Demand",
            yaxis_title="Frequency",
        )

        render_chart(
            figure,
            key=f"{prefix}_histogram",
            height=350,
        )

    with right:

        figure = go.Figure(
            go.Box(
                y=positive,
                name="Positive demand",
                marker_color="#10B981",
                boxpoints="outliers",
            )
        )

        figure.update_layout(
            title="Demand quantity variability",
            yaxis_title="Demand",
        )

        render_chart(
            figure,
            key=f"{prefix}_boxplot",
            height=350,
        )


# ==========================================================
# MODEL RECOMMENDATIONS
# ==========================================================

def render_recommendations(profile):

    section_header(
        "Candidate forecasting models"
    )

    classification = profile["classification"]

    recommendations = (
        classification.recommended_models
    )

    if not recommendations:

        st.info(
            "No model recommendations available "
            "for this demand pattern."
        )

        return

    for model in recommendations:

        name = str(
            getattr(model, "value", model)
        )

        st.write(
            "• " + model_label(name)
        )

    st.caption(
        "Recommendations are based on historical "
        "demand characteristics. Model eligibility, "
        "backtesting and independent holdout accuracy "
        "must determine the final champion."
    )


# ==========================================================
# EXPORTS
# ==========================================================

def build_demand_reports(profile):

    classification = asdict(
        profile["classification"]
    )

    classification["demand_pattern"] = (
        normalize_pattern(
            classification["demand_pattern"]
        )
    )

    return {
        "Demand summary": pd.DataFrame(
            [profile["summary"]]
        ),
        "Demand classification": pd.DataFrame(
            [classification]
        ),
        "Demand observations": profile["data"].copy(),
        "Zero-demand streaks": profile["zero_runs"].copy(),
        "Demand intervals": profile["intervals"].copy(),
    }


def render_exports(
    profile,
    prefix,
):

    section_header(
        "Download demand profiling reports"
    )

    reports = build_demand_reports(
        profile
    )

    columns = st.columns(2)

    for index, (name, report) in enumerate(
        reports.items()
    ):

        if report.empty:
            continue

        filename = (
            name.lower()
            .replace(" ", "_")
            .replace("-", "_")
            + ".csv"
        )

        with columns[index % 2]:

            st.download_button(
                label=f"Download {name}",
                data=report.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name=filename,
                mime="text/csv",
                on_click="ignore",
                key=f"{prefix}_export_{index}",
            )


# ==========================================================
# MAIN INTERFACE
# ==========================================================

def render_time_series_demand(
    series,
    statistics=None,
    prefix="lab_demand",
):

    section_header(
        "Demand profiling",
        (
            "Understand demand occurrence, "
            "variability and intermittency."
        ),
    )

    missing_strategy = st.selectbox(
        "Missing-value handling",
        options=[
            "error",
            "zero",
        ],
        format_func=lambda value: {
            "error": "Reject missing values",
            "zero": "Explicitly replace with zero",
        }[value],
        key=f"{prefix}_missing_strategy",
    )

    try:

        profile = build_demand_profile(
            series,
            missing_strategy=missing_strategy,
        )

    except ValueError as error:

        st.warning(str(error))

        return

    render_profile_summary(profile)

    render_classification(
        profile,
        prefix,
    )

    section_header(
        "Historical demand occurrence"
    )

    render_chart(
        build_demand_occurrence_chart(
            profile["data"]
        ),
        key=f"{prefix}_history",
        height=440,
    )

    render_zero_demand_analysis(
        profile,
        prefix,
    )

    render_interval_analysis(
        profile,
        prefix,
    )

    render_demand_distribution(
        profile,
        prefix,
    )

    render_recommendations(profile)

    render_exports(
        profile,
        prefix,
    )

    st.caption(
        "Demand profiling is exploratory. "
        "No forecasting models are executed "
        "and the original dataset remains unchanged."
    )
