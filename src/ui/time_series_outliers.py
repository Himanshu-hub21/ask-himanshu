
"""
Ask Himanshu — Outlier detection and rolling statistics.

Exploratory anomaly detection without modifying
the original historical dataset.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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


MAX_OBSERVATIONS = 50_000

DEFAULT_THRESHOLDS = {
    "iqr": 1.5,
    "zscore": 3.0,
    "modified_zscore": 3.5,
}

METHOD_LABELS = {
    "iqr": "Interquartile Range (IQR)",
    "zscore": "Z-score",
    "modified_zscore": "Modified Z-score",
}


# ==========================================================
# DATA VALIDATION
# ==========================================================

def prepare_outlier_history(series):

    if not {"ds", "y"}.issubset(
        series.columns
    ):
        raise ValueError(
            "Date and target columns are required."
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
            "Non-numeric target values detected."
        )

    data["y"] = numeric.astype(float)

    if np.isinf(data["y"]).any():
        raise ValueError(
            "Infinite target values detected."
        )

    if data["y"].notna().sum() == 0:
        raise ValueError(
            "No observed target values."
        )

    return data


# ==========================================================
# OUTLIER DETECTION
# ==========================================================

def detect_outliers(
    series,
    method="iqr",
    threshold=None,
):

    if method not in DEFAULT_THRESHOLDS:
        raise ValueError(
            "Unsupported outlier detection method."
        )

    if threshold is None:
        threshold = DEFAULT_THRESHOLDS[method]

    threshold = float(threshold)

    if (
        not np.isfinite(threshold)
        or threshold <= 0
    ):
        raise ValueError(
            "Threshold must be positive and finite."
        )

    data = prepare_outlier_history(series)

    values = data["y"].dropna()

    if len(values) < 4:
        raise ValueError(
            "At least four observed values are required."
        )

    data["outlier_score"] = np.nan

    lower = np.nan
    upper = np.nan
    center = np.nan
    scale = np.nan

    available = True
    warning = None

    # ------------------------------------------------------
    # IQR
    # ------------------------------------------------------

    if method == "iqr":

        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))

        scale = q3 - q1
        center = float(values.median())

        if scale == 0:

            available = False

            warning = (
                "IQR is zero. Reliable IQR-based "
                "detection is unavailable."
            )

        else:

            lower = q1 - threshold * scale
            upper = q3 + threshold * scale

            data["outlier_score"] = np.maximum(
                np.maximum(
                    (q1 - data["y"]) / scale,
                    (data["y"] - q3) / scale,
                ),
                0,
            )

    # ------------------------------------------------------
    # Z-SCORE
    # ------------------------------------------------------

    elif method == "zscore":

        center = float(values.mean())
        scale = float(values.std(ddof=0))

        if scale == 0:

            available = False

            warning = (
                "Standard deviation is zero. "
                "Z-score detection is unavailable."
            )

        else:

            lower = center - threshold * scale
            upper = center + threshold * scale

            data["outlier_score"] = (
                (data["y"] - center) / scale
            )

    # ------------------------------------------------------
    # MODIFIED Z-SCORE
    # ------------------------------------------------------

    else:

        center = float(values.median())

        scale = float(
            np.median(
                np.abs(values - center)
            )
        )

        if scale == 0:

            available = False

            warning = (
                "Median absolute deviation is zero. "
                "Modified Z-score detection is unavailable."
            )

        else:

            constant = 0.67448975

            lower = (
                center
                - threshold * scale / constant
            )

            upper = (
                center
                + threshold * scale / constant
            )

            data["outlier_score"] = (
                constant
                * (data["y"] - center)
                / scale
            )

    # ------------------------------------------------------
    # CLASSIFICATION
    # ------------------------------------------------------

    data["lower_bound"] = lower
    data["upper_bound"] = upper

    data["is_observed"] = data["y"].notna()

    data["is_outlier"] = pd.Series(
        pd.NA,
        index=data.index,
        dtype="boolean",
    )

    data["outlier_type"] = "Not evaluated"

    data.loc[
        ~data["is_observed"],
        "outlier_type",
    ] = "Missing observation"

    if available:

        observed = data["is_observed"]

        high = observed & data["y"].gt(upper)
        low = observed & data["y"].lt(lower)

        data.loc[
            observed,
            "is_outlier",
        ] = False

        data.loc[
            high | low,
            "is_outlier",
        ] = True

        data.loc[
            observed,
            "outlier_type",
        ] = "Normal"

        data.loc[
            high,
            "outlier_type",
        ] = "High outlier"

        data.loc[
            low,
            "outlier_type",
        ] = "Low outlier"

    evaluated = int(
        data["is_outlier"].notna().sum()
    )

    high_count = int(
        data["outlier_type"]
        .eq("High outlier")
        .sum()
    )

    low_count = int(
        data["outlier_type"]
        .eq("Low outlier")
        .sum()
    )

    total_outliers = high_count + low_count

    summary = {
        "method": method,
        "threshold": threshold,
        "available": available,
        "total_records": len(data),
        "observed_records": len(values),
        "evaluated_records": evaluated,
        "missing_records": int(
            data["y"].isna().sum()
        ),
        "total_outliers": total_outliers,
        "high_outliers": high_count,
        "low_outliers": low_count,
        "outlier_pct": (
            100 * total_outliers / evaluated
            if evaluated
            else np.nan
        ),
        "lower_bound": lower,
        "upper_bound": upper,
        "center": center,
        "scale": scale,
        "warning": warning,
    }

    return data, summary


# ==========================================================
# ROLLING STATISTICS
# ==========================================================

def calculate_rolling_statistics(
    series,
    window=6,
    min_periods=None,
):

    data = prepare_outlier_history(series)

    if not isinstance(
        window,
        (int, np.integer),
    ):
        raise ValueError(
            "Window must be an integer."
        )

    if not 2 <= window <= len(data):
        raise ValueError(
            "Window must be between 2 "
            "and the series length."
        )

    if min_periods is None:
        min_periods = window

    if (
        not isinstance(
            min_periods,
            (int, np.integer),
        )
        or not 1 <= min_periods <= window
    ):
        raise ValueError(
            "Invalid minimum observations."
        )

    rolling = data["y"].rolling(
        window=window,
        min_periods=min_periods,
        center=False,
    )

    data["rolling_mean"] = rolling.mean()

    data["rolling_median"] = rolling.median()

    data["rolling_std"] = rolling.std(
        ddof=0
    )

    data["rolling_min"] = rolling.min()

    data["rolling_max"] = rolling.max()

    data["rolling_count"] = (
        data["y"]
        .rolling(
            window=window,
            min_periods=1,
        )
        .count()
    )

    denominator = (
        data["rolling_mean"]
        .abs()
        .replace(0, np.nan)
    )

    data["rolling_cv"] = (
        data["rolling_std"]
        / denominator
    )

    data["rolling_cv_pct"] = (
        data["rolling_cv"] * 100
    )

    data["rolling_upper_2std"] = (
        data["rolling_mean"]
        + 2 * data["rolling_std"]
    )

    data["rolling_lower_2std"] = (
        data["rolling_mean"]
        - 2 * data["rolling_std"]
    )

    return data


# ==========================================================
# OUTLIER REPORT
# ==========================================================

def build_outlier_report(detection):

    required = {
        "ds",
        "y",
        "is_outlier",
        "outlier_type",
        "outlier_score",
        "lower_bound",
        "upper_bound",
    }

    if not required.issubset(
        detection.columns
    ):
        raise ValueError(
            "Invalid outlier detection report."
        )

    columns = [
        column
        for column in [
            "unique_id",
            "ds",
            "y",
            "outlier_type",
            "outlier_score",
            "lower_bound",
            "upper_bound",
        ]
        if column in detection.columns
    ]

    report = detection.loc[
        detection["is_outlier"].fillna(False),
        columns,
    ].copy()

    return report.reset_index(drop=True)


# ==========================================================
# METHOD COMPARISON
# ==========================================================

def compare_detection_methods(series):

    records = []

    for method, threshold in (
        DEFAULT_THRESHOLDS.items()
    ):

        _, summary = detect_outliers(
            series,
            method=method,
            threshold=threshold,
        )

        records.append({
            "method": METHOD_LABELS[method],
            "threshold": threshold,
            "available": summary["available"],
            "evaluated_records": (
                summary["evaluated_records"]
            ),
            "total_outliers": (
                summary["total_outliers"]
                if summary["available"]
                else np.nan
            ),
            "high_outliers": (
                summary["high_outliers"]
                if summary["available"]
                else np.nan
            ),
            "low_outliers": (
                summary["low_outliers"]
                if summary["available"]
                else np.nan
            ),
            "outlier_pct": summary["outlier_pct"],
            "lower_bound": summary["lower_bound"],
            "upper_bound": summary["upper_bound"],
            "warning": summary["warning"],
        })

    return pd.DataFrame(records)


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


def build_outlier_chart(
    detection,
    summary,
    show_bounds=True,
):

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=detection["ds"],
            y=detection["y"],
            mode="lines",
            name="Actual",
            line={
                "color": "#60A5FA",
                "width": 2,
            },
            connectgaps=False,
        )
    )

    for outlier_type, color in [
        ("High outlier", "#EF4444"),
        ("Low outlier", "#F59E0B"),
    ]:

        subset = detection.loc[
            detection["outlier_type"]
            == outlier_type
        ]

        if subset.empty:
            continue

        figure.add_trace(
            go.Scatter(
                x=subset["ds"],
                y=subset["y"],
                mode="markers",
                name=outlier_type,
                marker={
                    "color": color,
                    "size": 10,
                    "symbol": "diamond",
                },
                customdata=subset[
                    ["outlier_score"]
                ].to_numpy(),
                hovertemplate=(
                    "Date: %{x}<br>"
                    "Value: %{y:.3f}<br>"
                    "Score: %{customdata[0]:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    if show_bounds and summary["available"]:

        for bound, label in [
            ("upper_bound", "Upper threshold"),
            ("lower_bound", "Lower threshold"),
        ]:

            figure.add_hline(
                y=summary[bound],
                line_dash="dash",
                line_color="#F59E0B",
                annotation_text=label,
            )

    figure.update_layout(
        title=METHOD_LABELS[summary["method"]],
        xaxis_title="Date",
        yaxis_title="Target value",
    )

    return figure


def build_rolling_chart(
    rolling,
    show_mean=True,
    show_median=True,
    show_band=True,
):

    figure = go.Figure()

    if show_band:

        figure.add_trace(
            go.Scatter(
                x=rolling["ds"],
                y=rolling["rolling_lower_2std"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )

        figure.add_trace(
            go.Scatter(
                x=rolling["ds"],
                y=rolling["rolling_upper_2std"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(59,130,246,0.12)",
                name="Rolling mean ± 2 SD",
                hoverinfo="skip",
            )
        )

    figure.add_trace(
        go.Scatter(
            x=rolling["ds"],
            y=rolling["y"],
            mode="lines",
            name="Actual",
            line={
                "color": "#94A3B8",
                "width": 1.5,
            },
            connectgaps=False,
        )
    )

    if show_mean:

        figure.add_trace(
            go.Scatter(
                x=rolling["ds"],
                y=rolling["rolling_mean"],
                mode="lines",
                name="Rolling mean",
                line={
                    "color": "#3B82F6",
                    "width": 2.5,
                },
            )
        )

    if show_median:

        figure.add_trace(
            go.Scatter(
                x=rolling["ds"],
                y=rolling["rolling_median"],
                mode="lines",
                name="Rolling median",
                line={
                    "color": "#10B981",
                    "width": 2,
                    "dash": "dash",
                },
            )
        )

    figure.update_layout(
        xaxis_title="Date",
        yaxis_title="Target value",
    )

    return figure


# ==========================================================
# OUTLIER SUMMARY
# ==========================================================

def render_outlier_summary(summary):

    available = summary["available"]

    metric_cards(
        [
            {
                "label": "Potential outliers",
                "value": (
                    summary["total_outliers"]
                    if available
                    else "N/A"
                ),
            },
            {
                "label": "Outlier percentage",
                "value": format_percentage(
                    summary["outlier_pct"]
                ),
            },
            {
                "label": "High outliers",
                "value": (
                    summary["high_outliers"]
                    if available
                    else "N/A"
                ),
            },
            {
                "label": "Low outliers",
                "value": (
                    summary["low_outliers"]
                    if available
                    else "N/A"
                ),
            },
        ],
        columns=4,
    )

    metric_cards(
        [
            {
                "label": "Lower threshold",
                "value": format_number(
                    summary["lower_bound"]
                ),
            },
            {
                "label": "Upper threshold",
                "value": format_number(
                    summary["upper_bound"]
                ),
            },
            {
                "label": "Evaluated observations",
                "value": summary["evaluated_records"],
            },
            {
                "label": "Missing observations",
                "value": summary["missing_records"],
            },
        ],
        columns=4,
    )

    if summary["warning"]:
        st.warning(summary["warning"])


# ==========================================================
# OUTLIER INTERFACE
# ==========================================================

def render_outlier_detection(
    series,
    prefix,
):

    section_header(
        "Outlier detection",
        (
            "Identify unusual historical observations "
            "using configurable statistical methods."
        ),
    )

    left, right = st.columns(2)

    with left:

        method = st.selectbox(
            "Detection method",
            options=list(DEFAULT_THRESHOLDS),
            format_func=lambda value: (
                METHOD_LABELS[value]
            ),
            key=f"{prefix}_method",
        )

    with right:

        threshold = st.number_input(
            "Detection threshold",
            min_value=0.5,
            max_value=10.0,
            value=DEFAULT_THRESHOLDS[method],
            step=0.5,
            key=f"{prefix}_threshold_{method}",
        )

    explanations = {
        "iqr": (
            "Flags observations outside "
            "Q1 − k × IQR and Q3 + k × IQR."
        ),
        "zscore": (
            "Flags observations whose absolute "
            "standardized score exceeds the threshold."
        ),
        "modified_zscore": (
            "Uses the median and median absolute "
            "deviation to reduce sensitivity "
            "to extreme observations."
        ),
    }

    st.caption(explanations[method])

    try:

        detection, summary = detect_outliers(
            series,
            method=method,
            threshold=threshold,
        )

    except ValueError as error:

        st.warning(str(error))
        return

    render_outlier_summary(summary)

    show_bounds = st.checkbox(
        "Show detection boundaries",
        value=True,
        key=f"{prefix}_bounds",
    )

    render_chart(
        build_outlier_chart(
            detection,
            summary,
            show_bounds=show_bounds,
        ),
        key=f"{prefix}_outlier_chart",
        height=480,
    )

    report = build_outlier_report(detection)

    st.subheader("Detected outliers")

    if not summary["available"]:

        st.info(
            "Detection is unavailable for "
            "the selected method."
        )

    elif report.empty:

        st.success(
            "No potential outliers detected "
            "using the selected threshold."
        )

    else:

        safe_dataframe(
            report,
            use_container_width=True,
            hide_index=True,
            height=300,
        )

        st.download_button(
            "Download detected outliers",
            data=report.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="detected_outliers.csv",
            mime="text/csv",
            on_click="ignore",
            key=f"{prefix}_outlier_download",
        )

    with st.expander(
        "Compare all detection methods"
    ):

        comparison = compare_detection_methods(
            series
        )

        safe_dataframe(
            comparison,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Comparison uses each method's "
            "default threshold, not the "
            "custom threshold selected above."
        )

        st.download_button(
            "Download method comparison",
            data=comparison.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="outlier_method_comparison.csv",
            mime="text/csv",
            on_click="ignore",
            key=f"{prefix}_comparison_download",
        )

    st.download_button(
        "Download full detection report",
        data=detection.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="outlier_detection_report.csv",
        mime="text/csv",
        on_click="ignore",
        key=f"{prefix}_full_download",
    )

    st.info(
        "Potential outliers are not necessarily "
        "incorrect observations. Promotions, "
        "holidays, stockouts and genuine demand "
        "changes may explain unusual values."
    )


# ==========================================================
# ROLLING STATISTICS INTERFACE
# ==========================================================

def render_rolling_statistics(
    series,
    statistics,
    prefix,
):

    section_header(
        "Rolling statistics",
        (
            "Explore changes in local demand "
            "levels and volatility."
        ),
    )

    if len(series) < 2:

        st.warning(
            "Insufficient observations."
        )

        return

    default_windows = {
        "Daily": 7,
        "Business daily": 5,
        "Weekly": 4,
        "Monthly": 6,
        "Quarterly": 4,
        "Yearly": 3,
    }

    max_window = min(
        365,
        len(series),
    )

    default_window = min(
        default_windows.get(
            statistics["frequency"],
            6,
        ),
        max_window,
    )

    window = st.number_input(
        "Rolling window (observations)",
        min_value=2,
        max_value=max_window,
        value=default_window,
        step=1,
        key=f"{prefix}_window",
    )

    require_full_window = st.checkbox(
        "Require complete rolling window",
        value=True,
        key=f"{prefix}_complete_window",
    )

    min_periods = (
        int(window)
        if require_full_window
        else 1
    )

    rolling = calculate_rolling_statistics(
        series,
        window=int(window),
        min_periods=min_periods,
    )

    latest = rolling.iloc[-1]

    metric_cards(
        [
            {
                "label": "Latest rolling mean",
                "value": format_number(
                    latest["rolling_mean"]
                ),
            },
            {
                "label": "Latest rolling median",
                "value": format_number(
                    latest["rolling_median"]
                ),
            },
            {
                "label": "Latest rolling SD",
                "value": format_number(
                    latest["rolling_std"]
                ),
            },
            {
                "label": "Latest rolling CV",
                "value": format_percentage(
                    latest["rolling_cv_pct"]
                ),
            },
        ],
        columns=4,
    )

    left, middle, right = st.columns(3)

    with left:

        show_mean = st.checkbox(
            "Rolling mean",
            value=True,
            key=f"{prefix}_show_mean",
        )

    with middle:

        show_median = st.checkbox(
            "Rolling median",
            value=True,
            key=f"{prefix}_show_median",
        )

    with right:

        show_band = st.checkbox(
            "Show ±2 SD band",
            value=True,
            key=f"{prefix}_show_band",
        )

    render_chart(
        build_rolling_chart(
            rolling,
            show_mean=show_mean,
            show_median=show_median,
            show_band=show_band,
        ),
        key=f"{prefix}_rolling_chart",
        height=480,
    )

    st.caption(
        "The rolling standard-deviation band "
        "describes historical variability. "
        "It is not a forecast prediction interval."
    )

    left, right = st.columns(2)

    with left:

        figure = go.Figure(
            go.Scatter(
                x=rolling["ds"],
                y=rolling["rolling_std"],
                mode="lines",
                name="Rolling SD",
                line={"color": "#F59E0B"},
            )
        )

        figure.update_layout(
            title="Rolling standard deviation",
            yaxis_title="Standard deviation",
        )

        render_chart(
            figure,
            key=f"{prefix}_rolling_std",
            height=350,
        )

    with right:

        figure = go.Figure(
            go.Scatter(
                x=rolling["ds"],
                y=rolling["rolling_cv_pct"],
                mode="lines",
                name="Rolling CV",
                line={"color": "#8B5CF6"},
            )
        )

        figure.update_layout(
            title="Rolling coefficient of variation",
            yaxis_title="CV (%)",
        )

        render_chart(
            figure,
            key=f"{prefix}_rolling_cv",
            height=350,
        )

    if statistics["frequency"] == (
        "Irregular / missing periods"
    ):

        st.warning(
            "Rolling windows count records, "
            "not elapsed calendar periods. "
            "Interpret irregular series carefully."
        )

    st.caption(
        "Rolling statistics use trailing windows. "
        "The current observation is included. "
        "Missing values are not automatically imputed."
    )

    with st.expander(
        "Rolling statistics data"
    ):

        safe_dataframe(
            rolling,
            use_container_width=True,
            hide_index=True,
            height=400,
        )

    st.download_button(
        "Download rolling statistics",
        data=rolling.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="rolling_statistics.csv",
        mime="text/csv",
        on_click="ignore",
        key=f"{prefix}_rolling_download",
    )


# ==========================================================
# MAIN INTERFACE
# ==========================================================

def render_time_series_outliers(
    series,
    statistics,
    prefix="lab_outliers",
):

    section_header(
        "Outliers and rolling statistics",
        (
            "Investigate unusual demand "
            "and changing historical variability."
        ),
    )

    selected = st.radio(
        "Analysis type",
        options=[
            "Outlier detection",
            "Rolling statistics",
        ],
        horizontal=True,
        key=f"{prefix}_analysis_type",
    )

    series_hash = int(
        pd.util.hash_pandas_object(
            series[["ds", "y"]],
            index=True,
        ).sum()
    )

    analysis_prefix = (
        f"{prefix}_{series_hash}"
    )

    if selected == "Outlier detection":

        render_outlier_detection(
            series,
            prefix=analysis_prefix,
        )

    else:

        render_rolling_statistics(
            series,
            statistics,
            prefix=analysis_prefix,
        )

    st.caption(
        "All calculations are exploratory. "
        "No observations are removed, replaced "
        "or modified in the source dataset."
    )
