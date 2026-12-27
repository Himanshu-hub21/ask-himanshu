
"""
Ask Himanshu — Time series decomposition.

Interactive trend and seasonality analysis
using the existing SeasonalityAnalyzer backend.
"""

import logging
from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.seasonality import (
    SeasonalityAnalyzer,
)

from src.ui.components import (
    section_header,
    metric_cards,
    format_number,
    format_percentage,
)

from src.ui.safe_display import safe_dataframe

from src.ui.charts import decomposition_chart

from src.ui.theme import (
    style_plotly_figure,
    get_plotly_config,
)

from src.ui.model_comparison import model_label


logger = logging.getLogger(__name__)


MAX_ANALYSIS_PERIODS = 10_000

DEFAULT_SEASON_LENGTHS = {
    "Daily": 7,
    "Business daily": 5,
    "Weekly": 52,
    "Monthly": 12,
    "Quarterly": 4,
    "Yearly": 1,
}


# ==========================================================
# UTILITIES
# ==========================================================

def get_default_season_length(frequency):

    return DEFAULT_SEASON_LENGTHS.get(
        frequency,
        12,
    )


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
# VALIDATE ANALYSIS HISTORY
# ==========================================================

def prepare_analysis_history(
    series,
    season_length,
    missing_strategy="error",
):

    required = {"ds", "y"}

    if not required.issubset(
        series.columns
    ):

        raise ValueError(
            "Date and target columns are required."
        )

    if season_length < 2:

        raise ValueError(
            "STL requires a seasonal period "
            "of at least two observations."
        )

    data = series.copy()

    data = data.sort_values(
        "ds"
    ).reset_index(drop=True)

    if len(data) > MAX_ANALYSIS_PERIODS:

        raise ValueError(
            f"Maximum supported analysis length: "
            f"{MAX_ANALYSIS_PERIODS:,} periods."
        )

    if data["ds"].isna().any():

        raise ValueError(
            "Missing timestamps detected."
        )

    if data["ds"].duplicated().any():

        raise ValueError(
            "Duplicate timestamps detected."
        )

    if len(data) < max(
        8,
        2 * season_length,
    ):

        raise ValueError(
            "Insufficient history. At least "
            f"{max(8, 2 * season_length)} "
            "observations are required."
        )

    try:

        inferred_frequency = pd.infer_freq(
            pd.DatetimeIndex(data["ds"])
        )

    except ValueError:

        inferred_frequency = None

    if inferred_frequency is None:

        raise ValueError(
            "STL requires regularly spaced "
            "observations. Resolve missing "
            "timestamps before decomposition."
        )

    data["y"] = pd.to_numeric(
        data["y"],
        errors="coerce",
    )

    if np.isinf(
        data["y"].to_numpy(dtype=float)
    ).any():

        raise ValueError(
            "Infinite target values detected."
        )

    if data["y"].notna().sum() == 0:

        raise ValueError(
            "No observed target values."
        )

    data["is_imputed"] = (
        data["y"].isna()
    )

    if missing_strategy not in {
        "error",
        "interpolate",
        "forward_fill",
        "zero",
    }:

        raise ValueError(
            "Unsupported missing-value strategy."
        )

    if data["y"].isna().any():

        if missing_strategy == "error":

            raise ValueError(
                "Missing target values detected. "
                "Select an explicit imputation "
                "strategy."
            )

        elif missing_strategy == "interpolate":

            data["y"] = (
                data["y"].interpolate(
                    method="linear",
                    limit_area="inside",
                )
            )

        elif missing_strategy == "forward_fill":

            data["y"] = data["y"].ffill()

        elif missing_strategy == "zero":

            data["y"] = data["y"].fillna(0)

    if data["y"].isna().any():

        raise ValueError(
            "Missing values remain after "
            "imputation. Leading or trailing "
            "missing values may require a "
            "different strategy."
        )

    return data


# ==========================================================
# SEASONAL PROFILE
# ==========================================================

def build_seasonal_profile(
    decomposition,
    season_length,
):

    required = {
        "seasonal",
        "observed",
    }

    if not required.issubset(
        decomposition.columns
    ):

        raise ValueError(
            "Invalid decomposition columns."
        )

    data = decomposition.copy()

    data["seasonal_position"] = (
        np.arange(len(data))
        % season_length
        + 1
    )

    profile = (
        data.groupby(
            "seasonal_position",
            as_index=False,
        )
        .agg(
            mean_seasonal_effect=(
                "seasonal",
                "mean",
            ),
            median_seasonal_effect=(
                "seasonal",
                "median",
            ),
            mean_observed=(
                "observed",
                "mean",
            ),
            observations=(
                "seasonal",
                "count",
            ),
        )
    )

    return profile


# ==========================================================
# RESIDUAL STATISTICS
# ==========================================================

def calculate_residual_statistics(
    decomposition,
):

    residuals = (
        decomposition["residual"]
        .dropna()
        .to_numpy(dtype=float)
    )

    if len(residuals) == 0:

        return {
            "mean": np.nan,
            "std": np.nan,
            "mae": np.nan,
            "rmse": np.nan,
            "observations": 0,
        }

    return {
        "mean": float(
            np.mean(residuals)
        ),
        "std": float(
            np.std(
                residuals,
                ddof=0,
            )
        ),
        "mae": float(
            np.mean(
                np.abs(residuals)
            )
        ),
        "rmse": float(
            np.sqrt(
                np.mean(
                    residuals ** 2
                )
            )
        ),
        "observations": len(residuals),
    }


# ==========================================================
# TREND AND SEASONALITY SUMMARY
# ==========================================================

def render_diagnostic_summary(
    diagnostics,
):

    section_header(
        "Trend and seasonality diagnostics"
    )

    metric_cards(
        [
            {
                "label": "Trend strength",
                "value": format_number(
                    diagnostics.trend_strength,
                    decimals=3,
                ),
            },
            {
                "label": "Seasonal strength",
                "value": format_number(
                    diagnostics.seasonal_strength,
                    decimals=3,
                ),
            },
            {
                "label": "Trend direction",
                "value": str(
                    diagnostics.trend_direction
                ).title(),
            },
            {
                "label": "Trend change",
                "value": format_percentage(
                    diagnostics.trend_change_pct
                ),
            },
        ],
        columns=4,
    )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown("**Trend assessment**")

            st.write(
                str(
                    diagnostics.trend_strength_label
                ).title()
            )

            st.caption(
                "Trend strength measures the "
                "importance of long-term movement "
                "relative to residual variation."
            )

    with right:

        with st.container(border=True):

            st.markdown(
                "**Seasonality assessment**"
            )

            st.write(
                str(
                    diagnostics.seasonal_strength_label
                ).title()
            )

            st.caption(
                "Seasonal strength measures the "
                "importance of recurring seasonal "
                "variation."
            )

    st.caption(
        "Strength values range from 0 to 1. "
        "Higher values indicate stronger "
        "components. Our backend uses 0.60 "
        "as an advisory strength threshold."
    )

    if diagnostics.is_constant:

        st.info(
            "The selected series is constant. "
            "Trend and seasonal variation "
            "may be absent."
        )

    if diagnostics.warnings:

        with st.expander(
            "Diagnostic warnings"
        ):

            for warning in diagnostics.warnings:

                st.write(str(warning))


# ==========================================================
# COMPONENT CHART
# ==========================================================

def render_decomposition_components(
    decomposition,
    dates,
    prefix,
):

    section_header(
        "STL decomposition",
        (
            "Separate the historical series "
            "into its underlying components."
        ),
    )

    figure = decomposition_chart(
        decomposition=decomposition,
        dates=dates,
        height=650,
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
        config=get_plotly_config(),
        key=f"{prefix}_stl",
    )

    with st.expander(
        "Understanding the components"
    ):

        st.markdown(
            """
**Observed:** Original analytical series,
including explicitly imputed observations.

**Trend:** Estimated long-term movement.

**Seasonal:** Recurring effects at the
configured seasonal period.

**Residual:** Variation not explained by
the trend or seasonal components.

STL is an exploratory decomposition,
not a forecasting model.
"""
        )


# ==========================================================
# SEASONAL PROFILE CHART
# ==========================================================

def render_seasonal_profile(
    decomposition,
    season_length,
    prefix,
):

    section_header(
        "Seasonal profile",
        (
            "Explore the average seasonal effect "
            "at each position within a cycle."
        ),
    )

    profile = build_seasonal_profile(
        decomposition,
        season_length,
    )

    figure = go.Figure(
        go.Bar(
            x=profile["seasonal_position"],
            y=profile["mean_seasonal_effect"],
            marker_color=[
                "#10B981"
                if value >= 0
                else "#EF4444"
                for value in profile[
                    "mean_seasonal_effect"
                ]
            ],
            customdata=profile[
                ["observations"]
            ].to_numpy(),
            hovertemplate=(
                "Cycle position: %{x}<br>"
                "Mean seasonal effect: %{y:.3f}<br>"
                "Observations: %{customdata[0]}"
                "<extra></extra>"
            ),
        )
    )

    figure.add_hline(
        y=0,
        line_dash="dash",
        line_color="#94A3B8",
    )

    figure.update_layout(
        xaxis_title="Position within seasonal cycle",
        yaxis_title="Mean seasonal effect",
    )

    render_chart(
        figure,
        key=f"{prefix}_seasonal_profile",
    )

    highest = profile.loc[
        profile[
            "mean_seasonal_effect"
        ].idxmax()
    ]

    lowest = profile.loc[
        profile[
            "mean_seasonal_effect"
        ].idxmin()
    ]

    metric_cards(
        [
            {
                "label": "Highest seasonal position",
                "value": int(
                    highest["seasonal_position"]
                ),
            },
            {
                "label": "Highest seasonal effect",
                "value": format_number(
                    highest[
                        "mean_seasonal_effect"
                    ]
                ),
            },
            {
                "label": "Lowest seasonal position",
                "value": int(
                    lowest["seasonal_position"]
                ),
            },
            {
                "label": "Lowest seasonal effect",
                "value": format_number(
                    lowest[
                        "mean_seasonal_effect"
                    ]
                ),
            },
        ],
        columns=4,
    )

    st.caption(
        "Cycle position 1 corresponds to "
        "the first observation in the series. "
        "It does not necessarily represent "
        "January, Monday or the first day "
        "of a calendar period."
    )

    with st.expander(
        "Seasonal profile data"
    ):

        safe_dataframe(
            profile,
            use_container_width=True,
            hide_index=True,
        )


# ==========================================================
# RESIDUAL ANALYSIS
# ==========================================================

def render_residual_analysis(
    decomposition,
    prefix,
):

    section_header(
        "Residual analysis",
        (
            "Understand variation not explained "
            "by the decomposition."
        ),
    )

    statistics = (
        calculate_residual_statistics(
            decomposition
        )
    )

    metric_cards(
        [
            {
                "label": "Mean residual",
                "value": format_number(
                    statistics["mean"],
                    decimals=4,
                ),
            },
            {
                "label": "Residual standard deviation",
                "value": format_number(
                    statistics["std"]
                ),
            },
            {
                "label": "Residual MAE",
                "value": format_number(
                    statistics["mae"]
                ),
            },
            {
                "label": "Residual RMSE",
                "value": format_number(
                    statistics["rmse"]
                ),
            },
        ],
        columns=4,
    )

    left, right = st.columns(2)

    with left:

        figure = go.Figure(
            go.Histogram(
                x=decomposition["residual"],
                nbinsx=25,
                marker_color="#3B82F6",
            )
        )

        figure.update_layout(
            title="Residual distribution",
            xaxis_title="Residual",
            yaxis_title="Frequency",
        )

        render_chart(
            figure,
            key=f"{prefix}_residual_hist",
            height=350,
        )

    with right:

        figure = go.Figure(
            go.Box(
                y=decomposition["residual"],
                name="Residual",
                marker_color="#8B5CF6",
                boxpoints="outliers",
            )
        )

        figure.update_layout(
            title="Residual box plot",
            yaxis_title="Residual",
        )

        render_chart(
            figure,
            key=f"{prefix}_residual_box",
            height=350,
        )

    st.caption(
        "Residual errors describe the in-sample "
        "decomposition fit. They are not "
        "out-of-sample forecasting accuracy "
        "metrics."
    )


# ==========================================================
# MODEL RECOMMENDATIONS
# ==========================================================

def render_model_recommendations(
    diagnostics,
):

    section_header(
        "Candidate forecasting models"
    )

    recommendations = (
        diagnostics.recommended_models
    )

    if not recommendations:

        st.info(
            "No specific model recommendations "
            "are available."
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
        "These are diagnostic-based candidates. "
        "Final model selection should use "
        "backtesting and independent "
        "holdout evaluation."
    )


# ==========================================================
# EXPORT
# ==========================================================

def render_decomposition_export(
    decomposition,
    prepared,
    diagnostics,
    prefix,
):

    section_header(
        "Decomposition results"
    )

    export = decomposition.copy()

    export.insert(
        0,
        "date",
        prepared["ds"].to_numpy(),
    )

    export["is_imputed"] = (
        prepared["is_imputed"]
        .to_numpy()
    )

    safe_dataframe(
        export,
        use_container_width=True,
        hide_index=True,
        height=350,
    )

    left, right = st.columns(2)

    with left:

        st.download_button(
            "Download decomposition CSV",
            data=export.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="stl_decomposition.csv",
            mime="text/csv",
            on_click="ignore",
            key=f"{prefix}_stl_download",
        )

    with right:

        diagnostic_data = pd.DataFrame(
            [asdict(diagnostics)]
        )

        st.download_button(
            "Download diagnostics CSV",
            data=diagnostic_data.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="seasonality_diagnostics.csv",
            mime="text/csv",
            on_click="ignore",
            key=f"{prefix}_diagnostic_download",
        )


# ==========================================================
# MAIN INTERFACE
# ==========================================================

def render_time_series_decomposition(
    series,
    statistics,
    prefix="lab_decomposition",
):

    section_header(
        "Trend and seasonal decomposition",
        (
            "Analyze recurring patterns and "
            "long-term movement using robust STL."
        ),
    )

    default_season = (
        get_default_season_length(
            statistics["frequency"]
        )
    )

    max_season = min(
        366,
        len(series) // 2,
    )

    if max_season < 2:

        st.warning(
            "Insufficient history for "
            "seasonal decomposition."
        )

        return

    if default_season == 1:

        st.info(
            "Annual observations do not have "
            "an assumed within-year seasonal "
            "cycle. Select a multi-year cycle "
            "only if justified by the data."
        )

    left, right = st.columns(2)

    with left:

        season_length = st.number_input(
            "Seasonal period",
            min_value=2,
            max_value=max_season,
            value=min(
                max(default_season, 2),
                max_season,
            ),
            step=1,
            key=f"{prefix}_season_length",
            help=(
                "Number of observations in "
                "one complete seasonal cycle."
            ),
        )

    with right:

        missing_strategy = st.selectbox(
            "Missing-value handling",
            options=[
                "error",
                "interpolate",
                "forward_fill",
                "zero",
            ],
            format_func=lambda value: {
                "error": "Reject missing values",
                "interpolate":
                    "Linear interpolation",
                "forward_fill": "Forward fill",
                "zero": "Replace with zero",
            }[value],
            key=f"{prefix}_missing_strategy",
        )

    st.caption(
        "Examples: 7 for weekly seasonality "
        "in daily data, 12 for annual seasonality "
        "in monthly data, and 4 for quarterly data."
    )

    if (
        default_season >= 2
        and default_season > max_season
    ):

        st.warning(
            "The series is too short for the "
            "usual seasonal period. A shorter "
            "period is not necessarily meaningful."
        )

    # The signature changes whenever the
    # selected series or configuration changes.

    signature = (
        pd.util.hash_pandas_object(
            series[["ds", "y"]],
            index=True,
        ).values.tobytes(),
        int(season_length),
        missing_strategy,
    )

    state_key = "lab_decomposition_result"

    stored = st.session_state.get(
        state_key
    )

    if (
        stored is not None
        and stored["signature"] != signature
    ):

        st.session_state.pop(
            state_key,
            None,
        )

        stored = None

    if st.button(
        "Run STL decomposition",
        type="primary",
        key=f"{prefix}_run",
    ):

        st.session_state.pop(
            state_key,
            None,
        )

        stored = None

        try:

            prepared = prepare_analysis_history(
                series=series,
                season_length=int(season_length),
                missing_strategy=missing_strategy,
            )

            history = prepared[
                "y"
            ].to_numpy(dtype=float)

            analyzer = SeasonalityAnalyzer()

            with st.spinner(
                "Analyzing trend and seasonality..."
            ):

                diagnostics = analyzer.analyze(
                    history,
                    season_length=int(
                        season_length
                    ),
                )

                decomposition = analyzer.decompose(
                    history,
                    season_length=int(
                        season_length
                    ),
                )

            if (
                decomposition is None
                or decomposition.empty
            ):

                raise ValueError(
                    "Decomposition is unavailable "
                    "for the selected series."
                )

            stored = {
                "signature": signature,
                "prepared": prepared,
                "diagnostics": diagnostics,
                "decomposition": decomposition,
            }

            st.session_state[
                state_key
            ] = stored

        except ValueError as error:

            st.error(str(error))

        except Exception as error:

            logger.error(
                "STL analysis failed: %s",
                type(error).__name__,
            )

            st.error(
                "Unable to complete "
                "seasonal decomposition."
            )

    if stored is None:

        st.info(
            "Configure the seasonal period "
            "and run decomposition to "
            "view the results."
        )

        return

    prepared = stored["prepared"]

    diagnostics = stored["diagnostics"]

    decomposition = stored["decomposition"]

    st.success(
        "Trend and seasonality analysis completed."
    )

    imputed_count = int(
        prepared["is_imputed"].sum()
    )

    if imputed_count > 0:

        st.warning(
            f"{imputed_count} missing values "
            "were imputed for this analysis. "
            "The original dataset is unchanged."
        )

    render_diagnostic_summary(
        diagnostics
    )

    render_decomposition_components(
        decomposition=decomposition,
        dates=prepared["ds"],
        prefix=prefix,
    )

    render_seasonal_profile(
        decomposition=decomposition,
        season_length=int(season_length),
        prefix=prefix,
    )

    render_residual_analysis(
        decomposition,
        prefix,
    )

    render_model_recommendations(
        diagnostics
    )

    render_decomposition_export(
        decomposition,
        prepared,
        diagnostics,
        prefix,
    )
