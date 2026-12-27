
"""
Ask Himanshu — Stationarity and lag analysis.

ACF, PACF, ADF, KPSS and differencing.
No forecasting model execution or external APIs.
"""

import hashlib
import logging
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from statsmodels.tsa.stattools import (
    acf,
    pacf,
    adfuller,
    kpss,
)

from src.ui.components import (
    section_header,
    metric_cards,
    format_number,
)

from src.ui.safe_display import safe_dataframe

from src.ui.theme import (
    style_plotly_figure,
    get_plotly_config,
)


logger = logging.getLogger(__name__)

MIN_OBSERVATIONS = 20
MAX_OBSERVATIONS = 10_000
MAX_LAGS = 100

DEFAULT_SEASON_LENGTHS = {
    "Daily": 7,
    "Business daily": 5,
    "Weekly": 52,
    "Monthly": 12,
    "Quarterly": 4,
    "Yearly": 1,
}


# ==========================================================
# HISTORY PREPARATION
# ==========================================================

def prepare_stationarity_history(
    series,
    missing_strategy="error",
):

    if not {"ds", "y"}.issubset(
        series.columns
    ):

        raise ValueError(
            "Date and target columns are required."
        )

    data = (
        series[["ds", "y"]]
        .copy()
        .sort_values("ds")
        .reset_index(drop=True)
    )

    if len(data) < MIN_OBSERVATIONS:

        raise ValueError(
            f"At least {MIN_OBSERVATIONS} "
            "observations are required."
        )

    if len(data) > MAX_OBSERVATIONS:

        raise ValueError(
            f"Maximum supported observations: "
            f"{MAX_OBSERVATIONS:,}."
        )

    if (
        data["ds"].isna().any()
        or data["ds"].duplicated().any()
    ):

        raise ValueError(
            "Missing or duplicate timestamps detected."
        )

    frequency = pd.infer_freq(
        pd.DatetimeIndex(data["ds"])
    )

    if frequency is None:

        raise ValueError(
            "Regularly spaced observations are required."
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

    data["y"] = numeric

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

    data["is_imputed"] = data["y"].isna()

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
                "Choose an explicit imputation strategy."
            )

        elif missing_strategy == "interpolate":

            data["y"] = data["y"].interpolate(
                method="linear",
                limit_area="inside",
            )

        elif missing_strategy == "forward_fill":

            data["y"] = data["y"].ffill()

        elif missing_strategy == "zero":

            data["y"] = data["y"].fillna(0)

    if data["y"].isna().any():

        raise ValueError(
            "Missing values remain after imputation."
        )

    return data


# ==========================================================
# DIFFERENCING
# ==========================================================

def transform_series(
    data,
    difference_order=0,
    seasonal_difference=False,
    season_length=12,
):

    if difference_order not in {0, 1, 2}:

        raise ValueError(
            "Differencing order must be 0, 1 or 2."
        )

    transformed = data.copy()

    transformed["original"] = transformed["y"]

    values = transformed["y"].copy()

    if seasonal_difference:

        if season_length < 2:

            raise ValueError(
                "Seasonal period must be at least 2."
            )

        values = values.diff(season_length)

    for _ in range(difference_order):

        values = values.diff()

    transformed["transformed"] = values

    transformed = transformed.dropna(
        subset=["transformed"]
    ).reset_index(drop=True)

    if len(transformed) < MIN_OBSERVATIONS:

        raise ValueError(
            "Insufficient observations after "
            "differencing."
        )

    if not np.isfinite(
        transformed["transformed"]
        .to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Transformation produced non-finite values."
        )

    return transformed


# ==========================================================
# SERIES VALIDATION
# ==========================================================

def validate_values(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    if values.ndim != 1:

        raise ValueError(
            "A one-dimensional series is required."
        )

    if len(values) < MIN_OBSERVATIONS:

        raise ValueError(
            "Insufficient observations."
        )

    if not np.isfinite(values).all():

        raise ValueError(
            "Series contains non-finite values."
        )

    return values


def is_constant_series(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    return bool(
        np.all(values == values[0])
    )


def get_maximum_lags(observations):

    return max(
        0,
        min(
            MAX_LAGS,
            observations // 2 - 1,
        ),
    )


# ==========================================================
# ACF AND PACF
# ==========================================================

def calculate_correlations(
    values,
    nlags=20,
    alpha=0.05,
):

    values = validate_values(values)

    if is_constant_series(values):

        raise ValueError(
            "ACF and PACF are undefined "
            "for a constant series."
        )

    maximum_lags = get_maximum_lags(
        len(values)
    )

    if not 1 <= nlags <= maximum_lags:

        raise ValueError(
            f"Lags must be between 1 "
            f"and {maximum_lags}."
        )

    if not 0 < alpha < 1:

        raise ValueError(
            "Invalid significance level."
        )

    acf_values, acf_ci = acf(
        values,
        nlags=nlags,
        fft=True,
        alpha=alpha,
        bartlett_confint=True,
    result_object=False)

    pacf_values, pacf_ci = pacf(
        values,
        nlags=nlags,
        method="ywm",
        alpha=alpha,
    )

    records = []

    for method, coefficients, intervals in [
        ("ACF", acf_values, acf_ci),
        ("PACF", pacf_values, pacf_ci),
    ]:

        for lag in range(len(coefficients)):

            coefficient = float(
                coefficients[lag]
            )

            lower = float(
                intervals[lag, 0]
            )

            upper = float(
                intervals[lag, 1]
            )

            significant = bool(
                lag > 0
                and (
                    lower > 0
                    or upper < 0
                )
            )

            records.append({
                "method": method,
                "lag": lag,
                "correlation": coefficient,
                "ci_lower": lower,
                "ci_upper": upper,
                "band_lower": lower - coefficient,
                "band_upper": upper - coefficient,
                "significant": significant,
            })

    return pd.DataFrame(records)


# ==========================================================
# STATIONARITY TESTS
# ==========================================================

def run_stationarity_tests(
    values,
    alpha=0.05,
    regression="c",
):

    values = validate_values(values)

    if regression not in {"c", "ct"}:

        raise ValueError(
            "Regression must be 'c' or 'ct'."
        )

    if not 0 < alpha < 1:

        raise ValueError(
            "Invalid significance level."
        )

    if is_constant_series(values):

        return {
            "status": "constant_series",
            "alpha": alpha,
            "regression": regression,
            "adf": None,
            "kpss": None,
            "warnings": [
                "Stationarity tests are not "
                "informative for a constant series."
            ],
        }

    result = {
        "status": "inconclusive",
        "alpha": alpha,
        "regression": regression,
        "adf": None,
        "kpss": None,
        "warnings": [],
    }

    # ADF test
    try:

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            adf_result = adfuller(
                values,
                regression=regression,
                autolag="AIC",
                maxlag=min(
                    20,
                    len(values) // 2 - 3,
                ),
            )

        result["adf"] = {
            "statistic": float(adf_result[0]),
            "pvalue": float(adf_result[1]),
            "used_lags": int(adf_result[2]),
            "observations": int(adf_result[3]),
            "critical_values": adf_result[4],
            "reject_null": bool(
                adf_result[1] < alpha
            ),
        }

        result["warnings"].extend(
            "ADF: " + str(item.message)
            for item in captured
        )

    except Exception as error:

        result["warnings"].append(
            "ADF test unavailable: "
            + type(error).__name__
        )

    # KPSS test
    try:

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            kpss_result = kpss(
                values,
                regression=regression,
                nlags="auto",
            )

        result["kpss"] = {
            "statistic": float(kpss_result[0]),
            "pvalue": float(kpss_result[1]),
            "used_lags": int(kpss_result[2]),
            "critical_values": kpss_result[3],
            "reject_null": bool(
                kpss_result[1] < alpha
            ),
        }

        result["warnings"].extend(
            "KPSS: " + str(item.message)
            for item in captured
        )

    except Exception as error:

        result["warnings"].append(
            "KPSS test unavailable: "
            + type(error).__name__
        )

    adf_result = result["adf"]
    kpss_result = result["kpss"]

    if (
        adf_result is None
        or kpss_result is None
    ):

        return result

    if not (
        np.isfinite(adf_result["pvalue"])
        and np.isfinite(kpss_result["pvalue"])
    ):

        result["warnings"].append(
            "Non-finite test p-values detected."
        )

        return result

    adf_reject = adf_result["reject_null"]

    kpss_reject = kpss_result["reject_null"]

    if adf_reject and not kpss_reject:

        result["status"] = (
            "stationarity_supported"
        )

    elif not adf_reject and kpss_reject:

        result["status"] = (
            "non_stationarity_supported"
        )

    elif adf_reject and kpss_reject:

        result["status"] = (
            "conflicting_evidence"
        )

    else:

        result["status"] = (
            "inconclusive"
        )

    return result


# ==========================================================
# TEST REPORT
# ==========================================================

def build_test_report(results):

    records = []

    for name in ["adf", "kpss"]:

        test = results.get(name)

        if test is None:

            continue

        records.append({
            "test": name.upper(),
            "statistic": test["statistic"],
            "pvalue": test["pvalue"],
            "used_lags": test["used_lags"],
            "critical_1pct": test[
                "critical_values"
            ].get("1%", np.nan),
            "critical_5pct": test[
                "critical_values"
            ].get("5%", np.nan),
            "critical_10pct": test[
                "critical_values"
            ].get("10%", np.nan),
            "reject_null": test["reject_null"],
            "alpha": results["alpha"],
            "regression": results["regression"],
        })

    return pd.DataFrame(records)


# ==========================================================
# SIGNIFICANT LAGS
# ==========================================================

def identify_significant_lags(
    correlations,
):

    if correlations.empty:

        return correlations.copy()

    return (
        correlations.loc[
            correlations["significant"]
            & correlations["lag"].gt(0),
            [
                "method",
                "lag",
                "correlation",
                "ci_lower",
                "ci_upper",
            ],
        ]
        .sort_values(
            ["method", "lag"]
        )
        .reset_index(drop=True)
    )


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


def build_correlation_chart(
    correlations,
    method,
):

    data = correlations.loc[
        correlations["method"] == method
    ].sort_values("lag")

    color = (
        "#3B82F6"
        if method == "ACF"
        else "#8B5CF6"
    )

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=data["lag"],
            y=data["band_lower"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )

    figure.add_trace(
        go.Scatter(
            x=data["lag"],
            y=data["band_upper"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(96,165,250,0.15)",
            name="Confidence band",
            hoverinfo="skip",
        )
    )

    x = []
    y = []

    for row in data.itertuples():

        x.extend([
            row.lag,
            row.lag,
            None,
        ])

        y.extend([
            0,
            row.correlation,
            None,
        ])

    figure.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line={
                "color": color,
                "width": 2,
            },
            showlegend=False,
            hoverinfo="skip",
        )
    )

    figure.add_trace(
        go.Scatter(
            x=data["lag"],
            y=data["correlation"],
            mode="markers",
            name=method,
            marker={
                "size": 8,
                "color": [
                    "#F59E0B"
                    if significant
                    else color
                    for significant
                    in data["significant"]
                ],
            },
            hovertemplate=(
                "Lag: %{x}<br>"
                "Correlation: %{y:.4f}"
                "<extra></extra>"
            ),
        )
    )

    figure.add_hline(
        y=0,
        line_color="#94A3B8",
        line_width=1,
    )

    figure.update_layout(
        title=method,
        xaxis_title="Lag",
        yaxis_title="Correlation",
        yaxis_range=[-1.1, 1.1],
    )

    return figure


# ==========================================================
# TRANSFORMATION VISUALIZATION
# ==========================================================

def render_transformation(
    prepared,
    transformed,
    prefix,
):

    section_header(
        "Original and transformed series"
    )

    figure = go.Figure(
        go.Scatter(
            x=prepared["ds"],
            y=prepared["y"],
            mode="lines",
            name="Original",
            line={"color": "#60A5FA"},
        )
    )

    figure.update_layout(
        title="Original analytical series",
        yaxis_title="Target",
    )

    render_chart(
        figure,
        key=f"{prefix}_original",
        height=300,
    )

    figure = go.Figure(
        go.Scatter(
            x=transformed["ds"],
            y=transformed["transformed"],
            mode="lines",
            name="Transformed",
            line={"color": "#10B981"},
        )
    )

    figure.update_layout(
        title="Transformed series",
        yaxis_title="Transformed value",
    )

    render_chart(
        figure,
        key=f"{prefix}_transformed",
        height=300,
    )

    st.caption(
        "Differencing changes the analytical "
        "series only. The original dataset "
        "remains unchanged."
    )


# ==========================================================
# STATIONARITY INTERPRETATION
# ==========================================================

def render_stationarity_results(
    results,
):

    section_header(
        "Stationarity test results"
    )

    adf_result = results.get("adf")
    kpss_result = results.get("kpss")

    metric_cards(
        [
            {
                "label": "ADF statistic",
                "value": format_number(
                    adf_result["statistic"]
                    if adf_result else None,
                    decimals=4,
                ),
            },
            {
                "label": "ADF p-value",
                "value": format_number(
                    adf_result["pvalue"]
                    if adf_result else None,
                    decimals=6,
                ),
            },
            {
                "label": "KPSS statistic",
                "value": format_number(
                    kpss_result["statistic"]
                    if kpss_result else None,
                    decimals=4,
                ),
            },
            {
                "label": "KPSS p-value",
                "value": format_number(
                    kpss_result["pvalue"]
                    if kpss_result else None,
                    decimals=4,
                ),
            },
        ],
        columns=4,
    )

    status = results["status"]

    component = (
        "constant mean"
        if results["regression"] == "c"
        else "deterministic trend"
    )

    if status == "stationarity_supported":

        st.success(
            "The combined tests support stationarity "
            f"around a {component}."
        )

    elif status == "non_stationarity_supported":

        st.warning(
            "The combined tests support "
            "non-stationarity. Consider "
            "appropriate transformations."
        )

    elif status == "conflicting_evidence":

        st.warning(
            "Both null hypotheses were rejected. "
            "Investigate structural breaks, "
            "deterministic trends or model assumptions."
        )

    elif status == "constant_series":

        st.info(
            "Constant series detected. "
            "Standard stationarity tests "
            "are not informative."
        )

    else:

        st.info(
            "The stationarity evidence is "
            "inconclusive."
        )

    report = build_test_report(
        results
    )

    if not report.empty:

        safe_dataframe(
            report,
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "Failing to reject a null hypothesis "
        "does not prove that it is true. "
        "Test results depend on sample size, "
        "lag selection and regression assumptions."
    )

    st.caption(
        "KPSS p-values may be bounded by "
        "the available reference tables. "
        "Inspect diagnostic warnings."
    )

    if results["warnings"]:

        with st.expander(
            "Statistical test warnings"
        ):

            for warning in results["warnings"]:

                st.write(warning)


# ==========================================================
# CORRELATION RESULTS
# ==========================================================

def render_correlation_results(
    correlations,
    prefix,
):

    section_header(
        "Autocorrelation and partial autocorrelation"
    )

    if correlations.empty:

        st.info(
            "Correlation diagnostics are unavailable."
        )

        return

    for method in ["ACF", "PACF"]:

        figure = build_correlation_chart(
            correlations,
            method,
        )

        render_chart(
            figure,
            key=f"{prefix}_{method.lower()}",
        )

    st.caption(
        "Orange markers indicate lags whose "
        "pointwise confidence intervals exclude "
        "zero. Multiple-lag testing can produce "
        "false positives."
    )

    significant = identify_significant_lags(
        correlations
    )

    acf_lags = significant.loc[
        significant["method"] == "ACF",
        "lag",
    ].tolist()

    pacf_lags = significant.loc[
        significant["method"] == "PACF",
        "lag",
    ].tolist()

    left, right = st.columns(2)

    with left:

        st.markdown(
            "**Significant ACF lags**"
        )

        st.write(
            ", ".join(map(str, acf_lags))
            if acf_lags
            else "None detected"
        )

    with right:

        st.markdown(
            "**Significant PACF lags**"
        )

        st.write(
            ", ".join(map(str, pacf_lags))
            if pacf_lags
            else "None detected"
        )

    if not significant.empty:

        with st.expander(
            "Significant lag report"
        ):

            safe_dataframe(
                significant,
                use_container_width=True,
                hide_index=True,
            )

    with st.expander(
        "ARIMA interpretation guide"
    ):

        st.markdown(
            """
| Pattern | Possible structure |
|---|---|
| ACF tails off, PACF cuts off | AR(p) |
| ACF cuts off, PACF tails off | MA(q) |
| Both tail off | ARMA(p, q) |
| Slowly decaying ACF | Possible non-stationarity |
| Spikes at seasonal multiples | Possible seasonal dependence |

These are identification heuristics, not
automatic ARIMA parameter recommendations.
"""
        )


# ==========================================================
# EXPORTS
# ==========================================================

def render_stationarity_exports(
    stored,
    prefix,
):

    section_header(
        "Download analytical reports"
    )

    reports = {
        "Transformed series": (
            stored["transformed"]
        ),
        "Correlation report": (
            stored["correlations"]
        ),
        "Stationarity tests": (
            build_test_report(
                stored["tests"]
            )
        ),
        "Significant lags": (
            identify_significant_lags(
                stored["correlations"]
            )
        ),
    }

    columns = st.columns(2)

    for index, (name, report) in enumerate(
        reports.items()
    ):

        if report.empty:

            continue

        filename = (
            name.lower()
            .replace(" ", "_")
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

def render_time_series_stationarity(
    series,
    statistics,
    prefix="lab_stationarity",
):

    section_header(
        "Stationarity and lag analysis",
        (
            "Analyze temporal dependence "
            "and the effect of differencing."
        ),
    )

    if len(series) < MIN_OBSERVATIONS:

        st.warning(
            f"At least {MIN_OBSERVATIONS} "
            "observations are required."
        )

        return

    left, right = st.columns(2)

    with left:

        difference_order = st.selectbox(
            "Non-seasonal differencing order",
            options=[0, 1, 2],
            format_func=lambda value: {
                0: "Original series (d=0)",
                1: "First difference (d=1)",
                2: "Second difference (d=2)",
            }[value],
            key=f"{prefix}_difference",
        )

        seasonal_difference = st.checkbox(
            "Apply seasonal differencing (D=1)",
            key=f"{prefix}_seasonal",
        )

    with right:

        regression = st.selectbox(
            "Test regression",
            options=["c", "ct"],
            format_func=lambda value: {
                "c": "Constant",
                "ct": "Constant and linear trend",
            }[value],
            key=f"{prefix}_regression",
        )

        alpha = st.selectbox(
            "Significance level",
            options=[0.01, 0.05, 0.10],
            index=1,
            format_func=lambda value: (
                f"{value:.0%}"
            ),
            key=f"{prefix}_alpha",
        )

    season_length = DEFAULT_SEASON_LENGTHS.get(
        statistics["frequency"],
        12,
    )

    if seasonal_difference:

        maximum_season = min(
            366,
            len(series)
            - difference_order
            - MIN_OBSERVATIONS,
        )

        if maximum_season < 2:

            st.warning(
                "Insufficient history for "
                "seasonal differencing."
            )

            return

        season_length = st.number_input(
            "Seasonal differencing period",
            min_value=2,
            max_value=maximum_season,
            value=min(
                max(season_length, 2),
                maximum_season,
            ),
            step=1,
            key=f"{prefix}_season_length",
        )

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
            "interpolate": "Linear interpolation",
            "forward_fill": "Forward fill",
            "zero": "Replace with zero",
        }[value],
        key=f"{prefix}_missing",
    )

    estimated_observations = (
        len(series)
        - difference_order
        - (
            int(season_length)
            if seasonal_difference
            else 0
        )
    )

    if estimated_observations < MIN_OBSERVATIONS:

        st.warning(
            "Insufficient observations after "
            "the selected transformations."
        )

        return

    maximum_lags = get_maximum_lags(
        estimated_observations
    )

    nlags = st.slider(
        "Maximum lag",
        min_value=1,
        max_value=maximum_lags,
        value=min(24, maximum_lags),
        key=f"{prefix}_lags_{maximum_lags}",
    )

    st.caption(
        f"Estimated analytical observations: "
        f"{estimated_observations:,}."
    )

    digest = hashlib.sha256(
        pd.util.hash_pandas_object(
            series[["ds", "y"]],
            index=True,
        ).values.tobytes()
    ).hexdigest()

    signature = (
        digest,
        difference_order,
        seasonal_difference,
        int(season_length),
        regression,
        alpha,
        missing_strategy,
        nlags,
    )

    state_key = "lab_stationarity_result"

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
        "Run stationarity analysis",
        type="primary",
        key=f"{prefix}_run",
    ):

        st.session_state.pop(
            state_key,
            None,
        )

        stored = None

        try:

            prepared = prepare_stationarity_history(
                series,
                missing_strategy,
            )

            transformed = transform_series(
                prepared,
                difference_order=difference_order,
                seasonal_difference=seasonal_difference,
                season_length=int(season_length),
            )

            values = transformed[
                "transformed"
            ].to_numpy(dtype=float)

            with st.spinner(
                "Calculating stationarity diagnostics..."
            ):

                tests = run_stationarity_tests(
                    values,
                    alpha=alpha,
                    regression=regression,
                )

                if is_constant_series(values):

                    correlations = pd.DataFrame()

                else:

                    correlations = calculate_correlations(
                        values,
                        nlags=nlags,
                        alpha=alpha,
                    )

            stored = {
                "signature": signature,
                "prepared": prepared,
                "transformed": transformed,
                "tests": tests,
                "correlations": correlations,
            }

            st.session_state[
                state_key
            ] = stored

        except ValueError as error:

            st.error(str(error))

        except Exception as error:

            logger.error(
                "Stationarity analysis failed: %s",
                type(error).__name__,
            )

            st.error(
                "Unable to complete stationarity analysis."
            )

    if stored is None:

        st.info(
            "Configure and run the analysis "
            "to view stationarity diagnostics."
        )

        return

    st.success(
        "Stationarity analysis completed."
    )

    prepared = stored["prepared"]

    imputed_count = int(
        prepared["is_imputed"].sum()
    )

    if imputed_count:

        st.warning(
            f"{imputed_count} observations "
            "were imputed before transformation."
        )

    render_transformation(
        prepared,
        stored["transformed"],
        prefix,
    )

    render_stationarity_results(
        stored["tests"]
    )

    render_correlation_results(
        stored["correlations"],
        prefix,
    )

    render_stationarity_exports(
        stored,
        prefix,
    )
