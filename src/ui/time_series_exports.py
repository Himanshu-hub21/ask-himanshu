
"""
Ask Himanshu — Consolidated Time Series Lab exports.

Generates analytical reports and downloadable
Excel workbooks or ZIP archives entirely in memory.
"""

import hashlib
import io
import json
import re
import zipfile

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss

from src.ui.components import (
    section_header,
    metric_cards,
)

from src.ui.safe_display import safe_dataframe

from src.ui.time_series_demand import (
    build_demand_profile,
    build_demand_reports,
)

from src.ui.time_series_outliers import (
    prepare_outlier_history,
    detect_outliers,
    compare_detection_methods,
    calculate_rolling_statistics,
)


MAX_EXPORT_BYTES = 25 * 1024 * 1024
MAX_OBSERVATIONS = 50_000

EXPORT_STATE_KEY = "lab_prepared_export"

REPORT_GROUPS = [
    "Historical observations",
    "Descriptive statistics",
    "Demand profiling",
    "Outlier detection",
    "Rolling statistics",
    "STL decomposition",
    "Stationarity and autocorrelation",
]


# ==========================================================
# EXPORT SAFETY
# ==========================================================

def sanitize_export_value(value):

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(
        value,
        (list, tuple, dict, set, np.ndarray),
    ):

        if isinstance(value, np.ndarray):
            value = value.tolist()

        elif isinstance(value, set):
            value = sorted(value, key=str)

        value = json.dumps(
            value,
            ensure_ascii=False,
            default=str,
        )

    if isinstance(value, str):

        value = re.sub(
            r"[\x00-\x08\x0B\x0C\x0E-\x1F]",
            "",
            value,
        )

        # Prevent spreadsheet formula injection.
        if value.lstrip().startswith(
            ("=", "+", "-", "@")
        ):
            value = "'" + value

        return value[:32767]

    if isinstance(value, pd.Timestamp):

        if value.tzinfo is not None:
            return value.isoformat()

    if isinstance(value, float):

        if not np.isfinite(value):
            return None

    return value


def sanitize_report(dataframe):

    result = dataframe.copy(deep=True)

    result.columns = [
        str(sanitize_export_value(str(column)))
        for column in result.columns
    ]

    for column in result.columns:

        if (
            pd.api.types.is_object_dtype(
                result[column]
            )
            or pd.api.types.is_string_dtype(
                result[column]
            )
            or isinstance(
                result[column].dtype,
                pd.DatetimeTZDtype,
            )
        ):

            result[column] = (
                result[column]
                .map(sanitize_export_value)
            )

        elif pd.api.types.is_float_dtype(
            result[column]
        ):

            result[column] = (
                result[column]
                .replace(
                    [np.inf, -np.inf],
                    np.nan,
                )
            )

    return result


def safe_filename(name):

    filename = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        str(name),
    )

    return filename.strip("_").lower()[:80] or "report"


def unique_sheet_name(name, used):

    base = re.sub(
        r"[\[\]:*?/\\]",
        "_",
        str(name),
    ).strip("'")[:31]

    base = base or "Report"

    candidate = base
    counter = 1

    while candidate.lower() in used:

        suffix = f"_{counter}"

        candidate = (
            base[:31 - len(suffix)]
            + suffix
        )

        counter += 1

    used.add(candidate.lower())

    return candidate


# ==========================================================
# DESCRIPTIVE STATISTICS
# ==========================================================

def build_descriptive_report(data):

    observed = data["y"].dropna()

    mean = float(observed.mean())
    std = float(observed.std(ddof=0))

    statistics = {
        "total_observations": len(data),
        "observed_values": len(observed),
        "missing_values": int(
            data["y"].isna().sum()
        ),
        "start_date": data["ds"].min(),
        "end_date": data["ds"].max(),
        "total": float(observed.sum()),
        "mean": mean,
        "median": float(observed.median()),
        "standard_deviation": std,
        "variance": float(
            observed.var(ddof=0)
        ),
        "minimum": float(observed.min()),
        "maximum": float(observed.max()),
        "q1": float(observed.quantile(0.25)),
        "q3": float(observed.quantile(0.75)),
        "skewness": float(observed.skew()),
        "kurtosis": float(observed.kurt()),
        "coefficient_of_variation": (
            std / abs(mean)
            if mean != 0
            else np.nan
        ),
        "zero_observations": int(
            observed.eq(0).sum()
        ),
        "negative_observations": int(
            observed.lt(0).sum()
        ),
    }

    return pd.DataFrame(
        list(statistics.items()),
        columns=["metric", "value"],
    )


# ==========================================================
# REGULAR HISTORY VALIDATION
# ==========================================================

def prepare_regular_history(data):

    result = data.copy(deep=True)

    result["ds"] = pd.to_datetime(
        result["ds"],
        errors="raise",
    )

    result = result.sort_values(
        "ds"
    ).reset_index(drop=True)

    if result["ds"].duplicated().any():
        raise ValueError(
            "Duplicate timestamps detected."
        )

    if len(result) < 3:
        raise ValueError(
            "Insufficient observations."
        )

    frequency = pd.infer_freq(
        pd.DatetimeIndex(result["ds"])
    )

    if frequency is None:
        raise ValueError(
            "Regularly spaced timestamps are required."
        )

    if result["y"].isna().any():
        raise ValueError(
            "Missing observations must be resolved."
        )

    return result


# ==========================================================
# STL DECOMPOSITION
# ==========================================================

def build_stl_reports(data, season_length):

    history = prepare_regular_history(data)

    season_length = int(season_length)

    if season_length < 2:
        raise ValueError(
            "STL seasonal period must be at least 2."
        )

    if len(history) < max(
        8,
        2 * season_length,
    ):
        raise ValueError(
            "At least two seasonal cycles are required."
        )

    values = history["y"].to_numpy(
        dtype=float
    )

    fitted = STL(
        values,
        period=season_length,
        robust=True,
    ).fit()

    decomposition = pd.DataFrame({
        "ds": history["ds"],
        "observed": values,
        "trend": fitted.trend,
        "seasonal": fitted.seasonal,
        "residual": fitted.resid,
    })

    residual_variance = np.var(
        fitted.resid
    )

    def calculate_strength(component):

        denominator = np.var(
            component + fitted.resid
        )

        if denominator <= 0:
            return np.nan

        return float(
            np.clip(
                1 - residual_variance / denominator,
                0,
                1,
            )
        )

    summary = pd.DataFrame([{
        "season_length": season_length,
        "observations": len(history),
        "trend_strength": calculate_strength(
            fitted.trend
        ),
        "seasonal_strength": calculate_strength(
            fitted.seasonal
        ),
        "residual_mean": float(
            np.mean(fitted.resid)
        ),
        "residual_rmse": float(
            np.sqrt(
                np.mean(fitted.resid ** 2)
            )
        ),
    }])

    return {
        "STL decomposition": decomposition,
        "STL summary": summary,
    }


# ==========================================================
# STATIONARITY AND CORRELATION
# ==========================================================

def build_stationarity_reports(
    data,
    maximum_lag=24,
    difference_order=0,
):

    import warnings

    history = prepare_regular_history(data)

    values = history["y"].to_numpy(
        dtype=float
    )

    if difference_order not in {0, 1, 2}:
        raise ValueError(
            "Unsupported differencing order."
        )

    if difference_order:
        values = np.diff(
            values,
            n=difference_order,
        )

    if len(values) < 12:
        raise ValueError(
            "At least 12 observations are required."
        )

    if np.ptp(values) == 0:
        raise ValueError(
            "Stationarity tests are unavailable "
            "for constant series."
        )

    maximum_lag = int(maximum_lag)

    if maximum_lag < 1:
        raise ValueError(
            "Maximum lag must be positive."
        )

    acf_lag = min(
        maximum_lag,
        len(values) - 1,
    )

    pacf_lag = min(
        maximum_lag,
        len(values) // 2 - 1,
    )

    with warnings.catch_warnings(
        record=True
    ) as captured:

        warnings.simplefilter("always")

        acf_result = acf(
            values,
            nlags=acf_lag,
            alpha=0.05,
            fft=True,
        result_object=False)

        if hasattr(acf_result, "acf"):

            acf_values = acf_result.acf
            acf_ci = acf_result.confint

        else:

            acf_values, acf_ci = acf_result

        pacf_values, pacf_ci = pacf(
            values,
            nlags=pacf_lag,
            alpha=0.05,
            method="ywm",
        )

        test_records = []

        try:

            adf_result = adfuller(
                values,
                regression="c",
                autolag="AIC",
            )

            test_records.append({
                "test": "ADF",
                "statistic": adf_result[0],
                "p_value": adf_result[1],
                "lags": adf_result[2],
                "reject_null": (
                    adf_result[1] < 0.05
                ),
                "null_hypothesis": "Unit root",
                "status": "success",
            })

        except Exception as error:

            test_records.append({
                "test": "ADF",
                "status": "failed",
                "reason": type(error).__name__,
            })

        try:

            kpss_result = kpss(
                values,
                regression="c",
                nlags="auto",
            )

            test_records.append({
                "test": "KPSS",
                "statistic": kpss_result[0],
                "p_value": kpss_result[1],
                "lags": kpss_result[2],
                "reject_null": (
                    kpss_result[1] < 0.05
                ),
                "null_hypothesis": (
                    "Level stationarity"
                ),
                "status": "success",
            })

        except Exception as error:

            test_records.append({
                "test": "KPSS",
                "status": "failed",
                "reason": type(error).__name__,
            })

    def correlation_report(
        correlations,
        confidence,
    ):

        return pd.DataFrame({
            "lag": np.arange(
                len(correlations)
            ),
            "correlation": correlations,
            "lower_confidence": confidence[:, 0],
            "upper_confidence": confidence[:, 1],
            "significant": (
                (confidence[:, 0] > 0)
                | (confidence[:, 1] < 0)
            ),
        })

    tests = pd.DataFrame(test_records)

    tests["difference_order"] = (
        difference_order
    )

    tests["observations"] = len(values)

    return {
        "ACF": correlation_report(
            acf_values,
            acf_ci,
        ),
        "PACF": correlation_report(
            pacf_values,
            pacf_ci,
        ),
        "Stationarity tests": tests,
        "Stationarity warnings": pd.DataFrame(
            [
                {
                    "category": item.category.__name__,
                    "message": str(item.message),
                }
                for item in captured
            ],
            columns=["category", "message"],
        ),
    }


# ==========================================================
# REPORT GENERATION
# ==========================================================

def build_analytical_reports(
    series,
    report_groups=None,
    season_length=12,
    rolling_window=6,
    outlier_method="iqr",
    outlier_threshold=1.5,
    maximum_lag=24,
    difference_order=0,
):

    data = prepare_outlier_history(series)

    if len(data) > MAX_OBSERVATIONS:
        raise ValueError(
            "Maximum observation limit exceeded."
        )

    if report_groups is None:
        report_groups = REPORT_GROUPS.copy()

    report_groups = list(
        dict.fromkeys(report_groups)
    )

    if not report_groups:
        raise ValueError(
            "Select at least one report group."
        )

    unknown = set(report_groups) - set(
        REPORT_GROUPS
    )

    if unknown:
        raise ValueError(
            "Unsupported report group."
        )

    reports = {}
    statuses = []

    def execute(group, function):

        if group not in report_groups:
            return

        try:

            generated = function()

            reports.update(generated)

            statuses.append({
                "report_group": group,
                "status": "success",
                "reports_generated": len(generated),
                "reason": "",
            })

        except Exception as error:

            statuses.append({
                "report_group": group,
                "status": "failed",
                "reports_generated": 0,
                "reason": (
                    str(error)
                    if isinstance(error, ValueError)
                    else type(error).__name__
                ),
            })

    execute(
        "Historical observations",
        lambda: {
            "Historical observations": data.copy()
        },
    )

    execute(
        "Descriptive statistics",
        lambda: {
            "Descriptive statistics":
                build_descriptive_report(data)
        },
    )

    execute(
        "Demand profiling",
        lambda: build_demand_reports(
            build_demand_profile(data)
        ),
    )

    def outlier_reports():

        detection, summary = detect_outliers(
            data,
            method=outlier_method,
            threshold=outlier_threshold,
        )

        return {
            "Outlier detection": detection,
            "Outlier summary": pd.DataFrame(
                [summary]
            ),
            "Outlier method comparison":
                compare_detection_methods(data),
        }

    execute(
        "Outlier detection",
        outlier_reports,
    )

    execute(
        "Rolling statistics",
        lambda: {
            "Rolling statistics":
                calculate_rolling_statistics(
                    data,
                    window=int(rolling_window),
                )
        },
    )

    execute(
        "STL decomposition",
        lambda: build_stl_reports(
            data,
            season_length=season_length,
        ),
    )

    execute(
        "Stationarity and autocorrelation",
        lambda: build_stationarity_reports(
            data,
            maximum_lag=maximum_lag,
            difference_order=difference_order,
        ),
    )

    reports["Report configuration"] = (
        pd.DataFrame([{
            "generated_at_utc": (
                datetime.now(
                    timezone.utc
                ).isoformat()
            ),
            "observations": len(data),
            "season_length": season_length,
            "rolling_window": rolling_window,
            "outlier_method": outlier_method,
            "outlier_threshold": outlier_threshold,
            "maximum_lag": maximum_lag,
            "difference_order": difference_order,
            "missing_strategy": "no automatic imputation",
            "selected_groups": report_groups,
        }])
    )

    reports["Generation status"] = (
        pd.DataFrame(statuses)
    )

    return reports


# ==========================================================
# EXCEL EXPORT
# ==========================================================

def export_excel(reports):

    buffer = io.BytesIO()

    used_names = set()

    with pd.ExcelWriter(
        buffer,
        engine="openpyxl",
    ) as writer:

        for name, dataframe in reports.items():

            sheet_name = unique_sheet_name(
                name,
                used_names,
            )

            sanitized = sanitize_report(
                dataframe
            )

            sanitized.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False,
            )

            worksheet = writer.sheets[
                sheet_name
            ]

            worksheet.freeze_panes = "A2"

            if worksheet.max_column:

                worksheet.auto_filter.ref = (
                    worksheet.dimensions
                )

            for cells in worksheet.columns:

                sampled = list(cells[:100])

                maximum = max(
                    [
                        len(str(cell.value))
                        if cell.value is not None
                        else 0
                        for cell in sampled
                    ],
                    default=10,
                )

                worksheet.column_dimensions[
                    cells[0].column_letter
                ].width = min(
                    max(maximum + 2, 12),
                    50,
                )

    content = buffer.getvalue()

    if len(content) > MAX_EXPORT_BYTES:
        raise ValueError(
            "Excel export exceeds the 25 MB limit."
        )

    return content


# ==========================================================
# ZIP EXPORT
# ==========================================================

def export_zip(reports):

    buffer = io.BytesIO()

    used_names = set()

    with zipfile.ZipFile(
        buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:

        for name, dataframe in reports.items():

            base = safe_filename(name)

            filename = base + ".csv"

            counter = 1

            while filename in used_names:

                filename = (
                    f"{base}_{counter}.csv"
                )

                counter += 1

            used_names.add(filename)

            content = sanitize_report(
                dataframe
            ).to_csv(
                index=False
            ).encode("utf-8-sig")

            archive.writestr(
                filename,
                content,
            )

    content = buffer.getvalue()

    if len(content) > MAX_EXPORT_BYTES:
        raise ValueError(
            "ZIP export exceeds the 25 MB limit."
        )

    return content


# ==========================================================
# FINGERPRINT
# ==========================================================

def get_export_fingerprint(
    series,
    configuration,
):

    digest = hashlib.sha256()

    digest.update(
        pd.util.hash_pandas_object(
            series,
            index=True,
        ).to_numpy().tobytes()
    )

    digest.update(
        json.dumps(
            configuration,
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    )

    return digest.hexdigest()


# ==========================================================
# STREAMLIT INTERFACE
# ==========================================================

def render_time_series_exports(
    series,
    statistics=None,
    prefix="lab_exports",
):

    section_header(
        "Analytical exports",
        (
            "Generate a consolidated report "
            "for the selected historical series."
        ),
    )

    if series.empty:

        st.info(
            "Select a historical series first."
        )

        return

    if len(series) < 2:

        st.warning(
            "At least two observations are required."
        )

        return

    groups = st.multiselect(
        "Select analytical reports",
        options=REPORT_GROUPS,
        default=REPORT_GROUPS,
        key=f"{prefix}_groups",
    )

    export_format = st.radio(
        "Export format",
        options=[
            "Excel workbook",
            "ZIP archive",
        ],
        horizontal=True,
        key=f"{prefix}_format",
    )

    frequency = (
        statistics or {}
    ).get(
        "frequency",
        "Monthly",
    )

    seasonal_defaults = {
        "Daily": 7,
        "Business daily": 5,
        "Weekly": 52,
        "Monthly": 12,
        "Quarterly": 4,
        "Yearly": 2,
    }

    with st.expander(
        "Report configuration",
        expanded=True,
    ):

        left, right = st.columns(2)

        with left:

            season_length = st.number_input(
                "STL seasonal period",
                min_value=2,
                max_value=366,
                value=seasonal_defaults.get(
                    frequency,
                    12,
                ),
                step=1,
                key=f"{prefix}_season",
            )

            rolling_window = st.number_input(
                "Rolling window",
                min_value=2,
                max_value=min(
                    365,
                    len(series),
                ),
                value=min(
                    6,
                    len(series),
                ),
                step=1,
                key=f"{prefix}_rolling",
            )

            maximum_lag = st.number_input(
                "Maximum correlation lag",
                min_value=1,
                max_value=100,
                value=24,
                step=1,
                key=f"{prefix}_lag",
            )

        with right:

            outlier_method = st.selectbox(
                "Outlier detection method",
                options=[
                    "iqr",
                    "zscore",
                    "modified_zscore",
                ],
                key=f"{prefix}_method",
            )

            default_thresholds = {
                "iqr": 1.5,
                "zscore": 3.0,
                "modified_zscore": 3.5,
            }

            outlier_threshold = st.number_input(
                "Outlier threshold",
                min_value=0.5,
                max_value=10.0,
                value=default_thresholds[
                    outlier_method
                ],
                step=0.5,
                key=(
                    f"{prefix}_threshold_"
                    f"{outlier_method}"
                ),
            )

            difference_order = st.selectbox(
                "Stationarity differencing order",
                options=[0, 1, 2],
                key=f"{prefix}_difference",
            )

    configuration = {
        "report_groups": groups,
        "season_length": int(season_length),
        "rolling_window": int(rolling_window),
        "outlier_method": outlier_method,
        "outlier_threshold": float(
            outlier_threshold
        ),
        "maximum_lag": int(maximum_lag),
        "difference_order": int(
            difference_order
        ),
    }

    fingerprint = get_export_fingerprint(
        series,
        {
            **configuration,
            "format": export_format,
        },
    )

    prepared = st.session_state.get(
        EXPORT_STATE_KEY
    )

    if (
        prepared is not None
        and prepared["fingerprint"]
        != fingerprint
    ):

        st.session_state[
            EXPORT_STATE_KEY
        ] = None

    if st.button(
        "Prepare analytical report",
        type="primary",
        disabled=not groups,
        use_container_width=True,
        key=f"{prefix}_prepare",
    ):

        st.session_state[
            EXPORT_STATE_KEY
        ] = None

        try:

            with st.spinner(
                "Generating analytical reports..."
            ):

                reports = build_analytical_reports(
                    series,
                    **configuration,
                )

                if export_format == "Excel workbook":

                    content = export_excel(
                        reports
                    )

                    filename = (
                        "time_series_analysis.xlsx"
                    )

                    mime = (
                        "application/vnd.openxmlformats-"
                        "officedocument.spreadsheetml.sheet"
                    )

                else:

                    content = export_zip(
                        reports
                    )

                    filename = (
                        "time_series_analysis.zip"
                    )

                    mime = "application/zip"

                catalog = pd.DataFrame([
                    {
                        "report": name,
                        "rows": len(dataframe),
                        "columns": len(
                            dataframe.columns
                        ),
                    }
                    for name, dataframe
                    in reports.items()
                ])

                st.session_state[
                    EXPORT_STATE_KEY
                ] = {
                    "fingerprint": fingerprint,
                    "content": content,
                    "filename": filename,
                    "mime": mime,
                    "catalog": catalog,
                    "status": reports[
                        "Generation status"
                    ].copy(),
                }

        except Exception as error:

            st.error(
                "Unable to generate the report. "
                f"Error: {type(error).__name__}"
            )

    prepared = st.session_state.get(
        EXPORT_STATE_KEY
    )

    if prepared is None:

        st.caption(
            "Reports are generated only after "
            "you click Prepare analytical report."
        )

        return

    status = prepared["status"]

    successful = int(
        status["status"].eq("success").sum()
    )

    failed = int(
        status["status"].eq("failed").sum()
    )

    metric_cards(
        [
            {
                "label": "Reports generated",
                "value": len(
                    prepared["catalog"]
                ),
            },
            {
                "label": "Successful groups",
                "value": successful,
            },
            {
                "label": "Failed groups",
                "value": failed,
            },
            {
                "label": "File size",
                "value": (
                    f"{len(prepared['content']) / 1024:.1f} KB"
                ),
            },
        ],
        columns=4,
    )

    if failed:

        st.warning(
            "Some analytical reports could not "
            "be generated. Available reports "
            "are included in the download."
        )

    else:

        st.success(
            "Analytical report prepared successfully."
        )

    safe_dataframe(
        status,
        hide_index=True,
        use_container_width=True,
    )

    with st.expander(
        "Generated report catalog"
    ):

        safe_dataframe(
            prepared["catalog"],
            hide_index=True,
            use_container_width=True,
        )

    st.download_button(
        "Download analytical report",
        data=prepared["content"],
        file_name=prepared["filename"],
        mime=prepared["mime"],
        type="primary",
        on_click="ignore",
        use_container_width=True,
        key=f"{prefix}_download",
    )

    if st.button(
        "Clear prepared report",
        key=f"{prefix}_clear",
    ):

        st.session_state[
            EXPORT_STATE_KEY
        ] = None

        st.rerun()

    st.caption(
        "Reports are generated in memory. "
        "No forecasting models or external "
        "AI services are called."
    )
