
"""
Ask Himanshu â€” Forecasting export interface.

Responsibilities:
- Forecast report catalog
- Report selection
- Excel, CSV, JSON and ZIP exports
- In-memory file generation
- Session-isolated download management
- Shared forecasting result integration
"""

import hashlib
import logging
import time

import pandas as pd
import streamlit as st
from src.ui.safe_display import safe_dataframe

from src.forecasting.pipeline import ForecastingResult
from src.forecasting.schemas import ForecastConfig
from src.forecasting.backtesting import BacktestConfig
from src.forecasting.selection import SelectionConfig

from src.ui.services import get_result_service

from src.ui.session import (
    initialize_session_state,
    save_forecast_result,
    clear_forecast_results,
)

from src.ui.components import (
    section_header,
    metric_cards,
    format_number,
)


logger = logging.getLogger(__name__)


# ==========================================================
# CONFIGURATION
# ==========================================================

EXPORT_FORMATS = [
    "Excel",
    "CSV",
    "JSON",
    "ZIP",
]

EXPORT_DESCRIPTIONS = {
    "Excel": (
        "Multiple reports in a single Excel workbook."
    ),
    "CSV": (
        "A single report in UTF-8 CSV format."
    ),
    "JSON": (
        "Structured forecasting results and metadata."
    ),
    "ZIP": (
        "Multiple CSV reports in a compressed archive."
    ),
}

MAX_EXPORT_BYTES = 25 * 1024 * 1024

EXPORT_STATE_KEY = "studio_prepared_export"

SHARED_RUN_KEY = "studio_shared_run_token"


# ==========================================================
# SHARED SESSION INTEGRATION
# ==========================================================

def synchronize_forecast_result(
    result: ForecastingResult,
    forecast_config: ForecastConfig,
    backtest_config: BacktestConfig,
    selection_config: SelectionConfig,
) -> None:
    """
    Publish the current Forecasting Studio result
    to the shared application session.

    Model Arena and Time Series Lab can then
    access the same experiment without rerunning it.
    """

    initialize_session_state()

    run_token = (
        st.session_state.get(
            "studio_execution_fingerprint"
        ),
        st.session_state.get(
            "studio_forecast_run_count",
            0,
        ),
    )

    existing_token = st.session_state.get(
        SHARED_RUN_KEY
    )

    existing_result = st.session_state.get(
        "forecast_result"
    )

    if (
        existing_token == run_token
        and existing_result is result
    ):

        return

    save_forecast_result(
        result=result,
        forecast_config=forecast_config,
        backtest_config=backtest_config,
        selection_config=selection_config,
    )

    st.session_state[
        SHARED_RUN_KEY
    ] = run_token

    clear_prepared_export()


def invalidate_shared_forecast_result() -> None:
    """
    Remove shared results when the current
    Forecasting Studio experiment becomes invalid.
    """

    initialize_session_state()

    if st.session_state.get(
        SHARED_RUN_KEY
    ) is not None:

        clear_forecast_results()

    st.session_state[
        SHARED_RUN_KEY
    ] = None

    clear_prepared_export()


# ==========================================================
# EXPORT STATE
# ==========================================================

def clear_prepared_export() -> None:
    """Remove previously generated download bytes."""

    st.session_state.pop(
        EXPORT_STATE_KEY,
        None,
    )


def get_export_fingerprint(
    export_format: str,
    report_names: list[str],
    include_empty: bool,
) -> str:
    """Identify the current export configuration."""

    payload = repr(
        (
            st.session_state.get(
                SHARED_RUN_KEY
            ),
            export_format,
            tuple(report_names),
            include_empty,
        )
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def format_file_size(
    size_bytes: int,
) -> str:
    """Convert file size into readable units."""

    size = float(size_bytes)

    for unit in (
        "B",
        "KB",
        "MB",
        "GB",
    ):

        if size < 1024 or unit == "GB":

            return f"{size:.2f} {unit}"

        size /= 1024

    return f"{size_bytes} B"


# ==========================================================
# REPORT CATALOG
# ==========================================================

def normalize_catalog(
    catalog,
) -> pd.DataFrame:
    """Normalize the backend report catalog."""

    if isinstance(
        catalog,
        pd.DataFrame,
    ):

        dataframe = catalog.copy()

    else:

        dataframe = pd.DataFrame(
            catalog
        )

    required_columns = {
        "report",
        "rows",
        "available",
        "included_by_default",
    }

    missing = required_columns.difference(
        dataframe.columns
    )

    if missing:

        raise ValueError(
            "Unexpected report catalog schema."
        )

    return dataframe


def report_label(
    report_name: str,
    catalog: pd.DataFrame,
) -> str:
    """Generate a readable report selection label."""

    label = report_name.replace(
        "_",
        " ",
    ).title()

    matching = catalog.loc[
        catalog["report"] == report_name
    ]

    if matching.empty:

        return label

    rows = matching.iloc[0]["rows"]

    return f"{label} ({rows:,} rows)"


def update_report_selection(
    widget_key: str,
    report_names: list[str],
) -> None:
    """Update report selection through callbacks."""

    st.session_state[
        widget_key
    ] = report_names.copy()

    clear_prepared_export()


# ==========================================================
# EXPORT GENERATION
# ==========================================================

def generate_export(
    service,
    export_format: str,
    report_names: list[str],
    include_empty: bool = False,
):
    """Generate an export using the backend service."""

    if not report_names:

        raise ValueError(
            "At least one report must be selected."
        )

    if export_format == "Excel":

        return service.export_excel(
            report_names=report_names,
            include_empty=include_empty,
        )

    if export_format == "CSV":

        if len(report_names) != 1:

            raise ValueError(
                "CSV requires exactly one report."
            )

        return service.export_csv(
            report_name=report_names[0]
        )

    if export_format == "JSON":

        return service.export_json(
            report_names=report_names,
            include_reports=True,
        )

    if export_format == "ZIP":

        return service.export_zip(
            report_names=report_names,
            include_empty=include_empty,
        )

    raise ValueError(
        "Unsupported export format."
    )


# ==========================================================
# REPORT SELECTION
# ==========================================================

def render_report_selection(
    catalog: pd.DataFrame,
    export_format: str,
    include_empty: bool,
    prefix: str,
) -> list[str]:
    """Render the available report selection controls."""

    if include_empty:

        available = catalog.copy()

    else:

        available = catalog.loc[
            catalog["available"].astype(bool)
        ].copy()

    options = (
        available["report"]
        .astype(str)
        .tolist()
    )

    recommended = (
        available.loc[
            available[
                "included_by_default"
            ].astype(bool),
            "report",
        ]
        .astype(str)
        .tolist()
    )

    if not options:

        st.warning(
            "No reports are available for export."
        )

        return []

    if export_format == "CSV":

        report = st.selectbox(
            "Select report",
            options=options,
            format_func=lambda value: (
                report_label(value, catalog)
            ),
            key=f"{prefix}_csv_report",
        )

        return [report]

    widget_key = (
        f"{prefix}_reports"
    )

    if widget_key not in st.session_state:

        st.session_state[
            widget_key
        ] = recommended.copy()

    else:

        st.session_state[
            widget_key
        ] = [
            report
            for report in st.session_state[
                widget_key
            ]
            if report in options
        ]

    left, middle, right = st.columns(3)

    with left:

        st.button(
            "Select all",
            key=f"{prefix}_all",
            use_container_width=True,
            on_click=update_report_selection,
            args=(
                widget_key,
                options,
            ),
        )

    with middle:

        st.button(
            "Recommended",
            key=f"{prefix}_recommended",
            use_container_width=True,
            on_click=update_report_selection,
            args=(
                widget_key,
                recommended,
            ),
        )

    with right:

        st.button(
            "Clear selection",
            key=f"{prefix}_clear",
            use_container_width=True,
            on_click=update_report_selection,
            args=(
                widget_key,
                [],
            ),
        )

    selected = st.multiselect(
        "Reports to include",
        options=options,
        format_func=lambda value: (
            report_label(value, catalog)
        ),
        key=widget_key,
    )

    return selected


# ==========================================================
# MAIN EXPORT INTERFACE
# ==========================================================

def render_forecast_exports(
    result: ForecastingResult,
    forecast_config: ForecastConfig,
    backtest_config: BacktestConfig,
    selection_config: SelectionConfig,
) -> None:
    """Render forecasting export controls."""

    section_header(
        "7. Export forecasting results",
        (
            "Download forecasting reports for "
            "business analysis and further research."
        ),
    )

    run_count = st.session_state.get(
        "studio_forecast_run_count",
        0,
    )

    prefix = f"studio_export_{run_count}"

    try:

        service = get_result_service(
            result=result,
            forecast_config=forecast_config,
            backtest_config=backtest_config,
            selection_config=selection_config,
        )

        catalog = normalize_catalog(
            service.get_report_catalog()
        )

    except Exception as error:

        logger.error(
            "Export service initialization failed: %s",
            type(error).__name__,
        )

        st.error(
            "The forecasting export service "
            "could not be initialized."
        )

        return

    metric_cards(
        [
            {
                "label": "Total reports",
                "value": len(catalog),
            },
            {
                "label": "Available reports",
                "value": int(
                    catalog["available"]
                    .astype(bool)
                    .sum()
                ),
            },
            {
                "label": "Recommended reports",
                "value": int(
                    catalog["included_by_default"]
                    .astype(bool)
                    .sum()
                ),
            },
            {
                "label": "Export formats",
                "value": len(EXPORT_FORMATS),
            },
        ],
        columns=4,
    )

    export_format = st.radio(
        "Download format",
        options=EXPORT_FORMATS,
        horizontal=True,
        key=f"{prefix}_format",
    )

    st.caption(
        EXPORT_DESCRIPTIONS[
            export_format
        ]
    )

    include_empty = st.checkbox(
        "Include empty reports",
        value=False,
        key=f"{prefix}_include_empty",
    )

    selected_reports = render_report_selection(
        catalog=catalog,
        export_format=export_format,
        include_empty=include_empty,
        prefix=f"{prefix}_{export_format.lower()}",
    )

    selected_catalog = catalog.loc[
        catalog["report"].isin(
            selected_reports
        )
    ]

    total_rows = int(
        selected_catalog["rows"].sum()
    )

    st.caption(
        f"{len(selected_reports)} reports selected "
        f"with {total_rows:,} combined rows."
    )

    # ------------------------------------------------------
    # REPORT PREVIEW
    # ------------------------------------------------------

    with st.expander(
        "Report catalog"
    ):

        safe_dataframe(
            catalog,
            use_container_width=True,
            hide_index=True,
        )

    if selected_reports:

        with st.expander(
            "Preview selected reports"
        ):

            preview_report = st.selectbox(
                "Report preview",
                options=selected_reports,
                format_func=lambda value: (
                    report_label(value, catalog)
                ),
                key=f"{prefix}_preview",
            )

            try:

                preview = service.get_report(
                    preview_report
                )

                if preview.empty:

                    st.info(
                        "This report contains no rows."
                    )

                else:

                    safe_dataframe(
                        preview.head(20),
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.caption(
                        f"Showing up to 20 of "
                        f"{len(preview):,} rows."
                    )

            except Exception as error:

                logger.error(
                    "Report preview failed: %s",
                    type(error).__name__,
                )

                st.warning(
                    "Report preview is unavailable."
                )

    # ------------------------------------------------------
    # EXPORT PREPARATION
    # ------------------------------------------------------

    fingerprint = get_export_fingerprint(
        export_format,
        selected_reports,
        include_empty,
    )

    prepared = st.session_state.get(
        EXPORT_STATE_KEY
    )

    if (
        prepared is not None
        and prepared.get("fingerprint")
        != fingerprint
    ):

        clear_prepared_export()

    if st.button(
        "Prepare download",
        type="primary",
        use_container_width=True,
        disabled=not selected_reports,
        icon=":material/file_download:",
        key=f"{prefix}_prepare",
    ):

        clear_prepared_export()

        started_at = time.perf_counter()

        try:

            with st.spinner(
                "Generating forecasting reports..."
            ):

                export_file = generate_export(
                    service=service,
                    export_format=export_format,
                    report_names=selected_reports,
                    include_empty=include_empty,
                )

            size_bytes = len(
                export_file.content
            )

            if size_bytes > MAX_EXPORT_BYTES:

                st.error(
                    "The generated file exceeds "
                    "the 25 MB download limit. "
                    "Select fewer reports."
                )

            else:

                st.session_state[
                    EXPORT_STATE_KEY
                ] = {
                    "fingerprint": fingerprint,
                    "filename": export_file.filename,
                    "content": export_file.content,
                    "mime_type": export_file.mime_type,
                    "size_bytes": size_bytes,
                    "execution_seconds": (
                        time.perf_counter()
                        - started_at
                    ),
                    "report_count": len(
                        selected_reports
                    ),
                }

        except Exception as error:

            logger.error(
                "Forecast export failed: %s",
                type(error).__name__,
            )

            st.error(
                "Unable to generate the requested "
                "export. Try selecting fewer reports "
                "or a different file format."
            )

    # ------------------------------------------------------
    # DOWNLOAD
    # ------------------------------------------------------

    prepared = st.session_state.get(
        EXPORT_STATE_KEY
    )

    if (
        prepared is not None
        and prepared.get("fingerprint")
        == fingerprint
    ):

        st.success(
            "Your forecasting export is ready."
        )

        metric_cards(
            [
                {
                    "label": "Reports",
                    "value": prepared[
                        "report_count"
                    ],
                },
                {
                    "label": "File size",
                    "value": format_file_size(
                        prepared["size_bytes"]
                    ),
                },
                {
                    "label": "Generation time",
                    "value": format_number(
                        prepared[
                            "execution_seconds"
                        ],
                        decimals=2,
                        suffix=" s",
                    ),
                },
            ],
            columns=3,
        )

        st.download_button(
            label=(
                f"Download {export_format} file"
            ),
            data=prepared["content"],
            file_name=prepared["filename"],
            mime=prepared["mime_type"],
            use_container_width=True,
            icon=":material/download:",
            on_click="ignore",
            key=f"{prefix}_download",
        )

        st.button(
            "Clear prepared download",
            key=f"{prefix}_clear_download",
            on_click=clear_prepared_export,
        )

    st.caption(
        "Exports are generated from the current "
        "forecasting experiment and held in memory. "
        "Changing the experiment invalidates "
        "previously prepared downloads."
    )

