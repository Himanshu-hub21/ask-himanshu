
"""
Ask Himanshu — Forecasting Studio.

Step 15D.1:
Dataset upload, sample datasets, data inspection
and session-isolated dataset management.
"""

import hashlib
import logging
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from src.ui.safe_display import safe_dataframe

from src.ui.components import (
    page_header,
    metric_cards,
    section_header,
)


logger = logging.getLogger(__name__)


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_DATA_DIR = (
    PROJECT_ROOT / "data" / "sample_datasets"
)

MAX_UPLOAD_MB = 10

MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

MAX_ROWS = 50000

MAX_COLUMNS = 100


SAMPLE_DATASETS = {
    "Monthly demand": {
        "filename": "monthly_demand.csv",
        "description": (
            "Monthly synthetic demand across multiple "
            "products and demand patterns."
        ),
        "frequency": "Monthly",
    },
    "Weekly demand": {
        "filename": "weekly_demand.csv",
        "description": (
            "Weekly synthetic demand with multiple "
            "time series."
        ),
        "frequency": "Weekly",
    },
    "Daily demand": {
        "filename": "daily_demand.csv",
        "description": (
            "Daily demand with different trends "
            "and seasonal patterns."
        ),
        "frequency": "Daily",
    },
    "Single series": {
        "filename": "single_series.csv",
        "description": (
            "A single monthly time series suitable "
            "for introductory forecasting experiments."
        ),
        "frequency": "Monthly",
    },
    "Dirty monthly demand": {
        "filename": "dirty_monthly_demand.csv",
        "description": (
            "Synthetic demand containing missing values, "
            "missing periods and duplicate observations."
        ),
        "frequency": "Monthly",
    },
}


# ==========================================================
# SESSION STATE
# ==========================================================

DEFAULT_STATE = {
    "studio_dataset": None,
    "studio_dataset_name": None,
    "studio_dataset_source": None,
    "studio_dataset_hash": None,
    "studio_dataset_metadata": None,
    "studio_forecast_result": None,
    "studio_forecast_config": None,
    "studio_backtest_config": None,
    "studio_selection_config": None,
    "studio_upload_version": 0,
}


for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ==========================================================
# DATASET UTILITIES
# ==========================================================

def discover_sample_datasets() -> dict:
    """Discover available synthetic sample datasets."""

    available = {}

    if not SAMPLE_DATA_DIR.is_dir():

        return available

    files = sorted(
        SAMPLE_DATA_DIR.glob("*.csv")
    )

    for label, details in SAMPLE_DATASETS.items():

        path = (
            SAMPLE_DATA_DIR / details["filename"]
        )

        if path.is_file():

            available[label] = {
                **details,
                "path": path,
            }

    # Discover additional CSV files without requiring
    # exact predefined filenames.
    registered_paths = {
        item["path"].resolve()
        for item in available.values()
    }

    for path in files:

        if path.resolve() in registered_paths:

            continue

        label = (
            path.stem
            .replace("_", " ")
            .replace("-", " ")
            .title()
        )

        if label in available:

            label = f"{label} ({path.name})"

        available[label] = {
            "filename": path.name,
            "description": (
                "Built-in synthetic sample dataset."
            ),
            "frequency": "Auto",
            "path": path,
        }

    return available


def validate_dataset(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Apply basic upload-level validation."""

    if not isinstance(dataframe, pd.DataFrame):

        raise TypeError(
            "The uploaded dataset is invalid."
        )

    if dataframe.empty:

        raise ValueError(
            "The dataset contains no data rows."
        )

    if len(dataframe) > MAX_ROWS:

        raise ValueError(
            f"The dataset exceeds the maximum "
            f"limit of {MAX_ROWS:,} rows."
        )

    if len(dataframe.columns) > MAX_COLUMNS:

        raise ValueError(
            f"The dataset exceeds the maximum "
            f"limit of {MAX_COLUMNS} columns."
        )

    dataframe = dataframe.copy(deep=True)

    dataframe.columns = [
        str(column).strip()
        for column in dataframe.columns
    ]

    if any(
        not column
        for column in dataframe.columns
    ):

        raise ValueError(
            "Column names cannot be empty."
        )

    if dataframe.columns.duplicated().any():

        raise ValueError(
            "Duplicate column names are not supported."
        )

    return dataframe


def read_csv_dataset(
    content: bytes,
) -> pd.DataFrame:
    """Read CSV data with common encoding fallbacks."""

    last_error = None

    for encoding in (
        "utf-8-sig",
        "utf-8",
        "cp1252",
    ):

        try:

            dataframe = pd.read_csv(
                BytesIO(content),
                encoding=encoding,
                nrows=MAX_ROWS + 1,
            )

            return validate_dataset(dataframe)

        except UnicodeDecodeError as error:

            last_error = error

    raise ValueError(
        "Unable to decode the CSV file."
    ) from last_error


def read_excel_dataset(
    content: bytes,
    sheet_name: str,
) -> pd.DataFrame:
    """Read the selected Excel worksheet."""

    dataframe = pd.read_excel(
        BytesIO(content),
        sheet_name=sheet_name,
        engine="openpyxl",
        nrows=MAX_ROWS + 1,
    )

    return validate_dataset(dataframe)


def get_excel_sheets(
    content: bytes,
) -> list[str]:
    """Return available worksheet names."""

    with pd.ExcelFile(
        BytesIO(content),
        engine="openpyxl",
    ) as workbook:

        return workbook.sheet_names


def calculate_dataset_hash(
    content: bytes,
    sheet_name: str | None = None,
) -> str:
    """Generate a deterministic dataset fingerprint."""

    hasher = hashlib.sha256()

    hasher.update(content)

    if sheet_name is not None:

        hasher.update(
            sheet_name.encode("utf-8")
        )

    return hasher.hexdigest()


def get_dataset_metadata(
    dataframe: pd.DataFrame,
) -> dict:
    """Calculate basic dataset quality statistics."""

    total_cells = (
        len(dataframe)
        * len(dataframe.columns)
    )

    missing_values = int(
        dataframe.isna().sum().sum()
    )

    numeric_columns = (
        dataframe
        .select_dtypes(include="number")
        .columns
        .tolist()
    )

    return {
        "rows": int(len(dataframe)),
        "columns": int(len(dataframe.columns)),
        "missing_values": missing_values,
        "missing_percentage": (
            missing_values / total_cells * 100
            if total_cells
            else 0.0
        ),
        "duplicate_rows": int(
            dataframe.duplicated().sum()
        ),
        "numeric_columns": numeric_columns,
        "memory_mb": float(
            dataframe.memory_usage(
                index=True,
                deep=True,
            ).sum() / (1024 ** 2)
        ),
    }


def invalidate_forecast() -> None:
    """Invalidate all results associated with the old dataset."""

    from src.ui.state_sync import invalidate_dataset_results

    invalidate_dataset_results()


def store_dataset(
    dataframe: pd.DataFrame,
    name: str,
    source: str,
    fingerprint: str,
) -> bool:
    """Store a dataset in the current browser session."""

    dataframe = validate_dataset(dataframe)

    if (
        st.session_state["studio_dataset_hash"]
        == fingerprint
        and st.session_state["studio_dataset"]
        is not None
    ):

        return False

    metadata = get_dataset_metadata(dataframe)

    invalidate_forecast()

    st.session_state["studio_dataset"] = (
        dataframe.copy(deep=True)
    )

    st.session_state["studio_dataset_name"] = name

    st.session_state["studio_dataset_source"] = source

    st.session_state["studio_dataset_hash"] = fingerprint

    st.session_state["studio_dataset_metadata"] = metadata

    return True


def clear_dataset() -> None:
    """Clear the current forecasting dataset."""

    for key in (
        "studio_dataset",
        "studio_dataset_name",
        "studio_dataset_source",
        "studio_dataset_hash",
        "studio_dataset_metadata",
    ):

        st.session_state[key] = None

    invalidate_forecast()

    st.session_state["studio_upload_version"] += 1


def get_column_profile(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Generate a column-level data quality report."""

    records = []

    for column in dataframe.columns:

        series = dataframe[column]

        missing_count = int(
            series.isna().sum()
        )

        records.append(
            {
                "Column": column,
                "Data type": str(series.dtype),
                "Non-null values": int(
                    series.notna().sum()
                ),
                "Missing values": missing_count,
                "Missing (%)": round(
                    missing_count
                    / len(dataframe)
                    * 100,
                    2,
                ),
                "Unique values": int(
                    series.nunique(dropna=True)
                ),
            }
        )

    return pd.DataFrame(records)


# ==========================================================
# PAGE HEADER
# ==========================================================

page_header(
    title="Forecasting Studio",
    description=(
        "An interactive time series forecasting "
        "platform for demand analysis, model evaluation "
        "and future predictions."
    ),
    icon="📈",
)


# ==========================================================
# WORKFLOW INDICATOR
# ==========================================================

dataset_loaded = (
    st.session_state["studio_dataset"]
    is not None
)


workflow = [
    ("01", "Dataset", dataset_loaded),
    ("02", "Configuration", False),
    ("03", "Models", False),
    ("04", "Execution", False),
    ("05", "Results", False),
]


columns = st.columns(len(workflow))


for column, (number, label, complete) in zip(
    columns,
    workflow,
):

    with column:

        with st.container(border=True):

            if complete:

                st.markdown(
                    f":green[✓ {number}]"
                )

            else:

                st.markdown(
                    f":blue[{number}]"
                )

            st.markdown(
                f"**{label}**"
            )


st.divider()


# ==========================================================
# DATASET SOURCE
# ==========================================================

section_header(
    "1. Select your dataset",
    (
        "Upload your own time series data or explore "
        "the built-in synthetic datasets."
    ),
)


source = st.radio(
    "Dataset source",
    options=[
        "Sample dataset",
        "Upload dataset",
    ],
    horizontal=True,
    key="studio_source_selector",
)


# ==========================================================
# SAMPLE DATASETS
# ==========================================================

if source == "Sample dataset":

    samples = discover_sample_datasets()

    if not samples:

        st.warning(
            "No sample datasets were found."
        )

    else:

        left, right = st.columns([2, 1])

        with left:

            selected_sample = st.selectbox(
                "Select a sample dataset",
                options=list(samples.keys()),
                key="studio_sample_selector",
            )

            sample = samples[selected_sample]

            st.caption(
                sample["description"]
            )

        with right:

            st.markdown("**Dataset frequency**")

            st.markdown(
                sample["frequency"]
            )

        if st.button(
            "Load sample dataset",
            type="primary",
            icon=":material/database:",
            key="studio_load_sample",
        ):

            try:

                path = sample["path"]

                if path.stat().st_size > MAX_UPLOAD_BYTES:

                    raise ValueError(
                        "The sample dataset exceeds "
                        "the configured file size limit."
                    )

                content = path.read_bytes()

                dataframe = read_csv_dataset(
                    content
                )

                changed = store_dataset(
                    dataframe=dataframe,
                    name=path.name,
                    source="Sample dataset",
                    fingerprint=calculate_dataset_hash(
                        content
                    ),
                )

                if changed:

                    st.rerun()

                else:

                    st.info(
                        "This dataset is already loaded."
                    )

            except Exception as error:

                logger.error(
                    "Sample dataset loading failed: %s",
                    type(error).__name__,
                )

                st.error(
                    "Unable to load the selected "
                    "sample dataset."
                )

                if isinstance(error, ValueError):

                    st.caption(str(error))


# ==========================================================
# FILE UPLOAD
# ==========================================================

else:

    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel dataset",
        type=["csv", "xlsx"],
        accept_multiple_files=False,
        help=(
            f"Maximum file size: {MAX_UPLOAD_MB} MB. "
            f"Maximum rows: {MAX_ROWS:,}."
        ),
        key=(
            "studio_file_upload_"
            + str(
                st.session_state[
                    "studio_upload_version"
                ]
            )
        ),
    )

    if uploaded_file is not None:

        if uploaded_file.size > MAX_UPLOAD_BYTES:

            st.error(
                f"File size exceeds {MAX_UPLOAD_MB} MB."
            )

        else:

            content = uploaded_file.getvalue()

            extension = (
                Path(uploaded_file.name)
                .suffix.lower()
            )

            selected_sheet = None

            can_load = True

            if extension == ".xlsx":

                try:

                    sheets = get_excel_sheets(
                        content
                    )

                    if not sheets:

                        st.error(
                            "No worksheets were found."
                        )

                        can_load = False

                    else:

                        selected_sheet = st.selectbox(
                            "Select Excel worksheet",
                            options=sheets,
                            key=(
                                "studio_excel_sheet_"
                                + calculate_dataset_hash(
                                    content
                                )[:12]
                            ),
                        )

                except Exception:

                    st.error(
                        "Unable to read the Excel workbook."
                    )

                    can_load = False

            st.caption(
                f"File size: "
                f"{uploaded_file.size / 1024:.2f} KB"
            )

            if st.button(
                "Load uploaded dataset",
                type="primary",
                disabled=not can_load,
                icon=":material/upload:",
                key="studio_load_upload",
            ):

                try:

                    if extension == ".csv":

                        dataframe = read_csv_dataset(
                            content
                        )

                    elif extension == ".xlsx":

                        dataframe = read_excel_dataset(
                            content,
                            selected_sheet,
                        )

                    else:

                        raise ValueError(
                            "Unsupported file format."
                        )

                    dataset_name = uploaded_file.name

                    if selected_sheet:

                        dataset_name += (
                            f" — {selected_sheet}"
                        )

                    changed = store_dataset(
                        dataframe=dataframe,
                        name=dataset_name,
                        source="Uploaded dataset",
                        fingerprint=calculate_dataset_hash(
                            content,
                            selected_sheet,
                        ),
                    )

                    if changed:

                        st.rerun()

                    else:

                        st.info(
                            "This dataset is already loaded."
                        )

                except Exception as error:

                    logger.error(
                        "Dataset upload failed: %s",
                        type(error).__name__,
                    )

                    st.error(
                        "Unable to load the uploaded "
                        "dataset. Check its file format "
                        "and structure."
                    )

                    if isinstance(error, ValueError):

                        st.caption(str(error))


# ==========================================================
# DATASET INSPECTION
# ==========================================================

dataframe = st.session_state["studio_dataset"]


if dataframe is None:

    st.info(
        "Load a dataset to begin your "
        "forecasting workflow."
    )

    with st.expander(
        "Expected dataset format"
    ):

        st.markdown(
            """
Your dataset should contain:

- A date or timestamp column.
- A numeric target column representing demand,
  sales or another quantity.
- An optional series identifier, such as SKU,
  product, warehouse or location.
"""
        )

        safe_dataframe(
            pd.DataFrame(
                {
                    "date": [
                        "2025-01-01",
                        "2025-02-01",
                        "2025-03-01",
                        "2025-01-01",
                        "2025-02-01",
                        "2025-03-01",
                    ],
                    "sku": [
                        "SKU001",
                        "SKU001",
                        "SKU001",
                        "SKU002",
                        "SKU002",
                        "SKU002",
                    ],
                    "demand": [
                        120,
                        135,
                        128,
                        80,
                        92,
                        105,
                    ],
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.stop()


metadata = (
    st.session_state["studio_dataset_metadata"]
)


st.divider()


section_header(
    "2. Dataset overview",
    "Inspect the loaded data before configuration.",
)


left, right = st.columns([4, 1])


with left:

    st.success(
        "Dataset loaded successfully: "
        + st.session_state["studio_dataset_name"]
    )

    st.caption(
        "Source: "
        + st.session_state["studio_dataset_source"]
    )


with right:

    st.button(
        "Clear dataset",
        icon=":material/delete:",
        use_container_width=True,
        on_click=clear_dataset,
        key="studio_clear_dataset",
    )


metric_cards(
    [
        {
            "label": "Data rows",
            "value": f"{metadata['rows']:,}",
        },
        {
            "label": "Columns",
            "value": metadata["columns"],
        },
        {
            "label": "Missing values",
            "value": metadata["missing_values"],
        },
        {
            "label": "Duplicate rows",
            "value": metadata["duplicate_rows"],
        },
    ],
    columns=4,
)


metric_cards(
    [
        {
            "label": "Missing data",
            "value": (
                f"{metadata['missing_percentage']:.2f}%"
            ),
        },
        {
            "label": "Numeric columns",
            "value": len(
                metadata["numeric_columns"]
            ),
        },
        {
            "label": "Memory usage",
            "value": (
                f"{metadata['memory_mb']:.3f} MB"
            ),
        },
    ],
    columns=3,
)


# ==========================================================
# DATA QUALITY WARNINGS
# ==========================================================

if metadata["missing_values"] > 0:

    st.warning(
        f"The dataset contains "
        f"{metadata['missing_values']:,} "
        "missing cells. Missing target values "
        "will be handled during preprocessing."
    )


if metadata["duplicate_rows"] > 0:

    st.warning(
        f"The dataset contains "
        f"{metadata['duplicate_rows']:,} "
        "fully duplicated rows."
    )


if not metadata["numeric_columns"]:

    st.warning(
        "No numeric columns were detected. "
        "The target column will require further "
        "validation."
    )


# ==========================================================
# DATASET INSPECTION TABS
# ==========================================================

(
    preview_tab,
    columns_tab,
    statistics_tab,
    quality_tab,
) = st.tabs(
    [
        "Data preview",
        "Column information",
        "Descriptive statistics",
        "Data quality",
    ]
)


with preview_tab:

    preview_rows = st.selectbox(
        "Number of preview rows",
        options=[10, 25, 50, 100],
        index=1,
        key="studio_preview_rows",
    )

    safe_dataframe(
        dataframe.head(preview_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        f"Showing {min(preview_rows, len(dataframe))} "
        f"of {len(dataframe):,} rows."
    )


with columns_tab:

    safe_dataframe(
        get_column_profile(dataframe),
        use_container_width=True,
        hide_index=True,
    )


with statistics_tab:

    numeric_columns = (
        metadata["numeric_columns"]
    )

    if numeric_columns:

        statistics = (
            dataframe[numeric_columns]
            .describe()
            .transpose()
            .reset_index()
            .rename(
                columns={"index": "Column"}
            )
        )

        safe_dataframe(
            statistics,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No numeric columns are available "
            "for descriptive statistics."
        )


with quality_tab:

    column_profile = get_column_profile(
        dataframe
    )

    missing_columns = column_profile[
        column_profile["Missing values"] > 0
    ]

    if missing_columns.empty:

        st.success(
            "No missing cells were detected."
        )

    else:

        st.markdown(
            "**Columns containing missing values**"
        )

        safe_dataframe(
            missing_columns,
            use_container_width=True,
            hide_index=True,
        )

    duplicates = dataframe[
        dataframe.duplicated(keep=False)
    ]

    if duplicates.empty:

        st.success(
            "No fully duplicated rows were detected."
        )

    else:

        st.markdown(
            "**Duplicate row preview**"
        )

        safe_dataframe(
            duplicates.head(100),
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "This is preliminary dataset inspection. "
        "Time series frequency, duplicate timestamps, "
        "missing periods and model eligibility will "
        "be validated during forecasting configuration."
    )


# ==========================================================
# FORECAST CONFIGURATION
# ==========================================================

from src.ui.forecast_configuration import (
    render_forecast_configuration,
)

from src.ui.forecast_models import (
    render_forecast_models,
    invalidate_model_configuration,
)

from src.ui.forecast_execution import (
    render_forecast_execution,
    reset_execution_state,
)

from src.ui.forecast_dashboard import (
    render_forecast_dashboard,
)

from src.ui.forecast_exports import (
    render_forecast_exports,
    synchronize_forecast_result,
    invalidate_shared_forecast_result,
)

st.divider()

validated_config = render_forecast_configuration(
    dataframe
)

if validated_config is not None:

    st.divider()

    experiment = render_forecast_models(
        dataframe,
        validated_config,
    )

    if experiment is not None:

        (
            final_forecast_config,
            backtest_config,
            selection_config,
        ) = experiment

        st.divider()

        forecast_result = render_forecast_execution(
            dataframe=dataframe,
            forecast_config=final_forecast_config,
            backtest_config=backtest_config,
            selection_config=selection_config,
        )

        if forecast_result is not None:

            synchronize_forecast_result(
                result=forecast_result,
                forecast_config=final_forecast_config,
                backtest_config=backtest_config,
                selection_config=selection_config,
            )

            st.divider()

            render_forecast_dashboard(
                result=forecast_result,
                forecast_config=final_forecast_config,
            )

            st.divider()

            render_forecast_exports(
                result=forecast_result,
                forecast_config=final_forecast_config,
                backtest_config=backtest_config,
                selection_config=selection_config,
            )

            st.divider()

            section_header(
                "Continue exploring",
                (
                    "Explore model performance and "
                    "time series analytics using "
                    "the current forecasting experiment."
                ),
            )

            left, right = st.columns(2)

            with left:

                if st.button(
                    "Open Model Arena",
                    use_container_width=True,
                    icon=":material/leaderboard:",
                ):

                    st.switch_page(
                        "pages/model_arena.py"
                    )

            with right:

                if st.button(
                    "Open Time Series Lab",
                    use_container_width=True,
                    icon=":material/analytics:",
                ):

                    st.switch_page(
                        "pages/time_series_lab.py"
                    )

        else:

            invalidate_shared_forecast_result()

    else:

        reset_execution_state()

        invalidate_shared_forecast_result()

else:

    invalidate_model_configuration()

    reset_execution_state()

    invalidate_shared_forecast_result()

st.caption(
    "Uploaded datasets, forecast results and "
    "prepared downloads are held in the current "
    "Streamlit session. They are not intentionally "
    "written to disk or sent to the professional "
    "knowledge vector database."
)

