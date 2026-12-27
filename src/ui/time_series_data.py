
"""
Ask Himanshu — Time Series Lab data management.

Independent exploratory analysis without
forecasting execution or external API calls.
"""

import hashlib
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st

from src.ui.services import (
    get_available_sample_datasets,
    load_sample_dataset,
)

from src.ui.session import (
    get_forecast_dataset,
)

from src.ui.components import (
    section_header,
    metric_cards,
    format_number,
    format_percentage,
)

from src.ui.safe_display import safe_dataframe


MAX_ROWS = 50_000
MAX_COLUMNS = 100
MAX_UPLOAD_MB = 10


# ==========================================================
# SESSION MANAGEMENT
# ==========================================================

def initialize_lab_state():

    defaults = {
        "lab_dataset": None,
        "lab_dataset_name": None,
        "lab_dataset_source": None,
        "lab_dataset_hash": None,
        "lab_upload_version": 0,
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


def validate_dataset(dataframe):

    if not isinstance(
        dataframe,
        pd.DataFrame,
    ):

        raise ValueError(
            "A valid dataframe is required."
        )

    if dataframe.empty:

        raise ValueError(
            "The dataset is empty."
        )

    if len(dataframe) > MAX_ROWS:

        raise ValueError(
            f"Maximum supported rows: {MAX_ROWS:,}."
        )

    if len(dataframe.columns) > MAX_COLUMNS:

        raise ValueError(
            f"Maximum supported columns: {MAX_COLUMNS}."
        )

    data = dataframe.copy(deep=True)

    data.columns = [
        str(column).strip()
        for column in data.columns
    ]

    if data.columns.duplicated().any():

        raise ValueError(
            "Duplicate column names detected."
        )

    if len(data.columns) < 2:

        raise ValueError(
            "At least two columns are required."
        )

    return data


def store_lab_dataset(
    dataframe,
    name,
    source,
):


    # MEMORY_OPTIMIZATION_15H2C
    from src.ui.memory_manager import (
        clear_lab_analysis_cache,
    )

    clear_lab_analysis_cache()

    data = validate_dataset(
        dataframe
    )

    digest = hashlib.sha256()

    digest.update(
        pd.util.hash_pandas_object(
            data,
            index=True,
        ).values.tobytes()
    )

    digest.update(
        repr(
            list(data.columns)
        ).encode("utf-8")
    )

    digest.update(
        repr(
            list(data.dtypes)
        ).encode("utf-8")
    )

    st.session_state["lab_dataset"] = data

    st.session_state["lab_dataset_name"] = name

    st.session_state["lab_dataset_source"] = source

    st.session_state["lab_dataset_hash"] = (
        digest.hexdigest()
    )


def clear_lab_dataset():


    # MEMORY_OPTIMIZATION_15H2C
    from src.ui.memory_manager import (
        clear_lab_analysis_cache,
    )

    clear_lab_analysis_cache()

    for key in [
        "lab_dataset",
        "lab_dataset_name",
        "lab_dataset_source",
        "lab_dataset_hash",
    ]:

        st.session_state[key] = None

    st.session_state[
        "lab_upload_version"
    ] += 1


# ==========================================================
# FILE LOADING
# ==========================================================

def read_uploaded_dataset(
    content,
    filename,
    sheet_name=0,
):

    if len(content) > (
        MAX_UPLOAD_MB * 1024 * 1024
    ):

        raise ValueError(
            f"Maximum file size: {MAX_UPLOAD_MB} MB."
        )

    filename = filename.lower()

    if filename.endswith(".csv"):

        for encoding in [
            "utf-8-sig",
            "utf-8",
            "cp1252",
        ]:

            try:

                data = pd.read_csv(
                    BytesIO(content),
                    encoding=encoding,
                    nrows=MAX_ROWS + 1,
                )

                return validate_dataset(data)

            except UnicodeDecodeError:

                continue

        raise ValueError(
            "Unsupported CSV encoding."
        )

    if filename.endswith(".xlsx"):

        data = pd.read_excel(
            BytesIO(content),
            sheet_name=sheet_name,
            engine="openpyxl",
            nrows=MAX_ROWS + 1,
        )

        return validate_dataset(data)

    raise ValueError(
        "Only CSV and XLSX files are supported."
    )


# ==========================================================
# DATASET SOURCE
# ==========================================================

def render_dataset_selection():

    initialize_lab_state()

    section_header(
        "1. Dataset selection",
        "Choose the data you want to explore.",
    )

    source = st.radio(
        "Dataset source",
        options=[
            "Sample dataset",
            "Upload dataset",
            "Forecasting Studio",
        ],
        horizontal=True,
        key="lab_source_selector",
    )

    if source == "Sample dataset":

        samples = (
            get_available_sample_datasets()
        )

        options = list(samples)

        if not options:

            st.warning(
                "No sample datasets are available."
            )

        else:

            selected = st.selectbox(
                "Select sample dataset",
                options=options,
                key="lab_sample_selector",
            )

            if st.button(
                "Load sample dataset",
                key="lab_load_sample",
                type="primary",
            ):

                try:

                    data = load_sample_dataset(
                        selected
                    )

                    store_lab_dataset(
                        data,
                        selected,
                        "Sample dataset",
                    )

                except Exception as error:

                    st.error(
                        "Unable to load the sample "
                        f"dataset: {type(error).__name__}"
                    )

    elif source == "Upload dataset":

        uploaded = st.file_uploader(
            "Upload CSV or Excel",
            type=["csv", "xlsx"],
            key=(
                "lab_upload_"
                + str(
                    st.session_state[
                        "lab_upload_version"
                    ]
                )
            ),
        )

        st.caption(
            f"Maximum {MAX_UPLOAD_MB} MB, "
            f"{MAX_ROWS:,} rows."
        )

        if uploaded is not None:

            content = uploaded.getvalue()

            if len(content) > (
                MAX_UPLOAD_MB * 1024 * 1024
            ):

                st.error(
                    "The uploaded file is too large."
                )

            else:

                sheet = 0
                valid_file = True

                if uploaded.name.lower().endswith(
                    ".xlsx"
                ):

                    try:

                        with pd.ExcelFile(
                            BytesIO(content),
                            engine="openpyxl",
                        ) as workbook:

                            sheets = workbook.sheet_names

                        sheet = st.selectbox(
                            "Select worksheet",
                            options=sheets,
                            key="lab_sheet_selector",
                        )

                    except Exception:

                        st.error(
                            "Unable to read the workbook."
                        )

                        valid_file = False

                if valid_file and st.button(
                    "Load uploaded dataset",
                    type="primary",
                    key="lab_load_upload",
                ):

                    try:

                        data = read_uploaded_dataset(
                            content,
                            uploaded.name,
                            sheet,
                        )

                        store_lab_dataset(
                            data,
                            uploaded.name,
                            "Uploaded dataset",
                        )

                    except ValueError as error:

                        st.error(str(error))

                    except Exception:

                        st.error(
                            "Unable to read the dataset."
                        )

    else:

        data = get_forecast_dataset()

        if data is None:

            data = st.session_state.get(
                "studio_dataset"
            )

        if data is None:

            st.info(
                "Load a dataset in Forecasting "
                "Studio first."
            )

            if st.button(
                "Open Forecasting Studio",
                key="lab_open_studio",
            ):

                st.switch_page(
                    "pages/forecasting_studio.py"
                )

        else:

            st.caption(
                f"Available dataset: "
                f"{len(data):,} rows."
            )

            if st.button(
                "Use Forecasting Studio dataset",
                type="primary",
                key="lab_load_studio",
            ):

                name = (
                    st.session_state.get(
                        "studio_dataset_name"
                    )
                    or st.session_state.get(
                        "forecast_dataset_name"
                    )
                    or "Forecasting Studio dataset"
                )

                try:

                    store_lab_dataset(
                        data,
                        name,
                        "Forecasting Studio",
                    )

                except ValueError as error:

                    st.error(str(error))

    dataframe = st.session_state.get(
        "lab_dataset"
    )

    if dataframe is None:

        return None

    st.success(
        "Loaded: "
        + str(
            st.session_state[
                "lab_dataset_name"
            ]
        )
    )

    metric_cards(
        [
            {
                "label": "Rows",
                "value": f"{len(dataframe):,}",
            },
            {
                "label": "Columns",
                "value": len(dataframe.columns),
            },
            {
                "label": "Missing values",
                "value": int(
                    dataframe.isna().sum().sum()
                ),
            },
            {
                "label": "Duplicate rows",
                "value": int(
                    dataframe.duplicated().sum()
                ),
            },
        ],
        columns=4,
    )

    with st.expander(
        "Dataset preview"
    ):

        safe_dataframe(
            dataframe.head(100),
            use_container_width=True,
            hide_index=True,
        )

    st.button(
        "Clear dataset",
        on_click=clear_lab_dataset,
        key="lab_clear_dataset",
    )

    return dataframe


# ==========================================================
# COLUMN SUGGESTIONS
# ==========================================================

def suggest_column(
    columns,
    preferred_names,
    default=None,
):

    lookup = {
        str(column).lower(): column
        for column in columns
    }

    for name in preferred_names:

        if name in lookup:

            return lookup[name]

    return default


# ==========================================================
# FREQUENCY ANALYSIS
# ==========================================================

def infer_frequency(dates):

    index = pd.DatetimeIndex(
        dates
    ).sort_values().unique()

    if len(index) < 3:

        return "Insufficient history"

    try:

        frequency = pd.infer_freq(
            index
        )

    except ValueError:

        frequency = None

    if frequency is None:

        return "Irregular / missing periods"

    frequency = frequency.upper()

    if frequency == "D":

        return "Daily"

    if frequency.startswith("W"):

        return "Weekly"

    if frequency in {"M", "MS", "ME"}:

        return "Monthly"

    if frequency.startswith(
        ("Q", "QE", "QS")
    ):

        return "Quarterly"

    if frequency.startswith(
        ("A", "Y", "YS", "YE")
    ):

        return "Yearly"

    if frequency == "B":

        return "Business daily"

    return frequency


# ==========================================================
# TIME SERIES PREPARATION
# ==========================================================

def prepare_time_series(
    dataframe,
    date_column,
    target_column,
    id_column=None,
    duplicate_strategy="error",
):

    required = [
        date_column,
        target_column,
    ]

    if id_column is not None:

        required.append(id_column)

    if len(set(required)) != len(required):

        raise ValueError(
            "Date, target and ID columns "
            "must be different."
        )

    if not set(required).issubset(
        dataframe.columns
    ):

        raise ValueError(
            "Required columns are missing."
        )

    if duplicate_strategy not in {
        "error",
        "sum",
        "mean",
    }:

        raise ValueError(
            "Invalid duplicate strategy."
        )

    data = pd.DataFrame()

    if pd.api.types.is_numeric_dtype(
        dataframe[date_column]
    ):

        raise ValueError(
            "Numeric dates are not supported. "
            "Use a date or datetime column."
        )

    try:

        dates = pd.to_datetime(
            dataframe[date_column],
            errors="coerce",
        )

        if not pd.api.types.is_datetime64_any_dtype(
            dates.dtype
        ):

            raise ValueError(
                "Mixed date formats or time zones."
            )

        if dates.dt.tz is not None:

            raise ValueError(
                "Timezone-aware dates are "
                "not supported."
            )

    except Exception as error:

        raise ValueError(
            "Unable to parse the date column."
        ) from error

    data["ds"] = dates

    data["y"] = pd.to_numeric(
        dataframe[target_column],
        errors="coerce",
    )

    if data["ds"].isna().any():

        raise ValueError(
            "Invalid or missing dates detected."
        )

    invalid_target = (
        dataframe[target_column].notna()
        & data["y"].isna()
    )

    if invalid_target.any():

        raise ValueError(
            "The target contains non-numeric values."
        )

    if np.isinf(
        data["y"].to_numpy(dtype=float)
    ).any():

        raise ValueError(
            "Infinite target values detected."
        )

    if id_column is None:

        data["unique_id"] = "series_1"

    else:

        if dataframe[id_column].isna().any():

            raise ValueError(
                "Missing series identifiers detected."
            )

        data["unique_id"] = (
            dataframe[id_column]
            .astype(str)
            .str.strip()
        )

        if data["unique_id"].eq("").any():

            raise ValueError(
                "Empty series identifiers detected."
            )

    duplicates = data.duplicated(
        subset=["unique_id", "ds"],
        keep=False,
    )

    duplicate_count = int(
        duplicates.sum()
    )

    if duplicate_count > 0:

        if duplicate_strategy == "error":

            raise ValueError(
                f"{duplicate_count} rows contain "
                "duplicate series timestamps. "
                "Choose an aggregation strategy."
            )

        grouped = data.groupby(
            ["unique_id", "ds"],
            as_index=False,
        )["y"]

        if duplicate_strategy == "sum":

            data = grouped.sum(
                min_count=1
            )

        else:

            data = grouped.mean()

    data = data[
        ["unique_id", "ds", "y"]
    ].sort_values(
        ["unique_id", "ds"]
    ).reset_index(drop=True)

    return data


# ==========================================================
# COLUMN MAPPING INTERFACE
# ==========================================================

def render_series_configuration(
    dataframe,
):

    section_header(
        "2. Time series configuration",
        "Map the date, target and optional series ID.",
    )

    columns = list(
        dataframe.columns
    )

    prefix = (
        "lab_"
        + st.session_state[
            "lab_dataset_hash"
        ][:12]
    )

    date_default = suggest_column(
        columns,
        [
            "date",
            "ds",
            "timestamp",
            "datetime",
            "period",
        ],
        columns[0],
    )

    left, middle, right = st.columns(3)

    with left:

        date_column = st.selectbox(
            "Date column",
            options=columns,
            index=columns.index(
                date_default
            ),
            key=f"{prefix}_date",
        )

    targets = [
        column
        for column in columns
        if column != date_column
    ]

    target_default = suggest_column(
        targets,
        [
            "demand",
            "target",
            "y",
            "sales",
            "quantity",
            "value",
        ],
        None,
    )

    if target_default is None:

        numeric = [
            column
            for column in targets
            if pd.api.types.is_numeric_dtype(
                dataframe[column]
            )
        ]

        target_default = (
            numeric[0]
            if numeric
            else targets[0]
        )

    with middle:

        target_column = st.selectbox(
            "Target column",
            options=targets,
            index=targets.index(
                target_default
            ),
            key=f"{prefix}_target",
        )

    id_options = [None] + [
        column
        for column in columns
        if column not in {
            date_column,
            target_column,
        }
    ]

    id_default = suggest_column(
        id_options[1:],
        [
            "unique_id",
            "sku",
            "item_id",
            "series_id",
            "product_id",
            "id",
        ],
        None,
    )

    with right:

        id_column = st.selectbox(
            "Series ID",
            options=id_options,
            index=id_options.index(
                id_default
            ),
            format_func=lambda value: (
                "Single time series"
                if value is None
                else value
            ),
            key=f"{prefix}_id",
        )

    duplicate_strategy = st.selectbox(
        "Duplicate timestamp handling",
        options=[
            "error",
            "sum",
            "mean",
        ],
        format_func=lambda value: {
            "error": "Reject duplicates",
            "sum": "Sum duplicate observations",
            "mean": "Average duplicate observations",
        }[value],
        key=f"{prefix}_duplicates",
    )

    try:

        prepared = prepare_time_series(
            dataframe=dataframe,
            date_column=date_column,
            target_column=target_column,
            id_column=id_column,
            duplicate_strategy=duplicate_strategy,
        )

    except ValueError as error:

        st.error(str(error))

        return None

    series_options = sorted(
        prepared["unique_id"]
        .unique()
        .tolist()
    )

    selected_series = st.selectbox(
        "Select time series",
        options=series_options,
        key=f"{prefix}_series",
    )

    series = prepared.loc[
        prepared["unique_id"]
        == selected_series
    ].copy()

    st.caption(
        f"{len(series_options):,} time series "
        "available in this dataset."
    )

    return series.reset_index(
        drop=True
    )


# ==========================================================
# DESCRIPTIVE STATISTICS
# ==========================================================

def calculate_series_statistics(
    series,
):

    values = series["y"].dropna()

    count = len(values)

    mean = (
        float(values.mean())
        if count
        else np.nan
    )

    std = (
        float(values.std(ddof=0))
        if count
        else np.nan
    )

    return {
        "total_periods": len(series),
        "observed_periods": count,
        "missing_values": int(
            series["y"].isna().sum()
        ),
        "start_date": series["ds"].min(),
        "end_date": series["ds"].max(),
        "frequency": infer_frequency(
            series["ds"]
        ),
        "mean": mean,
        "median": (
            float(values.median())
            if count
            else np.nan
        ),
        "std": std,
        "minimum": (
            float(values.min())
            if count
            else np.nan
        ),
        "maximum": (
            float(values.max())
            if count
            else np.nan
        ),
        "total": (
            float(values.sum())
            if count
            else np.nan
        ),
        "zero_count": int(
            values.eq(0).sum()
        ),
        "zero_pct": (
            100 * values.eq(0).mean()
            if count
            else np.nan
        ),
        "negative_count": int(
            values.lt(0).sum()
        ),
        "coefficient_of_variation": (
            std / abs(mean)
            if np.isfinite(mean)
            and mean != 0
            else np.nan
        ),
        "q1": (
            float(values.quantile(0.25))
            if count
            else np.nan
        ),
        "q3": (
            float(values.quantile(0.75))
            if count
            else np.nan
        ),
    }
