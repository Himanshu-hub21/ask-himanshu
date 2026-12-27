
"""
Ask Himanshu — DataFrame display utilities.

Prepare DataFrames for Streamlit's Arrow serialization
without modifying the original analytical data.
"""

import json

import numpy as np
import pandas as pd
import pyarrow as pa


def stringify_value(value):
    """Convert complex display values safely to strings."""

    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, (list, tuple, dict, set, np.ndarray)):

        if isinstance(value, np.ndarray):
            value = value.tolist()

        if isinstance(value, set):
            value = list(value)

        return json.dumps(
            value,
            ensure_ascii=False,
            default=str,
        )

    if pd.api.types.is_scalar(value):
        if pd.isna(value):
            return None

    return str(value)


def make_arrow_compatible(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return an Arrow-compatible display copy.

    Compatible numeric, datetime, boolean and
    string columns retain their original types.

    Only incompatible columns are converted.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    display = dataframe.copy(deep=True)

    for column in display.columns:

        series = display[column]

        try:

            pa.array(
                series,
                from_pandas=True,
            )

        except (
            pa.ArrowInvalid,
            pa.ArrowTypeError,
            pa.ArrowNotImplementedError,
            TypeError,
            ValueError,
            OverflowError,
        ):

            display[column] = (
                series.map(stringify_value)
                .astype("string")
            )

    return display
