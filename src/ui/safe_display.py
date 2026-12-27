
"""
Arrow-compatible Streamlit DataFrame rendering.
"""

import pandas as pd
import streamlit as st

from src.ui.dataframe_utils import (
    make_arrow_compatible,
)


def safe_dataframe(data, *args, **kwargs):
    """Display a DataFrame without mixed-type Arrow errors."""

    if isinstance(data, pd.DataFrame):

        data = make_arrow_compatible(data)

    return st.dataframe(
        data,
        *args,
        **kwargs,
    )
