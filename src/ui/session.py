
"""
Session-state management for Ask Himanshu.

User datasets and forecasting results are isolated
within individual Streamlit sessions.
"""

from datetime import datetime, timezone
from typing import Any

import streamlit as st


MAX_CHAT_MESSAGES = 40


def get_default_state() -> dict[str, Any]:
    """Return fresh session defaults."""

    return {
        "chat_messages": [],
        "chat_last_response": None,
        "chat_total_queries": 0,
        "forecast_dataset": None,
        "forecast_dataset_name": None,
        "forecast_config": None,
        "backtest_config": None,
        "selection_config": None,
        "forecast_result": None,
        "forecast_completed_at": None,
        "forecast_run_id": 0,
        "forecast_error": None,
        "selected_series": None,
    }


def initialize_session_state() -> None:
    """Initialize missing session keys."""

    for key, value in get_default_state().items():

        if key not in st.session_state:

            st.session_state[key] = value


def append_chat_message(
    role: str,
    content: str,
    metadata: dict | None = None,
) -> None:
    """Append a message to the current chat history."""

    initialize_session_state()

    if role not in {"user", "assistant"}:
        raise ValueError("Unsupported chat role.")

    if not isinstance(content, str):
        raise TypeError("Message content must be a string.")

    message = {
        "role": role,
        "content": content,
        "metadata": metadata or {},
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    messages = list(
        st.session_state["chat_messages"]
    )

    messages.append(message)

    st.session_state["chat_messages"] = (
        messages[-MAX_CHAT_MESSAGES:]
    )

    if role == "user":

        st.session_state["chat_total_queries"] += 1


def get_chat_messages() -> list[dict]:
    """Return the current chat history."""

    initialize_session_state()

    return list(
        st.session_state["chat_messages"]
    )


def clear_chat_history() -> None:
    """Clear chat history without affecting forecasting."""

    initialize_session_state()

    st.session_state["chat_messages"] = []
    st.session_state["chat_last_response"] = None
    st.session_state["chat_total_queries"] = 0


def clear_forecast_results() -> None:
    """Invalidate previous forecasting results."""

    initialize_session_state()

    keys = [
        "forecast_config",
        "backtest_config",
        "selection_config",
        "forecast_result",
        "forecast_completed_at",
        "forecast_error",
        "selected_series",
    ]

    for key in keys:

        st.session_state[key] = None


def set_forecast_dataset(
    dataframe: Any,
    filename: str,
) -> None:
    """Store a new dataset and invalidate old results."""

    initialize_session_state()

    if dataframe is None or dataframe.empty:
        raise ValueError("Dataset cannot be empty.")

    clear_forecast_results()

    st.session_state["forecast_dataset"] = (
        dataframe.copy(deep=True)
    )

    st.session_state["forecast_dataset_name"] = filename


def get_forecast_dataset() -> Any:
    """Return the authoritative forecasting dataset."""

    from src.ui.state_sync import get_active_dataset

    initialize_session_state()

    return get_active_dataset()


def save_forecast_result(
    result: Any,
    forecast_config: Any,
    backtest_config: Any = None,
    selection_config: Any = None,
) -> None:
    """Store a completed forecasting execution."""

    initialize_session_state()

    if result is None:
        raise ValueError("Forecast result cannot be None.")

    st.session_state["forecast_result"] = result

    st.session_state["forecast_config"] = forecast_config

    st.session_state["backtest_config"] = backtest_config

    st.session_state["selection_config"] = selection_config

    st.session_state["forecast_completed_at"] = (
        datetime.now(timezone.utc).isoformat()
    )

    st.session_state["forecast_run_id"] += 1

    st.session_state["forecast_error"] = None

    st.session_state["selected_series"] = None


def get_forecast_result() -> Any:
    """Return only a valid current forecasting result."""

    from src.ui.state_sync import get_current_shared_result

    initialize_session_state()

    return get_current_shared_result()


def has_forecast_result() -> bool:
    """Check whether forecasting results are available."""

    return get_forecast_result() is not None


def clear_forecast_session() -> None:
    """Remove the dataset and associated forecasting results."""

    clear_forecast_results()

    st.session_state["forecast_dataset"] = None

    st.session_state["forecast_dataset_name"] = None


def reset_application_session() -> None:
    """Reset application-owned state only."""

    for key, value in get_default_state().items():

        st.session_state[key] = value
