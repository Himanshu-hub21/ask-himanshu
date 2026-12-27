
"""
Cross-page state synchronization for Ask Himanshu.

Keeps Forecasting Studio, Model Arena and Time Series Lab
consistent without affecting AI Assistant conversations.
"""

from typing import Any, MutableMapping

import streamlit as st


SHARED_RESULT_KEYS = (
    "forecast_config",
    "backtest_config",
    "selection_config",
    "forecast_result",
    "forecast_completed_at",
    "forecast_error",
    "selected_series",
    "studio_shared_run_token",
)


STUDIO_RESULT_KEYS = (
    "studio_forecast_result",
    "studio_forecast_config",
    "studio_final_forecast_config",
    "studio_backtest_config",
    "studio_selection_config",
    "studio_validation_report",
    "studio_validation_fingerprint",
    "studio_validation_dataset_hash",
    "studio_model_validation_report",
    "studio_model_config_fingerprint",
    "studio_execution_error",
    "studio_execution_seconds",
    "studio_execution_timestamp",
    "studio_execution_fingerprint",
)


def resolve_state(
    state: MutableMapping | None = None,
):
    """Resolve the active session or an injected test state."""

    if state is None:
        return st.session_state

    return state


def invalidate_shared_results(
    state: MutableMapping | None = None,
) -> None:
    """Invalidate shared experiment results and exports."""

    state = resolve_state(state)

    for key in SHARED_RESULT_KEYS:
        state[key] = None

    state.pop("studio_prepared_export", None)


def invalidate_dataset_results(
    state: MutableMapping | None = None,
) -> None:
    """Remove all experiment state tied to an old dataset."""

    state = resolve_state(state)

    for key in STUDIO_RESULT_KEYS:
        state[key] = None

    state["studio_execution_status"] = "idle"

    state["studio_execution_progress"] = []

    invalidate_shared_results(state)

    # Prevent legacy dataset references from remaining active.
    state["forecast_dataset"] = None
    state["forecast_dataset_name"] = None


def get_active_dataset(
    state: MutableMapping | None = None,
) -> Any:
    """Return the current authoritative forecasting dataset."""

    state = resolve_state(state)

    # Once Studio owns dataset state, its value is authoritative,
    # including None when the dataset has been cleared.
    if "studio_dataset" in state:
        return state.get("studio_dataset")

    return state.get("forecast_dataset")


def get_active_dataset_name(
    state: MutableMapping | None = None,
) -> str | None:
    """Return the name of the authoritative dataset."""

    state = resolve_state(state)

    if "studio_dataset" in state:
        return state.get("studio_dataset_name")

    return state.get("forecast_dataset_name")


def get_current_run_token(
    state: MutableMapping | None = None,
) -> tuple:
    """Identify the current Studio execution."""

    state = resolve_state(state)

    return (
        state.get("studio_execution_fingerprint"),
        state.get("studio_forecast_run_count", 0),
    )


def is_shared_result_current(
    state: MutableMapping | None = None,
) -> bool:
    """Check whether a shared result belongs to the active run."""

    state = resolve_state(state)

    result = state.get("forecast_result")

    if result is None:
        return False

    # Preserve compatibility with standalone shared-session usage.
    if "studio_dataset" not in state:
        return True

    if get_active_dataset(state) is None:
        return False

    if not state.get("studio_dataset_hash"):
        return False

    if state.get("studio_forecast_result") is not result:
        return False

    current_token = get_current_run_token(state)

    if not current_token[0]:
        return False

    if state.get("studio_shared_run_token") != current_token:
        return False

    if state.get("studio_execution_status") not in {
        "success",
        "partial_success",
    }:
        return False

    return True


def get_current_shared_result(
    state: MutableMapping | None = None,
) -> Any:
    """Return a valid shared result or invalidate stale state."""

    state = resolve_state(state)

    if is_shared_result_current(state):
        return state.get("forecast_result")

    if (
        state.get("forecast_result") is not None
        or state.get("studio_shared_run_token") is not None
    ):
        invalidate_shared_results(state)

    return None
