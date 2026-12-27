
"""
Session memory management for Ask Himanshu.

Responsibilities:
- Inspect process memory.
- Estimate session data memory.
- Remove obsolete analytical results.
- Release unused Python objects.
- Preserve shared model resources.

Never clear another user's session or globally
cached models during session cleanup.
"""

import gc
import os
import sys
from collections.abc import MutableMapping
from typing import Any

import psutil
import streamlit as st


LAB_RESULT_KEYS = (
    "lab_decomposition_result",
    "lab_stationarity_result",
    "lab_prepared_export",
)

EXPORT_RESULT_KEYS = (
    "studio_prepared_export",
    "lab_prepared_export",
)


def resolve_state(
    state: MutableMapping | None = None,
):
    """Support Streamlit state and standalone tests."""

    if state is not None:
        return state

    return st.session_state


def get_process_memory() -> dict:
    """Return current process memory information."""

    process = psutil.Process(os.getpid())

    memory = process.memory_info()

    return {
        "rss_mb": round(
            memory.rss / 1024**2,
            2,
        ),
        "vms_mb": round(
            memory.vms / 1024**2,
            2,
        ),
        "thread_count": process.num_threads(),
        "system_available_mb": round(
            psutil.virtual_memory().available
            / 1024**2,
            2,
        ),
    }


def estimate_object_bytes(
    value: Any,
    seen: set | None = None,
) -> int:
    """
    Estimate memory occupied by session objects.

    Avoid counting the same Python object twice.
    """

    if seen is None:
        seen = set()

    object_id = id(value)

    if object_id in seen:
        return 0

    seen.add(object_id)

    if value is None:
        return 0

    # Import only when memory estimation is requested.
    import numpy as np
    import pandas as pd

    if isinstance(value, pd.DataFrame):

        return int(
            value.memory_usage(
                index=True,
                deep=True,
            ).sum()
        )

    if isinstance(value, pd.Series):

        return int(
            value.memory_usage(
                index=True,
                deep=True,
            )
        )

    if isinstance(value, np.ndarray):

        return int(
            max(
                value.nbytes,
                sys.getsizeof(value),
            )
        )

    if isinstance(value, dict):

        return (
            sys.getsizeof(value)
            + sum(
                estimate_object_bytes(key, seen)
                + estimate_object_bytes(item, seen)
                for key, item in value.items()
            )
        )

    if isinstance(
        value,
        (list, tuple, set, frozenset),
    ):

        return (
            sys.getsizeof(value)
            + sum(
                estimate_object_bytes(item, seen)
                for item in value
            )
        )

    if hasattr(value, "__dict__"):

        return (
            sys.getsizeof(value)
            + estimate_object_bytes(
                vars(value),
                seen,
            )
        )

    return sys.getsizeof(value)


def get_session_memory_report(
    state: MutableMapping | None = None,
) -> dict:
    """Estimate memory used by current session data."""

    state = resolve_state(state)

    seen = set()

    objects = []

    for key in sorted(state.keys()):

        try:

            size = estimate_object_bytes(
                state[key],
                seen,
            )

        except Exception:

            size = 0

        objects.append({
            "key": key,
            "estimated_bytes": size,
            "estimated_mb": round(
                size / 1024**2,
                4,
            ),
        })

    objects.sort(
        key=lambda item: item["estimated_bytes"],
        reverse=True,
    )

    total_bytes = sum(
        item["estimated_bytes"]
        for item in objects
    )

    return {
        "session_keys": len(objects),
        "estimated_total_bytes": total_bytes,
        "estimated_total_mb": round(
            total_bytes / 1024**2,
            4,
        ),
        "objects": objects,
    }


def remove_session_keys(
    keys,
    state: MutableMapping | None = None,
) -> list[str]:
    """Remove specified session-owned objects."""

    state = resolve_state(state)

    removed = []

    for key in keys:

        if key in state:

            del state[key]

            removed.append(key)

    return removed


def clear_lab_analysis_cache(
    state: MutableMapping | None = None,
) -> list[str]:
    """Invalidate obsolete Time Series Lab analyses."""

    return remove_session_keys(
        LAB_RESULT_KEYS,
        state,
    )


def clear_prepared_exports(
    state: MutableMapping | None = None,
) -> list[str]:
    """Remove generated export files from session memory."""

    return remove_session_keys(
        EXPORT_RESULT_KEYS,
        state,
    )


def release_unused_memory() -> dict:
    """
    Request Python garbage collection.

    This does not guarantee that memory is
    returned to the operating system.
    """

    before = get_process_memory()

    collected = gc.collect()

    after = get_process_memory()

    return {
        "collected_objects": collected,
        "rss_before_mb": before["rss_mb"],
        "rss_after_mb": after["rss_mb"],
        "rss_released_mb": round(
            before["rss_mb"]
            - after["rss_mb"],
            2,
        ),
    }


def cleanup_obsolete_results(
    state: MutableMapping | None = None,
    clear_lab: bool = False,
    clear_exports: bool = False,
    collect_garbage: bool = True,
) -> dict:
    """Perform explicitly requested session cleanup."""

    state = resolve_state(state)

    removed = []

    if clear_lab:

        removed.extend(
            clear_lab_analysis_cache(state)
        )

    if clear_exports:

        removed.extend(
            clear_prepared_exports(state)
        )

    report = {
        "removed_keys": removed,
        "removed_count": len(removed),
    }

    if collect_garbage:

        report["garbage_collection"] = (
            release_unused_memory()
        )

    return report
