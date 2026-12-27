
"""
Tests for session memory management.

No external APIs or model loading required.
"""

# Windows DLL initialization workaround.
import torch

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.ui.memory_manager import (
    get_process_memory,
    estimate_object_bytes,
    get_session_memory_report,
    remove_session_keys,
    clear_lab_analysis_cache,
    clear_prepared_exports,
    release_unused_memory,
    cleanup_obsolete_results,
)


passed = 0


def check(condition, message):

    global passed

    assert condition, message

    passed += 1

    print("PASS:", message)


# 1. Process memory

memory = get_process_memory()

check(
    memory["rss_mb"] > 0,
    "Process RSS available",
)

check(
    memory["thread_count"] >= 1,
    "Process thread count available",
)

check(
    memory["system_available_mb"] >= 0,
    "Available system memory reported",
)


# 2. Object memory estimation

check(
    estimate_object_bytes(None) == 0,
    "None handled",
)

check(
    estimate_object_bytes("test") > 0,
    "String memory estimated",
)

check(
    estimate_object_bytes(b"x" * 1000) >= 1000,
    "Bytes memory estimated",
)

array = np.zeros(1000)

check(
    estimate_object_bytes(array) >= array.nbytes,
    "NumPy array memory estimated",
)

dataframe = pd.DataFrame({
    "date": pd.date_range(
        "2025-01-01",
        periods=100,
    ),
    "demand": np.arange(100),
})

check(
    estimate_object_bytes(dataframe) > 0,
    "DataFrame memory estimated",
)

check(
    estimate_object_bytes(
        dataframe["demand"]
    ) > 0,
    "Series memory estimated",
)

check(
    estimate_object_bytes({
        "data": dataframe,
        "values": [1, 2, 3],
    }) > 0,
    "Nested object memory estimated",
)


# 3. Duplicate object references

seen = set()

first = estimate_object_bytes(
    dataframe,
    seen,
)

second = estimate_object_bytes(
    dataframe,
    seen,
)

check(
    first > 0 and second == 0,
    "Duplicate object references counted once",
)


# 4. Circular references

circular = []

circular.append(circular)

check(
    estimate_object_bytes(circular) > 0,
    "Circular references handled",
)


# 5. Session report

state = {
    "dataset": dataframe,
    "dataset_reference": dataframe,
    "export": b"x" * 10000,
}

report = get_session_memory_report(state)

check(
    report["session_keys"] == 3,
    "Session keys counted correctly",
)

check(
    report["estimated_total_bytes"] >= 10000,
    "Session memory estimated",
)

check(
    report["objects"][0]["estimated_bytes"]
    >= report["objects"][-1]["estimated_bytes"],
    "Session objects sorted by memory",
)

check(
    len(state) == 3,
    "Memory inspection does not modify session",
)


# 6. Targeted removal

state = {
    "remove_me": 1,
    "preserve_me": 2,
}

removed = remove_session_keys(
    ["remove_me", "missing"],
    state,
)

check(
    removed == ["remove_me"],
    "Only existing keys removed",
)

check(
    state == {"preserve_me": 2},
    "Unrelated state preserved",
)


# 7. Lab cleanup

state = {
    "lab_dataset": dataframe,
    "lab_decomposition_result": {},
    "lab_stationarity_result": {},
    "lab_prepared_export": b"test",
    "forecast_result": "preserve",
    "chat_messages": [],
}

removed = clear_lab_analysis_cache(state)

check(
    len(removed) == 3,
    "All obsolete Lab results removed",
)

check(
    "lab_dataset" in state,
    "Active Lab dataset preserved",
)

check(
    "forecast_result" in state,
    "Forecasting result preserved",
)

check(
    "chat_messages" in state,
    "Chat history preserved",
)


# 8. Export cleanup

state = {
    "studio_prepared_export": b"forecast",
    "lab_prepared_export": b"analysis",
    "studio_forecast_result": "preserve",
}

removed = clear_prepared_exports(state)

check(
    len(removed) == 2,
    "Both prepared exports removed",
)

check(
    "studio_forecast_result" in state,
    "Forecasting results remain available",
)


# 9. Combined cleanup

state = {
    "lab_decomposition_result": {},
    "lab_stationarity_result": {},
    "lab_prepared_export": b"test",
    "studio_prepared_export": b"test",
    "chat_messages": [],
}

report = cleanup_obsolete_results(
    state=state,
    clear_lab=True,
    clear_exports=True,
    collect_garbage=False,
)

check(
    report["removed_count"] == 4,
    "Combined cleanup removes four objects",
)

check(
    state == {"chat_messages": []},
    "Combined cleanup preserves chat",
)

report = cleanup_obsolete_results(
    state=state,
    clear_lab=True,
    clear_exports=True,
    collect_garbage=False,
)

check(
    report["removed_count"] == 0,
    "Repeated cleanup is safe",
)


# 10. Garbage collection

report = release_unused_memory()

check(
    report["collected_objects"] >= 0,
    "Garbage collection executed",
)

check(
    report["rss_after_mb"] > 0,
    "Post-cleanup RSS available",
)


print("\n" + "=" * 65)
print(f"ALL MEMORY MANAGEMENT CHECKS PASSED: {passed}")
print("=" * 65)

print("\nProcess memory:")

for key, value in get_process_memory().items():

    print(f"{key}: {value}")
