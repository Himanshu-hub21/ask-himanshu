
"""
UI foundation smoke tests.

Run:
    uv run python -m tests.test_ui_foundation
"""

# PyTorch must be imported before NumPy/Pandas on Windows.
import torch

import math
from unittest.mock import patch

import pandas as pd
import plotly.graph_objects as go

from src.ui.theme import (
    APP_NAME,
    get_plotly_layout,
    get_plotly_config,
    style_plotly_figure,
)

from src.ui.components import (
    format_number,
    format_percentage,
)

from src.ui.session import (
    get_default_state,
    initialize_session_state,
    append_chat_message,
    clear_chat_history,
    set_forecast_dataset,
    save_forecast_result,
    has_forecast_result,
    clear_forecast_session,
    MAX_CHAT_MESSAGES,
)

from src.ui.charts import (
    select_series,
    empty_figure,
    forecast_chart,
    model_comparison_chart,
    demand_distribution_chart,
    demand_classification_chart,
    decomposition_chart,
    forecast_error_chart,
)

from src.ui.services import (
    get_model_registry,
    get_backend_information,
    get_available_sample_datasets,
    load_sample_dataset,
    get_forecasting_pipeline,
)


PASSED = 0
FAILED = 0


def check(name, condition):

    global PASSED, FAILED

    if condition:

        PASSED += 1
        print(f"[PASS] {name}")

    else:

        FAILED += 1
        print(f"[FAIL] {name}")


def section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def test_theme():

    section("THEME AND FORMATTING")

    check(
        "Application name",
        APP_NAME == "Ask Himanshu",
    )

    check(
        "Plotly template",
        get_plotly_layout()["template"] == "plotly_dark",
    )

    check(
        "Responsive chart configuration",
        get_plotly_config()["responsive"] is True,
    )

    figure = style_plotly_figure(go.Figure())

    check(
        "Plotly figure styling",
        figure.layout.height == 420,
    )

    check(
        "Number formatting",
        format_number(1234.567) == "1,234.57",
    )

    check(
        "Percentage formatting",
        format_percentage(6.7968) == "6.80%",
    )

    check(
        "Missing value formatting",
        format_number(None) == "N/A",
    )

    check(
        "NaN formatting",
        format_number(math.nan) == "N/A",
    )

    check(
        "Infinity formatting",
        format_number(math.inf) == "N/A",
    )

    check(
        "Invalid value formatting",
        format_number("invalid") == "N/A",
    )


def test_session():

    section("SESSION STATE")

    first = get_default_state()
    second = get_default_state()

    first["chat_messages"].append("test")

    check(
        "Independent session defaults",
        second["chat_messages"] == [],
    )

    state = {}

    with patch(
        "src.ui.session.st.session_state",
        state,
    ):

        initialize_session_state()

        check(
            "Session initialization",
            "forecast_result" in state,
        )

        append_chat_message(
            "user",
            "Tell me about Himanshu.",
        )

        append_chat_message(
            "assistant",
            "Professional portfolio response.",
        )

        check(
            "Chat message storage",
            len(state["chat_messages"]) == 2,
        )

        check(
            "Query counter",
            state["chat_total_queries"] == 1,
        )

        for i in range(MAX_CHAT_MESSAGES + 5):

            append_chat_message(
                "user",
                f"Test query {i}",
            )

        check(
            "Chat history limit",
            len(state["chat_messages"])
            == MAX_CHAT_MESSAGES,
        )

        dataset = pd.DataFrame(
            {
                "date": ["2025-01-01"],
                "demand": [100],
            }
        )

        set_forecast_dataset(
            dataset,
            "test.csv",
        )

        check(
            "Dataset storage",
            state["forecast_dataset_name"] == "test.csv",
        )

        check(
            "Dataset copy isolation",
            state["forecast_dataset"] is not dataset,
        )

        save_forecast_result(
            result={"status": "success"},
            forecast_config={"horizon": 6},
        )

        check(
            "Forecast result storage",
            has_forecast_result(),
        )

        check(
            "Forecast run counter",
            state["forecast_run_id"] == 1,
        )

        clear_chat_history()

        check(
            "Chat clearing",
            state["chat_messages"] == [],
        )

        check(
            "Chat clearing preserves forecast",
            has_forecast_result(),
        )

        set_forecast_dataset(
            dataset,
            "new_test.csv",
        )

        check(
            "New dataset invalidates old forecast",
            not has_forecast_result(),
        )

        clear_forecast_session()

        check(
            "Forecast session clearing",
            state["forecast_dataset"] is None,
        )


def test_charts():

    section("CHART GENERATION")

    history = pd.DataFrame(
        {
            "unique_id": ["SKU_001"] * 12,
            "ds": pd.date_range(
                "2025-01-01",
                periods=12,
                freq="MS",
            ),
            "y": list(range(100, 112)),
        }
    )

    holdout = pd.DataFrame(
        {
            "unique_id": ["SKU_001"] * 2,
            "ds": pd.date_range(
                "2025-11-01",
                periods=2,
                freq="MS",
            ),
            "actual": [110, 111],
            "prediction": [108, 113],
        }
    )

    future = pd.DataFrame(
        {
            "unique_id": ["SKU_001"] * 3,
            "ds": pd.date_range(
                "2026-01-01",
                periods=3,
                freq="MS",
            ),
            "prediction": [112, 114, 116],
            "lower_80": [100, 102, 104],
            "upper_80": [124, 126, 128],
        }
    )

    check(
        "Series filtering",
        len(select_series(history, "SKU_001")) == 12,
    )

    check(
        "Empty figure",
        isinstance(empty_figure(), go.Figure),
    )

    figure = forecast_chart(
        history,
        holdout,
        future,
        "SKU_001",
    )

    check(
        "Forecast chart generation",
        isinstance(figure, go.Figure),
    )

    check(
        "Forecast chart includes interval traces",
        len(figure.data) == 5,
    )

    figure = forecast_chart(
        history,
        holdout,
        future,
        "SKU_001",
        show_intervals=False,
    )

    check(
        "Prediction interval toggle",
        len(figure.data) == 3,
    )

    rankings = pd.DataFrame(
        {
            "unique_id": ["SKU_001"] * 2,
            "model": ["auto_ets", "naive"],
            "selection_rank": [1, 2],
            "selection_score": [5.0, 10.0],
            "selection_metric": ["wmape", "wmape"],
            "is_champion": [True, False],
        }
    )

    check(
        "Model comparison chart",
        len(
            model_comparison_chart(
                rankings,
                "SKU_001",
            ).data
        ) == 1,
    )

    diagnostics = pd.DataFrame(
        {
            "unique_id": ["SKU_001", "SKU_002"],
            "demand_pattern": ["smooth", "lumpy"],
            "adi": [1.0, 2.5],
            "cv2": [0.1, 0.8],
        }
    )

    check(
        "Demand distribution chart",
        len(
            demand_distribution_chart(
                diagnostics
            ).data
        ) == 1,
    )

    check(
        "ADI/CV2 classification chart",
        len(
            demand_classification_chart(
                diagnostics
            ).data
        ) == 2,
    )

    decomposition = pd.DataFrame(
        {
            "observed": [100, 110, 120],
            "trend": [100, 110, 120],
            "seasonal": [0, 0, 0],
            "residual": [0, 0, 0],
        }
    )

    check(
        "Seasonal decomposition chart",
        len(
            decomposition_chart(
                decomposition
            ).data
        ) == 4,
    )

    errors = forecast_error_chart(
        holdout,
        "SKU_001",
    )

    check(
        "Forecast error chart",
        len(errors.data) == 1,
    )

    check(
        "Correct signed forecast errors",
        list(errors.data[0].y) == [-2, 2],
    )

    check(
        "Chart input preservation",
        "error" not in holdout.columns,
    )


def test_services():

    section("BACKEND SERVICE INTEGRATION")

    registry = get_model_registry()

    check(
        "Model registry initialization",
        registry is not None,
    )

    information = get_backend_information()

    check(
        "Eight available forecasting models",
        information["available_models"] == 8,
    )

    check(
        "Twelve catalog models",
        information["catalog_models"] == 12,
    )

    check(
        "Three baseline models",
        information["baseline_models"] == 3,
    )

    check(
        "Four statistical models",
        information["statistical_models"] == 4,
    )

    check(
        "One foundation model",
        information["foundation_models"] == 1,
    )

    samples = get_available_sample_datasets()

    check(
        "Monthly sample dataset available",
        "Monthly demand" in samples,
    )

    check(
        "Weekly sample dataset available",
        "Weekly demand" in samples,
    )

    check(
        "Daily sample dataset available",
        "Daily demand" in samples,
    )

    dataset = load_sample_dataset(
        "Monthly demand"
    )

    check(
        "Monthly sample dataset loading",
        len(dataset) == 480,
    )

    check(
        "Forecasting pipeline initialization",
        get_forecasting_pipeline() is not None,
    )

    print(
        "\nAvailable sample datasets:",
        list(samples),
    )


def main():

    print("=" * 75)
    print("ASK HIMANSHU — UI FOUNDATION TESTS")
    print("=" * 75)

    test_theme()
    test_session()
    test_charts()
    test_services()

    section("FINAL SUMMARY")

    print(f"Total checks : {PASSED + FAILED}")
    print(f"Passed       : {PASSED}")
    print(f"Failed       : {FAILED}")

    if FAILED:

        raise SystemExit(1)

    print("\nAll UI foundation checks passed.")


if __name__ == "__main__":
    main()
