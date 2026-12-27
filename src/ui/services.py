
"""
Lazy backend service initialization.

Shared resources contain model infrastructure only.

User datasets and results remain session-specific.
"""

from pathlib import Path
from threading import RLock
from typing import Any

import streamlit as st

from dotenv import load_dotenv

from src.ui.backend_metadata import (
    get_model_metadata,
    get_technology_metadata,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(
    PROJECT_ROOT / ".env",
    override=False,
)

SAMPLE_DATA_DIR = (
    PROJECT_ROOT / "data" / "sample_datasets"
)


SAMPLE_DATASETS = {
    "Monthly demand": "monthly_demand.csv",
    "Weekly demand": "weekly_demand.csv",
    "Daily demand": "daily_demand.csv",
    "Single series": "single_series.csv",
    "Dirty monthly demand": "data_quality_challenges.csv",
}


@st.cache_resource(show_spinner=False)
def get_rag_resource() -> tuple[Any, Any]:

    from src.rag_pipeline import RAGPipeline

    return RAGPipeline(), RLock()


def answer_professional_query(
    query: str,
) -> dict:

    from src.security.rate_limiter import (
        RateLimitDecision,
    )

    from src.ui.request_guard import (
        authorize_query,
        build_rejection_response,
        get_rag_execution_gate,
    )

    gate = get_rag_execution_gate()

    acquired = gate.acquire(
        blocking=False
    )

    if not acquired:

        return build_rejection_response(
            RateLimitDecision(
                allowed=False,
                retry_after_seconds=5,
                reason="server_busy",
            )
        )

    try:

        decision = authorize_query(query)

        if not decision.allowed:

            return build_rejection_response(
                decision
            )

        pipeline, lock = get_rag_resource()

        with lock:

            return pipeline.answer_query(
                query.strip()
            )

    finally:

        gate.release()


def get_forecasting_pipeline() -> Any:

    from src.forecasting.pipeline import (
        ForecastingPipeline,
    )

    return ForecastingPipeline()


def get_model_registry() -> Any:

    from src.forecasting.registry import (
        ModelRegistry,
    )

    return ModelRegistry()


def get_result_service(
    result: Any,
    forecast_config: Any = None,
    backtest_config: Any = None,
    selection_config: Any = None,
) -> Any:

    from src.forecasting.results import (
        ForecastResultService,
    )

    return ForecastResultService(
        result=result,
        forecast_config=forecast_config,
        backtest_config=backtest_config,
        selection_config=selection_config,
    )


def get_available_sample_datasets() -> dict[str, Path]:

    available = {}

    for label, filename in SAMPLE_DATASETS.items():

        path = SAMPLE_DATA_DIR / filename

        if path.is_file():

            available[label] = path

    return available


def load_sample_dataset(
    dataset_name: str,
) -> Any:

    import pandas as pd

    available = get_available_sample_datasets()

    if dataset_name not in available:

        raise ValueError(
            f"Sample dataset unavailable: {dataset_name}"
        )

    return pd.read_csv(
        available[dataset_name]
    )


def get_backend_information() -> dict[str, Any]:

    return {
        **get_model_metadata(),
        **get_technology_metadata(),
        "sample_datasets": len(
            get_available_sample_datasets()
        ),
    }
