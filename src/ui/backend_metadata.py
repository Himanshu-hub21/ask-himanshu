
"""
Lightweight backend metadata for Ask Himanshu.

This module must not import forecasting implementations,
PyTorch, StatsForecast, Chronos or external API clients.
"""


MODEL_CATALOG = (
    ("naive", "baseline", True),
    ("seasonal_naive", "baseline", True),
    ("recursive_6ma", "baseline", True),
    ("auto_ets", "statistical", True),
    ("auto_arima", "statistical", True),
    ("croston", "statistical", True),
    ("tsb", "statistical", True),
    ("chronos_bolt_tiny", "foundation", True),
    ("chronos_bolt_mini", "foundation", False),
    ("lightgbm", "machine_learning", False),
    ("ibm_ttm", "foundation", False),
    ("timesfm", "foundation", False),
)


def get_model_metadata() -> dict:
    """Return model counts without importing implementations."""

    available = [
        model
        for model in MODEL_CATALOG
        if model[2]
    ]

    return {
        "available_models": len(available),
        "catalog_models": len(MODEL_CATALOG),
        "baseline_models": sum(
            model[1] == "baseline"
            for model in available
        ),
        "statistical_models": sum(
            model[1] == "statistical"
            for model in available
        ),
        "foundation_models": sum(
            model[1] == "foundation"
            for model in available
        ),
    }


def get_implemented_model_names() -> tuple[str, ...]:
    """Return implemented model identifiers."""

    return tuple(
        name
        for name, category, available in MODEL_CATALOG
        if available
    )


def get_technology_metadata() -> dict:
    """Return application technology information."""

    return {
        "vector_database": "Pinecone",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "llm_provider": "Groq",
        "forecasting_device": "CPU",
    }
