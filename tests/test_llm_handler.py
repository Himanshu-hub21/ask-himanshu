
import logging

from unittest.mock import patch

from src.llm_handler import (
    LLMHandler,
    LLMResponseError
)

from src.schemas import LLMResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)


CONTEXT = """
[S1]
Himanshu is an Associate Data Scientist
working on supply chain forecasting.

[S2]
He has experience with Python, SQL,
machine learning and time series forecasting.

[S3]
His forecasting model achieved a MAPE of 14.8%.
"""

SOURCE_IDS = ["S1", "S2", "S3"]


def main():

    handler = LLMHandler()

    print("\n[PASS] LLM initialization")

    # Test 1: Grounded structured response.

    result = handler.generate_structured_response(
        query="What is Himanshu's current role?",
        context=CONTEXT,
        allowed_source_ids=SOURCE_IDS
    )

    assert result.response.is_answerable

    assert "associate data scientist" in (
        result.response.answer.lower()
    )

    assert "S1" in result.response.source_ids

    print("[PASS] Structured response")

    print(result.model_dump_json(indent=2))

    # Test 2: Numerical accuracy.

    result = handler.generate_structured_response(
        query="What MAPE did his model achieve?",
        context=CONTEXT,
        allowed_source_ids=SOURCE_IDS
    )

    assert result.response.is_answerable
    assert "14.8%" in result.response.answer
    assert "S3" in result.response.source_ids

    print("[PASS] Numerical accuracy")

    # Test 3: Missing information.

    result = handler.generate_structured_response(
        query="What is Himanshu's current salary?",
        context=CONTEXT,
        allowed_source_ids=SOURCE_IDS
    )

    assert not result.response.is_answerable
    assert not result.response.source_ids

    print("[PASS] Missing information handling")

    # Test 4: Empty context without an API call.

    with patch.object(
        handler,
        "_call_structured_model"
    ) as mock_call:

        result = handler.generate_structured_response(
            query="What is his current role?",
            context="",
            allowed_source_ids=[]
        )

        assert not result.response.is_answerable
        assert result.usage.total_tokens == 0

        mock_call.assert_not_called()

    print("[PASS] Empty context short-circuit")

    # Test 5: Invalid citation rejection.

    invalid_response = LLMResponse(
        answer="Test response",
        category="general",
        is_answerable=True,
        source_ids=["S999"]
    )

    try:

        handler._validate_citations(
            invalid_response,
            SOURCE_IDS
        )

    except LLMResponseError:

        print("[PASS] Invalid citation rejected")

    else:

        raise AssertionError(
            "Invalid citation was accepted."
        )

    # Test 6: Missing citation rejection.

    invalid_response = LLMResponse(
        answer="Test response",
        category="general",
        is_answerable=True,
        source_ids=[]
    )

    try:

        handler._validate_citations(
            invalid_response,
            SOURCE_IDS
        )

    except LLMResponseError:

        print("[PASS] Missing citation rejected")

    else:

        raise AssertionError(
            "Missing citation was accepted."
        )

    # Test 7: Simulated primary model failure.

    original_call = handler._call_structured_model

    attempted_models = []

    def simulated_failure(
        model,
        prompt,
        allowed_source_ids
    ):

        attempted_models.append(model)

        if model == handler.model:
            raise LLMResponseError(
                "Simulated primary failure."
            )

        return original_call(
            model,
            prompt,
            allowed_source_ids
        )

    with patch.object(
        handler,
        "_call_structured_model",
        side_effect=simulated_failure
    ):

        result = handler.generate_structured_response(
            query="What is Himanshu's current role?",
            context=CONTEXT,
            allowed_source_ids=SOURCE_IDS
        )

    assert result.usage.fallback_used
    assert result.usage.attempt_count == 2

    assert attempted_models == [
        handler.model,
        handler.fallback_model
    ]

    assert result.response.is_answerable
    assert "associate data scientist" in (
        result.response.answer.lower()
    )

    print("[PASS] Fallback model execution")

    # Test 8: Legacy compatibility.

    response = handler.generate_response(
        prompt=(
            f"Context:\n{CONTEXT}\n\n"
            "Question: What is Himanshu's current role?"
        )
    )

    assert isinstance(response, str)

    assert "associate data scientist" in response.lower()

    print("[PASS] Legacy interface compatibility")

    print("\nAll LLM handler tests passed.")


if __name__ == "__main__":
    main()
