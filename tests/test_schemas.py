
from pydantic import ValidationError

from src.schemas import (
    LLMResponse,
    LLMUsage,
    LLMResult
)


def main():

    response = LLMResponse(
        answer="Himanshu has forecasting experience.",
        category="work_experience",
        is_answerable=True,
        key_points=[
            "Time series forecasting",
            "Machine learning"
        ],
        source_ids=["S1", "S2"],
        suggested_questions=[
            "Which forecasting models has he used?"
        ]
    )

    print("[PASS] Valid response creation")

    usage = LLMUsage(
        prompt_tokens=500,
        completion_tokens=100,
        total_tokens=600,
        latency_seconds=0.85,
        model="test-model"
    )

    print("[PASS] Usage metadata creation")

    result = LLMResult(
        response=response,
        usage=usage
    )

    serialized = result.model_dump_json(
        indent=2
    )

    restored = LLMResult.model_validate_json(
        serialized
    )

    assert restored == result

    print("[PASS] JSON serialization")
    print("[PASS] JSON deserialization")

    try:

        LLMResponse(
            answer="Test",
            category="invalid_category",
            is_answerable=True
        )

    except ValidationError:

        print("[PASS] Invalid category rejected")

    else:

        raise AssertionError(
            "Invalid category was accepted"
        )

    try:

        LLMResponse(
            answer="",
            category="general",
            is_answerable=True
        )

    except ValidationError:

        print("[PASS] Empty answer rejected")

    else:

        raise AssertionError(
            "Empty answer was accepted"
        )

    print("\nSAMPLE STRUCTURED RESPONSE")
    print("=" * 60)

    print(serialized)

    print("\nAll schema tests passed.")


if __name__ == "__main__":
    main()
