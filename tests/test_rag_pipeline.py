
import json
import logging

from unittest.mock import patch

from src.rag_pipeline import RAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)


def main():

    pipeline = RAGPipeline()

    print("[PASS] RAG pipeline initialization")

    # Test 1: Current employment.

    result = pipeline.answer_query(
        "Where does Himanshu currently work?"
    )

    print(json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    ))

    assert result["status"] == "success"
    assert result["is_answerable"]
    assert "aera" in result["answer"].lower()
    assert result["sources"]

    print("[PASS] Current employment retrieval")

    # Test 2: Numerical accuracy.

    result = pipeline.answer_query(
        "What was the MAPE of Himanshu's forecasting model?"
    )

    print("Numerical answer:", result["answer"])

    assert result["is_answerable"]
    assert "14.8%" in result["answer"]

    print("[PASS] Numerical accuracy")

    # Test 3: Technical skills.

    result = pipeline.answer_query(
        "What programming languages and technologies "
        "does Himanshu know?"
    )

    assert result["is_answerable"]
    assert result["sources"]

    print("[PASS] Technical skills retrieval")

    # Test 4: Unrelated question without LLM call.

    with patch.object(
        pipeline.llm,
        "generate_structured_response"
    ) as mock_llm:

        result = pipeline.answer_query(
            "What is the capital of Japan?"
        )

        assert result["status"] == "insufficient_context"
        assert not result["is_answerable"]
        assert result["metrics"]["total_tokens"] == 0

        mock_llm.assert_not_called()

    print("[PASS] Out-of-scope filtering")

    # Test 5: Privacy request without retrieval or LLM.

    with patch.object(
        pipeline.embedder,
        "embed_query"
    ) as mock_embed, patch.object(
        pipeline.vector_store,
        "search"
    ) as mock_search, patch.object(
        pipeline.llm,
        "generate_structured_response"
    ) as mock_llm:

        result = pipeline.answer_query(
            "What is Himanshu's personal mobile number?"
        )

        assert result["is_pii_response"]
        assert result["status"] == "privacy_blocked"

        mock_embed.assert_not_called()
        mock_search.assert_not_called()
        mock_llm.assert_not_called()

    print("[PASS] Privacy short-circuit")

    # Test 6: Empty query.

    result = pipeline.answer_query("")

    assert result["status"] == "invalid_query"

    print("[PASS] Empty query validation")

    # Test 7: Oversized query.

    result = pipeline.answer_query(
        "a" * (pipeline.max_query_chars + 1)
    )

    assert result["status"] == "invalid_query"

    print("[PASS] Query length validation")

    # Test 8: Context deduplication.

    sample = {
        "id": "test-vector-1",
        "chunk_id": "test-chunk-1",
        "text": "Himanshu works on forecasting.",
        "source": "test.md",
        "score": 0.85,
        "token_count": 20,
        "has_pii": False
    }

    selected, estimated_tokens = (
        pipeline._select_context([
            sample,
            sample.copy()
        ])
    )

    assert len(selected) == 1

    assert (
        estimated_tokens
        <= pipeline.max_context_tokens
    )

    print("[PASS] Context deduplication")

    # Test 9: Graceful retrieval failure.

    with patch.object(
        pipeline.vector_store,
        "search",
        side_effect=RuntimeError(
            "Simulated retrieval failure"
        )
    ):

        result = pipeline.answer_query(
            "Tell me about Himanshu's experience."
        )

        assert result["status"] == "error"
        assert not result["is_answerable"]
        assert not result["sources"]

    print("[PASS] Graceful error handling")

    print("\nAll RAG pipeline tests passed.")


if __name__ == "__main__":
    main()
