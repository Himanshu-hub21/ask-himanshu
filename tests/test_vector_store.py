
import time
import uuid
import logging

from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)


def wait_until(
    condition,
    timeout=60,
    interval=2
):
    """Wait for Pinecone's eventually consistent operations."""

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        if condition():
            return

        time.sleep(interval)

    raise TimeoutError(
        "Pinecone operation did not become visible."
    )


def main():

    run_id = uuid.uuid4().hex[:12]

    embedder = EmbeddingGenerator()

    store = VectorStore(
        namespace=f"test-vector-store-{run_id}"
    )

    print("[PASS] Pinecone connection")

    assert store.get_namespace_count() == 0

    print("[PASS] Empty test namespace")

    chunks = [
        {
            "text": (
                "Himanshu develops time series "
                "and demand forecasting models."
            ),
            "source": "work_experience.md",
            "page": 1,
            "chunk_id": "work_001",
            "has_pii": False
        },
        {
            "text": (
                "Himanshu uses Python, SQL and "
                "machine learning for data analysis."
            ),
            "source": "technical_skills.md",
            "page": 1,
            "chunk_id": "skills_001",
            "has_pii": False
        },
        {
            "text": (
                "Pizza is a popular Italian food."
            ),
            "source": "unrelated.md",
            "page": 1,
            "chunk_id": "unrelated_001",
            "has_pii": False
        }
    ]

    embedded_chunks = embedder.embed_chunks(chunks)

    print("[PASS] FastEmbed document embeddings")

    expected_ids = [
        store._generate_vector_id(chunk)
        for chunk in embedded_chunks
    ]

    try:

        vector_ids = store.insert_chunks(
            embedded_chunks
        )

        assert len(vector_ids) == 3

        wait_until(
            lambda: store.get_namespace_count() == 3
        )

        print("[PASS] Vector indexing")

        # Repeated ingestion should not create duplicates.
        repeated_ids = store.insert_chunks(
            embedded_chunks
        )

        assert vector_ids == repeated_ids

        wait_until(
            lambda: store.get_namespace_count() == 3
        )

        print("[PASS] Deterministic vector IDs")

        query = (
            "What forecasting experience "
            "does Himanshu have?"
        )

        query_embedding = embedder.embed_query(query)

        results = store.search(
            query_embedding=query_embedding.tolist(),
            top_k=3
        )

        assert len(results) == 3

        print("\nSearch results:")

        for rank, result in enumerate(
            results,
            start=1
        ):
            print(
                f"{rank}. "
                f"Score: {result['score']:.4f} | "
                f"Source: {result['source']} | "
                f"{result['text']}"
            )

        scores = {
            result["source"]: result["score"]
            for result in results
        }

        assert (
            scores["work_experience.md"]
            > scores["unrelated.md"]
        )

        print("\n[PASS] Semantic retrieval")

        filtered_results = store.search(
            query_embedding=query_embedding.tolist(),
            top_k=3,
            metadata_filter={
                "source": {
                    "$eq": "work_experience.md"
                }
            }
        )

        assert len(filtered_results) == 1

        assert (
            filtered_results[0]["source"]
            == "work_experience.md"
        )

        print("[PASS] Metadata filtering")

        try:

            store.search(
                query_embedding=[1.0, 2.0],
                top_k=3
            )

        except ValueError:

            print("[PASS] Invalid dimension handling")

        else:

            raise AssertionError(
                "Invalid vector dimension accepted."
            )

        pii_chunk = {
            **embedded_chunks[0],
            "has_pii": True
        }

        try:

            store.insert_chunks([pii_chunk])

        except ValueError:

            print("[PASS] PII indexing protection")

        else:

            raise AssertionError(
                "PII chunk was accepted."
            )

    finally:

        store.delete_vectors(expected_ids)

        wait_until(
            lambda: store.get_namespace_count() == 0
        )

        print("[PASS] Test data cleanup")

    print("\nAll vector store integration tests passed.")


if __name__ == "__main__":
    main()
