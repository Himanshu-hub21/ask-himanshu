
import logging
import numpy as np

from src.embeddings import EmbeddingGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)


def main():

    generator = EmbeddingGenerator()

    assert generator.get_sentence_embedding_dimension() == 384
    print("[PASS] Model dimension")

    chunks = [
        {
            "text": "Himanshu develops demand forecasting models.",
            "source": "work_experience.md",
            "page": 1
        },
        {
            "text": "Himanshu has experience with Python and SQL.",
            "source": "technical_skills.md",
            "page": 1
        },
        {
            "text": "Pizza is a popular Italian food.",
            "source": "test_document.md",
            "page": 1
        }
    ]

    embedded_chunks = generator.embed_chunks(chunks)

    assert len(embedded_chunks) == 3

    for chunk in embedded_chunks:
        assert len(chunk["embedding"]) == 384
        assert np.isfinite(chunk["embedding"]).all()
        assert "source" in chunk
        assert "page" in chunk

    print("[PASS] Document embeddings")
    print("[PASS] Metadata preserved")

    query = "What is Himanshu's forecasting experience?"

    query_embedding = generator.embed_query(query)

    assert query_embedding.shape == (384,)

    print("[PASS] Query embedding")

    scores = []

    for chunk in embedded_chunks:

        document_embedding = np.asarray(
            chunk["embedding"]
        )

        score = float(
            np.dot(query_embedding, document_embedding)
            / (
                np.linalg.norm(query_embedding)
                * np.linalg.norm(document_embedding)
            )
        )

        scores.append(score)

        print(
            f"Similarity: {score:.4f} | "
            f"{chunk['text']}"
        )

    assert scores[0] > scores[2]

    print("[PASS] Semantic relevance")

    assert generator.embed_chunks([]) == []
    assert generator.embed_documents([]) == []

    print("[PASS] Empty document handling")

    for invalid_query in ["", "   ", None]:

        try:
            generator.embed_query(invalid_query)
        except (ValueError, TypeError):
            continue

        raise AssertionError(
            "Invalid query was not rejected."
        )

    print("[PASS] Invalid query handling")

    print("\nAll embedding service tests passed.")


if __name__ == "__main__":
    main()
