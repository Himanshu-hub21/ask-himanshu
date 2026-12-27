
import time

import numpy as np
from fastembed import TextEmbedding


import os
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5"
)

EXPECTED_DIMENSION = int(
    os.getenv("EMBEDDING_DIMENSION", "384")
)

CACHE_DIR = os.getenv(
    "EMBEDDING_CACHE_DIR",
    ".cache/fastembed"
)

def cosine_similarity(vector_a, vector_b):
    return float(
        np.dot(vector_a, vector_b)
        / (
            np.linalg.norm(vector_a)
            * np.linalg.norm(vector_b)
        )
    )


def main():

    # 1. Initialize embedding model
    start = time.perf_counter()

    model = TextEmbedding(
    model_name=MODEL_NAME,
    cache_dir=CACHE_DIR,
    threads=2
    )

    print("[PASS] Embedding model initialized")
    print(
        f"Model initialization time: "
        f"{time.perf_counter() - start:.3f} seconds"
    )

    # 2. Sample documents
    documents = [
        "Himanshu works as a Data Scientist.",
        "He develops machine learning models.",
        "He specializes in time series forecasting.",
        "The weather is pleasant today.",
        "Pizza is a popular Italian food."
    ]

    # 3. Generate document embeddings
    start = time.perf_counter()

    embeddings = np.asarray(
        list(model.passage_embed(documents))
    )

    elapsed = time.perf_counter() - start

    print("\nEmbedding shape:", embeddings.shape)
    print(f"Total embedding time: {elapsed:.3f}s")
    print(f"Time per document: {elapsed / len(documents):.3f}s")

    assert embeddings.shape == (
        len(documents),
        EXPECTED_DIMENSION
    )

    assert np.isfinite(embeddings).all()

    print("[PASS] Embedding dimensions validated")

    # 4. Generate query embedding
    query = "What experience does Himanshu have in forecasting?"

    start = time.perf_counter()

    query_embedding = next(
        model.query_embed(query)
    )

    print(
        f"\nQuery embedding time: "
        f"{time.perf_counter() - start:.3f}s"
    )

    # 5. Calculate similarity
    scores = [
        cosine_similarity(query_embedding, embedding)
        for embedding in embeddings
    ]

    ranked_results = sorted(
        zip(documents, scores),
        key=lambda item: item[1],
        reverse=True
    )

    print(f"\nQuery: {query}")
    print("\nRanked results:")

    for rank, (document, score) in enumerate(
        ranked_results,
        start=1
    ):
        print(f"{rank}. Score: {score:.4f} | {document}")

    print("\n[PASS] Semantic similarity test completed")


if __name__ == "__main__":
    main()
