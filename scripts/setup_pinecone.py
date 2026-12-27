
import os
import time

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "ask-himanshu")
DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))


def main():
    if not API_KEY:
        raise ValueError("PINECONE_API_KEY is missing.")

    pc = Pinecone(api_key=API_KEY)

    if INDEX_NAME not in pc.list_indexes().names():

        print(f"Creating index: {INDEX_NAME}")

        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        print("Index creation requested.")

    else:
        print(f"Index '{INDEX_NAME}' already exists.")

    # Wait for the index to become ready
    for _ in range(60):
        description = pc.describe_index(INDEX_NAME)

        if description.status["ready"]:
            break

        print("Waiting for index to become ready...")
        time.sleep(2)
    else:
        raise TimeoutError("Index is not ready yet.")

    assert description.dimension == DIMENSION
    assert description.metric == "cosine"

    print("\n[PASS] Pinecone index is ready.")
    print(f"Name: {description.name}")
    print(f"Dimensions: {description.dimension}")
    print(f"Metric: {description.metric}")
    print(f"Host: {description.host}")


if __name__ == "__main__":
    main()
