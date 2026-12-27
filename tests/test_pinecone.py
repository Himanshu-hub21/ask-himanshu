
import os
from dotenv import load_dotenv
from pinecone import Pinecone


def main():
    load_dotenv()

    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME")

    if not api_key or not index_name:
        raise ValueError("Missing Pinecone configuration.")

    # Initialize Pinecone client
    pc = Pinecone(api_key=api_key)
    print("[PASS] Pinecone client initialized")

    # Get index configuration
    description = pc.describe_index(index_name)

    print(f"Index name: {description.name}")
    print(f"Dimensions: {description.dimension}")
    print(f"Metric: {description.metric}")
    print(f"Host: {description.host}")

    assert description.dimension == 384
    assert description.metric == "cosine"

    # Connect directly to index
    index = pc.Index(host=description.host)

    # Retrieve index statistics
    stats = index.describe_index_stats()

    print("\nIndex statistics:")
    print(stats)

    print("\n[PASS] Pinecone connectivity test completed")


if __name__ == "__main__":
    main()
