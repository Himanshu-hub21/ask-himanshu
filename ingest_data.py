
import os
import json
import time
import argparse
import hashlib
import logging

from datetime import datetime, timezone
from pathlib import Path
from collections import Counter

from dotenv import load_dotenv

from src.data_processing import DocumentProcessor
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def calculate_file_hash(path: Path) -> str:
    """Generate a SHA-256 fingerprint for a document."""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def save_json(path: Path, data) -> None:
    """Save JSON using an atomic file replacement."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

    temporary_path.replace(path)


def verify_indexing(
    store: VectorStore,
    expected_ids: list[str],
    timeout: int = 120
) -> None:
    """Verify expected vectors after eventual consistency."""

    expected_count = len(expected_ids)

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        actual_count = store.get_namespace_count()

        if actual_count == expected_count:

            fetched_ids = set()

            for start in range(
                0,
                expected_count,
                100
            ):

                batch = expected_ids[
                    start:start + 100
                ]

                response = store.index.fetch(
                    ids=batch,
                    namespace=store.namespace
                )

                fetched_ids.update(
                    response.vectors.keys()
                )

            if fetched_ids == set(expected_ids):

                logger.info(
                    "Verified all %d expected vectors.",
                    expected_count
                )

                return

        logger.info(
            "Waiting for index consistency: %d/%d",
            actual_count,
            expected_count
        )

        time.sleep(3)

    raise TimeoutError(
        "Unable to verify all indexed vectors."
    )


def main():

    parser = argparse.ArgumentParser(
        description="Professional knowledge base ingestion"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Process and validate without uploading"
    )

    parser.add_argument(
        "--namespace",
        default=None,
        help="Override the configured Pinecone namespace"
    )

    args = parser.parse_args()

    pipeline_start = time.perf_counter()

    output_dir = Path(
        os.getenv(
            "DATA_PROCESSED_DIR",
            "data/processed"
        )
    )

    print("=" * 60)
    print("ASK HIMANSHU - KNOWLEDGE BASE INGESTION")
    print("=" * 60)

    # Step 1: Discover documents.

    processor = DocumentProcessor()

    documents = processor.discover_documents()

    if not documents:
        raise ValueError("No supported documents found.")

    logger.info(
        "Discovered %d documents.",
        len(documents)
    )

    document_manifest = []

    for path in documents:

        document_manifest.append({
            "source": path.relative_to(
                processor.raw_dir
            ).as_posix(),
            "sha256": calculate_file_hash(path),
            "size_bytes": path.stat().st_size
        })

    # Step 2: Process and sanitize documents.

    processing_start = time.perf_counter()

    chunks = processor.process_all_documents()

    if not chunks:
        raise ValueError("No chunks generated.")

    for chunk in chunks:

        if chunk["has_pii"]:

            raise ValueError(
                "Restricted PII detected."
            )

        if processor.privacy.contains_restricted_pii(
            chunk["text"]
        ):

            raise ValueError(
                "Restricted information remains."
            )

        if chunk["token_count"] > processor.chunk_size:

            raise ValueError(
                "Chunk exceeds configured token limit."
            )

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):

        raise ValueError(
            "Duplicate chunk IDs detected."
        )

    source_counts = Counter(
        chunk["source"]
        for chunk in chunks
    )

    for document in document_manifest:

        document["chunk_count"] = source_counts[
            document["source"]
        ]

        current_hash = calculate_file_hash(
            processor.raw_dir / document["source"]
        )

        if current_hash != document["sha256"]:

            raise RuntimeError(
                "Document changed during processing."
            )

    processing_time = (
        time.perf_counter() - processing_start
    )

    save_json(
        output_dir / "chunks_preview.json",
        chunks
    )

    logger.info(
        "Processed %d chunks in %.3f seconds.",
        len(chunks),
        processing_time
    )

    # Dry-run stops before embedding and cloud access.

    if args.dry_run:

        print("\nDRY-RUN SUMMARY")
        print("=" * 60)

        print(f"Documents: {len(documents)}")
        print(f"Chunks: {len(chunks)}")

        print(
            "Maximum tokens:",
            max(
                chunk["token_count"]
                for chunk in chunks
            )
        )

        print("Detected restricted PII: 0")
        print("Vectors uploaded: 0")

        print("\n[PASS] Dry-run completed.")

        return

    # Step 3: Connect to Pinecone.

    store = VectorStore(
        namespace=args.namespace
    )

    existing_count = store.get_namespace_count()

    expected_ids = [
        store._generate_vector_id(chunk)
        for chunk in chunks
    ]

    # Prevent stale vectors from accumulating.

    if existing_count > 0:

        if existing_count != len(expected_ids):

            raise RuntimeError(
                "Target namespace contains a different "
                "number of vectors. Use a fresh namespace "
                "for changed documents."
            )

        existing_ids = set()

        for start in range(
            0,
            len(expected_ids),
            100
        ):

            response = store.index.fetch(
                ids=expected_ids[start:start + 100],
                namespace=store.namespace
            )

            existing_ids.update(
                response.vectors.keys()
            )

        if existing_ids != set(expected_ids):

            raise RuntimeError(
                "Existing vectors differ from the "
                "current knowledge base. "
                "Use a fresh namespace."
            )

        logger.info(
            "Existing vectors match the expected IDs."
        )

    # Step 4: Generate semantic embeddings.

    embedding_start = time.perf_counter()

    embedder = EmbeddingGenerator()

    embedded_chunks = embedder.embed_chunks(
        chunks
    )

    embedding_time = (
        time.perf_counter() - embedding_start
    )

    if len(embedded_chunks) != len(chunks):

        raise RuntimeError(
            "Embedding count mismatch."
        )

    save_json(
        output_dir / "chunks_embedded.json",
        embedded_chunks
    )

    # Step 5: Upload vectors.

    indexing_start = time.perf_counter()

    vector_ids = store.insert_chunks(
        embedded_chunks
    )

    if set(vector_ids) != set(expected_ids):

        raise RuntimeError(
            "Indexed vector IDs do not match."
        )

    # Step 6: Verify uploaded vectors.

    verify_indexing(
        store,
        expected_ids
    )

    indexing_time = (
        time.perf_counter() - indexing_start
    )

    total_time = (
        time.perf_counter() - pipeline_start
    )

    # Step 7: Save ingestion manifest.

    manifest = {
        "status": "completed",
        "ingested_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "index_name": store.index_name,
        "namespace": store.namespace,

        "embedding_model": embedder.model_name,
        "embedding_dimension": embedder.dimension,

        "chunk_size": processor.chunk_size,
        "chunk_overlap": processor.chunk_overlap,

        "document_count": len(documents),
        "chunk_count": len(chunks),
        "vector_count": len(vector_ids),

        "documents": document_manifest,
        "vector_ids": vector_ids,

        "performance": {
            "processing_seconds": round(
                processing_time, 3
            ),
            "embedding_seconds": round(
                embedding_time, 3
            ),
            "indexing_and_verification_seconds": round(
                indexing_time, 3
            ),
            "total_seconds": round(
                total_time, 3
            )
        }
    }

    save_json(
        output_dir / "ingestion_manifest.json",
        manifest
    )

    # Step 8: Display summary.

    print("\n" + "=" * 60)
    print("INGESTION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Verified vectors: {len(vector_ids)}")

    print(f"Index: {store.index_name}")
    print(f"Namespace: {store.namespace}")

    print(
        f"Embedding dimension: {embedder.dimension}"
    )

    print(
        f"Processing time: {processing_time:.3f}s"
    )

    print(
        f"Embedding time: {embedding_time:.3f}s"
    )

    print(
        f"Indexing and verification: "
        f"{indexing_time:.3f}s"
    )

    print(f"Total time: {total_time:.3f}s")

    print("\n[PASS] Knowledge base indexed.")
    print("[PASS] Ingestion manifest saved.")


if __name__ == "__main__":
    main()
