
import os
import json
import hashlib
import logging
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

logger = logging.getLogger(__name__)


class VectorStore:
    """Manage Pinecone vector storage and retrieval."""

    def __init__(
        self,
        namespace: Optional[str] = None
    ):
        self.api_key = os.getenv("PINECONE_API_KEY")

        self.index_name = os.getenv(
            "PINECONE_INDEX_NAME",
            "ask-himanshu-local"
        )

        self.namespace = namespace or os.getenv(
            "PINECONE_NAMESPACE",
            "portfolio-v1"
        )

        self.vector_size = int(
            os.getenv("EMBEDDING_DIMENSION", "384")
        )

        self.batch_size = int(
            os.getenv("PINECONE_BATCH_SIZE", "100")
        )

        self.default_top_k = int(
            os.getenv("RAG_TOP_K", "5")
        )

        if not self.api_key:
            raise ValueError(
                "PINECONE_API_KEY is missing."
            )

        if not 1 <= self.batch_size <= 1000:
            raise ValueError("Invalid batch size.")

        if self.vector_size <= 0 or self.default_top_k <= 0:
            raise ValueError("Invalid vector configuration.")

        self.client = Pinecone(api_key=self.api_key)

        description = self.client.describe_index(
            self.index_name
        )

        if description.dimension != self.vector_size:
            raise ValueError(
                f"Index dimension: {description.dimension}, "
                f"expected: {self.vector_size}"
            )

        if description.metric != "cosine":
            raise ValueError(
                "Pinecone index must use cosine similarity."
            )

        self.index = self.client.Index(
            host=description.host
        )

        logger.info(
            "Connected to Pinecone | Index: %s | Namespace: %s",
            self.index_name,
            self.namespace
        )

    @staticmethod
    def _generate_vector_id(chunk: dict) -> str:
        """Generate a deterministic ID from chunk content."""

        identity = {
            "source": str(chunk["source"]),
            "page": chunk.get("page", 0),
            "chunk_id": str(chunk["chunk_id"]),
            "text": chunk["text"]
        }

        content = json.dumps(
            identity,
            sort_keys=True,
            ensure_ascii=False
        )

        return hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

    def _validate_vector(self, vector) -> list[float]:
        """Validate vector dimensions and numerical values."""

        vector = np.asarray(
            vector,
            dtype=np.float32
        )

        if vector.shape != (self.vector_size,):
            raise ValueError(
                f"Expected dimension {self.vector_size}, "
                f"received shape {vector.shape}."
            )

        if not np.isfinite(vector).all():
            raise ValueError(
                "Vector contains invalid numerical values."
            )

        if np.linalg.norm(vector) == 0:
            raise ValueError("Zero vectors are not allowed.")

        return vector.tolist()

    def _prepare_record(self, chunk: dict) -> dict:
        """Convert a document chunk into a Pinecone record."""

        required_fields = {
            "text",
            "source",
            "chunk_id",
            "embedding",
            "has_pii"
        }

        missing = required_fields - chunk.keys()

        if missing:
            raise ValueError(
                f"Missing chunk fields: {sorted(missing)}"
            )

        if not isinstance(chunk["text"], str):
            raise TypeError("Chunk text must be a string.")

        if not chunk["text"].strip():
            raise ValueError("Chunk text cannot be empty.")

        if not isinstance(chunk["has_pii"], bool):
            raise TypeError("has_pii must be a boolean.")

        if chunk["has_pii"]:
            raise ValueError(
                "Chunks containing PII must be sanitized "
                "before indexing."
            )

        metadata = {
            "text": chunk["text"],
            "source": str(chunk["source"]),
            "page": int(chunk.get("page") or 0),
            "chunk_id": str(chunk["chunk_id"]),
            "has_pii": False,
            "section": str(chunk.get("section", "Overview")),
            "token_count": int(chunk.get("token_count", 0)),
            "document_type": str(chunk.get("document_type", "")),
            "word_count": int(
                chunk.get(
                    "word_count",
                    len(chunk["text"].split())
                )
            ),
            "embedding_model": os.getenv(
                "EMBEDDING_MODEL",
                "BAAI/bge-small-en-v1.5"
            )
        }

        metadata_size = len(
            json.dumps(
                metadata,
                ensure_ascii=False
            ).encode("utf-8")
        )

        if metadata_size > 40 * 1024:
            raise ValueError("Chunk metadata exceeds 40 KB.")

        return {
            "id": self._generate_vector_id(chunk),
            "values": self._validate_vector(
                chunk["embedding"]
            ),
            "metadata": metadata
        }

    def create_collection(self) -> None:
        """
        Compatibility method for the existing ingestion script.

        Pinecone index creation is handled separately.
        Namespaces are created automatically during upsert.
        """

        logger.info(
            "Index '%s' is available.",
            self.index_name
        )

    def insert_chunks(self, chunks: list[dict]) -> list[str]:
        """Insert or update document vectors in batches."""

        if not chunks:
            logger.warning("No chunks supplied for indexing.")
            return []

        records = [
            self._prepare_record(chunk)
            for chunk in chunks
        ]

        # Remove duplicate records within the current batch.
        records = list({
            record["id"]: record
            for record in records
        }.values())

        total = len(records)

        for start in range(0, total, self.batch_size):

            batch = records[
                start:start + self.batch_size
            ]

            response = self.index.upsert(
                vectors=batch,
                namespace=self.namespace
            )

            if response.upserted_count != len(batch):
                raise RuntimeError(
                    "Pinecone upsert count mismatch."
                )

            logger.info(
                "Indexed %d/%d vectors",
                min(start + len(batch), total),
                total
            )

        return [
            record["id"]
            for record in records
        ]

    def search(
        self,
        query_embedding: list[float],
        top_k: Optional[int] = None,
        metadata_filter: Optional[dict] = None
    ) -> list[dict]:
        """Retrieve semantically relevant document chunks."""

        vector = self._validate_vector(
            query_embedding
        )

        top_k = (
            self.default_top_k
            if top_k is None
            else top_k
        )

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        # Always exclude records flagged as containing PII.
        safe_filter = {
            "has_pii": {"$eq": False}
        }

        if metadata_filter:
            safe_filter = {
                "$and": [
                    safe_filter,
                    metadata_filter
                ]
            }

        response = self.index.query(
            namespace=self.namespace,
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            include_values=False,
            filter=safe_filter
        )

        retrieved_chunks = []

        for match in response.matches:

            metadata = match.metadata or {}

            retrieved_chunks.append({
                "id": match.id,
                "text": metadata.get("text", ""),
                "source": metadata.get("source", ""),
                "page": int(metadata.get("page", 0)),
                "chunk_id": metadata.get("chunk_id", ""),
                "score": float(match.score),
                "has_pii": metadata.get("has_pii", False),
                "section": metadata.get("section", "Overview"),
                "token_count": int(metadata.get("token_count", 0)),
                "document_type": metadata.get("document_type", ""),
                "word_count": int(
                    metadata.get("word_count", 0)
                )
            })

        return retrieved_chunks

    def get_index_stats(self):
        """Return statistics for the complete Pinecone index."""

        return self.index.describe_index_stats()

    def get_namespace_count(self) -> int:
        """Return the vector count for the current namespace."""

        stats = self.get_index_stats()

        namespace_stats = stats.namespaces.get(
            self.namespace
        )

        if namespace_stats is None:
            return 0

        return int(namespace_stats.vector_count)

    def delete_vectors(self, vector_ids: list[str]) -> None:
        """Delete specific vectors from the current namespace."""

        if not vector_ids:
            return

        for start in range(0, len(vector_ids), 1000):

            self.index.delete(
                ids=vector_ids[start:start + 1000],
                namespace=self.namespace
            )

        logger.info(
            "Requested deletion of %d vectors.",
            len(vector_ids)
        )
