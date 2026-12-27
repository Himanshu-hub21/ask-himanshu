
import os
import time
import logging
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from fastembed import TextEmbedding

load_dotenv()

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generate semantic embeddings using FastEmbed."""

    def __init__(
        self,
        model_name: Optional[str] = None
    ):
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL",
            "BAAI/bge-small-en-v1.5"
        )

        self.dimension = int(
            os.getenv("EMBEDDING_DIMENSION", "384")
        )

        self.cache_dir = os.getenv(
            "EMBEDDING_CACHE_DIR",
            ".cache/fastembed"
        )

        self.threads = int(
            os.getenv("EMBEDDING_THREADS", "2")
        )

        self.batch_size = int(
            os.getenv("EMBEDDING_BATCH_SIZE", "32")
        )

        if min(self.dimension, self.threads, self.batch_size) <= 0:
            raise ValueError(
                "Embedding configuration must be positive."
            )

        start = time.perf_counter()

        self.model = TextEmbedding(
            model_name=self.model_name,
            cache_dir=self.cache_dir,
            threads=self.threads
        )

        logger.info(
            "Loaded embedding model %s in %.3f seconds",
            self.model_name,
            time.perf_counter() - start
        )

    @staticmethod
    def _validate_text(text: str) -> str:
        """Validate input text."""

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        text = text.strip()

        if not text:
            raise ValueError("Input text cannot be empty.")

        return text

    def _validate_embedding(
        self,
        embedding: np.ndarray
    ) -> np.ndarray:
        """Validate embedding dimensions and values."""

        embedding = np.asarray(
            embedding,
            dtype=np.float32
        )

        if embedding.shape != (self.dimension,):
            raise ValueError(
                f"Expected dimension {self.dimension}, "
                f"received shape {embedding.shape}."
            )

        if not np.isfinite(embedding).all():
            raise ValueError(
                "Embedding contains invalid numerical values."
            )

        if np.linalg.norm(embedding) == 0:
            raise ValueError("Embedding is a zero vector.")

        return embedding

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:
        """Generate document embeddings in batches."""

        if not texts:
            return []

        validated_texts = [
            self._validate_text(text)
            for text in texts
        ]

        start = time.perf_counter()

        embeddings = [
            self._validate_embedding(embedding).tolist()
            for embedding in self.model.passage_embed(
                validated_texts,
                batch_size=self.batch_size
            )
        ]

        if len(embeddings) != len(validated_texts):
            raise RuntimeError("Embedding count mismatch.")

        logger.info(
            "Generated %d embeddings in %.3f seconds",
            len(embeddings),
            time.perf_counter() - start
        )

        return embeddings

    def embed_chunks(
        self,
        chunks: list[dict]
    ) -> list[dict]:
        """Generate embeddings for document chunks."""

        if not chunks:
            return []

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = self.embed_documents(texts)

        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding

        return chunks

    def embed_query(
        self,
        query: str
    ) -> np.ndarray:
        """Generate a semantic query embedding."""

        query = self._validate_text(query)

        embedding = next(
            self.model.query_embed(query)
        )

        return self._validate_embedding(embedding)

    def get_sentence_embedding_dimension(self) -> int:
        """Return the configured embedding dimension."""

        return self.dimension
