import os
import re
import time
import logging

from typing import Optional

from dotenv import load_dotenv

from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.llm_handler import LLMHandler
from src.privacy_filter import PrivacyFilter
from src.security.prompt_guard import PromptGuard

load_dotenv()

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Professional RAG pipeline for Ask Himanshu.

    Features:
    - Query validation
    - Privacy protection
    - Semantic retrieval
    - Similarity threshold filtering
    - Context deduplication
    - Context budgeting
    - Structured LLM responses
    - Validated source mapping
    - Stage-level performance metrics
    """

    def __init__(self):

        self.top_k = int(
            os.getenv("RAG_TOP_K", "8")
        )

        self.min_similarity = float(
            os.getenv("RAG_MIN_SIMILARITY", "0.65")
        )

        self.context_min_similarity = float(
            os.getenv(
                "RAG_CONTEXT_MIN_SIMILARITY",
                "0.60"
            )
        )

        self.max_context_chunks = int(
            os.getenv("RAG_MAX_CONTEXT_CHUNKS", "5")
        )

        self.max_context_tokens = int(
            os.getenv("RAG_MAX_CONTEXT_TOKENS", "2000")
        )

        self.max_query_chars = int(
            os.getenv("RAG_MAX_QUERY_CHARS", "1000")
        )

        self.enable_deduplication = (
            os.getenv(
                "RAG_ENABLE_DEDUPLICATION",
                "true"
            ).lower() == "true"
        )

        self._validate_config()

        self.embedder = EmbeddingGenerator()
        self.vector_store = VectorStore()
        self.llm = LLMHandler()
        self.privacy = PrivacyFilter()
        self.prompt_guard = PromptGuard()

        logger.info(
            "RAG initialized | Top K: %d | "
            "Threshold: %.2f | Context threshold: %.2f",
            self.top_k,
            self.min_similarity,
            self.context_min_similarity
        )

    def _validate_config(self):

        if not 1 <= self.top_k <= 100:
            raise ValueError("Invalid RAG_TOP_K.")

        if not (
            -1 <= self.context_min_similarity
            <= self.min_similarity <= 1
        ):
            raise ValueError(
                "Invalid similarity thresholds."
            )

        if not 1 <= self.max_context_chunks <= self.top_k:
            raise ValueError(
                "Invalid maximum context chunks."
            )

        if self.max_context_tokens <= 0:
            raise ValueError(
                "Invalid context token budget."
            )

        if self.max_query_chars <= 0:
            raise ValueError(
                "Invalid query character limit."
            )

    @staticmethod
    def _normalize_text(text: str) -> str:

        return re.sub(
            r"\s+",
            " ",
            text.strip().lower()
        )

    @staticmethod
    def _estimate_tokens(chunk: dict) -> int:

        token_count = int(
            chunk.get("token_count") or 0
        )

        if token_count > 0:
            return token_count

        # Approximation when metadata is unavailable.
        return max(
            1,
            len(chunk["text"]) // 3
        )

    @staticmethod
    def _initialize_metrics() -> dict:

        return {
            "embedding_seconds": 0.0,
            "retrieval_seconds": 0.0,
            "context_seconds": 0.0,
            "llm_seconds": 0.0,
            "total_seconds": 0.0,
            "retrieved_chunks": 0,
            "selected_chunks": 0,
            "context_tokens_estimated": 0,
            "top_similarity": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "model": None,
            "fallback_used": False,
            "attempt_count": 0
        }

    @staticmethod
    def _build_response(
        answer: str,
        metrics: dict,
        start: float,
        category: str = "general",
        status: str = "success",
        is_answerable: bool = False,
        is_pii_response: bool = False,
        key_points: Optional[list] = None,
        sources: Optional[list] = None,
        suggested_questions: Optional[list] = None
    ) -> dict:

        metrics["total_seconds"] = round(
            time.perf_counter() - start,
            4
        )

        return {
            "answer": answer,
            "category": category,
            "status": status,
            "is_answerable": is_answerable,
            "is_pii_response": is_pii_response,
            "key_points": key_points or [],
            "sources": sources or [],
            "suggested_questions": (
                suggested_questions or []
            ),
            "metrics": metrics
        }

    def _select_context(
        self,
        retrieved_chunks: list[dict]
    ) -> tuple[list[dict], int]:

        selected = []
        seen_ids = set()
        seen_texts = set()

        estimated_tokens = 0

        ranked_chunks = sorted(
            retrieved_chunks,
            key=lambda chunk: chunk["score"],
            reverse=True
        )

        for chunk in ranked_chunks:

            if len(selected) >= self.max_context_chunks:
                break

            if chunk["score"] < self.context_min_similarity:
                continue

            if chunk.get("has_pii", True):
                continue

            text = chunk.get("text", "").strip()

            if not text:
                continue

            # Additional privacy protection before Groq.
            text = self.privacy.redact_pii_from_text(
                self.prompt_guard.redact_secrets(text)
            )

            chunk_id = chunk.get("id") or chunk.get(
                "chunk_id"
            )

            normalized = self._normalize_text(text)

            if self.enable_deduplication:

                if chunk_id and chunk_id in seen_ids:
                    continue

                if normalized in seen_texts:
                    continue

            safe_chunk = {
                **chunk,
                "text": text
            }

            # Reserve additional space for source metadata.
            metadata_overhead = max(
                40,
                len(
                    str(chunk.get("source", ""))
                    + str(chunk.get("section", ""))
                ) // 3
            )

            token_count = (
                self._estimate_tokens(safe_chunk)
                + metadata_overhead
            )

            if (
                estimated_tokens + token_count
                > self.max_context_tokens
            ):
                continue

            selected.append(safe_chunk)

            if chunk_id:
                seen_ids.add(chunk_id)

            seen_texts.add(normalized)

            estimated_tokens += token_count

        return selected, estimated_tokens

    def _build_context(
        self,
        selected_chunks: list[dict]
    ) -> tuple[str, dict]:

        context_blocks = []
        source_mapping = {}

        for index, chunk in enumerate(
            selected_chunks,
            start=1
        ):

            source_id = f"S{index}"

            source = self.privacy.redact_pii_from_text(
                self.prompt_guard.redact_secrets(str(chunk["source"]))
            )

            section = self.privacy.redact_pii_from_text(
                self.prompt_guard.redact_secrets(str(chunk.get("section", "Overview")))
            )

            page = int(chunk.get("page", 0))

            context_blocks.append(
                f"[{source_id}]\n"
                f"Document: {source}\n"
                f"Section: {section}\n"
                f"Page: {page if page > 0 else 'N/A'}\n"
                f"Content:\n{chunk['text']}"
            )

            source_mapping[source_id] = {
                "source_id": source_id,
                "source": source,
                "section": section,
                "page": page,
                "score": round(
                    float(chunk["score"]), 4
                ),
                "chunk_id": self.privacy.redact_pii_from_text(
                    self.prompt_guard.redact_secrets(str(chunk.get("chunk_id", "")))
                ),
                "document_type": chunk.get(
                    "document_type", ""
                )
            }

        return (
            "\n\n".join(context_blocks),
            source_mapping
        )

    def answer_query(
        self,
        query: str,
        top_k: Optional[int] = None
    ) -> dict:

        start = time.perf_counter()

        metrics = self._initialize_metrics()

        # 1. Validate input.

        if not isinstance(query, str) or not query.strip():

            return self._build_response(
                answer="Please enter a valid question.",
                category="general",
                status="invalid_query",
                metrics=metrics,
                start=start
            )

        query = query.strip()

        if len(query) > self.max_query_chars:

            return self._build_response(
                answer=(
                    "Please keep your question within "
                    f"{self.max_query_chars} characters."
                ),
                category="general",
                status="invalid_query",
                metrics=metrics,
                start=start
            )

        retrieval_k = (
            self.top_k
            if top_k is None
            else top_k
        )

        if not isinstance(retrieval_k, int) or not (
            1 <= retrieval_k <= 100
        ):
            raise ValueError("Invalid top_k.")

        # 2. Privacy protection.

        if self.privacy.is_pii_request(query):

            return self._build_response(
                answer=self.privacy.handle_pii_request(
                    query
                ),
                category="privacy",
                status="privacy_blocked",
                is_pii_response=True,
                metrics=metrics,
                start=start
            )

        decision = self.prompt_guard.inspect_query(query)
        if not decision.allowed:
            return self._build_response(
                answer=self.prompt_guard.build_rejection_response()["answer"],
                category="out_of_scope", status="security_restricted",
                metrics=metrics, start=start
            )

        safe_query = self.privacy.redact_pii_from_text(
            query
        )

        try:

            # 3. Generate query embedding.

            stage_start = time.perf_counter()

            query_embedding = self.embedder.embed_query(
                safe_query
            )

            metrics["embedding_seconds"] = round(
                time.perf_counter() - stage_start,
                4
            )

            # 4. Retrieve candidates from Pinecone.

            stage_start = time.perf_counter()

            retrieved_chunks = self.vector_store.search(
                query_embedding=query_embedding.tolist(),
                top_k=retrieval_k
            )

            metrics["retrieval_seconds"] = round(
                time.perf_counter() - stage_start,
                4
            )

            metrics["retrieved_chunks"] = len(
                retrieved_chunks
            )

            top_score = max(
                (
                    float(chunk["score"])
                    for chunk in retrieved_chunks
                ),
                default=None
            )

            metrics["top_similarity"] = (
                round(top_score, 4)
                if top_score is not None
                else None
            )

            # 5. Reject low-relevance queries.

            if (
                top_score is None
                or top_score < self.min_similarity
            ):

                return self._build_response(
                    answer=(
                        "I couldn't find sufficiently relevant "
                        "information in Himanshu's professional "
                        "knowledge base to answer that question."
                    ),
                    category="out_of_scope",
                    status="insufficient_context",
                    suggested_questions=[
                        "What is Himanshu's professional experience?",
                        "What are his technical skills?",
                        "Tell me about his forecasting projects."
                    ],
                    metrics=metrics,
                    start=start
                )

            # 6. Filter and construct context.

            stage_start = time.perf_counter()

            selected_chunks, estimated_tokens = (
                self._select_context(retrieved_chunks)
            )

            context, source_mapping = self._build_context(
                selected_chunks
            )

            context = self.prompt_guard.redact_secrets(context)
            source_mapping = self.prompt_guard.sanitize_response(source_mapping)

            metrics["context_seconds"] = round(
                time.perf_counter() - stage_start,
                4
            )

            metrics["selected_chunks"] = len(
                selected_chunks
            )

            metrics["context_tokens_estimated"] = (
                estimated_tokens
            )

            if not selected_chunks:

                return self._build_response(
                    answer=(
                        "I don't have sufficient professional "
                        "information to answer that question."
                    ),
                    category="out_of_scope",
                    status="insufficient_context",
                    metrics=metrics,
                    start=start
                )

            # 7. Generate structured LLM response.

            stage_start = time.perf_counter()

            result = self.llm.generate_structured_response(
                query=safe_query,
                context=context,
                allowed_source_ids=list(
                    source_mapping.keys()
                )
            )

            metrics["llm_seconds"] = round(
                time.perf_counter() - stage_start,
                4
            )

            response = result.response.model_copy(update={
                "answer": self.prompt_guard.redact_secrets(result.response.answer),
                "key_points": self.prompt_guard.sanitize_response(result.response.key_points),
                "suggested_questions": self.prompt_guard.sanitize_response(result.response.suggested_questions),
            })
            usage = result.usage

            metrics.update({
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
                "model": usage.model,
                "fallback_used": usage.fallback_used,
                "attempt_count": usage.attempt_count
            })

            # 8. Map validated citations to actual metadata.

            sources = [
                source_mapping[source_id]
                for source_id in response.source_ids
                if source_id in source_mapping
            ]

            # 9. Apply privacy protection to generated fields.

            answer = self.privacy.redact_pii_from_text(
                response.answer
            )

            key_points = [
                self.privacy.redact_pii_from_text(point)
                for point in response.key_points
            ]

            suggested_questions = [
                self.privacy.redact_pii_from_text(question)
                for question in response.suggested_questions
                if not self.privacy.is_pii_request(question)
                and self.prompt_guard.inspect_query(question).allowed
            ]

            final_response = self._build_response(
                answer=answer,
                category=response.category.value,
                status=(
                    "success"
                    if response.is_answerable
                    else "insufficient_context"
                ),
                is_answerable=response.is_answerable,
                key_points=(
                    key_points
                    if response.is_answerable
                    else []
                ),
                sources=sources,
                suggested_questions=suggested_questions,
                metrics=metrics,
                start=start
            )

            logger.info(
                "RAG completed | Status: %s | "
                "Latency: %.3fs | Tokens: %d",
                final_response["status"],
                metrics["total_seconds"],
                metrics["total_tokens"]
            )

            return self.prompt_guard.sanitize_response(final_response)

        except Exception as error:

            logger.error(
                "RAG execution failed | Error type: %s",
                type(error).__name__
            )

            return self._build_response(
                answer=(
                    "I encountered a temporary error while "
                    "processing your question. Please try again."
                ),
                category="general",
                status="error",
                metrics=metrics,
                start=start
            )
