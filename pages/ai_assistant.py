
"""
Ask Himanshu — AI Assistant.

Professional knowledge assistant powered by
Retrieval-Augmented Generation (RAG).

Features:
- Session-isolated chat history
- Suggested questions
- Source attribution
- Response performance metrics
- Privacy-aware responses
- Lazy backend initialization
- User-friendly error handling
"""

import logging
import math
from pathlib import Path
from typing import Any

import streamlit as st

from src.ui.components import (
    page_header,
    metric_cards,
    format_number,
)

from src.ui.session import (
    initialize_session_state,
    append_chat_message,
    get_chat_messages,
    clear_chat_history,
)

from src.ui.services import (
    answer_professional_query,
)


logger = logging.getLogger(__name__)


# ==========================================================
# CONFIGURATION
# ==========================================================

MAX_QUERY_LENGTH = 1000

SUGGESTED_QUESTIONS = [
    "Tell me about Himanshu's professional experience.",
    "What forecasting models has Himanshu worked with?",
    "What are Himanshu's technical skills?",
    "Explain Himanshu's research projects.",
    "What did Himanshu work on at Xpressbees?",
    "What is Himanshu's current role at Aera Technology?",
    "Tell me about his machine learning projects.",
    "How can I contact Himanshu professionally?",
]


initialize_session_state()


if "assistant_pending_query" not in st.session_state:

    st.session_state["assistant_pending_query"] = None


if "assistant_show_sources" not in st.session_state:

    st.session_state["assistant_show_sources"] = True


if "assistant_show_metrics" not in st.session_state:

    st.session_state["assistant_show_metrics"] = False


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def normalize_response(response: Any) -> dict:
    """Normalize backend responses for safe UI rendering."""

    if not isinstance(response, dict):

        raise TypeError(
            "The RAG backend returned an invalid response."
        )

    answer = response.get("answer")

    if not isinstance(answer, str) or not answer.strip():

        answer = (
            "I could not generate a reliable answer "
            "to this question."
        )

    sources = response.get("sources") or []

    if not isinstance(sources, list):

        sources = []

    key_points = response.get("key_points") or []

    if not isinstance(key_points, list):

        key_points = []

    suggested_questions = (
        response.get("suggested_questions") or []
    )

    if not isinstance(suggested_questions, list):

        suggested_questions = []

    metrics = response.get("metrics") or {}

    if not isinstance(metrics, dict):

        metrics = {}

    category = response.get("category", "general")

    if hasattr(category, "value"):

        category = category.value

    return {
        "answer": answer.strip(),
        "category": str(category),
        "status": str(
            response.get("status", "unknown")
        ),
        "is_answerable": bool(
            response.get("is_answerable", False)
        ),
        "is_pii_response": bool(
            response.get("is_pii_response", False)
        ),
        "sources": [
            source
            for source in sources
            if isinstance(source, dict)
        ],
        "key_points": [
            point
            for point in key_points
            if isinstance(point, str)
            and point.strip()
        ][:5],
        "suggested_questions": [
            question.strip()
            for question in suggested_questions
            if isinstance(question, str)
            and question.strip()
            and len(question) <= MAX_QUERY_LENGTH
        ][:3],
        "metrics": metrics,
    }


def get_metric(
    metrics: dict,
    *keys: str,
) -> Any:
    """Return the first available metric."""

    for key in keys:

        value = metrics.get(key)

        if value is not None:

            return value

    return None


def format_similarity(value: Any) -> str:
    """Format cosine similarity without implying probability."""

    try:

        score = float(value)

        if not math.isfinite(score):

            return "N/A"

        return f"{score:.3f}"

    except (TypeError, ValueError, OverflowError):

        return "N/A"


def queue_question(question: str) -> None:
    """Queue a suggested question for processing."""

    if not isinstance(question, str):

        return

    question = question.strip()

    if not question:

        return

    st.session_state["assistant_pending_query"] = (
        question[:MAX_QUERY_LENGTH]
    )


def reset_conversation() -> None:
    """Reset chat state without affecting forecasting."""

    clear_chat_history()

    st.session_state["assistant_pending_query"] = None


# ==========================================================
# SOURCE ATTRIBUTION
# ==========================================================

def render_sources(sources: list[dict]) -> None:
    """Display professional knowledge source references."""

    if not sources:

        return

    with st.expander(
        f"Supporting sources ({len(sources)})",
        expanded=False,
        icon=":material/description:",
    ):

        for index, source in enumerate(
            sources,
            start=1,
        ):

            raw_source = str(
                source.get(
                    "source",
                    source.get(
                        "filename",
                        "Knowledge document",
                    ),
                )
            )

            # Avoid exposing absolute server paths.
            source_name = Path(
                raw_source.replace("\\", "/")
            ).name

            page = source.get("page")

            section = source.get("section")

            score = source.get(
                "score",
                source.get("similarity"),
            )

            with st.container(border=True):

                st.text(
                    f"{index}. {source_name}"
                )

                details = []

                if page not in (
                    None,
                    "",
                    0,
                    "0",
                ):

                    details.append(
                        f"Page: {page}"
                    )

                if section:

                    details.append(
                        f"Section: {section}"
                    )

                if score is not None:

                    details.append(
                        "Similarity: "
                        + format_similarity(score)
                    )

                if details:

                    st.caption(
                        " | ".join(details)
                    )

        st.caption(
            "Similarity measures semantic relevance "
            "between the question and retrieved text. "
            "It is not a probability that the answer "
            "is correct."
        )


# ==========================================================
# RESPONSE METRICS
# ==========================================================

def render_response_metrics(metrics: dict) -> None:
    """Display available backend performance metrics."""

    if not metrics:

        return

    total_latency = get_metric(
        metrics,
        "total_seconds",
        "total_latency_seconds",
        "total_latency",
        "total_execution_seconds",
        "execution_seconds",
        "latency_seconds",
    )

    embedding_latency = get_metric(
        metrics,
        "embedding_seconds",
        "embedding_latency_seconds",
        "embedding_latency",
    )

    retrieval_latency = get_metric(
        metrics,
        "retrieval_seconds",
        "retrieval_latency_seconds",
        "retrieval_latency",
        "search_seconds",
    )

    llm_latency = get_metric(
        metrics,
        "llm_seconds",
        "llm_latency_seconds",
        "llm_latency",
        "generation_seconds",
    )

    total_tokens = get_metric(
        metrics,
        "total_tokens",
    )

    top_similarity = get_metric(
        metrics,
        "top_similarity",
        "top_score",
        "max_similarity",
    )

    model = get_metric(
        metrics,
        "model",
        "model_name",
        "llm_model",
    )

    fallback_used = get_metric(
        metrics,
        "fallback_used",
        "used_fallback",
    )

    cards = []

    for label, value in [
        ("Total response time", total_latency),
        ("Embedding time", embedding_latency),
        ("Retrieval time", retrieval_latency),
        ("LLM generation time", llm_latency),
    ]:

        if value is not None:

            cards.append(
                {
                    "label": label,
                    "value": format_number(
                        value,
                        decimals=3,
                        suffix=" s",
                    ),
                }
            )

    if total_tokens is not None:

        cards.append(
            {
                "label": "Total tokens",
                "value": format_number(
                    total_tokens,
                    decimals=0,
                ),
            }
        )

    if top_similarity is not None:

        cards.append(
            {
                "label": "Top similarity",
                "value": format_similarity(
                    top_similarity
                ),
            }
        )

    with st.expander(
        "Response performance",
        expanded=False,
        icon=":material/monitoring:",
    ):

        if cards:

            metric_cards(
                cards,
                columns=3,
            )

        else:

            st.caption(
                "Detailed timing metrics are "
                "unavailable for this response."
            )

        if model:

            st.text(
                f"LLM: {model}"
            )

        if fallback_used is not None:

            st.caption(
                "Fallback model used: "
                + (
                    "Yes"
                    if fallback_used
                    else "No"
                )
            )


# ==========================================================
# ASSISTANT RESPONSE RENDERING
# ==========================================================

def render_assistant_response(
    response: dict,
) -> None:
    """Render an assistant answer and optional metadata."""

    answer = response.get(
        "answer",
        "No answer available.",
    )

    # Never enable unsafe HTML for generated answers.
    st.markdown(
        answer,
        unsafe_allow_html=False,
    )

    category = response.get("category")

    if category and category != "general":

        category_label = (
            str(category)
            .replace("_", " ")
            .title()
        )

        st.caption(
            f"Category: {category_label}"
        )

    if response.get("is_pii_response"):

        st.caption(
            "Privacy protection applied."
        )

    elif response.get("status") == "error":

        st.caption(
            "The request could not be completed."
        )

    elif not response.get("is_answerable", True):

        st.caption(
            "A reliable answer was not available "
            "in the professional knowledge base."
        )

    if st.session_state["assistant_show_sources"]:

        render_sources(
            response.get("sources", [])
        )

    if st.session_state["assistant_show_metrics"]:

        render_response_metrics(
            response.get("metrics", {})
        )


def render_chat_history() -> None:
    """Render messages from the current session."""

    for message in get_chat_messages():

        role = message.get("role")

        if role not in {"user", "assistant"}:

            continue

        with st.chat_message(role):

            if role == "assistant":

                metadata = message.get(
                    "metadata",
                    {},
                )

                if metadata:

                    render_assistant_response(
                        metadata
                    )

                else:

                    st.markdown(
                        message.get("content", ""),
                        unsafe_allow_html=False,
                    )

            else:

                st.text(
                    message.get("content", "")
                )


# ==========================================================
# QUERY EXECUTION
# ==========================================================

def process_query(query: str) -> None:
    """Execute one RAG query and update session history."""

    if not isinstance(query, str):

        return

    query = query.strip()

    if not query:

        return

    if len(query) > MAX_QUERY_LENGTH:

        st.warning(
            f"Please limit your question to "
            f"{MAX_QUERY_LENGTH} characters."
        )

        return

    append_chat_message(
        role="user",
        content=query,
    )

    with st.chat_message("user"):

        st.text(query)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching professional knowledge..."
            ):

                raw_response = (
                    answer_professional_query(query)
                )

                response = normalize_response(
                    raw_response
                )

        except Exception as error:

            # Avoid logging queries, API keys or
            # raw provider error messages.
            logger.error(
                "AI Assistant request failed: %s",
                type(error).__name__,
            )

            response = {
                "answer": (
                    "I am temporarily unable to access "
                    "the professional knowledge service. "
                    "Please try again shortly.\n\n"
                    "You can also explore the Professional "
                    "Portfolio page for more information."
                ),
                "category": "general",
                "status": "error",
                "is_answerable": False,
                "is_pii_response": False,
                "sources": [],
                "key_points": [],
                "suggested_questions": [],
                "metrics": {},
            }

        append_chat_message(
            role="assistant",
            content=response["answer"],
            metadata=response,
        )

        st.session_state["chat_last_response"] = (
            response
        )

        render_assistant_response(response)


# ==========================================================
# PAGE HEADER
# ==========================================================

page_header(
    title="Ask Himanshu AI",
    description=(
        "An AI-powered professional knowledge assistant "
        "built using Retrieval-Augmented Generation."
    ),
    icon="🤖",
)


st.html(
    """
    <div style="
        background: #131D2E;
        border: 1px solid #263449;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 12px;
    ">
        <div style="
            color: #60A5FA;
            font-size: 16px;
            font-weight: 600;
        ">
            Your interactive professional guide
        </div>

        <div style="
            color: #94A3B8;
            font-size: 14px;
            line-height: 1.7;
            margin-top: 8px;
        ">
            Ask questions about my professional
            experience, technical skills, machine
            learning projects, forecasting expertise,
            education and research contributions.
        </div>
    </div>
    """
)


# ==========================================================
# CHAT CONTROLS
# ==========================================================

col1, col2, col3 = st.columns([2, 2, 1])


with col1:

    st.toggle(
        "Show supporting sources",
        key="assistant_show_sources",
    )


with col2:

    st.toggle(
        "Show response metrics",
        key="assistant_show_metrics",
    )


with col3:

    st.button(
        "Clear chat",
        icon=":material/delete:",
        use_container_width=True,
        on_click=reset_conversation,
    )


st.caption(
    f"Questions asked in this session: "
    f"{st.session_state['chat_total_queries']}"
)


# ==========================================================
# ARCHITECTURE INFORMATION
# ==========================================================

with st.expander(
    "How this AI Assistant works",
    expanded=False,
    icon=":material/psychology:",
):

    metric_cards(
        [
            {
                "label": "Embedding dimensions",
                "value": "384",
            },
            {
                "label": "Vector database",
                "value": "Pinecone",
            },
            {
                "label": "Architecture",
                "value": "RAG",
            },
        ],
        columns=3,
    )

    st.markdown(
        """
**Retrieval pipeline**

1. The question is checked by the privacy filter.
2. FastEmbed generates a semantic query embedding.
3. Pinecone retrieves relevant professional documents.
4. Retrieved content is filtered by relevance.
5. The language model generates a grounded response.
6. Supporting sources and available metrics are returned.
"""
    )

    st.caption(
        "Embedding model: BAAI/bge-small-en-v1.5"
    )

    st.caption(
        "Language model inference: Groq"
    )

    st.info(
        "This assistant is designed for professional "
        "questions about Himanshu. It is not a "
        "general-purpose chatbot."
    )


st.divider()


# ==========================================================
# INITIAL SUGGESTED QUESTIONS
# ==========================================================

messages = get_chat_messages()


if not messages:

    st.subheader("Start a conversation")

    st.caption(
        "Choose a suggested question or enter your own."
    )

    for start in range(
        0,
        len(SUGGESTED_QUESTIONS),
        2,
    ):

        columns = st.columns(2)

        for offset, question in enumerate(
            SUGGESTED_QUESTIONS[start:start + 2]
        ):

            with columns[offset]:

                st.button(
                    question,
                    key=f"initial_question_{start + offset}",
                    use_container_width=True,
                    on_click=queue_question,
                    args=(question,),
                )

    st.divider()


# ==========================================================
# CHAT HISTORY
# ==========================================================

render_chat_history()


# ==========================================================
# QUERY INPUT
# ==========================================================

typed_query = st.chat_input(
    "Ask me about Himanshu...",
    max_chars=MAX_QUERY_LENGTH,
    key="assistant_chat_input",
)


pending_query = st.session_state.pop(
    "assistant_pending_query",
    None,
)


active_query = (
    typed_query
    if typed_query
    else pending_query
)


if active_query:

    process_query(active_query)

    # Refresh counters and follow-up suggestions.
    # The pending query has already been consumed.
    st.rerun()


# ==========================================================
# FOLLOW-UP SUGGESTIONS
# ==========================================================

last_response = st.session_state.get(
    "chat_last_response"
)


if isinstance(last_response, dict):

    suggestions = last_response.get(
        "suggested_questions",
        [],
    )

    if suggestions:

        st.markdown("**Explore further**")

        for index, question in enumerate(
            suggestions[:3]
        ):

            st.button(
                question,
                key=f"followup_question_{index}",
                use_container_width=True,
                on_click=queue_question,
                args=(question,),
            )


# ==========================================================
# PRIVACY AND DISCLAIMER
# ==========================================================

st.divider()

st.caption(
    "This assistant generates answers from professional "
    "knowledge documents. AI-generated responses may "
    "occasionally be incomplete or inaccurate."
)

st.caption(
    "Questions are processed through external AI and "
    "retrieval services. Please avoid entering personal, "
    "confidential or sensitive information."
)

st.caption(
    "For professional inquiries, contact "
    "hsramteke21@gmail.com."
)
