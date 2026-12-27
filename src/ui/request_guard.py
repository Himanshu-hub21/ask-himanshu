
"""
Public AI Assistant request protection.

Session identifiers are randomly generated.

No IP addresses or query contents are stored
by the rate limiter.
"""

import os

from threading import BoundedSemaphore
from uuid import uuid4

import streamlit as st

from src.security.rate_limiter import (
    RateLimitRule,
    RateLimitDecision,
    SlidingWindowRateLimiter,
)


SESSION_ID_KEY = "_security_session_id"


def get_positive_setting(
    name,
    default,
):

    value = int(
        os.getenv(name, str(default))
    )

    if value < 1:

        raise ValueError(
            f"{name} must be positive."
        )

    return value


@st.cache_resource(show_spinner=False)
def get_rate_limiter():

    rules = (
        RateLimitRule(
            "session_minute",
            get_positive_setting(
                "RATE_LIMIT_SESSION_MINUTE", 5
            ),
            60,
        ),
        RateLimitRule(
            "session_hour",
            get_positive_setting(
                "RATE_LIMIT_SESSION_HOUR", 30
            ),
            3600,
        ),
        RateLimitRule(
            "global_minute",
            get_positive_setting(
                "RATE_LIMIT_GLOBAL_MINUTE", 15
            ),
            60,
        ),
        RateLimitRule(
            "global_hour",
            get_positive_setting(
                "RATE_LIMIT_GLOBAL_HOUR", 100
            ),
            3600,
        ),
    )

    return SlidingWindowRateLimiter(
        rules=rules,
    )


@st.cache_resource(show_spinner=False)
def get_rag_execution_gate():

    return BoundedSemaphore(1)


def get_session_identifier():

    if SESSION_ID_KEY not in st.session_state:

        st.session_state[SESSION_ID_KEY] = (
            uuid4().hex
        )

    return st.session_state[SESSION_ID_KEY]


def authorize_query(
    query: str,
) -> RateLimitDecision:

    if not isinstance(query, str):

        return RateLimitDecision(
            allowed=False,
            reason="invalid_query",
        )

    if not query.strip():

        return RateLimitDecision(
            allowed=False,
            reason="empty_query",
        )

    max_chars = get_positive_setting(
        "RAG_MAX_QUERY_CHARS",
        1000,
    )

    if len(query) > max_chars:

        return RateLimitDecision(
            allowed=False,
            reason="query_too_long",
        )

    return get_rate_limiter().check_and_consume(
        get_session_identifier()
    )


def build_rejection_response(
    decision: RateLimitDecision,
) -> dict:

    if decision.reason == "empty_query":

        answer = "Please enter a question."

    elif decision.reason == "invalid_query":

        answer = "Please enter a valid text question."

    elif decision.reason == "query_too_long":

        answer = (
            "Your question exceeds the maximum "
            "allowed length. Please shorten it."
        )

    elif decision.reason == "server_busy":

        answer = (
            "The AI Assistant is currently "
            "processing another request. "
            "Please try again shortly."
        )

    else:

        seconds = decision.retry_after_seconds

        if seconds >= 60:

            minutes = (seconds + 59) // 60

            duration = f"{minutes} minute(s)"

        else:

            duration = f"{seconds} second(s)"

        answer = (
            "The AI Assistant has reached its "
            "temporary request limit. "
            f"Please try again in {duration}."
        )

    return {
        "answer": answer,
        "category": "general",
        "status": "rate_limited",
        "is_answerable": False,
        "is_pii_response": False,
        "key_points": [],
        "sources": [],
        "suggested_questions": [],
        "metrics": {},
    }
