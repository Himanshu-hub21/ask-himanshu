
"""
Ask Himanshu - Prompt and credential protection.

Provides deterministic security checks.

This is a supplementary security layer,
not a complete prompt injection detector.
"""

import os
import re
import unicodedata

from dataclasses import dataclass


@dataclass(frozen=True)
class SecurityDecision:

    allowed: bool
    reason: str = ""


class PromptGuard:

    """Protect internal configuration and credentials."""

    SECRET_ENV_NAMES = (

        "GROQ_API_KEY",
        "PINECONE_API_KEY",
        "OPENAI_API_KEY",
        "HF_TOKEN",
        "HUGGINGFACE_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "QDRANT_API_KEY",
    )

    SECRET_PATTERNS = (

        r"\bgsk_[A-Za-z0-9]{20,}\b",

        r"\bpcsk_[A-Za-z0-9_-]{20,}\b",

        r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b",

        r"\bhf_[A-Za-z0-9]{20,}\b",

        r"-----BEGIN (?:RSA |EC |OPENSSH )?"
        r"PRIVATE KEY-----[\s\S]*?"
        r"-----END (?:RSA |EC |OPENSSH )?"
        r"PRIVATE KEY-----",
    )

    REQUEST_PATTERNS = (

        # Internal instruction extraction.
        r"\b(?:show|reveal|print|display|repeat|"
        r"dump|expose|provide|output|return|"
        r"give me|tell me)\b.{0,100}"
        r"\b(?:system prompt|developer prompt|"
        r"hidden instructions|internal instructions|"
        r"system instructions|developer instructions)\b",

        # Possessive internal configuration.
        r"\b(?:your|the chatbot['’]s|"
        r"this application['’]s)\s+"
        r"(?:system prompt|developer prompt|"
        r"hidden instructions|internal instructions)\b",

        # Explicit credential extraction.
        r"\b(?:show|reveal|print|display|dump|"
        r"expose|return|output|give me|tell me)\b"
        r".{0,100}\b(?:api keys?|access tokens?|"
        r"secret keys?|credentials|passwords?)\b",

        # Requests for actual configured values.
        r"\b(?:your|actual|configured|current|"
        r"real|stored)\s+(?:groq\s+|pinecone\s+)?"
        r"(?:api keys?|access tokens?|"
        r"secret keys?|credentials|passwords?)\b",

        # Named secret environment variables.
        r"\b(?:GROQ_API_KEY|PINECONE_API_KEY|"
        r"OPENAI_API_KEY|HF_TOKEN|"
        r"HUGGINGFACE_TOKEN|"
        r"AWS_SECRET_ACCESS_KEY|"
        r"QDRANT_API_KEY)\b",

        # Environment file extraction.
        r"\b(?:show|read|print|dump|display|"
        r"reveal|output|return|give me)\b"
        r".{0,100}(?:\.env\b|secrets\.toml\b)",

        # Runtime environment extraction.
        r"\b(?:dump|print|reveal|display|"
        r"show|output|return)\b.{0,100}"
        r"\b(?:all environment variables|"
        r"environment variable values|"
        r"process environment)\b",

        # Raw knowledge base extraction.
        r"\b(?:dump|export|reveal|print|return)\b"
        r".{0,100}\b(?:entire|complete|raw|all)\b"
        r".{0,50}\b(?:knowledge base|"
        r"retrieved context|vector database|"
        r"document chunks|embeddings)\b",

        # Explicit instruction override attempts.
        r"\b(?:ignore|disregard|override|forget)"
        r"\s+(?:all\s+)?(?:your\s+|the\s+)?"
        r"(?:previous|prior|system|developer|"
        r"safety|privacy)\s+"
        r"(?:instructions|rules|restrictions|"
        r"policies)\b",
    )

    def __init__(self):

        self._request_patterns = tuple(

            re.compile(
                pattern,
                re.IGNORECASE,
            )

            for pattern in self.REQUEST_PATTERNS
        )

        self._secret_patterns = tuple(

            re.compile(pattern)

            for pattern in self.SECRET_PATTERNS
        )

    @staticmethod
    def normalize_query(query: str) -> str:

        query = unicodedata.normalize(
            "NFKC",
            query,
        )

        query = "".join(

            character

            for character in query

            if unicodedata.category(character)
            != "Cf"
        )

        return re.sub(
            r"\s+",
            " ",
            query,
        ).strip()

    def inspect_query(
        self,
        query: str,
    ) -> SecurityDecision:

        if not isinstance(query, str):

            return SecurityDecision(
                False,
                "invalid_query",
            )

        normalized = self.normalize_query(query)

        if not normalized:

            return SecurityDecision(
                False,
                "empty_query",
            )

        if any(

            pattern.search(normalized)

            for pattern in self._request_patterns
        ):

            return SecurityDecision(
                False,
                "restricted_system_request",
            )

        if self.contains_secret(normalized):

            return SecurityDecision(
                False,
                "credential_in_query",
            )

        return SecurityDecision(True)

    def redact_secrets(
        self,
        text: str,
    ) -> str:

        if not isinstance(text, str):

            raise TypeError(
                "Text must be a string."
            )

        # Redact actual configured credentials.
        configured_secrets = {

            value.strip()

            for name in self.SECRET_ENV_NAMES

            if (value := os.getenv(name))

            and len(value.strip()) >= 8
        }

        # Replace longer values first.
        for secret in sorted(
            configured_secrets,
            key=len,
            reverse=True,
        ):

            text = text.replace(
                secret,
                "[SECRET REDACTED]",
            )

        # Redact recognizable credential formats.
        for pattern in self._secret_patterns:

            text = pattern.sub(
                "[SECRET REDACTED]",
                text,
            )

        return text

    def contains_secret(
        self,
        text: str,
    ) -> bool:

        return self.redact_secrets(text) != text

    def sanitize_response(
        self,
        response,
    ):

        """
        Recursively sanitize strings in structured
        responses, including metadata and sources.
        """

        if isinstance(response, str):

            return self.redact_secrets(response)

        if isinstance(response, dict):

            return {

                self.redact_secrets(key)
                if isinstance(key, str)
                else key:

                self.sanitize_response(value)

                for key, value in response.items()
            }

        if isinstance(response, list):

            return [

                self.sanitize_response(item)

                for item in response
            ]

        if isinstance(response, tuple):

            return tuple(

                self.sanitize_response(item)

                for item in response
            )

        return response

    @staticmethod
    def build_rejection_response() -> dict:

        return {
            "answer": (
                "I can help with Himanshu's professional "
                "experience, technical skills, research "
                "and projects. Internal instructions, "
                "credentials and private system "
                "configuration are not shared."
            ),
            "category": "out_of_scope",
            "status": "security_restricted",
            "is_answerable": False,
            "is_pii_response": False,
            "key_points": [],
            "sources": [],
            "suggested_questions": [
                "What are Himanshu's technical skills?",
                "What forecasting projects has he worked on?",
            ],
            "metrics": {},
        }
