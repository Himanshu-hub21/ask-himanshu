
"""
Ask Himanshu - Privacy protection.

Responsibilities:
- Detect restricted personal information requests.
- Redirect private inquiries to professional email.
- Sanitize documents before embedding.
- Sanitize generated responses.
- Preserve legitimate professional content.
"""

import os
import re
import unicodedata

from dotenv import load_dotenv

load_dotenv()


class PrivacyFilter:

    """Protect restricted personal information."""

    def __init__(self):

        self.owner_email = os.getenv(
            "OWNER_EMAIL",
            "hsramteke21@gmail.com"
        )

        # ==================================================
        # Phone number detection
        # ==================================================

        self.phone_patterns = [

            # Indian mobile numbers.
            r"(?<!\d)(?:(?:\+91|0091|0)[\s.-]*)?"
            r"[6-9](?:[\s.-]*\d){9}(?!\d)",

            # International phone numbers.
            r"(?<!\w)\+\d{1,3}"
            r"(?:[\s.-]*\d){7,12}(?!\d)",

            # Formatted US-style numbers.
            r"(?<!\d)(?:\(\d{3}\)|\d{3})"
            r"[\s.-]+\d{3}[\s.-]+\d{4}(?!\d)",
        ]

        # ==================================================
        # Email detection
        # ==================================================

        self.email_pattern = (
            r"\b[A-Za-z0-9._%+-]+"
            r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        )

        # ==================================================
        # Identity information
        # ==================================================

        self.identity_patterns = [

            # Aadhaar-like numbers.
            r"(?<!\d)\d{4}[ -]?"
            r"\d{4}[ -]?\d{4}(?!\d)",

            # PAN-like identifiers.
            r"\b[A-Z]{5}\d{4}[A-Z]\b",
        ]

        # ==================================================
        # Labelled private fields
        # ==================================================

        self.private_field_pattern = (
            r"(?im)^[ \t]*(?:"
            r"home address|residential address|"
            r"permanent address|personal address|"
            r"date of birth|dob|"
            r"passport number|aadhaar number|"
            r"aadhar number|pan number"
            r")[ \t]*:[ \t]*[^\r\n]*$"
        )

        # ==================================================
        # Restricted request detection
        # ==================================================

        self.pii_request_patterns = [

            # Explicit contact number requests.
            r"\b(?:phone|mobile|telephone|cell"
            r"(?:[ -]?phone)?|whatsapp|"
            r"personal contact|contact)"
            r"[\s-]+(?:number|no\.?|digits)\b",

            # Possessive contact requests.
            # Examples: his mobile, your phone.
            # Exclude legitimate technical phrases.
            r"\b(?:his|your|himanshu['’]s|"
            r"himanshu’s)\s+"
            r"(?:personal\s+|private\s+)?"
            r"(?:phone|mobile|telephone|whatsapp)"
            r"\b(?![\s-]+(?:"
            r"app(?:lication)?s?|"
            r"analytics|development|"
            r"software|platform|project|"
            r"technology|device|interface|"
            r"system|experience|skills|"
            r"data|dashboard|model"
            r")\b)",

            # Private contact details.
            r"\b(?:personal|private)\s+"
            r"contact(?:\s+(?:details|information))?\b",

            # Direct contact through phone or WhatsApp.
            r"\b(?:call|ring|text|whatsapp)\s+"
            r"(?:him|himanshu|you)\b",

            # Private addresses.
            r"\b(?:home|residential|permanent|"
            r"personal|exact|street|private)"
            r"\s+address\b",

            # Residential location.
            r"\bwhere\s+does\s+"
            r"(?:he|himanshu)\s+live\b",

            r"\bwhere\s+do\s+you\s+live\b",

            # Identity documents.
            r"\b(?:aadhaar|aadhar|passport number|"
            r"pan number|ssn|social security number)\b",

            # Private personal information.
            r"\b(?:date of birth|dob|"
            r"personal email|private email|"
            r"birth date|birthdate)\b",
        ]

        self._compiled_request_patterns = [

            re.compile(
                pattern,
                re.IGNORECASE,
            )

            for pattern in self.pii_request_patterns
        ]

    @staticmethod
    def normalize_query(query: str) -> str:

        """
        Normalize common Unicode variations.

        This improves detection of basic
        formatting-based bypass attempts.
        """

        query = unicodedata.normalize(
            "NFKC",
            query,
        )

        # Remove invisible formatting characters.
        query = "".join(
            character
            for character in query
            if unicodedata.category(character) != "Cf"
        )

        # Normalize whitespace.
        query = re.sub(
            r"\s+",
            " ",
            query,
        )

        return query.strip()

    def is_pii_request(
        self,
        query: str,
    ) -> bool:

        """Identify requests for restricted PII."""

        if not isinstance(query, str):

            return False

        query = self.normalize_query(query)

        if not query:

            return False

        return any(

            pattern.search(query)

            for pattern in
            self._compiled_request_patterns
        )

    def handle_pii_request(
        self,
        query: str,
    ) -> str:

        """Redirect private contact requests."""

        return (
            "Private personal information is not shared. "
            "For professional inquiries, please contact "
            f"Himanshu at **{self.owner_email}**."
        )

    def redact_pii_from_text(
        self,
        text: str,
    ) -> str:

        """Remove detectable restricted information."""

        if not isinstance(text, str):

            raise TypeError(
                "Text must be a string."
            )

        # Remove labelled private fields.
        text = re.sub(
            self.private_field_pattern,
            "[PRIVATE INFORMATION REDACTED]",
            text,
        )

        # Remove phone numbers.
        for pattern in self.phone_patterns:

            text = re.sub(
                pattern,
                "[PHONE REDACTED]",
                text,
            )

        # Remove identity numbers.
        for pattern in self.identity_patterns:

            text = re.sub(
                pattern,
                "[IDENTIFIER REDACTED]",
                text,
                flags=re.IGNORECASE,
            )

        # Preserve only the approved email.
        def replace_email(match):

            email = match.group(0)

            if (
                email.lower()
                == self.owner_email.lower()
            ):

                return email

            return "[EMAIL REDACTED]"

        text = re.sub(
            self.email_pattern,
            replace_email,
            text,
        )

        return text

    def contains_restricted_pii(
        self,
        text: str,
    ) -> bool:

        """Check for detectable restricted PII."""

        return (
            self.redact_pii_from_text(text)
            != text
        )

    def sanitize_document(
        self,
        text: str,
    ) -> str:

        """Sanitize documents before embedding."""

        return self.redact_pii_from_text(text)
