
import os
import re
import logging
import unicodedata
from pathlib import Path
from typing import Optional

import pdfplumber
from docx import Document
from dotenv import load_dotenv
from tokenizers import Tokenizer

from src.privacy_filter import PrivacyFilter

load_dotenv()

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Extract, sanitize and chunk professional documents."""

    SUPPORTED_EXTENSIONS = {
        ".pdf",
        ".md",
        ".txt",
        ".docx"
    }

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        raw_dir: Optional[str] = None
    ):

        self.chunk_size = (
            chunk_size if chunk_size is not None
            else int(os.getenv("CHUNK_SIZE", "350"))
        )

        self.chunk_overlap = (
            chunk_overlap if chunk_overlap is not None
            else int(os.getenv("CHUNK_OVERLAP", "50"))
        )

        self.raw_dir = Path(
            raw_dir or os.getenv("DATA_RAW_DIR", "data/raw")
        ).resolve()

        self.tokenizer_model = os.getenv(
            "TOKENIZER_MODEL",
            "BAAI/bge-small-en-v1.5"
        )

        if not 0 < self.chunk_size <= 510:
            raise ValueError("Chunk size must be between 1 and 510.")

        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Invalid chunk overlap.")

        self.tokenizer = Tokenizer.from_pretrained(
            self.tokenizer_model
        )

        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

        self.privacy = PrivacyFilter()

    def discover_documents(self) -> list[Path]:
        """Recursively discover supported documents."""

        if not self.raw_dir.is_dir():
            raise FileNotFoundError(self.raw_dir)

        return sorted(
            path for path in self.raw_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
            and not path.name.startswith(("~$", "."))
        )

    @staticmethod
    def clean_text(text: str) -> str:
        """Clean text without destroying technical information."""

        text = unicodedata.normalize("NFC", text)

        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        text = re.sub(
            r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
            "",
            text
        )

        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def count_tokens(self, text: str) -> int:
        """Count tokens using the embedding model tokenizer."""

        return len(
            self.tokenizer.encode(
                text,
                add_special_tokens=False
            ).ids
        )

    def extract_text_from_pdf(
        self,
        pdf_path: str
    ) -> dict[int, str]:
        """Extract text page by page."""

        pages = {}

        with pdfplumber.open(pdf_path) as pdf:

            for page_number, page in enumerate(
                pdf.pages,
                start=1
            ):

                text = page.extract_text() or ""

                if text.strip():
                    pages[page_number] = text
                else:
                    logger.warning(
                        "No extractable text: %s, page %d",
                        Path(pdf_path).name,
                        page_number
                    )

        if not pages:
            raise ValueError(
                f"No extractable PDF text: {pdf_path}"
            )

        return pages

    @staticmethod
    def extract_text_from_docx(path: Path) -> str:
        """Extract paragraphs and tables from Word documents."""

        document = Document(str(path))

        parts = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        for table in document.tables:

            for row in table.rows:

                parts.append(
                    " | ".join(
                        cell.text
                        for cell in row.cells
                    )
                )

        return "\n\n".join(parts)

    @staticmethod
    def extract_markdown_sections(
        text: str
    ) -> list[tuple[str, str]]:
        """Split Markdown using ATX headings."""

        sections = []
        headings = {}
        current_lines = []
        current_section = "Overview"
        in_fence = False

        for line in text.splitlines():

            if re.match(r"^\s*(?:```|~~~)", line):
                in_fence = not in_fence
                current_lines.append(line)
                continue

            match = (
                re.match(r"^\s*(#{1,6})\s+(.+)$", line)
                if not in_fence else None
            )

            if match:

                body = "\n".join(current_lines).strip()

                if body:
                    sections.append(
                        (current_section, body)
                    )

                level = len(match.group(1))
                heading = match.group(2).strip()

                headings = {
                    key: value
                    for key, value in headings.items()
                    if key < level
                }

                headings[level] = heading

                current_section = " > ".join(
                    headings[key]
                    for key in sorted(headings)
                )

                current_lines = []

            else:
                current_lines.append(line)

        body = "\n".join(current_lines).strip()

        if body:
            sections.append((current_section, body))

        return sections

    def chunk_text(
        self,
        text: str,
        source: str,
        page: int = 0,
        section: str = "Overview",
        section_id: int = 0
    ) -> list[dict]:
        """Create overlapping token-aware chunks."""

        text = self.clean_text(
            self.privacy.sanitize_document(text)
        )

        section = self.privacy.sanitize_document(section)

        if not text:
            return []

        # Include section context in every embedding.
        prefix = (
            f"Section: {section}\n\n"
            if section != "Overview" else ""
        )

        # Reserve a small margin for tokenizer boundaries.
        available_tokens = (
            self.chunk_size
            - self.count_tokens(prefix)
            - 4
        )

        if available_tokens <= self.chunk_overlap:
            raise ValueError(
                f"Section heading too long: {source}"
            )

        encoded = self.tokenizer.encode(
            text,
            add_special_tokens=False
        )

        offsets = encoded.offsets
        chunks = []
        start = 0

        while start < len(offsets):

            end = min(
                start + available_tokens,
                len(offsets)
            )

            # Slice original text to preserve capitalization,
            # punctuation and formatting.
            while end > start:

                char_start = offsets[start][0]
                char_end = offsets[end - 1][1]

                body = text[char_start:char_end].strip()

                chunk_text = prefix + body

                token_count = self.count_tokens(chunk_text)

                if token_count <= self.chunk_size:
                    break

                end -= 1

            if end <= start:
                raise ValueError(
                    f"Unable to create valid chunk: {source}"
                )

            if body:

                has_pii = (
                    self.privacy.contains_restricted_pii(
                        chunk_text
                    )
                )

                if has_pii:
                    raise ValueError(
                        f"Restricted PII remains in {source}"
                    )

                chunks.append({
                    "text": chunk_text,
                    "source": source,
                    "page": int(page),
                    "section": section,
                    "chunk_id": (
                        f"{source}:"
                        f"{page}:"
                        f"{section_id}:"
                        f"{start}"
                    ),
                    "word_count": len(chunk_text.split()),
                    "token_count": token_count,
                    "has_pii": False,
                    "document_type": (
                        Path(source).suffix.lower().lstrip(".")
                    )
                })

            if end >= len(offsets):
                break

            start = max(
                start + 1,
                end - self.chunk_overlap
            )

        return chunks

    def process_document(
        self,
        file_path: str
    ) -> list[dict]:
        """Process a supported document."""

        path = Path(file_path).resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported document format: {extension}"
            )

        try:
            source = path.relative_to(
                self.raw_dir
            ).as_posix()
        except ValueError:
            source = path.name

        if self.privacy.contains_restricted_pii(source):
            raise ValueError(
                "Rename document to remove restricted PII."
            )

        logger.info("Processing: %s", source)

        chunks = []

        if extension == ".pdf":

            pages = self.extract_text_from_pdf(str(path))

            for page, text in pages.items():

                chunks.extend(
                    self.chunk_text(
                        text=text,
                        source=source,
                        page=page
                    )
                )

        elif extension == ".md":

            text = path.read_text(encoding="utf-8-sig")

            text = self.privacy.sanitize_document(text)

            sections = self.extract_markdown_sections(text)

            for section_id, (heading, body) in enumerate(
                sections
            ):

                chunks.extend(
                    self.chunk_text(
                        text=body,
                        source=source,
                        section=heading,
                        section_id=section_id
                    )
                )

        else:

            if extension == ".docx":
                text = self.extract_text_from_docx(path)
            else:
                text = path.read_text(encoding="utf-8-sig")

            chunks.extend(
                self.chunk_text(
                    text=text,
                    source=source
                )
            )

        if not chunks:
            raise ValueError(
                f"No usable chunks extracted from {source}"
            )

        logger.info(
            "Created %d chunks from %s",
            len(chunks),
            source
        )

        return chunks

    def process_all_documents(self) -> list[dict]:
        """Process every supported knowledge document."""

        documents = self.discover_documents()

        if not documents:
            raise ValueError("No supported documents found.")

        all_chunks = []

        for path in documents:

            all_chunks.extend(
                self.process_document(str(path))
            )

        return all_chunks
