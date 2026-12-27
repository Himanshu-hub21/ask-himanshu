
import logging
import json
from collections import Counter
from pathlib import Path

from src.data_processing import DocumentProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)


def main():

    processor = DocumentProcessor()

    print("[PASS] Document processor initialized")

    documents = processor.discover_documents()

    print(f"\nDiscovered documents: {len(documents)}")

    formats = Counter(
        path.suffix.lower()
        for path in documents
    )

    for extension, count in sorted(formats.items()):

        print(f"  {extension}: {count}")

    assert documents

    print("[PASS] Recursive document discovery")

    technical_text = (
        "14.8% MAPE | R² = 0.95 | C++ | Python & SQL"
    )

    assert processor.clean_text(
        technical_text
    ) == technical_text

    print("[PASS] Technical symbols preserved")

    sample = (
        "# Work Experience\n\n"
        "Himanshu develops forecasting models.\n\n"
        "## Technical Skills\n\n"
        "Python, SQL and machine learning."
    )

    sections = processor.extract_markdown_sections(sample)

    assert len(sections) == 2

    assert sections[0][0] == "Work Experience"

    assert sections[1][0] == (
        "Work Experience > Technical Skills"
    )

    print("[PASS] Markdown section extraction")

    long_text = (
        "Himanshu develops time series forecasting models. "
        * 200
    )

    test_chunks = processor.chunk_text(
        text=long_text,
        source="test.md"
    )

    assert len(test_chunks) > 1

    assert all(
        chunk["token_count"] <= processor.chunk_size
        for chunk in test_chunks
    )

    print("[PASS] Token-aware chunking")

    print("\nProcessing actual knowledge documents...\n")

    all_chunks = processor.process_all_documents()

    assert all_chunks

    required_fields = {
        "text",
        "source",
        "page",
        "section",
        "chunk_id",
        "word_count",
        "token_count",
        "has_pii",
        "document_type"
    }

    for chunk in all_chunks:

        assert required_fields.issubset(chunk)

        assert chunk["text"].strip()

        assert chunk["token_count"] <= processor.chunk_size

        assert isinstance(chunk["page"], int)

        assert chunk["has_pii"] is False

        assert not (
            processor.privacy.contains_restricted_pii(
                chunk["text"]
            )
        )

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in all_chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))

    print("\n[PASS] Chunk metadata validation")
    print("[PASS] Unique chunk IDs")
    print("[PASS] Detectable PII validation")

    source_counts = Counter(
        chunk["source"]
        for chunk in all_chunks
    )

    print("\nCHUNKS PER DOCUMENT")
    print("=" * 60)

    for source, count in sorted(source_counts.items()):

        print(f"{count:4d} | {source}")

    token_counts = [
        chunk["token_count"]
        for chunk in all_chunks
    ]

    print("\nPROCESSING SUMMARY")
    print("=" * 60)

    print(f"Total documents: {len(documents)}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Minimum tokens: {min(token_counts)}")
    print(f"Maximum tokens: {max(token_counts)}")

    print(
        f"Average tokens: "
        f"{sum(token_counts) / len(token_counts):.2f}"
    )

    print("Chunks flagged with restricted PII: 0")

    output_dir = Path("data/processed")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / "chunks_preview.json"

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(
            all_chunks,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nPreview saved to: {output_path}")

    print("\nAll document processing tests passed.")


if __name__ == "__main__":
    main()
