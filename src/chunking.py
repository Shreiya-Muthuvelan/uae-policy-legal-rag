
import re
from collections import Counter

from langchain_text_splitters import RecursiveCharacterTextSplitter


def normalize_text(text):
    """Normalize text for repeated-header detection."""

    text = re.sub(r"\s+", " ", text.strip())
    return text.casefold()


def chunk_documents(
    extracted_pages: list,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    min_chunk_chars: int = 30,
    remove_repeated_short_pages: bool = True,
):
    """
    Convert extracted PDF pages into chunks.

    Each chunk retains the original filename and PDF page number.

    Pages with insufficient text are not automatically discarded.
    Instead, empty pages are skipped, and repeated short-page boilerplate
    can optionally be excluded.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    # Find short text patterns repeated across pages of the same PDF.
    short_page_counts = Counter()

    if remove_repeated_short_pages:
        for page in extracted_pages:
            text = page.get("text", "").strip()
            metadata = page.get("metadata", {})
            filename = metadata.get("file_name", "")

            normalized = normalize_text(text)

            if normalized and len(text) <= 120:
                short_page_counts[(filename, normalized)] += 1

    chunked_dataset = []

    skipped_empty_pages = 0
    skipped_repeated_pages = 0
    skipped_short_chunks = 0

    for page in extracted_pages:

        page_text = page.get("text", "").strip()
        page_meta = page.get("metadata", {}).copy()

        if not page_text:
            skipped_empty_pages += 1
            continue

        normalized = normalize_text(page_text)

        # Skip only repeated, short text patterns, such as a title
        # repeated across many pages. A repeated pattern is a candidate
        # for removal, not proof that it is irrelevant.
        if (
            remove_repeated_short_pages
            and len(page_text) <= 120
            and short_page_counts[
                (page_meta.get("file_name", ""), normalized)
            ] >= 3
        ):
            skipped_repeated_pages += 1
            continue

        chunks = text_splitter.split_text(page_text)

        for idx, chunk_text in enumerate(chunks):

            chunk_text = chunk_text.strip()

            if len(chunk_text) < min_chunk_chars:
                skipped_short_chunks += 1
                continue

            chunk_meta = page_meta.copy()

            chunk_meta["chunk_id"] = (
                f"{page_meta['file_name']}"
                f"_p{page_meta['page_number']}"
                f"_c{idx + 1}"
            )

            chunk_meta["chunk_index"] = idx + 1
            chunk_meta["total_chunks_in_page"] = len(chunks)
            chunk_meta["chunk_char_count"] = len(chunk_text)

            chunked_dataset.append({
                "text": chunk_text,
                "metadata": chunk_meta,
            })

    print("\nChunking summary")
    print("----------------")
    print(f"Input pages: {len(extracted_pages)}")
    print(f"Output chunks: {len(chunked_dataset)}")
    print(f"Empty pages skipped: {skipped_empty_pages}")
    print(f"Repeated short pages skipped: {skipped_repeated_pages}")
    print(f"Short chunks skipped: {skipped_short_chunks}")

    return chunked_dataset

