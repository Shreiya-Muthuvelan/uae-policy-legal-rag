
from pathlib import Path
import re

import pandas as pd
import pymupdf


def clean_text(text):
    """Clean extracted PDF text."""
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_useful_text(text, min_chars=100):
    """Determine whether a page contains enough meaningful text."""
    if len(text) < min_chars:
        return False

    # Count words containing at least two letters.
    words = re.findall(r"\b[A-Za-z]{2,}\b", text)

    # Reject pages dominated by page numbers, symbols, or noise.
    return len(words) >= 15


def text_extraction(
    folder_path="docs",
    metadata_df=None,
    min_text_chars=100,
):
    """
    Extract readable text from PDFs without OCR.

    Pages with insufficient text are excluded.
    Image content is not processed.
    """
    folder_path = Path(folder_path)

    if not folder_path.exists():
        raise FileNotFoundError(
            f"PDF folder not found: {folder_path}"
        )

    if metadata_df is not None:
        metadata_df = metadata_df.copy()

        if "file_name" in metadata_df.columns:
            metadata_df["file_name"] = (
                metadata_df["file_name"].astype(str).str.strip()
            )

    pdf_paths = sorted(
        path for path in folder_path.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    extracted_pages = []
    skipped_pages = []

    for pdf_path in pdf_paths:
        print(f"\nProcessing: {pdf_path.name}")

        csv_metadata = {}

        if (
            metadata_df is not None
            and "file_name" in metadata_df.columns
        ):
            matched_rows = metadata_df[
                metadata_df["file_name"] == pdf_path.name
            ]

            if not matched_rows.empty:
                csv_metadata = matched_rows.iloc[0].to_dict()

        with pymupdf.open(pdf_path) as doc:
            doc_metadata = doc.metadata or {}
            total_pages = len(doc)

            for page_index, page in enumerate(doc):
                page_number = page_index + 1

                # Extract only the text already present in the PDF.
                raw_text = page.get_text("text")
                text = clean_text(raw_text)

                if not is_useful_text(text, min_text_chars):
                    skipped_pages.append({
                        "file_name": pdf_path.name,
                        "page_number": page_number,
                        "reason": "Insufficient meaningful text",
                        "characters": len(text),
                    })

                    print(
                        f"  Skipping page {page_number}: "
                        f"only {len(text)} characters"
                    )
                    continue

                page_metadata = {
                    "file_name": pdf_path.name,
                    "page_number": page_number,
                    "total_pages": total_pages,
                    "title": doc_metadata.get("title"),
                    "extraction_method": "standard",
                    "extraction_status": "ok",
                    "extracted_text_chars": len(text),
                }

                page_metadata.update(csv_metadata)

                # Keep the actual PDF metadata accurate.
                page_metadata["file_name"] = pdf_path.name
                page_metadata["page_number"] = page_number
                page_metadata["total_pages"] = total_pages
                page_metadata["extraction_method"] = "standard"
                page_metadata["extraction_status"] = "ok"
                page_metadata["extracted_text_chars"] = len(text)

                extracted_pages.append({
                    "text": text,
                    "metadata": page_metadata,
                })

        print(f"Finished: {pdf_path.name}")

    print("\nExtraction summary")
    print("------------------")
    print(f"PDFs processed: {len(pdf_paths)}")
    print(f"Pages retained: {len(extracted_pages)}")
    print(f"Pages skipped: {len(skipped_pages)}")

    if skipped_pages:
        skipped_df = pd.DataFrame(skipped_pages)
        skipped_df.to_csv(
            "metadata/skipped_pages.csv",
            index=False,
        )
        print("Skipped-page report: metadata/skipped_pages.csv")

    return extracted_pages


if __name__ == "__main__":
    metadata_path = Path("metadata/documents.csv")

    metadata_df = (
        pd.read_csv(metadata_path)
        if metadata_path.exists()
        else None
    )

    extracted_pages = text_extraction(
        folder_path="docs",
        metadata_df=metadata_df,
    )

