from pathlib import Path

import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

from .extraction import text_extraction
from .chunking import chunk_documents


def initialize_vector_store(
    chunked_dataset: list,
    db_path: str = "vector_db_test",
    collection_name: str = "legal_docs",
    model_name: str = "BAAI/bge-small-en-v1.5",
):
    """
    Build a fresh ChromaDB collection from the supplied chunks.

    This function deletes and recreates the named collection within
    the specified database directory.
    """

    client = chromadb.PersistentClient(path=db_path)

    # Ensure that this test collection is rebuilt from scratch.
    try:
        client.delete_collection(name=collection_name)
        print(f"Deleted existing collection: {collection_name}")
    except Exception:
        pass

    embedding_fn = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_name
        )
    )

    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    ids = []
    documents = []
    metadatas = []

    for item in chunked_dataset:

        text = item["text"].strip()
        meta = item["metadata"]

        if not text:
            continue

        clean_meta = {}

        for key, value in meta.items():

            if value is None:
                continue

            if isinstance(value, (str, int, float, bool)):
                clean_meta[key] = value
            else:
                clean_meta[key] = str(value)

        ids.append(meta["chunk_id"])
        documents.append(text)
        metadatas.append(clean_meta)

    batch_size = 100

    print(f"Indexing {len(documents)} chunks into {db_path}")

    for start in range(0, len(documents), batch_size):

        end = start + batch_size

        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    print(f"Stored chunks: {collection.count()}")

    return collection



def build_pipeline(
    docs_path="docs",
    metadata_path="metadata/documents.csv",
    db_path="vector_db_test",
    collection_name="legal_docs",
):
    metadata_file = Path(metadata_path)

    if metadata_file.exists():
        metadata_df = pd.read_csv(metadata_file)
    else:
        metadata_df = None

    # 1. Extract readable text without OCR.
    extracted_pages = text_extraction(
        folder_path=docs_path,
        metadata_df=metadata_df,
        min_text_chars=100,
    )

    print(f"\nPages retained for processing: {len(extracted_pages)}")

    # 2. Generate chunks from the extracted text.
    chunked_dataset = chunk_documents(
        extracted_pages=extracted_pages,
        chunk_size=500,
        chunk_overlap=100,
        remove_repeated_short_pages=False,
    )

    print(f"Chunks generated: {len(chunked_dataset)}")

    # 3. Create a fresh vector store.
    collection = initialize_vector_store(
        chunked_dataset=chunked_dataset,
        db_path=db_path,
        collection_name=collection_name,
    )

    return collection




if __name__ == "__main__":

    collection = build_pipeline()

    query = (
        "What are the UAE's priorities for scientific research, "
        "technology development, and innovation?"
    )

    results = collection.query(
        query_texts=[query],
        n_results=min(5, collection.count()),
    )

    print("\nRetrieval test")
    print("--------------")

    for i, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        print(f"\nResult {i + 1}")
        print(f"Distance: {distance:.4f}")
        print(f"File: {metadata.get('file_name')}")
        print(f"Page: {metadata.get('page_number')}")
        print(document[:1000])

