
import chromadb
from chromadb.utils import embedding_functions
from google import genai
from huggingface_hub import InferenceClient
import os
from google.genai import types
from dotenv import load_dotenv

# Load variables from .env into environment variables
load_dotenv()
client=genai.Client()

chroma_client=chromadb.PersistentClient(path="vector_db_test")
hf_embedding_fn=embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-en-v1.5")
collection=chroma_client.get_or_create_collection(name="legal_docs",embedding_function=hf_embedding_fn)

def retrieve_context(query:str,top_k:int=5):
    results=collection.query(query_texts=[query],n_results=top_k)
    context_blocks=[]
    sources=[]

    for i in range(len(results["ids"][0])):
        doc_text=results["documents"][0][i]
        meta=results["metadatas"][0][i]
        file_name=meta.get("file_name","Unknown File")
        page_num=meta.get("page_number","N/A")

        block=f"[Source {i+1}: File={file_name}, Page={page_num}]\n{doc_text}\n"
        context_blocks.append(block)
        sources.append({"file_name":file_name,"page_number":page_num})
    full_context="\n---\n".join(context_blocks)
    return full_context,sources

def generate_rag_response(query:str,top_k:int=3):
    context,_=retrieve_context(query=query,top_k=top_k)
    prompt = f"""
        You are a UAE government policy research assistant.

    Answer the question using only the retrieved document context.

    Instructions:
    - Answer the question directly using relevant information from the context.
    - Do not introduce unsupported facts or outside knowledge.
    - Cite factual claims using [File Name, Page X].
    - Use the exact filenames and page numbers provided in the context.
    - If the context does not contain enough information, clearly state
    what information is missing.
    - Do not invent citations, page numbers, policies, or statistics.

    Retrieved context:
    {context}

    Question:
    {query}
    """
   
    response = client.models.generate_content(model="gemini-3.8-flash",contents=prompt)
    return response.text

def debug_retrieval(query: str, top_k: int = 5):
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )

    for i, chunk_id in enumerate(results["ids"][0]):
        document = results["documents"][0][i]
        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        print(f"\n--- Result {i + 1} ---")
        print(f"Distance: {distance:.4f}")
        print(f"File: {metadata.get('file_name')}")
        print(f"Page: {metadata.get('page_number')}")
        print(f"Chunk ID: {chunk_id}")
        print(f"Text:\n{document[:1000]}")
if __name__ == "__main__":
    query = "What is UAE's policy position on artificial intelligence?"

    answer = generate_rag_response(query)

    print("\nGenerated Answer:\n")
    print(answer)
    print("Check debugging function")
    debug_retrieval("How does the UAE government use data sharing and official statistics "
    "to support evidence-based decision-making?")

    debug_retrieval("What are the UAE's priorities for scientific research, "
    "technology development, and innovation?")