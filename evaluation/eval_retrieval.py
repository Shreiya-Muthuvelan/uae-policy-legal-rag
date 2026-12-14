import pandas as pd
import numpy as np
import chromadb
from chromadb.utils import embedding_functions

def eval_retriever(csv_path:str,collection,top_k:int=5):
    df=pd.read_csv(csv_path)
    df["question"]=df["question"].str.strip()
    df["expected_documents"]=df["expected_documents"].astype(str).str.strip()
    hits=[]
    reciprocal_ranks=[]

    for idx,row in df.iterrows():
        q_id=row.get("ID",idx+1)
        query=row["question"]

        raw_expected=row["expected_documents"]
        expected_docs=[doc.strip() for doc in raw_expected.split(",") if doc.strip()]
        results=collection.query(query_texts=[query],n_results=top_k)

        retrieved_metadatas=results["metadatas"][0]
        hit=False
        rank=0
        for pos,meta in enumerate(retrieved_metadatas,start=1):
            retrieved_file=meta.get("file_name","").strip()
            if retrieved_file in expected_docs:
                hit=True
                rank=pos
                break
        hits.append(1 if hit else 0)
        reciprocal_ranks.append(1.0/rank if hit else 0.0)
    hit_rate = float(np.mean(hits))
    mrr = float(np.mean(reciprocal_ranks))


    print(f"Total Test Questions: {len(df)}")
    print(f"Hit Rate @ {top_k}:       {hit_rate:.2%} ({sum(hits)}/{len(df)})")
    print(f"MRR @ {top_k}:            {mrr:.4f}")

    return {"hit_rate": hit_rate, "mrr": mrr}

client = chromadb.PersistentClient(path="vector_db_test")
hf_embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-small-en-v1.5")
collection = client.get_collection(name="legal_docs",embedding_function=hf_embedding_fn)

metrics = eval_retriever(csv_path="evaluation/retrieval_questions.csv",collection=collection,top_k=5 )