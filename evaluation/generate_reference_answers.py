import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

from src.extraction import text_extraction

load_dotenv()
metadata_df=pd.read_csv("metadata/documents.csv")
metadata_df["file_name"]=metadata_df["file_name"].str.strip()

folder_path=Path("docs")
extracted_pages=text_extraction(folder_path=folder_path,metadata_df=metadata_df)

questions_df=pd.read_csv("evaluation/retrieval_questions.csv")

def get_document_text(filename):
    pages=[]
    for page in extracted_pages:
        metadata=page["metadata"]
        if metadata_df["filename"]==filename:
            pages.append(
                f"[Page {metadata['page_number']}]\n"
                f"{page['text']}"
            )
    return "\n\n".join(pages)

ai_text = get_document_text("docs/public_policy_ai.pdf")

print(ai_text[:3000])