# UAE Policy & Legal Intelligence — An Evaluated RAG System

An evaluation-focused Retrieval-Augmented Generation (RAG) system for question answering over UAE government policy documents. The system combines semantic retrieval with grounded LLM-based answer generation, providing source-document and page-level citations.

**Project Status:** Core RAG pipeline implemented; generation evaluation in progress.

## Overview

The project aims to build a document-grounded question-answering system that retrieves relevant information from UAE government policy publications and generates answers supported by the original source material.

The current knowledge base consists of 12 English-language UAE government policy documents covering topics such as artificial intelligence, space, data sharing, environmental policy, digital wellbeing, scientific research, and sustainable development.

## Implementation

The current pipeline consists of the following components:

### 1. Document Ingestion

- Extracts PDF text page by page using PyMuPDF.
- Preserves page numbers and document metadata.
- Integrates document-level information from a metadata CSV file.
- Organises extracted content into structured records for downstream processing.

### 2. Text Chunking

- Splits extracted document text into smaller passages for semantic retrieval.
- Uses a chunk size of 500 characters with an overlap of 100 characters.
- Preserves source filenames, page numbers, and chunk IDs in chunk metadata.

### 3. Embeddings & Vector Storage

- Generates dense embeddings using `BAAI/bge-small-en-v1.5` through Sentence Transformers.
- Stores document chunks, embeddings, and metadata in ChromaDB.
- Uses cosine distance for semantic similarity search.
- Supports persistent vector storage and batch upserts.

### 4. Semantic Retrieval

- Converts user queries into embeddings.
- Retrieves the most relevant document chunks from ChromaDB.
- Returns retrieved text alongside source filenames and page numbers.
- Uses top-3 retrieval by default in the answer-generation pipeline.

### 5. Grounded Answer Generation

- Uses the Hugging Face Inference API with `Qwen2.5-72B-Instruct`.
- Constructs prompts using retrieved document context.
- Instructs the model to answer using the provided documents rather than unsupported external information.
- Includes source-document and page-level citations in generated answers.
- Instructs the model to acknowledge when the available context is insufficient to answer a question.

## Retrieval Evaluation

Retrieval performance is evaluated using a manually prepared benchmark of 30 questions, stored in `retrieval_questions.csv`.

The benchmark includes direct factual questions, semantic variations, multi-document questions, and questions requiring information synthesis.

| Metric | Result |
|---|---:|
| Hit Rate@5 | 86.67% |
| MRR@5 | 0.7611 |

- **Hit Rate@5:** At least one expected relevant document appeared in the top five retrieved results for 26 out of 30 questions.
- **MRR@5:** Measures the reciprocal rank of the first relevant document across the evaluation queries.

These results represent the initial retrieval baseline and do not measure the accuracy or faithfulness of generated answers.

## Generation Evaluation

Generation evaluation is currently in progress.

A separate evaluation dataset, `generation_eval.csv`, is being developed with reference answers and expected source documents.

The planned evaluation focuses on:

- Answer correctness
- Faithfulness to retrieved context
- Answer completeness
- Citation accuracy
- Abstention behaviour when sufficient evidence is unavailable

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| PDF Processing | PyMuPDF |
| Data Processing | Pandas |
| Embeddings | Sentence Transformers |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Vector Database | ChromaDB |
| LLM | Qwen2.5-72B-Instruct |
| Inference | Hugging Face Inference API |

*The structure above represents the intended repository organisation.*

## Dataset & Documents

The original UAE government policy PDFs used to build the knowledge base are maintained locally and are **not committed to this repository**.

The `metadata/` directory contains document-level metadata used by the ingestion pipeline.

To reproduce the pipeline, the corresponding source PDFs must be obtained separately and placed in the expected local documents directory.

## Future Work

- Complete reference-answer-based generation evaluation.
- Analyse retrieval and generation failure cases.
- Expand the knowledge base to UAE legal and regulatory documents.
- Introduce provision-aware chunking and more granular legal citations.
- Explore multilingual retrieval, including Arabic-language documents.

---
**Note:** This project is under active development. Evaluation results and supported document collections reflect the current implementation.