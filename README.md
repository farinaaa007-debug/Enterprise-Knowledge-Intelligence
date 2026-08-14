# Enterprise Knowledge Intelligence

A production-grade Retrieval-Augmented Generation (RAG) system built with Python and FastAPI.

## Features

- Multi-format document ingestion
- PDF, DOCX, HTML, CSV and TXT support
- Hybrid semantic + keyword search
- BM25 retrieval
- Vector embeddings
- Reranking
- Role-based access control
- Source citations
- Confidence scoring
- Multi-document reasoning
- Conversation memory
- Dashboard and analytics
- REST API with FastAPI

## Technologies

- Python
- FastAPI
- Uvicorn
- Sentence Transformers
- BM25
- NumPy

## Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload