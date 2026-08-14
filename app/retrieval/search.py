from pathlib import Path
import json
import math
import re
from collections import Counter

import numpy as np
from sentence_transformers import SentenceTransformer

from app.retrieval.chunker import chunk_text


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
INDEX_DIR = BASE_DIR / "data"
INDEX_FILE = INDEX_DIR / "index.json"

INDEX_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EMBEDDING MODEL
# ============================================================

MODEL_NAME = "all-MiniLM-L6-v2"

_embedding_model = None


def _get_embedding_model():
    """
    Load SentenceTransformer only once.
    """

    global _embedding_model

    if _embedding_model is None:
        _embedding_model = SentenceTransformer(MODEL_NAME)

    return _embedding_model


# ============================================================
# TOKENIZATION
# ============================================================

def _tokens(text):
    """
    Basic tokenization used by BM25.
    """

    return re.findall(
        r"\b[a-zA-Z0-9]+\b",
        (text or "").lower()
    )


# ============================================================
# INDEX STORAGE
# ============================================================

def _load_index():
    """
    Load indexed document chunks.
    """

    if not INDEX_FILE.exists():
        return []

    try:
        data = json.loads(
            INDEX_FILE.read_text(
                encoding="utf-8"
            )
        )

        if isinstance(data, list):
            return data

        return []

    except Exception:
        return []


def _save_index(records):
    """
    Save document index.
    """

    INDEX_FILE.write_text(
        json.dumps(
            records,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


# ============================================================
# EMBEDDING HELPERS
# ============================================================

def _create_embedding(text):
    """
    Create one normalized dense semantic embedding.
    """

    model = _get_embedding_model()

    embedding = model.encode(
        text,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embedding.tolist()


def _create_embeddings(texts):
    """
    Create normalized embeddings for multiple chunks.
    """

    if not texts:
        return []

    model = _get_embedding_model()

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embeddings.tolist()


def _cosine_similarity(
    query_embedding,
    document_embedding
):
    """
    Calculate cosine similarity.
    """

    if not query_embedding or not document_embedding:
        return 0.0

    query_vector = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    document_vector = np.asarray(
        document_embedding,
        dtype=np.float32
    )

    denominator = (
        np.linalg.norm(query_vector)
        * np.linalg.norm(document_vector)
    )

    if denominator == 0:
        return 0.0

    score = float(
        np.dot(
            query_vector,
            document_vector
        ) / denominator
    )

    return score


# ============================================================
# DOCUMENT INDEXING
# ============================================================

def index_document(
    file_path,
    text,
    allowed_roles=None
):
    """
    Chunk + embed + index an uploaded document.

    Each chunk stores:
        filename
        chunk_id
        text
        allowed_roles
        embedding
    """

    allowed_roles = allowed_roles or [
        "employee",
        "manager",
        "admin"
    ]

    records = _load_index()

    filename = Path(file_path).name

    # Remove old chunks belonging to this document.
    records = [
        record
        for record in records
        if record.get("filename") != filename
    ]

    chunks = chunk_text(text)

    if not chunks:
        return 0

    embeddings = _create_embeddings(chunks)

    for number, (chunk, embedding) in enumerate(
        zip(chunks, embeddings),
        start=1
    ):
        records.append(
            {
                "filename": filename,
                "chunk_id": number,
                "text": chunk,
                "allowed_roles": allowed_roles,
                "embedding": embedding,
            }
        )

    _save_index(records)

    return len(chunks)


# ============================================================
# BM25
# ============================================================

def _bm25(
    query_terms,
    document_terms,
    all_documents
):
    """
    BM25 keyword relevance score.
    """

    if not query_terms:
        return 0.0

    if not document_terms:
        return 0.0

    if not all_documents:
        return 0.0

    tf = Counter(document_terms)

    document_length = len(document_terms)

    average_document_length = (
        sum(
            len(document)
            for document in all_documents
        )
        / max(len(all_documents), 1)
    )

    k1 = 1.5
    b = 0.75

    document_frequency = Counter()

    for document in all_documents:
        for term in set(document):
            document_frequency[term] += 1

    score = 0.0

    for term in query_terms:

        if term not in tf:
            continue

        df = document_frequency.get(
            term,
            0
        )

        idf = math.log(
            1
            + (
                len(all_documents)
                - df
                + 0.5
            )
            / (
                df
                + 0.5
            )
        )

        term_frequency = tf[term]

        denominator = (
            term_frequency
            + k1
            * (
                1
                - b
                + b
                * document_length
                / max(
                    average_document_length,
                    1
                )
            )
        )

        score += (
            idf
            * (
                term_frequency
                * (k1 + 1)
            )
            / denominator
        )

    return score


# ============================================================
# SCORE NORMALIZATION
# ============================================================

def _normalize_scores(
    results,
    field
):
    """
    Normalize scores to 0-1 using the maximum score.
    """

    if not results:
        return results

    values = [
        float(
            result.get(
                field,
                0.0
            )
        )
        for result in results
    ]

    maximum = max(values)

    if maximum <= 0:
        for result in results:
            result[
                f"{field}_normalized"
            ] = 0.0

        return results

    for result in results:

        result[
            f"{field}_normalized"
        ] = round(
            float(
                result.get(
                    field,
                    0.0
                )
            )
            / maximum,
            4
        )

    return results


# ============================================================
# RERANKING
# ============================================================

def _rerank(
    query,
    results
):
    """
    Lightweight final reranking.

    Factors:
        1. Hybrid retrieval score
        2. Query/document keyword overlap
        3. Exact phrase bonus
    """

    query_terms = set(
        _tokens(query)
    )

    query_lower = query.lower().strip()

    for result in results:

        text = result.get(
            "text",
            ""
        )

        text_lower = text.lower()

        document_terms = set(
            _tokens(text)
        )

        overlap = len(
            query_terms.intersection(
                document_terms
            )
        )

        # Small keyword overlap bonus.
        overlap_bonus = min(
            overlap * 0.02,
            0.10
        )

        # Exact phrase bonus.
        phrase_bonus = (
            0.20
            if (
                query_lower
                and query_lower in text_lower
            )
            else 0.0
        )

        result["rerank_score"] = round(
            result.get(
                "hybrid_score",
                0.0
            )
            + overlap_bonus
            + phrase_bonus,
            4
        )

    results.sort(
        key=lambda item: item.get(
            "rerank_score",
            0.0
        ),
        reverse=True
    )

    return results


# ============================================================
# HYBRID SEARCH
# ============================================================

def search_documents(
    query,
    role="employee",
    top_k=5
):
    """
    Hybrid RAG retrieval.

    Pipeline:

        User Query
             ↓
        Role Filtering
             ↓
        Dense Semantic Embedding
             +
        BM25 Keyword Search
             ↓
        Score Normalization
             ↓
        65% BM25 + 35% Dense
             ↓
        Reranking
             ↓
        Top-K Evidence
    """

    records = _load_index()

    if not query or not query.strip():
        return []

    query = query.strip()

    query_terms = _tokens(query)

    if not query_terms:
        return []

    # ========================================================
    # ROLE / RBAC FILTER
    # ========================================================

    visible_records = [
        record
        for record in records
        if role in record.get(
            "allowed_roles",
            [
                "employee",
                "manager",
                "admin"
            ]
        )
    ]

    if not visible_records:
        return []

    # ========================================================
    # DENSE SEMANTIC SEARCH
    # ========================================================

    query_embedding = _create_embedding(
        query
    )

    # ========================================================
    # DOCUMENT TOKENS FOR BM25
    # ========================================================

    all_documents = [
        _tokens(
            record.get(
                "text",
                ""
            )
        )
        for record in visible_records
    ]

    raw_results = []

    # ========================================================
    # DENSE + BM25
    # ========================================================

    embeddings_changed = False

    for record, document_terms in zip(
        visible_records,
        all_documents
    ):

        # -------------------------------
        # BM25
        # -------------------------------

        bm25_score = _bm25(
            query_terms,
            document_terms,
            all_documents
        )

        # -------------------------------
        # Dense embedding
        # -------------------------------

        embedding = record.get(
            "embedding"
        )

        # Backward compatibility:
        # old records without embeddings
        # automatically receive one.
        if not embedding:

            embedding = _create_embedding(
                record.get(
                    "text",
                    ""
                )
            )

            record["embedding"] = embedding

            embeddings_changed = True

        dense_score = _cosine_similarity(
            query_embedding,
            embedding
        )

        # Cosine similarity can theoretically
        # be slightly below zero.
        dense_score = max(
            0.0,
            dense_score
        )

        # Keep documents having either
        # keyword or semantic relevance.
        if (
            bm25_score > 0
            or dense_score > 0
        ):

            raw_results.append(
                {
                    **record,

                    "bm25_score": round(
                        bm25_score,
                        4
                    ),

                    "dense_score": round(
                        dense_score,
                        4
                    ),
                }
            )

    if not raw_results:
        return []

    # ========================================================
    # NORMALIZE BM25
    # ========================================================

    raw_results = _normalize_scores(
        raw_results,
        "bm25_score"
    )

    # ========================================================
    # HYBRID SCORE
    # ========================================================

    for result in raw_results:

        bm25_normalized = result.get(
            "bm25_score_normalized",
            0.0
        )

        dense_score = result.get(
            "dense_score",
            0.0
        )

        # Hybrid:
        # 65% lexical / keyword
        # 35% semantic
        result["hybrid_score"] = round(
            (
                0.65
                * bm25_normalized
            )
            + (
                0.35
                * dense_score
            ),
            4
        )

    # ========================================================
    # INITIAL RANKING
    # ========================================================

    raw_results.sort(
        key=lambda item: item.get(
            "hybrid_score",
            0.0
        ),
        reverse=True
    )

    # ========================================================
    # RERANK TOP CANDIDATES
    # ========================================================

    candidate_count = max(
        top_k * 3,
        10
    )

    candidates = raw_results[
        :candidate_count
    ]

    reranked = _rerank(
        query,
        candidates
    )

    # ========================================================
    # FINAL TOP-K
    # ========================================================

    final_results = reranked[
        :max(1, top_k)
    ]

    # ========================================================
    # ADD RETRIEVAL METADATA
    # ========================================================

    for rank, result in enumerate(
        final_results,
        start=1
    ):

        result["rank"] = rank

        result["citation"] = (
            f"[{rank}]"
        )

        result["retrieval_method"] = (
            "hybrid_bm25_dense_reranked"
        )

    # Save automatically generated embeddings.
    if embeddings_changed:
        _save_index(records)

    return final_results