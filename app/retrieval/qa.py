from app.retrieval.search import search_documents


# ============================================================
# CONFIGURATION
# ============================================================

MAX_CONTEXT_CHARS = 12000
MAX_CHUNKS = 5


# ============================================================
# TEXT HELPERS
# ============================================================

def _clean_text(text):
    """
    Clean unnecessary whitespace.
    """

    return " ".join(
        (text or "").split()
    ).strip()


def _deduplicate_results(results):
    """
    Remove duplicate document chunks.
    """

    unique = []
    seen = set()

    for result in results:

        filename = result.get(
            "filename",
            "unknown"
        )

        chunk_id = result.get(
            "chunk_id",
            0
        )

        key = (
            filename,
            chunk_id
        )

        if key in seen:
            continue

        seen.add(key)
        unique.append(result)

    return unique


# ============================================================
# CONTEXT COMPRESSION
# ============================================================

def _compress_context(
    results,
    max_chars=MAX_CONTEXT_CHARS
):
    """
    Keep the highest-ranked evidence while
    limiting total context size.

    This prevents unnecessarily large
    retrieval context.
    """

    selected = []
    current_length = 0

    for result in results:

        text = _clean_text(
            result.get(
                "text",
                ""
            )
        )

        if not text:
            continue

        remaining = (
            max_chars
            - current_length
        )

        if remaining <= 0:
            break

        if len(text) > remaining:
            text = text[
                :remaining
            ]

            # Avoid ending halfway through
            # a word where possible.
            last_space = text.rfind(" ")

            if last_space > 100:
                text = text[
                    :last_space
                ]

        compressed = {
            **result,
            "text": text
        }

        selected.append(
            compressed
        )

        current_length += len(
            text
        )

        if len(selected) >= MAX_CHUNKS:
            break

    return selected


# ============================================================
# ANSWER BUILDING
# ============================================================

def _build_answer(results):
    """
    Build an evidence-grounded extractive answer.

    Every evidence block receives a citation.
    """

    if not results:
        return (
            "I could not find relevant information "
            "in the uploaded documents."
        )

    answer_parts = []

    for index, result in enumerate(
        results,
        start=1
    ):

        text = _clean_text(
            result.get(
                "text",
                ""
            )
        )

        if not text:
            continue

        filename = result.get(
            "filename",
            "unknown"
        )

        chunk_id = result.get(
            "chunk_id",
            0
        )

        answer_parts.append(
            f"[{index}] "
            f"{text}\n"
            f"Source: {filename} "
            f"(chunk {chunk_id})"
        )

    if not answer_parts:
        return (
            "I could not find relevant information "
            "in the uploaded documents."
        )

    return "\n\n".join(
        answer_parts
    )


# ============================================================
# SOURCE / CITATION BUILDING
# ============================================================

def _build_sources(results):
    """
    Build structured citation metadata.
    """

    sources = []

    for index, result in enumerate(
        results,
        start=1
    ):

        sources.append(
            {
                "citation": f"[{index}]",

                "filename": result.get(
                    "filename",
                    "unknown"
                ),

                "chunk_id": result.get(
                    "chunk_id",
                    0
                ),

                "rank": result.get(
                    "rank",
                    index
                ),

                "retrieval_method": result.get(
                    "retrieval_method",
                    "hybrid_bm25_dense_reranked"
                ),

                "score": round(
                    float(
                        result.get(
                            "rerank_score",
                            0.0
                        )
                    ),
                    4
                ),

                "bm25_score": round(
                    float(
                        result.get(
                            "bm25_score",
                            0.0
                        )
                    ),
                    4
                ),

                "dense_score": round(
                    float(
                        result.get(
                            "dense_score",
                            0.0
                        )
                    ),
                    4
                ),

                "hybrid_score": round(
                    float(
                        result.get(
                            "hybrid_score",
                            0.0
                        )
                    ),
                    4
                ),
            }
        )

    return sources


# ============================================================
# CONFIDENCE
# ============================================================

def _calculate_confidence(results):
    """
    Estimate retrieval confidence.

    Uses the top reranking score and
    number of supporting chunks.
    """

    if not results:
        return 0.0

    top_score = float(
        results[0].get(
            "rerank_score",
            0.0
        )
    )

    # Normalize the score into 0-1.
    score_component = min(
        1.0,
        max(
            0.0,
            top_score
        )
    )

    evidence_component = min(
        1.0,
        len(results) / 3.0
    )

    confidence = (
        0.75
        * score_component
        + 0.25
        * evidence_component
    )

    return round(
        min(
            1.0,
            max(
                0.0,
                confidence
            )
        ),
        2
    )


# ============================================================
# GROUNDING / EVIDENCE SCORE
# ============================================================

def _calculate_grounding_score(results):
    """
    Estimate how strongly the response is supported
    by retrieved evidence.

    This is a lightweight retrieval-based signal,
    not a full LLM hallucination detector.
    """

    if not results:
        return 0.0

    valid_scores = []

    for result in results:

        hybrid = float(
            result.get(
                "hybrid_score",
                0.0
            )
        )

        dense = float(
            result.get(
                "dense_score",
                0.0
            )
        )

        # Combine both retrieval signals.
        evidence_score = (
            0.65 * hybrid
            + 0.35 * dense
        )

        valid_scores.append(
            evidence_score
        )

    if not valid_scores:
        return 0.0

    score = max(
        valid_scores
    )

    return round(
        min(
            1.0,
            max(
                0.0,
                score
            )
        ),
        2
    )


# ============================================================
# MULTI-DOCUMENT INFORMATION
# ============================================================

def _multi_document_info(results):
    """
    Determine whether evidence came from
    multiple uploaded documents.
    """

    filenames = sorted(
        {
            result.get(
                "filename",
                "unknown"
            )
            for result in results
        }
    )

    return {
        "multi_document": (
            len(filenames) > 1
        ),

        "document_count": len(
            filenames
        ),

        "documents": filenames,
    }


# ============================================================
# MAIN QA / RAG FUNCTION
# ============================================================

def answer_question(
    question,
    role="employee"
):
    """
    End-to-end retrieval / QA flow.

    Pipeline:

        Question
            ↓
        RBAC filtering
            ↓
        Dense semantic retrieval
            +
        BM25 keyword retrieval
            ↓
        Hybrid ranking
            ↓
        Reranking
            ↓
        Deduplication
            ↓
        Context compression
            ↓
        Evidence-based answer
            ↓
        Citations + confidence
            ↓
        Multi-document information
    """

    if not question or not question.strip():

        return {
            "answer": (
                "Please provide a question."
            ),

            "sources": [],

            "confidence": 0.0,

            "grounding_score": 0.0,

            "multi_document": False,

            "document_count": 0,

            "documents": [],
        }

    question = question.strip()

    # ========================================================
    # RETRIEVAL
    # ========================================================

    results = search_documents(
        question,
        role=role,
        top_k=MAX_CHUNKS
    )

    # ========================================================
    # NO RESULTS
    # ========================================================

    if not results:

        return {
            "answer": (
                "I could not find relevant information "
                "in the uploaded documents."
            ),

            "sources": [],

            "confidence": 0.0,

            "grounding_score": 0.0,

            "multi_document": False,

            "document_count": 0,

            "documents": [],
        }

    # ========================================================
    # REMOVE DUPLICATES
    # ========================================================

    results = _deduplicate_results(
        results
    )

    # ========================================================
    # CONTEXT COMPRESSION
    # ========================================================

    results = _compress_context(
        results
    )

    if not results:

        return {
            "answer": (
                "Relevant documents were found, "
                "but no usable text was available."
            ),

            "sources": [],

            "confidence": 0.0,

            "grounding_score": 0.0,

            "multi_document": False,

            "document_count": 0,

            "documents": [],
        }

    # ========================================================
    # ANSWER
    # ========================================================

    answer = _build_answer(
        results
    )

    # ========================================================
    # CITATIONS
    # ========================================================

    sources = _build_sources(
        results
    )

    # ========================================================
    # CONFIDENCE
    # ========================================================

    confidence = _calculate_confidence(
        results
    )

    # ========================================================
    # GROUNDING
    # ========================================================

    grounding_score = (
        _calculate_grounding_score(
            results
        )
    )

    # ========================================================
    # MULTI-DOCUMENT
    # ========================================================

    document_info = (
        _multi_document_info(
            results
        )
    )

    # ========================================================
    # FINAL RESPONSE
    # ========================================================

    return {
        "answer": answer,

        "sources": sources,

        "confidence": confidence,

        "grounding_score": grounding_score,

        "multi_document": (
            document_info[
                "multi_document"
            ]
        ),

        "document_count": (
            document_info[
                "document_count"
            ]
        ),

        "documents": (
            document_info[
                "documents"
            ]
        ),
    }