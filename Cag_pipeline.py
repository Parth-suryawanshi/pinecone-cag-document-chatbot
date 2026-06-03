from typing import Any

from config import (
    config,
    call_groq,
    embed_text,
    get_pinecone_index,
)


def search_cag_chunks(question: str, doc_id: str | None = None) -> list[dict[str, Any]]:
    """
    Searches context-rich chunks from Pinecone.
    """
    index = get_pinecone_index()

    question_vector = embed_text(question)

    query_filter = None

    if doc_id:
        query_filter = {
            "doc_id": {
                "$eq": doc_id
            }
        }

    result = index.query(
        vector=question_vector,
        top_k=config.TOP_K,
        include_metadata=True,
        filter=query_filter,
    )

    result_matches = getattr(result, "matches", None)

    if result_matches is None:
        result_matches = result.get("matches", [])

    matches = []

    for match in result_matches:
        if isinstance(match, dict):
            score = match.get("score")
            metadata = match.get("metadata", {})
        else:
            score = getattr(match, "score", None)
            metadata = getattr(match, "metadata", {})

        matches.append(
            {
                "score": score,
                "file_name": metadata.get("file_name"),
                "chunk_index": metadata.get("chunk_index"),
                "chunk_context": metadata.get("chunk_context"),
                "chunk_text": metadata.get("chunk_text"),
                "contextual_chunk": metadata.get("contextual_chunk"),
            }
        )

    return matches


def generate_answer(question: str, matches: list[dict[str, Any]]) -> str:
    """
    Generates final answer using retrieved CAG chunks.
    """
    if not matches:
        return "I don't know based on the uploaded document."

    context_parts = []

    for i, item in enumerate(matches, start=1):
        context_parts.append(
            f"""
Source {i}
File: {item.get("file_name")}
Chunk Index: {item.get("chunk_index")}
Similarity Score: {item.get("score")}

{item.get("contextual_chunk")}
""".strip()
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a helpful document question-answering assistant.

Use only the context below to answer the question.
If the answer is not available in the context, say:
"I don't know based on the uploaded document."

Context:
{context}

Question:
{question}

Answer:
"""

    return call_groq(prompt, temperature=0.2)


def ask_cag(question: str, doc_id: str | None = None) -> dict[str, Any]:
    """
    Final CAG query pipeline.
    """
    question = question.strip()

    if not question:
        return {
            "answer": "Please ask a valid question.",
            "sources": [],
        }

    matches = search_cag_chunks(question, doc_id)
    answer = generate_answer(question, matches)

    return {
        "answer": answer,
        "sources": matches,
    }