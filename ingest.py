import io
import uuid
from typing import Any

from pypdf import PdfReader
from docx import Document

from config import (
    config,
    call_groq,
    embed_text,
    get_pinecone_index,
)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []

    for page in reader.pages:
        text = page.extract_text()

        if text:
            pages.append(text)

    return "\n".join(pages)


def extract_text_from_docx(file_bytes: bytes) -> str:
    document = Document(io.BytesIO(file_bytes))
    paragraphs = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            paragraphs.append(text)

    return "\n".join(paragraphs)


def extract_text_from_txt(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1")


def extract_text(file_name: str, file_bytes: bytes) -> str:
    lower_name = file_name.lower()

    if lower_name.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)

    if lower_name.endswith(".docx"):
        return extract_text_from_docx(file_bytes)

    if lower_name.endswith(".txt"):
        return extract_text_from_txt(file_bytes)

    raise ValueError("Only PDF, DOCX, and TXT files are supported.")


def chunk_text(text: str) -> list[str]:
    """
    Splits document text into overlapping chunks.
    """
    if config.CHUNK_OVERLAP >= config.CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    clean_text = text.replace("\n\n", "\n").strip()

    chunks = []
    start = 0

    while start < len(clean_text):
        end = start + config.CHUNK_SIZE
        chunk = clean_text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(clean_text):
            break

        start = end - config.CHUNK_OVERLAP

    return chunks


def enrich_chunk(chunk: str, full_document: str) -> str:
    """
    Main CAG step.
    Groq adds context summary for each chunk.
    """
    prompt = f"""
You are enhancing chunks of a document for Context-Augmented Generation.

Your task:
1. Explain how this chunk connects to the overall document.
2. Write a short, factual, context-rich summary.
3. Do not invent anything.
4. Do not answer any user question.
5. Do not copy the chunk directly.

Full document preview:
{full_document[:3500]}

Specific chunk:
{chunk}

Context summary:
"""

    return call_groq(prompt, temperature=0.2)


def make_contextual_chunk(chunk: str, chunk_context: str) -> str:
    return f"""
Context Summary:
{chunk_context}

Original Chunk:
{chunk}
""".strip()


def upsert_in_batches(index, vectors: list[dict[str, Any]], batch_size: int = 50) -> None:
    """
    Uploads vectors into Pinecone in small batches.
    """
    for start in range(0, len(vectors), batch_size):
        batch = vectors[start:start + batch_size]
        index.upsert(vectors=batch)


def ingest_document(file_name: str, file_bytes: bytes) -> dict[str, Any]:
    """
    Complete CAG ingestion pipeline:

    1. Extract text
    2. Create chunks
    3. Enrich every chunk using Groq
    4. Create embedding of context + chunk
    5. Store in Pinecone
    """
    index = get_pinecone_index()

    text = extract_text(file_name, file_bytes)

    if not text.strip():
        raise ValueError("No readable text found in this document.")

    chunks = chunk_text(text)
    doc_id = str(uuid.uuid4())

    vectors = []

    for chunk_index, chunk in enumerate(chunks):
        chunk_context = enrich_chunk(chunk, text)
        contextual_chunk = make_contextual_chunk(chunk, chunk_context)

        vector = embed_text(contextual_chunk)

        vectors.append(
            {
                "id": f"{doc_id}-{chunk_index}",
                "values": vector,
                "metadata": {
                    "doc_id": doc_id,
                    "file_name": file_name,
                    "chunk_index": chunk_index,
                    "chunk_context": chunk_context,
                    "chunk_text": chunk,
                    "contextual_chunk": contextual_chunk,
                },
            }
        )

    upsert_in_batches(index=index, vectors=vectors)

    return {
        "doc_id": doc_id,
        "file_name": file_name,
        "chunks": len(chunks),
        "message": "Document processed and stored in Pinecone successfully.",
    }