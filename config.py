import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec


load_dotenv()


@dataclass
class AppConfig:
    GROQ_API_KEY: str
    GROQ_MODEL: str

    PINECONE_API_KEY: str
    PINECONE_INDEX_NAME: str
    PINECONE_CLOUD: str
    PINECONE_REGION: str

    EMBEDDING_MODEL: str

    CHUNK_SIZE: int
    CHUNK_OVERLAP: int
    TOP_K: int


def get_config() -> AppConfig:
    groq_api_key = os.getenv("GROQ_API_KEY")
    pinecone_api_key = os.getenv("PINECONE_API_KEY")

    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is missing in .env file.")

    if not pinecone_api_key:
        raise ValueError("PINECONE_API_KEY is missing in .env file.")

    return AppConfig(
        GROQ_API_KEY=groq_api_key,
        GROQ_MODEL=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),

        PINECONE_API_KEY=pinecone_api_key,
        PINECONE_INDEX_NAME=os.getenv("PINECONE_INDEX_NAME", "cag-documents"),
        PINECONE_CLOUD=os.getenv("PINECONE_CLOUD", "aws"),
        PINECONE_REGION=os.getenv("PINECONE_REGION", "us-east-1"),

        EMBEDDING_MODEL=os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        ),

        CHUNK_SIZE=int(os.getenv("CHUNK_SIZE", "900")),
        CHUNK_OVERLAP=int(os.getenv("CHUNK_OVERLAP", "150")),
        TOP_K=int(os.getenv("TOP_K", "3")),
    )


config = get_config()

embedder = SentenceTransformer(config.EMBEDDING_MODEL)

groq_client = Groq(
    api_key=config.GROQ_API_KEY
)

pinecone_client = Pinecone(
    api_key=config.PINECONE_API_KEY
)


def call_groq(prompt: str, temperature: float = 0.2) -> str:
    """
    Calls Groq LLM and returns generated text.
    """
    response = groq_client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        temperature=temperature,
        max_completion_tokens=1024,
    )

    return response.choices[0].message.content.strip()


def get_embedding_dimension() -> int:
    """
    Returns embedding vector size.
    all-MiniLM-L6-v2 usually gives 384 dimensions.
    """
    dimension = embedder.get_sentence_embedding_dimension()

    if dimension is None:
        dimension = len(embedder.encode("test").tolist())

    return int(dimension)


def embed_text(text: str) -> list[float]:
    """
    Converts text into vector embedding.
    """
    return embedder.encode(text).tolist()


def pinecone_index_exists(index_name: str) -> bool:
    """
    Checks whether Pinecone index already exists.
    """
    indexes = pinecone_client.list_indexes()

    try:
        return index_name in indexes.names()
    except Exception:
        existing_names = []

        for item in indexes:
            if isinstance(item, dict):
                existing_names.append(item.get("name"))
            else:
                existing_names.append(getattr(item, "name", None))

        return index_name in existing_names


def setup_pinecone_index() -> None:
    """
    Creates Pinecone index if it does not exist.
    """
    if pinecone_index_exists(config.PINECONE_INDEX_NAME):
        return

    pinecone_client.create_index(
        name=config.PINECONE_INDEX_NAME,
        dimension=get_embedding_dimension(),
        metric="cosine",
        spec=ServerlessSpec(
            cloud=config.PINECONE_CLOUD,
            region=config.PINECONE_REGION,
        ),
    )

    while True:
        description = pinecone_client.describe_index(config.PINECONE_INDEX_NAME)
        status = description.status

        if isinstance(status, dict):
            ready = status.get("ready", False)
        else:
            ready = getattr(status, "ready", False)

        if ready:
            break

        time.sleep(2)


def get_pinecone_index():
    """
    Returns Pinecone index object.
    """
    setup_pinecone_index()
    return pinecone_client.Index(config.PINECONE_INDEX_NAME)