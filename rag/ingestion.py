"""
Document ingestion pipeline — load, split, embed, and store in Qdrant.
"""

import logging
from pathlib import Path

from django.conf import settings
from langchain_community.document_loaders import TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

logger = logging.getLogger(__name__)


def get_embeddings() -> OpenAIEmbeddings:
    """Return the configured embedding model."""
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        openai_api_key=settings.OPENAI_API_KEY,
    )


def get_qdrant_client() -> QdrantClient:
    """Return a Qdrant client connected to the configured host."""
    return QdrantClient(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT,
    )


def get_vector_store() -> QdrantVectorStore:
    """
    Connect to an existing Qdrant collection.
    Creates the collection if it does not exist yet (via from_documents with empty list).
    """
    client = get_qdrant_client()
    embeddings = get_embeddings()

    # Check if collection exists
    try:
        client.get_collection(settings.QDRANT_COLLECTION)
        return QdrantVectorStore.from_existing_collection(
            embedding=embeddings,
            collection_name=settings.QDRANT_COLLECTION,
            url=f"http://{settings.QDRANT_HOST}:{settings.QDRANT_PORT}",
        )
    except (UnexpectedResponse, Exception):
        logger.info("Collection '%s' not found — it will be created on first ingest.", settings.QDRANT_COLLECTION)
        # Return a store that will be created on first ingest
        return QdrantVectorStore.from_documents(
            documents=[],
            embedding=embeddings,
            url=f"http://{settings.QDRANT_HOST}:{settings.QDRANT_PORT}",
            collection_name=settings.QDRANT_COLLECTION,
        )


def get_retriever(k: int = 4):
    """Return a retriever backed by the Qdrant vector store."""
    store = get_vector_store()
    return store.as_retriever(search_kwargs={"k": k})


def ingest_file(file_path: str | Path) -> int:
    """
    Ingest a single file into the Qdrant vector store.

    Args:
        file_path: Path to the file to ingest.

    Returns:
        Number of chunks created and stored.
    """
    file_path = Path(file_path)
    logger.info("Ingesting file: %s", file_path)

    # ── Load ──────────────────────────────────────────────────────────────────
    loader = TextLoader(str(file_path), encoding="utf-8")
    documents = loader.load()

    # ── Split ─────────────────────────────────────────────────────────────────
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    # Add source metadata
    for chunk in chunks:
        chunk.metadata["source"] = file_path.name

    logger.info("Split into %d chunks.", len(chunks))

    # ── Embed & Store ─────────────────────────────────────────────────────────
    embeddings = get_embeddings()
    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=f"http://{settings.QDRANT_HOST}:{settings.QDRANT_PORT}",
        collection_name=settings.QDRANT_COLLECTION,
    )

    logger.info("Stored %d chunks in Qdrant collection '%s'.", len(chunks), settings.QDRANT_COLLECTION)
    return len(chunks)


def get_collection_info() -> dict:
    """Return info about the current Qdrant collection."""
    client = get_qdrant_client()
    try:
        info = client.get_collection(settings.QDRANT_COLLECTION)
        return {
            "collection": settings.QDRANT_COLLECTION,
            "document_count": info.points_count or 0,
            "status": str(info.status),
        }
    except Exception:
        return {
            "collection": settings.QDRANT_COLLECTION,
            "document_count": 0,
            "status": "not_found",
        }
