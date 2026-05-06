"""
Django views for the Adaptive RAG API and web UI.
"""

import logging
import tempfile
from pathlib import Path

from django.conf import settings
from django.shortcuts import render
from rest_framework import status
from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response

from rag.graph.builder import run_query
from rag.ingestion import get_collection_info, get_qdrant_client, ingest_file
from rag.serializers import (
    HealthResponseSerializer,
    IngestResponseSerializer,
    QueryRequestSerializer,
    QueryResponseSerializer,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Web UI
# ══════════════════════════════════════════════════════════════════════════════
def index_view(request):
    """Serve the main chat interface."""
    return render(request, "rag/index.html")


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/query — Ask a question
# ══════════════════════════════════════════════════════════════════════════════
@api_view(["POST"])
def query_view(request):
    """
    Run a question through the Adaptive RAG pipeline and return the answer.
    """
    serializer = QueryRequestSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

    question = serializer.validated_data["question"]

    try:
        result = run_query(question)

        sources = []
        for doc in result.get("documents", []):
            sources.append({
                "content": doc.page_content[:300],
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", 0),
            })

        response_data = {
            "answer": result.get("generation", "No answer generated."),
            "sources": sources,
            "question": result.get("question", question),
            "retries": result.get("retries", 0),
            "route": result.get("route", "retrieve"),
        }

        return Response(response_data, status=status.HTTP_200_OK)

    except Exception as e:
        logger.exception("Error running query: %s", str(e))
        return Response(
            {"error": f"Pipeline error: {str(e)}"},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/ingest — Upload and ingest a document
# ══════════════════════════════════════════════════════════════════════════════
@api_view(["POST"])
@parser_classes([MultiPartParser, FormParser])
def ingest_view(request):
    """
    Upload a document file, split it into chunks, embed, and store in Qdrant.
    """
    uploaded_file = request.FILES.get("file")
    if not uploaded_file:
        return Response(
            {"error": "No file provided. Send a file with key 'file'."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    # Validate file extension
    allowed_extensions = {".txt", ".md", ".csv"}
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in allowed_extensions:
        return Response(
            {"error": f"Unsupported file type '{suffix}'. Allowed: {', '.join(allowed_extensions)}"},
            status=status.HTTP_400_BAD_REQUEST,
        )

    try:
        # Save uploaded file to data directory
        save_path = settings.DATA_DIR / uploaded_file.name
        with open(save_path, "wb") as f:
            for chunk in uploaded_file.chunks():
                f.write(chunk)

        # Ingest
        chunk_count = ingest_file(save_path)

        response_data = {
            "status": "success",
            "filename": uploaded_file.name,
            "chunks": chunk_count,
            "message": f"Successfully ingested '{uploaded_file.name}' into {chunk_count} chunks.",
        }

        return Response(response_data, status=status.HTTP_201_CREATED)

    except Exception as e:
        logger.exception("Error ingesting file: %s", str(e))
        return Response(
            {"error": f"Ingestion error: {str(e)}"},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/health — Health check
# ══════════════════════════════════════════════════════════════════════════════
@api_view(["GET"])
def health_view(request):
    """
    Health check endpoint — verifies Qdrant connectivity and collection status.
    """
    try:
        client = get_qdrant_client()
        client.get_collections()
        qdrant_status = "connected"
    except Exception:
        qdrant_status = "disconnected"

    collection_info = get_collection_info()

    response_data = {
        "status": "healthy" if qdrant_status == "connected" else "degraded",
        "qdrant": qdrant_status,
        "collection": collection_info.get("collection", settings.QDRANT_COLLECTION),
        "document_count": collection_info.get("document_count", 0),
    }

    return Response(response_data, status=status.HTTP_200_OK)


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/collections — List collections
# ══════════════════════════════════════════════════════════════════════════════
@api_view(["GET"])
def collections_view(request):
    """
    List all Qdrant collections and their document counts.
    """
    try:
        client = get_qdrant_client()
        collections = client.get_collections().collections
        data = []
        for col in collections:
            info = client.get_collection(col.name)
            data.append({
                "name": col.name,
                "document_count": info.points_count or 0,
                "status": str(info.status),
            })
        return Response({"collections": data}, status=status.HTTP_200_OK)
    except Exception as e:
        logger.exception("Error listing collections: %s", str(e))
        return Response(
            {"error": str(e)},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
