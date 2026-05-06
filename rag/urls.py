"""
URL routing for the RAG app.
"""

from django.urls import path

from rag import views

urlpatterns = [
    # ── Web UI ────────────────────────────────────────────────────────────────
    path("", views.index_view, name="index"),

    # ── API Endpoints ─────────────────────────────────────────────────────────
    path("api/query", views.query_view, name="api-query"),
    path("api/ingest", views.ingest_view, name="api-ingest"),
    path("api/health", views.health_view, name="api-health"),
    path("api/collections", views.collections_view, name="api-collections"),
]
