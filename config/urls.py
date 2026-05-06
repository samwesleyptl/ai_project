"""
URL configuration for the Adaptive RAG project.
"""

from django.urls import include, path

urlpatterns = [
    path("", include("rag.urls")),
]
