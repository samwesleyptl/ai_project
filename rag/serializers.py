"""
Pydantic serializers for REST API request/response validation.
"""

from rest_framework import serializers


class QueryRequestSerializer(serializers.Serializer):
    """Incoming user question."""
    question = serializers.CharField(
        max_length=2000,
        help_text="The question to ask the RAG system.",
    )


class SourceDocumentSerializer(serializers.Serializer):
    """A single source document returned with the answer."""
    content = serializers.CharField()
    source = serializers.CharField(required=False, default="unknown")
    page = serializers.IntegerField(required=False, default=0)


class QueryResponseSerializer(serializers.Serializer):
    """RAG pipeline response."""
    answer = serializers.CharField()
    sources = SourceDocumentSerializer(many=True)
    question = serializers.CharField()
    retries = serializers.IntegerField()
    route = serializers.CharField()


class IngestResponseSerializer(serializers.Serializer):
    """Response after document ingestion."""
    status = serializers.CharField()
    filename = serializers.CharField()
    chunks = serializers.IntegerField()
    message = serializers.CharField()


class HealthResponseSerializer(serializers.Serializer):
    """Health check response."""
    status = serializers.CharField()
    qdrant = serializers.CharField()
    collection = serializers.CharField()
    document_count = serializers.IntegerField()
