"""
LangGraph state definition for the Adaptive RAG pipeline.

The state is a shared TypedDict that flows through every node in the graph.
Each node reads from the state and returns a partial dict to update it.
"""

from __future__ import annotations

from typing import TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict):
    """
    Shared state for the Adaptive RAG pipeline.

    Attributes:
        question:    The original user question.
        generation:  The LLM-generated answer.
        documents:   Retrieved documents from the vector store.
        retries:     Number of generation retries (max 3).
        route:       The routing decision — "retrieve" or "direct".
    """
    question: str
    generation: str
    documents: list[Document]
    retries: int
    route: str
