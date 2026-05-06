"""
LangGraph builder — assembles and compiles the Adaptive RAG state graph.

Graph topology:
    START → route_question
      ├─ "retrieve"  → retrieve → grade_documents → decide_to_generate
      │                                               ├─ "generate" → generate → check_hallucination
      │                                               │                           ├─ "grounded"     → END
      │                                               │                           └─ "not_grounded" → generate
      │                                               └─ "rewrite"  → rewrite_query → retrieve
      └─ "direct"    → direct_generate → END
"""

from __future__ import annotations

import logging

from langgraph.graph import END, StateGraph

from rag.graph.edges import check_hallucination, decide_to_generate, route_question
from rag.graph.nodes import (
    direct_generate,
    generate,
    grade_documents,
    retrieve,
    rewrite_query,
)
from rag.graph.state import GraphState

logger = logging.getLogger(__name__)

# Module-level cache so the graph is compiled once
_compiled_graph = None


def build_graph() -> StateGraph:
    """
    Construct and return the Adaptive RAG state graph (uncompiled).
    """
    graph = StateGraph(GraphState)

    # ── Add nodes ─────────────────────────────────────────────────────────────
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("generate", generate)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("direct_generate", direct_generate)

    # ── Entry point: route the question ───────────────────────────────────────
    graph.set_conditional_entry_point(
        route_question,
        {
            "retrieve": "retrieve",
            "direct": "direct_generate",
        },
    )

    # ── After retrieval → grade documents ─────────────────────────────────────
    graph.add_edge("retrieve", "grade_documents")

    # ── After grading → decide: generate or rewrite ───────────────────────────
    graph.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "generate": "generate",
            "rewrite": "rewrite_query",
        },
    )

    # ── Rewrite loops back to retrieve ────────────────────────────────────────
    graph.add_edge("rewrite_query", "retrieve")

    # ── After generation → hallucination check ────────────────────────────────
    graph.add_conditional_edges(
        "generate",
        check_hallucination,
        {
            "grounded": END,
            "not_grounded": "generate",
        },
    )

    # ── Direct generation goes straight to END ────────────────────────────────
    graph.add_edge("direct_generate", END)

    return graph


def get_compiled_graph():
    """
    Return the compiled graph, building it on first call.
    """
    global _compiled_graph
    if _compiled_graph is None:
        logger.info("Building and compiling the Adaptive RAG graph…")
        graph = build_graph()
        _compiled_graph = graph.compile()
        logger.info("Graph compiled successfully.")
    return _compiled_graph


def run_query(question: str) -> dict:
    """
    Run a question through the full Adaptive RAG pipeline.

    Args:
        question: The user's question.

    Returns:
        Final graph state containing the answer, sources, retries, etc.
    """
    app = get_compiled_graph()

    initial_state: GraphState = {
        "question": question,
        "generation": "",
        "documents": [],
        "retries": 0,
        "route": "",
    }

    logger.info("Running query: %s", question)
    result = app.invoke(initial_state)
    logger.info("Pipeline complete. Route=%s, Retries=%d", result.get("route", "retrieve"), result.get("retries", 0))
    return result
