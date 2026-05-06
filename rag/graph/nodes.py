"""
LangGraph nodes — the core processing functions of the Adaptive RAG pipeline.

Each node receives the current GraphState and returns a partial dict to update it.
"""

from __future__ import annotations

import logging

from django.conf import settings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag.graph.state import GraphState
from rag.ingestion import get_retriever

logger = logging.getLogger(__name__)


def _get_llm() -> ChatOpenAI:
    """Return the configured LLM instance."""
    return ChatOpenAI(
        model=settings.LLM_MODEL,
        temperature=0,
        openai_api_key=settings.OPENAI_API_KEY,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Node 1: Retrieve documents from Qdrant
# ══════════════════════════════════════════════════════════════════════════════
def retrieve(state: GraphState) -> dict:
    """
    Retrieve relevant documents from the Qdrant vector store.
    """
    logger.info("── NODE: retrieve ── question=%s", state["question"])

    retriever = get_retriever(k=4)
    documents = retriever.invoke(state["question"])

    logger.info("Retrieved %d documents.", len(documents))
    return {"documents": documents}


# ══════════════════════════════════════════════════════════════════════════════
# Node 2: Grade retrieved documents for relevance
# ══════════════════════════════════════════════════════════════════════════════
def grade_documents(state: GraphState) -> dict:
    """
    Evaluate each retrieved document's relevance to the question.
    Keep only documents the LLM judges as relevant.
    """
    logger.info("── NODE: grade_documents ──")

    llm = _get_llm()
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a document relevance grader. Given a user question and a "
            "document, determine if the document contains information relevant to "
            "answering the question.\n\n"
            "Respond with ONLY 'yes' or 'no'.",
        ),
        (
            "human",
            "Question: {question}\n\nDocument:\n{document}",
        ),
    ])
    chain = prompt | llm | StrOutputParser()

    relevant_docs = []
    for doc in state["documents"]:
        result = chain.invoke({
            "question": state["question"],
            "document": doc.page_content,
        })
        if result.strip().lower() == "yes":
            relevant_docs.append(doc)
            logger.info("  ✓ Relevant: %s…", doc.page_content[:60])
        else:
            logger.info("  ✗ Not relevant: %s…", doc.page_content[:60])

    logger.info("Kept %d / %d documents.", len(relevant_docs), len(state["documents"]))
    return {"documents": relevant_docs}


# ══════════════════════════════════════════════════════════════════════════════
# Node 3: Generate answer using retrieved context
# ══════════════════════════════════════════════════════════════════════════════
def generate(state: GraphState) -> dict:
    """
    Generate an answer using the question and relevant documents as context.
    """
    logger.info("── NODE: generate ── retries=%d", state.get("retries", 0))

    llm = _get_llm()
    context = "\n\n---\n\n".join(doc.page_content for doc in state["documents"])

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful AI assistant. Answer the user's question based "
            "ONLY on the provided context. If the context does not contain enough "
            "information to answer, say so clearly. Do not make up information.\n\n"
            "Context:\n{context}",
        ),
        (
            "human",
            "{question}",
        ),
    ])
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": context,
        "question": state["question"],
    })

    retries = state.get("retries", 0) + 1
    logger.info("Generated answer (retry #%d): %s…", retries, answer[:80])
    return {"generation": answer, "retries": retries}


# ══════════════════════════════════════════════════════════════════════════════
# Node 4: Rewrite the user query for better retrieval
# ══════════════════════════════════════════════════════════════════════════════
def rewrite_query(state: GraphState) -> dict:
    """
    Rewrite the user's question to improve retrieval results.
    """
    logger.info("── NODE: rewrite_query ── original=%s", state["question"])

    llm = _get_llm()
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a query rewriter. Your goal is to rewrite the user's "
            "question to be more specific and better suited for semantic search "
            "against a document knowledge base.\n\n"
            "Return ONLY the rewritten question, nothing else.",
        ),
        (
            "human",
            "Original question: {question}\n\nRewritten question:",
        ),
    ])
    chain = prompt | llm | StrOutputParser()

    rewritten = chain.invoke({"question": state["question"]})
    logger.info("Rewritten to: %s", rewritten)
    return {"question": rewritten}


# ══════════════════════════════════════════════════════════════════════════════
# Node 5: Direct generation (no retrieval needed)
# ══════════════════════════════════════════════════════════════════════════════
def direct_generate(state: GraphState) -> dict:
    """
    Answer the question directly without retrieval (for simple/general queries).
    """
    logger.info("── NODE: direct_generate ──")

    llm = _get_llm()
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful AI assistant. Answer the user's question to the "
            "best of your knowledge. Be concise and accurate.",
        ),
        (
            "human",
            "{question}",
        ),
    ])
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({"question": state["question"]})
    logger.info("Direct answer: %s…", answer[:80])
    return {
        "generation": answer,
        "documents": [],
        "retries": 0,
        "route": "direct",
    }
