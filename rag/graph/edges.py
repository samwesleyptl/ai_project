"""
LangGraph conditional edge functions — routing and grading logic.

These functions inspect the current state and return the name of the next
node the graph should transition to.
"""

from __future__ import annotations

import logging

from django.conf import settings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag.graph.state import GraphState

logger = logging.getLogger(__name__)

MAX_RETRIES = 3


def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.LLM_MODEL,
        temperature=0,
        openai_api_key=settings.OPENAI_API_KEY,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Edge 1: Route the question — does it need retrieval or not?
# ══════════════════════════════════════════════════════════════════════════════
def route_question(state: GraphState) -> str:
    """
    Classify whether the question requires document retrieval or can be
    answered directly from the LLM's knowledge.

    Returns:
        "retrieve" or "direct"
    """
    logger.info("── EDGE: route_question ──")

    llm = _get_llm()
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a query router. Given a user question, decide whether it "
            "needs to search a knowledge base (document retrieval) or can be "
            "answered from general knowledge.\n\n"
            "Respond with ONLY one word:\n"
            "- 'retrieve' — if the question is about specific documents, data, "
            "or domain-specific knowledge\n"
            "- 'direct' — if it's a simple greeting, general knowledge, or "
            "conversational question",
        ),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()

    decision = chain.invoke({"question": state["question"]}).strip().lower()

    if decision not in ("retrieve", "direct"):
        decision = "retrieve"  # Default to retrieval when in doubt

    logger.info("Route decision: %s", decision)
    return decision


# ══════════════════════════════════════════════════════════════════════════════
# Edge 2: Decide whether to generate or rewrite after grading
# ══════════════════════════════════════════════════════════════════════════════
def decide_to_generate(state: GraphState) -> str:
    """
    After grading documents, decide whether we have enough relevant context
    to generate an answer, or if we need to rewrite the query and re-retrieve.

    Returns:
        "generate" or "rewrite"
    """
    logger.info("── EDGE: decide_to_generate ──")

    retries = state.get("retries", 0)

    if not state["documents"]:
        if retries >= MAX_RETRIES:
            logger.info("No relevant docs & max retries reached → generate anyway.")
            return "generate"
        logger.info("No relevant docs → rewrite query.")
        return "rewrite"

    logger.info("Found %d relevant docs → generate.", len(state["documents"]))
    return "generate"


# ══════════════════════════════════════════════════════════════════════════════
# Edge 3: Check if the generated answer is grounded in the context
# ══════════════════════════════════════════════════════════════════════════════
def check_hallucination(state: GraphState) -> str:
    """
    Validate that the generated answer is grounded in the retrieved documents.
    If not, loop back to regenerate.

    Returns:
        "grounded" or "not_grounded"
    """
    logger.info("── EDGE: check_hallucination ──")

    retries = state.get("retries", 0)
    if retries >= MAX_RETRIES:
        logger.info("Max retries reached → accept answer.")
        return "grounded"

    if not state["documents"]:
        logger.info("No documents to check against → accept answer.")
        return "grounded"

    llm = _get_llm()
    context = "\n\n".join(doc.page_content for doc in state["documents"])

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a hallucination grader. Given the source documents and a "
            "generated answer, determine if the answer is grounded in / supported "
            "by the source documents.\n\n"
            "Respond with ONLY 'yes' or 'no'.\n"
            "- 'yes' means the answer is fully supported by the documents.\n"
            "- 'no' means the answer contains information not in the documents.",
        ),
        (
            "human",
            "Source documents:\n{context}\n\nGenerated answer:\n{generation}\n\n"
            "Is the answer grounded in the documents?",
        ),
    ])
    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "context": context,
        "generation": state["generation"],
    })

    if result.strip().lower() == "yes":
        logger.info("Answer is grounded ✓")
        return "grounded"
    else:
        logger.info("Answer has hallucinations ✗ → regenerate.")
        return "not_grounded"
