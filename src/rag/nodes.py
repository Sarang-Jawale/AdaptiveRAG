"""
LangGraph node implementations for Adaptive-RAG V2 — Stage A + Stage B.

Each function is an async LangGraph node that receives the full State dict and
returns a partial dict with only the fields it updates.  Graph wiring lives
exclusively in graph_builder.py.

Stage A nodes:
  classify_query   — routes the query to index / general / search
  retrieve_chunks  — queries Qdrant with user_id filter (session isolation)
  grade_context    — evaluates whether retrieved chunks sufficiently answer the query
  generate         — produces the final answer from question + evidence
  general_llm      — answers general knowledge questions using conversation history
  web_search       — retrieves web results via Tavily

Stage B nodes:
  rewrite_query    — rewrites the query to improve retrieval; increments retry_count
  verify_answer    — checks whether generated_answer is grounded in context_str
  regenerate       — produces a strictly faithful answer after verification failure
"""

import asyncio

from langchain_tavily import TavilySearch
from langchain_core.messages import AIMessage
from langchain_core.prompts import PromptTemplate

from src.config.settings import config, settings
from src.core.logger import get_logger
from src.db.qdrant_client import FieldCondition, Filter, MatchValue, get_qdrant_client
from src.llms.openai import embeddings, llm
from src.models.grade import GradeResult
from src.models.route_identifier import RouteIdentifier
from src.models.state import RetrievedChunk, State, WebSource
from src.models.verification_result import VerificationResult

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# classify_query
# ---------------------------------------------------------------------------

async def classify_query(state: State) -> dict:
    """
    Classify the user's query as 'index', 'general', or 'search'.

    Reads original_query from state; does NOT perform retrieval.
    Sets: route, node_trace.
    """
    question = state["original_query"]
    node_trace = list(state["node_trace"]) + ["classify_query"]

    classify_prompt = PromptTemplate(
        template=config.prompt("classify_prompt"),
        input_variables=["question"],
    )
    chain = classify_prompt | llm.with_structured_output(RouteIdentifier)

    try:
        result: RouteIdentifier = await chain.ainvoke({"question": question})
        route = result.route
    except Exception as exc:
        logger.warning("classify_query structured output failed (%s); defaulting to 'general'", exc)
        route = "general"

    logger.info("classify_query | query=%r | route=%s", question[:80], route)
    return {"route": route, "node_trace": node_trace}


# ---------------------------------------------------------------------------
# retrieve_chunks
# ---------------------------------------------------------------------------

async def retrieve_chunks(state: State) -> dict:
    """
    Query Qdrant for the top-K chunks belonging to this user session.

    Uses current_query (which may have been rewritten by rewrite_query).
    The user_id filter ensures Session A never retrieves Session B's documents.

    Sets: retrieved_chunks, node_trace.
    """
    query = state["current_query"]
    user_id = state["user_id"]
    node_trace = list(state["node_trace"]) + ["retrieve_chunks"]

    # Embed the query (sync call wrapped in thread to avoid blocking event loop)
    query_vector: list[float] = await asyncio.to_thread(
        embeddings.embed_query, query
    )

    qdrant = get_qdrant_client()
    raw_results = await asyncio.to_thread(
        qdrant.search,
        collection_name=settings.QDRANT_COLLECTION,
        query_vector=query_vector,
        query_filter=Filter(
            must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
        ),
        limit=settings.RETRIEVAL_TOP_K,
        score_threshold=settings.RETRIEVAL_SCORE_THRESHOLD,
        with_payload=True,
    )

    chunks: list[RetrievedChunk] = []
    for hit in raw_results:
        payload = hit.payload or {}
        chunks.append(
            RetrievedChunk(
                content=payload.get("content", ""),
                doc_id=payload.get("doc_id", ""),
                chunk_id=payload.get("chunk_id", str(hit.id)),
                filename=payload.get("filename", "unknown"),
                page=int(payload.get("page", 0)),
                chunk_index=int(payload.get("chunk_index", 0)),
                score=float(hit.score),
            )
        )

    logger.info(
        "retrieve_chunks | user_id=%s | query=%r | retry=%d | found=%d chunks",
        user_id, query[:60], state["retry_count"], len(chunks),
    )
    return {"retrieved_chunks": chunks, "node_trace": node_trace}


# ---------------------------------------------------------------------------
# grade_context
# ---------------------------------------------------------------------------

async def grade_context(state: State) -> dict:
    """
    Evaluate whether the retrieved chunks sufficiently answer the query.

    Inputs consumed: original_query, retrieved_chunks.
    If sufficient: populates relevant_chunks and context_str.
    If insufficient: relevant_chunks=[], context_str="" — route_after_grade
      decides whether to rewrite, escalate to web, or generate anyway.

    Sets: relevant_chunks, context_str, node_trace.
    """
    question = state["original_query"]
    chunks = state["retrieved_chunks"]
    node_trace = list(state["node_trace"]) + ["grade_context"]

    if not chunks:
        logger.info("grade_context | no chunks to grade (retry=%d)", state["retry_count"])
        return {"relevant_chunks": [], "context_str": "", "node_trace": node_trace}

    chunks_text = "\n\n".join(
        f"[Chunk {i + 1} | {c['filename']}, p.{c['page']} | score={c['score']:.3f}]\n{c['content']}"
        for i, c in enumerate(chunks)
    )

    grade_prompt = PromptTemplate(
        template=config.prompt("grade_prompt"),
        input_variables=["question", "chunks"],
    )
    chain = grade_prompt | llm.with_structured_output(GradeResult)

    try:
        result: GradeResult = await chain.ainvoke(
            {"question": question, "chunks": chunks_text}
        )
        sufficient = result.sufficient
        reason = result.reason
    except Exception as exc:
        logger.warning("grade_context structured output failed (%s); treating as insufficient", exc)
        sufficient = False
        reason = str(exc)

    logger.info("grade_context | sufficient=%s | reason=%s", sufficient, reason[:80])

    if sufficient:
        context_parts = [
            f"[Source: {c['filename']}, p.{c['page']}]\n{c['content']}"
            for c in chunks
        ]
        context_str = "\n\n---\n\n".join(context_parts)
        return {
            "relevant_chunks": list(chunks),
            "context_str": context_str,
            "node_trace": node_trace,
        }
    else:
        return {"relevant_chunks": [], "context_str": "", "node_trace": node_trace}


# ---------------------------------------------------------------------------
# rewrite_query  (Stage B)
# ---------------------------------------------------------------------------

async def rewrite_query(state: State) -> dict:
    """
    Rewrite the current query to improve vector retrieval.

    Called when grade_context returned insufficient evidence and
    retry_count < MAX_RETRIES.  Increments retry_count.

    Preserves original_query; updates current_query.
    Sets: current_query, retry_count, node_trace.
    """
    original_query = state["original_query"]
    current_query = state["current_query"]
    retry_count = state["retry_count"] + 1
    node_trace = list(state["node_trace"]) + [f"rewrite_query(retry={retry_count})"]

    rewrite_prompt = PromptTemplate(
        template=config.prompt("rewrite_prompt"),
        input_variables=["original_query", "current_query", "reason"],
    )
    chain = rewrite_prompt | llm

    reason = "Retrieved chunks did not contain sufficient information to answer the question."

    try:
        result = await chain.ainvoke(
            {
                "original_query": original_query,
                "current_query": current_query,
                "reason": reason,
            }
        )
        new_query = result.content.strip()
        if not new_query:
            new_query = current_query
    except Exception as exc:
        logger.warning("rewrite_query failed (%s); keeping current query", exc)
        new_query = current_query

    logger.info(
        "rewrite_query | retry=%d | %r → %r",
        retry_count, current_query[:60], new_query[:60],
    )
    return {
        "current_query": new_query,
        "retry_count": retry_count,
        "node_trace": node_trace,
    }


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------

async def generate(state: State) -> dict:
    """
    Generate the final answer from the user's question and retrieved evidence.

    Always receives original_query + context_str — never relies on message
    position.  context_str may contain document chunks (index path) or
    web snippets (search/escalation path).

    Sets: generated_answer, messages (appended), node_trace.
    """
    question = state["original_query"]
    context_str = state["context_str"]
    node_trace = list(state["node_trace"]) + ["generate"]

    if not context_str.strip():
        answer = (
            "I could not find sufficient information to answer this question. "
            "If you expected document-based answers, ensure the relevant document "
            "is uploaded. You may also try rephrasing your question."
        )
        logger.info("generate | no context; returning fallback")
        return {
            "generated_answer": answer,
            "messages": [AIMessage(content=answer)],
            "node_trace": node_trace,
        }

    generate_prompt = PromptTemplate(
        template=config.prompt("generate_prompt"),
        input_variables=["question", "context"],
    )
    chain = generate_prompt | llm
    result = await chain.ainvoke({"question": question, "context": context_str})
    answer: str = result.content

    logger.info("generate | answer_length=%d chars", len(answer))
    return {
        "generated_answer": answer,
        "messages": [AIMessage(content=answer)],
        "node_trace": node_trace,
    }


# ---------------------------------------------------------------------------
# general_llm
# ---------------------------------------------------------------------------

async def general_llm(state: State) -> dict:
    """
    Answer general knowledge questions using the full conversation history.

    No retrieval is performed.  Verification is not applied (no document
    context to verify against).

    Sets: generated_answer, messages (appended), node_trace.
    """
    node_trace = list(state["node_trace"]) + ["general_llm"]

    result = await llm.ainvoke(state["messages"])
    answer: str = result.content

    logger.info("general_llm | answer_length=%d chars", len(answer))
    return {
        "generated_answer": answer,
        "messages": [result],
        "node_trace": node_trace,
    }


# ---------------------------------------------------------------------------
# web_search
# ---------------------------------------------------------------------------

async def web_search(state: State) -> dict:
    """
    Retrieve web results for the query via Tavily.

    Uses original_query as the starting point (not current_query, which may
    have been rewritten for vector search and be overly specific for web).
    Internally rewrites the query for web search using a dedicated prompt.

    Sets: context_str, web_sources, node_trace.
    NOTE: graph routes to generate after this node.
    """
    original_query = state["original_query"]
    node_trace = list(state["node_trace"]) + ["web_search"]

    # Rewrite query for web search
    web_query = await _rewrite_for_web(original_query)

    try:
        search_tool = TavilySearch(max_results=5)
        response: dict = await asyncio.to_thread(search_tool.invoke, {"query": web_query})
        raw: list[dict] = response.get("results", [])
    except Exception as exc:
        logger.warning("web_search Tavily call failed: %s", exc)
        return {
            "context_str": (
                "Web search is currently unavailable. "
                "Please try again later or rephrase your query."
            ),
            "web_sources": [],
            "node_trace": node_trace,
        }

    web_sources: list[WebSource] = []
    snippets: list[str] = []

    for item in raw:
        url = item.get("url", "unknown")
        title = item.get("title", url)
        content = item.get("content", "")
        if content:
            web_sources.append(WebSource(title=title, url=url, content=content))
            snippets.append(f"[Web: {url}]\n{content}")

    context_str = "\n\n---\n\n".join(snippets)
    logger.info("web_search | query=%r | results=%d", web_query[:60], len(web_sources))

    return {
        "context_str": context_str,
        "web_sources": web_sources,
        "node_trace": node_trace,
    }


# ---------------------------------------------------------------------------
# verify_answer  (Stage B)
# ---------------------------------------------------------------------------

async def verify_answer(state: State) -> dict:
    """
    Check whether generated_answer is grounded in context_str.

    This node receives DISTINCT fields:
      - context_str:       the evidence (document chunks or web snippets)
      - generated_answer:  the answer to verify

    Never compares the answer against itself.

    Sets: is_faithful, node_trace.
    """
    question = state["original_query"]
    context = state["context_str"]
    answer = state["generated_answer"]
    node_trace = list(state["node_trace"]) + ["verify_answer"]

    # If there was no context, we cannot verify faithfulness meaningfully.
    # Treat the fallback "no evidence" answer as faithful (it correctly states the limitation).
    if not context.strip():
        logger.info("verify_answer | no context to verify against; marking faithful")
        return {"is_faithful": True, "node_trace": node_trace}

    verify_prompt = PromptTemplate(
        template=config.prompt("verify_prompt"),
        input_variables=["question", "context", "answer"],
    )
    chain = verify_prompt | llm.with_structured_output(VerificationResult)

    try:
        result: VerificationResult = await chain.ainvoke(
            {"question": question, "context": context, "answer": answer}
        )
        is_faithful = result.faithful
        logger.info(
            "verify_answer | faithful=%s | reason=%s | unsupported_claims=%d",
            is_faithful, result.reason[:80], len(result.unsupported_claims),
        )
        # Store unsupported claims in token_usage dict (repurposed for now;
        # Stage C would add a dedicated state field)
        unsupported = result.unsupported_claims
    except Exception as exc:
        logger.warning("verify_answer structured output failed (%s); marking faithful", exc)
        is_faithful = True
        unsupported = []

    token_usage = dict(state.get("token_usage", {}))
    token_usage["unsupported_claims"] = unsupported

    return {
        "is_faithful": is_faithful,
        "token_usage": token_usage,
        "node_trace": node_trace,
    }


# ---------------------------------------------------------------------------
# regenerate  (Stage B)
# ---------------------------------------------------------------------------

async def regenerate(state: State) -> dict:
    """
    Produce a strictly faithful answer after verification failure.

    Uses a stricter prompt that explicitly lists the unsupported claims from
    the previous attempt and instructs the model not to repeat them.

    Only called once (route_after_verify returns END after regenerated=True).

    Sets: generated_answer, messages (appended), regenerated, node_trace.
    """
    question = state["original_query"]
    context_str = state["context_str"]
    node_trace = list(state["node_trace"]) + ["regenerate"]

    unsupported = state.get("token_usage", {}).get("unsupported_claims", [])
    unsupported_text = (
        "\n".join(f"- {c}" for c in unsupported) if unsupported else "None listed."
    )

    if not context_str.strip():
        answer = (
            "The available evidence is insufficient to provide a fully supported answer. "
            "Please upload more relevant documents or try a web search."
        )
        return {
            "generated_answer": answer,
            "messages": [AIMessage(content=answer)],
            "regenerated": True,
            "node_trace": node_trace,
        }

    regen_prompt = PromptTemplate(
        template=config.prompt("regenerate_prompt"),
        input_variables=["question", "context", "unsupported_claims"],
    )
    chain = regen_prompt | llm

    try:
        result = await chain.ainvoke(
            {
                "question": question,
                "context": context_str,
                "unsupported_claims": unsupported_text,
            }
        )
        answer = result.content
    except Exception as exc:
        logger.warning("regenerate LLM call failed (%s); using fallback", exc)
        answer = (
            "I was unable to produce a fully verified answer. "
            "The available evidence may be insufficient for this question."
        )

    logger.info("regenerate | answer_length=%d chars", len(answer))
    return {
        "generated_answer": answer,
        "messages": [AIMessage(content=answer)],
        "regenerated": True,
        "node_trace": node_trace,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

async def _rewrite_for_web(question: str) -> str:
    """Rewrite a natural language question into a concise web search query."""
    web_rewrite_prompt = PromptTemplate(
        template=config.prompt("web_search_rewrite_prompt"),
        input_variables=["question"],
    )
    chain = web_rewrite_prompt | llm
    try:
        result = await chain.ainvoke({"question": question})
        query = result.content.strip()
        return query if query else question
    except Exception:
        return question
