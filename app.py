"""FastAPI backend & local web UI for Practo Domain Support Agent (Part 3 Tasks 11 & 12)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dataset import APPOINTMENTS, validate_dataset
from src.config import (
    BASE_DIR,
    COST_PER_1K_TOKENS_USD,
    ESCALATION_THRESHOLD,
    MAX_COST_USD_PER_REQUEST,
    MAX_INPUT_TOKENS_PER_REQUEST,
    SIMILARITY_THRESHOLD,
)
from src.evaluate import run_evaluation
from src.governance import (
    RISK_CLASSIFICATION,
    guarded_tool_call_attempt,
    verify_least_autonomy,
)
from src.knowledge_base import PolicyDocument
from src.schemas import (
    AddDocumentRequest,
    AddDocumentResponse,
    AskRequest,
    AskResponse,
)
from src.service import BudgetExceededError, SupportPipeline
from src.tools import compute_escalation_score

STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Practo Domain Support Agent API",
    version="1.1.0",
    description="CrewAI + ChromaDB RAG + Autogen Review + 4-Layer AI Governance + Local Web UI",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_pipeline: Optional[SupportPipeline] = None


def get_pipeline() -> SupportPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = SupportPipeline()
    return _pipeline


class RagCompareRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=5)


class ReviewTestRequest(BaseModel):
    draft_answer: str = Field(..., min_length=1)
    retrieved_contexts: List[str] = Field(default_factory=list)
    appointment_record_id: Optional[str] = None


class MemoryResetRequest(BaseModel):
    session_id: str = Field(..., min_length=1)


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "track": "Practo (Healthcare)"}


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest) -> AskResponse:
    pipeline = get_pipeline()
    try:
        result = await pipeline.handle_query_async(
            query=request.query,
            session_id=request.session_id,
            use_cache=request.use_cache,
            endpoint="POST /ask",
        )
    except BudgetExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc

    return AskResponse(
        trace_id=result["trace_id"],
        session_id=result["session_id"],
        masked_query=result["masked_query"],
        crew_output=result["crew_output"],
        review_verdict=result["review_verdict"],
        cache_hit=result["cache_hit"],
        latency_ms=result["latency_ms"],
    )


@app.post("/add-document", response_model=AddDocumentResponse)
async def add_document(request: AddDocumentRequest) -> AddDocumentResponse:
    pipeline = get_pipeline()
    res = pipeline.add_document(
        PolicyDocument(
            doc_id=request.doc_id,
            topic=request.topic,
            title=request.title,
            content=request.content,
        )
    )
    return AddDocumentResponse(**res)


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket) -> None:
    """Real-time multi-turn support WebSocket that survives mid-session disconnects."""
    await websocket.accept()
    pipeline = get_pipeline()
    session_id = websocket.query_params.get("session_id", "ws-session")
    try:
        while True:
            query_text = await websocket.receive_text()
            try:
                result = await pipeline.handle_query_async(
                    query=query_text,
                    session_id=session_id,
                    use_cache=False,
                    endpoint="WS /ws/chat",
                )
                await websocket.send_json(
                    {
                        "trace_id": result["trace_id"],
                        "session_id": result["session_id"],
                        "masked_query": result["masked_query"],
                        "answer": result["review_verdict"].final_answer,
                        "approved": result["review_verdict"].approved,
                        "review_reason": result["review_verdict"].reason,
                        "crew_draft": result["crew_output"].answer,
                        "intent": result["crew_output"].intent,
                        "grounded": result["crew_output"].grounded,
                        "guardrail_triggered": result["crew_output"].guardrail_triggered,
                        "appointment_record_id": result["crew_output"].appointment_record_id,
                        "escalation_score": result["crew_output"].escalation_score,
                        "recommend_escalation": result["crew_output"].recommend_escalation,
                        "sources": result["crew_output"].sources,
                        "latency_ms": result["latency_ms"],
                    }
                )
            except BudgetExceededError as exc:
                await websocket.send_json({"error": str(exc), "status": "rejected_budget"})
    except WebSocketDisconnect:
        # Gracefully close client handler while keeping FastAPI server running.
        return


# --- Local Web UI Management & Inspection Endpoints ---


@app.get("/api/appointments")
def list_appointments() -> Dict[str, Any]:
    summary = validate_dataset(APPOINTMENTS)
    enriched = []
    for rec in APPOINTMENTS:
        score = compute_escalation_score(
            bool(rec["follow_up_required"]), int(rec["days_since_created"])
        )
        enriched.append(
            {
                **rec,
                "escalation_score": score,
                "recommend_escalation": score > ESCALATION_THRESHOLD,
            }
        )
    return {
        "summary": summary,
        "escalation_threshold": ESCALATION_THRESHOLD,
        "records": enriched,
    }


@app.get("/api/documents")
def list_documents() -> Dict[str, Any]:
    pipeline = get_pipeline()
    return {
        "similarity_threshold": pipeline.rag.similarity_threshold,
        "fixed_overlap_chunks": pipeline.rag.fixed_collection.count(),
        "sentence_chunks": pipeline.rag.sentence_collection.count(),
        "documents": [
            {
                "doc_id": d.doc_id,
                "topic": d.topic,
                "title": d.title,
                "content": d.content,
            }
            for d in pipeline.rag.documents
        ],
    }


@app.post("/api/rag/compare")
def compare_rag(request: RagCompareRequest) -> Dict[str, Any]:
    pipeline = get_pipeline()
    fixed_res = pipeline.rag.generate_grounded_answer(
        request.query, strategy="fixed_overlap", top_k=request.top_k
    )
    sentence_res = pipeline.rag.generate_grounded_answer(
        request.query, strategy="sentence", top_k=request.top_k
    )
    return {
        "query": request.query,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "fixed_overlap": fixed_res,
        "sentence": sentence_res,
    }


@app.get("/api/governance")
def governance_status() -> Dict[str, Any]:
    pipeline = get_pipeline()
    return {
        "risk_classification": RISK_CLASSIFICATION,
        "least_autonomy": verify_least_autonomy(pipeline.crew),
        "blocked_tool_demo": guarded_tool_call_attempt(
            pipeline.crew.retrieval_agent, "check_appointment_status"
        ),
        "runtime_budget": {
            "max_input_tokens_per_request": MAX_INPUT_TOKENS_PER_REQUEST,
            "max_cost_usd_per_request": MAX_COST_USD_PER_REQUEST,
            "cost_per_1k_tokens_usd": COST_PER_1K_TOKENS_USD,
        },
        "cache_stats": {
            "hits": pipeline.cache.stats.hits,
            "misses": pipeline.cache.stats.misses,
            "entries": len(pipeline.cache._entries),
        },
        "tool_calls": {
            "rag_lookup": pipeline.crew.rag_tool.call_count,
            "check_appointment_status": pipeline.crew.lookup_tool.call_count,
        },
    }


@app.post("/api/cache/clear")
def clear_cache() -> Dict[str, str]:
    pipeline = get_pipeline()
    pipeline.cache.clear()
    return {"status": "cleared"}


@app.post("/api/memory/reset")
def reset_memory(request: MemoryResetRequest) -> Dict[str, str]:
    pipeline = get_pipeline()
    pipeline.memory.reset_session(request.session_id)
    return {"status": "reset", "session_id": request.session_id}


@app.get("/api/memory/{session_id}")
def get_memory(session_id: str) -> Dict[str, Any]:
    pipeline = get_pipeline()
    return {
        "session_id": session_id,
        "messages": pipeline.memory.get_history_messages(session_id),
    }


@app.post("/api/review-test")
async def review_test(request: ReviewTestRequest) -> Dict[str, Any]:
    pipeline = get_pipeline()
    res = await pipeline.review_stage.review_async(
        draft_answer=request.draft_answer,
        retrieved_contexts=request.retrieved_contexts,
        appointment_record_id=request.appointment_record_id,
    )
    return {
        "verdict": res["verdict"].model_dump(),
        "transcript": res["transcript"],
    }


@app.post("/api/evaluate")
async def run_eval_endpoint() -> Dict[str, Any]:
    pipeline = get_pipeline()
    return await run_evaluation(pipeline)


@app.get("/api/logs")
def get_logs(limit: int = 50) -> Dict[str, Any]:
    pipeline = get_pipeline()
    log_path: Path = pipeline.logger.log_file
    if not log_path.exists():
        return {"log_file": str(log_path), "entries": []}
    lines = log_path.read_text(encoding="utf-8").splitlines()
    entries = []
    for line in lines[-max(1, min(limit, 200)):]:
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    entries.reverse()
    return {"log_file": str(log_path), "entries": entries}
