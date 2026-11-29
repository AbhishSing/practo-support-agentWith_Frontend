"""End-to-end support pipeline combining governance, caching, memory, CrewAI, Autogen, and logging."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from src.cache import QueryResponseCache
from src.crew import PractoSupportCrew
from src.governance import enforce_runtime_budget
from src.guardrails import apply_input_guardrails
from src.knowledge_base import PolicyDocument
from src.logging_utils import StructuredJSONLLogger
from src.memory import SessionMemoryManager
from src.rag_core import PractoRAG
from src.review_stage import AutogenReviewStage
from src.schemas import PractoSupportResponse, ReviewVerdict


class BudgetExceededError(ValueError):
    """Raised when a request violates the runtime token or USD budget cap."""


class SupportPipeline:
    """Unified runtime orchestrator for Practo Domain Support."""

    def __init__(
        self,
        rag: Optional[PractoRAG] = None,
        logger: Optional[StructuredJSONLLogger] = None,
    ) -> None:
        self.rag = rag or PractoRAG()
        if self.rag.sentence_collection.count() == 0:
            self.rag.index_all()

        self.crew = PractoSupportCrew(rag=self.rag)
        self.memory = SessionMemoryManager()
        self.review_stage = AutogenReviewStage()
        self.cache = QueryResponseCache()
        self.logger = logger or StructuredJSONLLogger()

    async def handle_query_async(
        self,
        query: str,
        session_id: str = "default",
        use_cache: bool = True,
        endpoint: str = "POST /ask",
    ) -> Dict[str, Any]:
        trace_id = self.logger.new_trace_id()
        start = time.perf_counter()

        # 1. Input PII masking (before budget/cache/logging/LLM).
        input_guard = apply_input_guardrails(query)
        masked_query = input_guard.masked_query

        # 2. Runtime Governance budget check (Task 15).
        budget = enforce_runtime_budget(masked_query)
        if not budget.allowed:
            latency_ms = (time.perf_counter() - start) * 1000.0
            self.logger.log_event(
                trace_id=trace_id,
                endpoint=endpoint,
                raw_query=query,
                latency_ms=latency_ms,
                status="rejected_budget",
                session_id=session_id,
                guardrail_triggered="runtime_budget_cap",
                extra={
                    "estimated_tokens": budget.estimated_tokens,
                    "estimated_cost_usd": budget.estimated_cost_usd,
                },
            )
            raise BudgetExceededError(budget.reason)

        # 3. Cache check (keyed by normalized masked query).
        if use_cache and not input_guard.injection_detected:
            cached = self.cache.get(masked_query)
            if cached is not None:
                latency_ms = (time.perf_counter() - start) * 1000.0
                self.memory.contextualize_and_record_user(session_id, masked_query)
                self.memory.record_assistant_reply(
                    session_id, cached["review_verdict"].final_answer
                )
                self.logger.log_event(
                    trace_id=trace_id,
                    endpoint=endpoint,
                    raw_query=query,
                    latency_ms=latency_ms,
                    status="ok",
                    session_id=session_id,
                    cache_hit=True,
                    intent=cached["crew_output"].intent,
                    guardrail_triggered=cached["crew_output"].guardrail_triggered,
                    review_approved=cached["review_verdict"].approved,
                )
                return {
                    "trace_id": trace_id,
                    "session_id": session_id,
                    "masked_query": masked_query,
                    "crew_output": cached["crew_output"],
                    "review_verdict": cached["review_verdict"],
                    "cache_hit": True,
                    "latency_ms": round(latency_ms, 2),
                }

        # 4. Session Memory contextualization (Task 8).
        contextualized_query = self.memory.contextualize_and_record_user(
            session_id, masked_query
        )

        # 5. CrewAI 3-agent execution + structured Pydantic validation (Tasks 7 & 9).
        crew_result = self.crew.run(contextualized_query)
        crew_output: PractoSupportResponse = crew_result["response"]
        if input_guard.pii_masked and crew_output.guardrail_triggered is None:
            crew_output = crew_output.model_copy(
                update={"guardrail_triggered": "input_pii_masked"}
            )

        # 6. Autogen 2-agent compliance review stage (Task 14).
        review_res = await self.review_stage.review_async(
            draft_answer=crew_output.answer,
            retrieved_contexts=crew_result.get("contexts", []),
            appointment_record_id=crew_output.appointment_record_id,
        )
        verdict: ReviewVerdict = review_res["verdict"]

        self.memory.record_assistant_reply(session_id, verdict.final_answer)

        if use_cache and not input_guard.injection_detected and crew_output.grounded:
            self.cache.set(
                masked_query,
                {
                    "crew_output": crew_output,
                    "review_verdict": verdict,
                },
            )

        latency_ms = (time.perf_counter() - start) * 1000.0
        self.logger.log_event(
            trace_id=trace_id,
            endpoint=endpoint,
            raw_query=query,
            latency_ms=latency_ms,
            status="ok",
            session_id=session_id,
            cache_hit=False,
            intent=crew_output.intent,
            guardrail_triggered=crew_output.guardrail_triggered,
            review_approved=verdict.approved,
        )

        return {
            "trace_id": trace_id,
            "session_id": session_id,
            "masked_query": masked_query,
            "crew_output": crew_output,
            "review_verdict": verdict,
            "cache_hit": False,
            "latency_ms": round(latency_ms, 2),
            "review_transcript": review_res["transcript"],
        }

    def add_document(
        self, doc: PolicyDocument, endpoint: str = "POST /add-document"
    ) -> Dict[str, Any]:
        trace_id = self.logger.new_trace_id()
        start = time.perf_counter()
        counts = self.rag.add_document(doc)
        self.cache.clear()
        latency_ms = (time.perf_counter() - start) * 1000.0
        self.logger.log_event(
            trace_id=trace_id,
            endpoint=endpoint,
            raw_query=f"add_document:{doc.doc_id}:{doc.title}",
            latency_ms=latency_ms,
            status="ok",
            intent="admin_index",
        )
        return {
            "trace_id": trace_id,
            "doc_id": doc.doc_id,
            **counts,
            "status": "indexed",
        }
