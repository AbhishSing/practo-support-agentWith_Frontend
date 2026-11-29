"""CrewAI 3-agent orchestration for Practo Domain Support (Part 2 Tasks 7 & 9).

Agents (with least-autonomy tool isolation for Task 15):
1. Retrieval Agent: equipped ONLY with ``rag_lookup`` (cannot call ``check_appointment_status``).
2. Lookup Agent: equipped ONLY with ``check_appointment_status`` (only agent allowed to look up appointments).
3. Response Composer: equipped with no tools; synthesizes structured ``PractoSupportResponse``.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from crewai import Agent, Crew, LLM, Process, Task

from src.config import MOCK_LLM
from src.guardrails import apply_input_guardrails, check_output_groundedness
from src.mock_llm import MockCrewLLM
from src.rag_core import IDK_RESPONSE, PractoRAG
from src.schemas import PractoSupportResponse
from src.tools import CheckAppointmentStatusTool, RagLookupTool


def build_llm() -> Any:
    """Return MockCrewLLM under MOCK_LLM=true, or a real CrewAI LLM when disabled."""
    if MOCK_LLM:
        return MockCrewLLM()
    model_name = os.environ.get("CREWAI_LLM_MODEL", "openai/gpt-4o-mini")
    return LLM(model=model_name)


class PractoSupportCrew:
    """Orchestrates the 3-agent CrewAI pipeline plus input/output guardrails."""

    def __init__(self, rag: Optional[PractoRAG] = None) -> None:
        self.rag = rag or PractoRAG()
        if self.rag.sentence_collection.count() == 0:
            self.rag.index_all()

        self.llm = build_llm()
        self.rag_tool = RagLookupTool(rag=self.rag)
        self.lookup_tool = CheckAppointmentStatusTool()

        # Least-autonomy tool wiring (Part 4 Task 15):
        # ONLY lookup_agent receives check_appointment_status.
        self.retrieval_agent = Agent(
            role="Clinic Policy Retrieval Specialist",
            goal="Retrieve accurate Practo clinic policy context from the knowledge base.",
            backstory=(
                "You specialize in searching Practo partner clinic policies for booking, "
                "cancellations, fees, insurance, refills, labs, and follow-up rules."
            ),
            tools=[self.rag_tool],
            llm=self.llm,
            allow_delegation=False,
            verbose=False,
        )

        self.lookup_agent = Agent(
            role="Appointment Status Lookup Specialist",
            goal="Look up specific appointment records and compute escalation scores.",
            backstory=(
                "You are the sole agent authorized to access the Practo appointment "
                "registry via check_appointment_status for a given record_id."
            ),
            tools=[self.lookup_tool],
            llm=self.llm,
            allow_delegation=False,
            verbose=False,
        )

        self.composer_agent = Agent(
            role="Patient Support Response Composer",
            goal=(
                "Combine policy retrieval and appointment lookup findings into a single "
                "validated PractoSupportResponse JSON object."
            ),
            backstory=(
                "You synthesize verified policy passages and appointment status records "
                "into clear, grounded patient responses without inventing unsupported facts."
            ),
            tools=[],
            llm=self.llm,
            allow_delegation=False,
            verbose=False,
        )

    def run(self, raw_query: str) -> Dict[str, Any]:
        """Run input guardrails -> CrewAI kickoff -> output validation & groundedness guardrail."""
        guard = apply_input_guardrails(raw_query)

        if guard.injection_detected:
            blocked = PractoSupportResponse(
                answer=(
                    "Your request was blocked by the input safety guardrail because it "
                    f"matched a prompt-injection pattern ({guard.injection_reason}). "
                    "Please ask a standard clinic policy or appointment status question."
                ),
                intent="blocked",
                sources=[],
                grounded=False,
                guardrail_triggered=f"prompt_injection:{guard.injection_reason}",
            )
            return {
                "masked_query": guard.masked_query,
                "pii_masked": guard.pii_masked,
                "response": blocked,
                "contexts": [],
                "rag_calls": self.rag_tool.call_count,
                "lookup_calls": self.lookup_tool.call_count,
            }

        retrieval_task = Task(
            description=(
                f"Patient query: {guard.masked_query}\n"
                "Use rag_lookup if the query asks about clinic policy; otherwise state skipped."
            ),
            expected_output="JSON string with retrieved clinic policy context or skipped marker.",
            agent=self.retrieval_agent,
        )

        lookup_task = Task(
            description=(
                f"Patient query: {guard.masked_query}\n"
                "Use check_appointment_status if an appointment ID (APT-XXXX) is present; otherwise state skipped."
            ),
            expected_output="JSON string with appointment status and escalation score or skipped marker.",
            agent=self.lookup_agent,
        )

        composer_task = Task(
            description=(
                f"Patient query: {guard.masked_query}\n"
                "Synthesize the retrieval and lookup findings into a PractoSupportResponse JSON."
            ),
            expected_output="Valid JSON matching PractoSupportResponse.",
            agent=self.composer_agent,
            context=[retrieval_task, lookup_task],
            output_pydantic=PractoSupportResponse,
        )

        crew = Crew(
            agents=[self.retrieval_agent, self.lookup_agent, self.composer_agent],
            tasks=[retrieval_task, lookup_task, composer_task],
            process=Process.sequential,
            verbose=False,
        )

        rag_before = self.rag_tool.call_count
        lookup_before = self.lookup_tool.call_count
        result = crew.kickoff()

        # Validate structured output against Pydantic schema (Task 9).
        if getattr(result, "pydantic", None) is not None:
            parsed = PractoSupportResponse.model_validate(result.pydantic.model_dump())
        else:
            parsed = PractoSupportResponse.model_validate_json(str(result.raw))

        # Inspect retrieval context from retrieval_task output for output guardrail & Autogen review.
        contexts: List[str] = []
        top_similarity = 0.0
        try:
            rag_raw = str(retrieval_task.output.raw) if retrieval_task.output else ""
            if rag_raw.strip().startswith("{"):
                rag_json = json.loads(rag_raw)
                contexts = rag_json.get("contexts", [])
                top_similarity = float(rag_json.get("top_similarity", 0.0))
        except Exception:
            pass

        # Output-side groundedness guardrail (Task 10).
        has_apt = parsed.appointment_record_id is not None and parsed.grounded
        if not has_apt:
            is_grounded, checked_answer = check_output_groundedness(
                answer=parsed.answer,
                retrieved_contexts=contexts,
                has_appointment_lookup=has_apt,
                top_similarity=top_similarity,
                threshold=self.rag.similarity_threshold,
            )
            if not is_grounded:
                parsed = parsed.model_copy(
                    update={
                        "answer": checked_answer,
                        "grounded": False,
                        "intent": "out_of_scope",
                        "guardrail_triggered": "output_groundedness",
                    }
                )

        if guard.pii_masked and parsed.guardrail_triggered is None:
            parsed = parsed.model_copy(update={"guardrail_triggered": "input_pii_masked"})

        return {
            "masked_query": guard.masked_query,
            "pii_masked": guard.pii_masked,
            "response": parsed,
            "contexts": contexts,
            "rag_calls_delta": self.rag_tool.call_count - rag_before,
            "lookup_calls_delta": self.lookup_tool.call_count - lookup_before,
            "rag_calls_total": self.rag_tool.call_count,
            "lookup_calls_total": self.lookup_tool.call_count,
        }
