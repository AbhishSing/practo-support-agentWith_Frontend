"""Four-layer AI Governance model enforcement (Part 4 Task 15).

Layers covered:
1. Data & Knowledge Governance: curated Practo KB + synthetic seeded dataset.
2. Model & Agent Governance (Application Layer):
   - Least-autonomy enforcement: ONLY Lookup Agent has ``check_appointment_status``.
   - Explicit system risk classification (High Risk — healthcare/patient data).
3. Runtime & Operational Governance (Runtime Layer):
   - Per-request token & USD cost budget enforcement rejecting oversized requests.
4. Oversight & Audit Governance:
   - Autogen compliance review + masked JSONL trace logging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from src.config import (
    COST_PER_1K_TOKENS_USD,
    MAX_COST_USD_PER_REQUEST,
    MAX_INPUT_TOKENS_PER_REQUEST,
)


RISK_CLASSIFICATION: Dict[str, str] = {
    "risk_level": "High",
    "domain": "Healthcare (Practo Patient Support)",
    "justification": (
        "Under the Low/Medium/High AI-risk taxonomy (Low: summarization/transcription; "
        "Medium: code generation/customer support tickets; High: medical data, hiring "
        "decisions, financial data), this system is classified as HIGH RISK because it "
        "handles patient appointment metadata, clinical follow-up urgency flags, and "
        "healthcare policy guidance where inaccurate answers (e.g., wrong emergency "
        "protocol, wrong medication refill rule, or leaked contact numbers) directly "
        "impact patient safety and privacy."
    ),
}


@dataclass(frozen=True)
class BudgetCheckResult:
    allowed: bool
    estimated_tokens: int
    estimated_cost_usd: float
    max_tokens: int
    max_cost_usd: float
    reason: str


def estimate_tokens(text: str) -> int:
    """Deterministic token estimator (~1.33 tokens per whitespace word)."""
    words = len(text.split())
    return max(1, int(round(words * 1.33)))


def enforce_runtime_budget(
    query: str,
    max_tokens: int = MAX_INPUT_TOKENS_PER_REQUEST,
    max_cost_usd: float = MAX_COST_USD_PER_REQUEST,
) -> BudgetCheckResult:
    """Reject oversized requests before invoking the multi-agent crew."""
    tokens = estimate_tokens(query)
    # Include estimated crew/review multiplier (3 CrewAI agents + 2 Autogen reviewers ~= 6x).
    projected_total_tokens = tokens * 6
    estimated_cost = round((projected_total_tokens / 1000.0) * COST_PER_1K_TOKENS_USD, 6)

    if tokens > max_tokens or estimated_cost > max_cost_usd:
        return BudgetCheckResult(
            allowed=False,
            estimated_tokens=tokens,
            estimated_cost_usd=estimated_cost,
            max_tokens=max_tokens,
            max_cost_usd=max_cost_usd,
            reason=(
                f"Request rejected by Runtime Governance budget cap: "
                f"input_tokens={tokens} (limit={max_tokens}), "
                f"projected_cost_usd=${estimated_cost:.6f} (limit=${max_cost_usd:.4f})."
            ),
        )

    return BudgetCheckResult(
        allowed=True,
        estimated_tokens=tokens,
        estimated_cost_usd=estimated_cost,
        max_tokens=max_tokens,
        max_cost_usd=max_cost_usd,
        reason="Within runtime token and cost budget.",
    )


def verify_least_autonomy(crew_instance: Any) -> Dict[str, Any]:
    """Programmatically verify that ONLY Lookup Agent holds check_appointment_status."""
    agents_report: List[Dict[str, Any]] = []
    violations: List[str] = []

    for agent in (
        crew_instance.retrieval_agent,
        crew_instance.lookup_agent,
        crew_instance.composer_agent,
    ):
        tool_names = [t.name for t in getattr(agent, "tools", [])]
        has_lookup = "check_appointment_status" in tool_names
        is_lookup_agent = agent is crew_instance.lookup_agent
        if has_lookup and not is_lookup_agent:
            violations.append(f"{agent.role} unexpectedly has check_appointment_status")
        if is_lookup_agent and not has_lookup:
            violations.append("Lookup Agent is missing check_appointment_status")
        agents_report.append(
            {
                "role": agent.role,
                "tools": tool_names,
                "can_call_check_appointment_status": has_lookup,
            }
        )

    return {
        "compliant": len(violations) == 0,
        "violations": violations,
        "agents": agents_report,
        "explanation": (
            "Application-layer least autonomy is enforced by isolating tool bindings per role: "
            "only the Appointment Status Lookup Specialist receives check_appointment_status; "
            "the Retrieval Specialist receives only rag_lookup, and the Response Composer has "
            "zero tools. Neither Retrieval nor Composer can query patient appointment records."
        ),
    }


def guarded_tool_call_attempt(agent: Any, tool_name: str) -> Dict[str, Any]:
    """Demonstrate attempting to invoke ``tool_name`` from an agent's toolset."""
    available = {t.name: t for t in getattr(agent, "tools", [])}
    if tool_name not in available:
        return {
            "allowed": False,
            "agent_role": agent.role,
            "requested_tool": tool_name,
            "reason": f"Access denied by least-autonomy guard: {agent.role} is not wired with {tool_name}.",
        }
    return {
        "allowed": True,
        "agent_role": agent.role,
        "requested_tool": tool_name,
        "reason": f"{agent.role} is authorized to invoke {tool_name}.",
    }
