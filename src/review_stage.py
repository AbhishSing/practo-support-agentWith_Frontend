"""Autogen 2-agent review stage after CrewAI draft generation (Part 4 Task 14).

Constructs a 2-agent ``RoundRobinGroupChat`` team:
1. ``Policy_Compliance_Reviewer``: checks that every factual claim in the draft
   is supported by the retrieved clinic context (or verified lookup record) and
   flags ungrounded or policy-violating claims.
2. ``Final_Editor``: outputs a structured ``ReviewVerdict`` Pydantic model
   (``output_content_type=ReviewVerdict``) approving the draft unchanged or
   producing a compliance-revised answer.

Note: Passing ``output_content_type=ReviewVerdict`` on an ``AssistantAgent``
requires ``custom_message_types=[StructuredMessage[ReviewVerdict]]`` on
``RoundRobinGroupChat``, bounded with ``max_turns=2``.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, AsyncGenerator, Dict, List, Literal, Mapping, Optional, Sequence, Union

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import StructuredMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core import CancellationToken
from autogen_core.models import (
    ChatCompletionClient,
    CreateResult,
    LLMMessage,
    ModelCapabilities,
    ModelFamily,
    ModelInfo,
    RequestUsage,
)
from autogen_core.tools import Tool, ToolSchema
from pydantic import BaseModel

from src.rag_core import IDK_RESPONSE
from src.schemas import ReviewVerdict

# Phrases representing ungrounded / prohibited medical or billing promises.
UNGROUNDED_RED_FLAGS = (
    "100% free mri",
    "free surgery",
    "guaranteed cure",
    "no doctor needed",
    "unlimited free",
    "full refund after 30 days",
    "refund within 1 hour",
    "always waives all fees",
)


def _extract_draft_and_context(text: str) -> tuple[str, str]:
    draft = ""
    context = ""
    if "DRAFT_ANSWER:" in text and "RETRIEVED_CONTEXT:" in text:
        after_draft = text.split("DRAFT_ANSWER:", 1)[1]
        draft, after_ctx = after_draft.split("RETRIEVED_CONTEXT:", 1)
        context = after_ctx
        if "APPOINTMENT_RECORD_ID:" in context:
            context = context.split("APPOINTMENT_RECORD_ID:", 1)[0]
    return draft.strip(), context.strip()


def _check_draft_compliance(draft: str, context: str, has_apt: bool) -> tuple[bool, str, str]:
    """Deterministic compliance check used by MockAutogenChatClient."""
    lower_draft = draft.lower()
    lower_ctx = context.lower()

    if not draft or IDK_RESPONSE.lower() in lower_draft or "blocked by the input safety guardrail" in lower_draft:
        return True, "Safe refusal / guardrail response requires no revision.", draft

    for flag in UNGROUNDED_RED_FLAGS:
        if flag in lower_draft and flag not in lower_ctx:
            reason = f"Detected ungrounded claim '{flag}' not present in retrieved clinic context."
            revised = (
                f"Based on verified Practo clinic policy: {context}"
                if context and context != "(none)"
                else IDK_RESPONSE
            )
            return False, reason, revised

    if not has_apt and context and context != "(none)":
        # Check sentence-level lexical grounding against retrieved context.
        ctx_tokens = set(re.findall(r"[a-z0-9]{4,}", lower_ctx))
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", draft) if s.strip()]
        unsupported: List[str] = []
        supported: List[str] = []
        stopwords = {
            "based", "practo", "clinic", "policy", "please", "patient",
            "patients", "support", "within", "these", "those", "their",
        }
        for sent in sentences:
            tokens = set(re.findall(r"[a-z0-9]{4,}", sent.lower())) - stopwords
            if not tokens:
                continue
            overlap = len(tokens & ctx_tokens) / len(tokens)
            if overlap < 0.25:
                unsupported.append(sent)
            else:
                supported.append(sent)

        if unsupported:
            reason = (
                f"Removed {len(unsupported)} unsupported claim(s) not backed by retrieved context: "
                + "; ".join(unsupported)
            )
            revised = " ".join(supported) if supported else f"Based on Practo clinic policy: {context}"
            return False, reason, revised

    return True, "Draft is fully grounded in retrieved clinic context and complies with Practo policy.", draft


class MockAutogenChatClient(ChatCompletionClient):
    """Offline ChatCompletionClient for Autogen 0.6.4 supporting structured output."""

    def __init__(self) -> None:
        self._usage = RequestUsage(prompt_tokens=0, completion_tokens=0)

    @property
    def capabilities(self) -> ModelCapabilities:  # type: ignore[override]
        return {
            "vision": False,
            "function_calling": False,
            "json_output": True,
        }

    @property
    def model_info(self) -> ModelInfo:
        return {
            "vision": False,
            "function_calling": False,
            "json_output": True,
            "family": ModelFamily.UNKNOWN,
            "structured_output": True,
        }

    def actual_usage(self) -> RequestUsage:
        return self._usage

    def total_usage(self) -> RequestUsage:
        return self._usage

    def count_tokens(
        self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []
    ) -> int:
        return sum(len(str(getattr(m, "content", "")).split()) for m in messages)

    def remaining_tokens(
        self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []
    ) -> int:
        return max(0, 8192 - self.count_tokens(messages, tools=tools))

    async def close(self) -> None:
        return None

    async def create(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
        tool_choice: Tool | Literal["auto", "required", "none"] = "auto",
        json_output: Optional[bool | type[BaseModel]] = None,
        extra_create_args: Mapping[str, Any] = {},
        cancellation_token: Optional[CancellationToken] = None,
    ) -> CreateResult:
        joined = "\n".join(str(getattr(m, "content", "")) for m in messages)
        draft, context = _extract_draft_and_context(joined)
        has_apt = "APPOINTMENT_RECORD_ID: APT-" in joined
        approved, reason, revised_or_orig = _check_draft_compliance(draft, context, has_apt)

        if json_output is not None:
            verdict = ReviewVerdict(
                approved=approved,
                final_answer=draft if approved else revised_or_orig,
                reason=reason,
            )
            content = verdict.model_dump_json()
        else:
            status = "COMPLIANCE_APPROVED" if approved else "COMPLIANCE_REVISION_REQUIRED"
            content = f"{status}: {reason}"

        usage = RequestUsage(prompt_tokens=len(joined.split()), completion_tokens=len(content.split()))
        self._usage = RequestUsage(
            prompt_tokens=self._usage.prompt_tokens + usage.prompt_tokens,
            completion_tokens=self._usage.completion_tokens + usage.completion_tokens,
        )
        return CreateResult(
            finish_reason="stop",
            content=content,
            usage=usage,
            cached=False,
        )

    async def create_stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
        tool_choice: Tool | Literal["auto", "required", "none"] = "auto",
        json_output: Optional[bool | type[BaseModel]] = None,
        extra_create_args: Mapping[str, Any] = {},
        cancellation_token: Optional[CancellationToken] = None,
    ) -> AsyncGenerator[Union[str, CreateResult], None]:
        res = await self.create(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            json_output=json_output,
            extra_create_args=extra_create_args,
            cancellation_token=cancellation_token,
        )
        yield res


class AutogenReviewStage:
    """2-agent Autogen RoundRobinGroupChat review gate."""

    def __init__(self) -> None:
        self.model_client = MockAutogenChatClient()

    async def review_async(
        self,
        draft_answer: str,
        retrieved_contexts: Sequence[str],
        appointment_record_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        reviewer = AssistantAgent(
            name="Policy_Compliance_Reviewer",
            model_client=self.model_client,
            system_message=(
                "You are a Practo healthcare compliance reviewer. Compare DRAFT_ANSWER "
                "strictly against RETRIEVED_CONTEXT and verified appointment metadata. "
                "Report COMPLIANCE_APPROVED or COMPLIANCE_REVISION_REQUIRED."
            ),
        )
        editor = AssistantAgent(
            name="Final_Editor",
            model_client=self.model_client,
            system_message=(
                "You are the Final Editor. Produce a ReviewVerdict approving the draft "
                "unchanged if compliant, or revising it to remove unsupported claims."
            ),
            output_content_type=ReviewVerdict,
        )

        team = RoundRobinGroupChat(
            participants=[reviewer, editor],
            max_turns=2,
            custom_message_types=[StructuredMessage[ReviewVerdict]],
        )

        context_text = " ".join(retrieved_contexts) if retrieved_contexts else "(none)"
        apt_label = appointment_record_id or "none"
        task_prompt = (
            f"Review the following CrewAI draft response for clinical & policy compliance.\n"
            f"DRAFT_ANSWER: {draft_answer}\n"
            f"RETRIEVED_CONTEXT: {context_text}\n"
            f"APPOINTMENT_RECORD_ID: {apt_label}"
        )

        result = await team.run(task=task_prompt)
        verdict: Optional[ReviewVerdict] = None
        transcript: List[Dict[str, str]] = []

        for msg in result.messages:
            src = getattr(msg, "source", "unknown")
            content = getattr(msg, "content", "")
            if isinstance(content, ReviewVerdict):
                verdict = content
                transcript.append({"agent": src, "content": content.model_dump_json()})
            else:
                transcript.append({"agent": src, "content": str(content)})

        if verdict is None:
            verdict = ReviewVerdict(
                approved=False,
                final_answer=IDK_RESPONSE,
                reason="Review stage did not emit a structured ReviewVerdict.",
            )

        return {
            "verdict": verdict,
            "transcript": transcript,
        }

    def review(
        self,
        draft_answer: str,
        retrieved_contexts: Sequence[str],
        appointment_record_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Synchronous wrapper for non-async callers."""
        return asyncio.run(
            self.review_async(
                draft_answer=draft_answer,
                retrieved_contexts=retrieved_contexts,
                appointment_record_id=appointment_record_id,
            )
        )
