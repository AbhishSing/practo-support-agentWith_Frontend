"""Deterministic offline CrewAI BaseLLM implementation for MOCK_LLM mode.

Follows both CrewAI extension guidelines:
1. Extends ``crewai.llms.base_llm.BaseLLM`` directly.
2. Never searches the system-prompt template (which contains the example line
   ``Observation: the result of the action``) for tool observations; only
   inspects assistant messages generated during the agent execution loop.
3. Never dispatches tool arguments by tool-name substrings (e.g., matching
   ``"lookup"`` would misclassify ``rag_lookup``); parses each tool's declared
   ``Tool Arguments`` schema from the prompt and dispatches by schema fields
   (``record_id`` vs ``query``).
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from crewai.llms.base_llm import BaseLLM

from src.rag_core import IDK_RESPONSE
from src.schemas import PractoSupportResponse

TOOL_BLOCK_RE = re.compile(
    r"Tool Name:\s*(?P<name>[^\n]+)\nTool Arguments:\s*(?P<args>\{[^\n]+\})",
    re.MULTILINE,
)
APT_ID_RE = re.compile(r"\bAPT-\d{4}\b", re.IGNORECASE)


class MockCrewLLM(BaseLLM):
    """Deterministic ReAct-compatible BaseLLM for offline CrewAI execution."""

    def __init__(self, model: str = "mock-practo-llm", temperature: Optional[float] = 0.0) -> None:
        super().__init__(model=model, temperature=temperature)
        self.call_count: int = 0

    def supports_stop_words(self) -> bool:
        return True

    def get_context_window_size(self) -> int:
        return 8192

    @staticmethod
    def _extract_declared_tools(system_text: str) -> List[Tuple[str, Dict[str, Any]]]:
        """Parse declared tools and their argument schemas from the system prompt."""
        marker = "You ONLY have access to the following tools"
        end_marker = "IMPORTANT: Use the following format"
        if marker not in system_text:
            return []
        section = system_text.split(marker, 1)[1]
        if end_marker in section:
            section = section.split(end_marker, 1)[0]

        tools: List[Tuple[str, Dict[str, Any]]] = []
        for match in TOOL_BLOCK_RE.finditer(section):
            name = match.group("name").strip()
            raw_args = match.group("args").strip()
            try:
                args_dict = ast.literal_eval(raw_args)
            except (ValueError, SyntaxError):
                args_dict = {}
            if isinstance(args_dict, dict):
                tools.append((name, args_dict))
        return tools

    @staticmethod
    def _extract_user_query(user_text: str) -> str:
        """Extract the original patient query from CrewAI's task prompt."""
        m = re.search(r"Patient query:\s*(.+?)(?:\n|$)", user_text)
        if m:
            return m.group(1).strip()
        if "Current Task:" in user_text:
            after = user_text.split("Current Task:", 1)[1]
            for stop_tok in ("\nThis is the expected criteria", "\n\nThis is the context", "\nBegin!"):
                if stop_tok in after:
                    after = after.split(stop_tok, 1)[0]
            return after.strip()
        return user_text.strip()

    @staticmethod
    def _extract_observations(messages: List[Dict[str, str]]) -> List[str]:
        """Extract real tool observations ONLY from assistant messages (never system prompt)."""
        observations: List[str] = []
        for msg in messages:
            if msg.get("role") != "assistant":
                continue
            content = msg.get("content", "")
            if "\nObservation:" in content:
                obs_part = content.split("\nObservation:", 1)[1].strip()
                observations.append(obs_part)
        return observations

    @staticmethod
    def _extract_upstream_context(user_text: str) -> str:
        """Extract upstream agent outputs passed to the Response Composer."""
        marker = "This is the context you're working with:"
        if marker not in user_text:
            return ""
        after = user_text.split(marker, 1)[1]
        for stop_tok in ("\n\nBegin!", "\nBegin!"):
            if stop_tok in after:
                after = after.split(stop_tok, 1)[0]
        return after.strip()

    def _handle_tool_agent(
        self,
        declared_tools: List[Tuple[str, Dict[str, Any]]],
        query: str,
        observations: List[str],
    ) -> str:
        """Emit either a schema-dispatched tool Action or a Final Answer from Observation."""
        if observations:
            latest_obs = observations[-1]
            return (
                "Thought: I have received the tool observation and can now return the result.\n"
                f"Final Answer: {latest_obs}"
            )

        apt_match = APT_ID_RE.search(query)
        # Dispatch strictly by declared argument schema fields, never tool name substrings.
        for tool_name, arg_schema in declared_tools:
            if "record_id" in arg_schema:
                if apt_match:
                    record_id = apt_match.group(0).upper()
                    payload = json.dumps({"record_id": record_id})
                    return (
                        f"Thought: The query references appointment {record_id}, so I will call the record_id schema tool.\n"
                        f"Action: {tool_name}\n"
                        f"Action Input: {payload}"
                    )
                return (
                    "Thought: No appointment record_id was found in the patient query.\n"
                    'Final Answer: {"found": false, "skipped": true, "reason": "No appointment record_id in query"}'
                )

            if "query" in arg_schema:
                # Strip pure appointment-status phrasing if both exist, or pass full query.
                clean_q = APT_ID_RE.sub("", query).strip() or query
                # If query is purely "check status of APT-1001" without policy terms, skip policy RAG.
                pure_status_only = bool(apt_match) and len(
                    [w for w in re.findall(r"[a-z]+", clean_q.lower()) if w not in {
                        "check", "status", "of", "appointment", "my", "the", "what", "is",
                        "for", "please", "tell", "me", "and", "lookup", "record", "id"
                    }]
                ) == 0
                if pure_status_only:
                    return (
                        "Thought: The query only requests appointment status, so no policy lookup is needed.\n"
                        'Final Answer: {"skipped": true, "reason": "Pure appointment lookup query"}'
                    )
                payload = json.dumps({"query": query})
                return (
                    "Thought: I will search the Practo clinic-policy knowledge base using the query schema tool.\n"
                    f"Action: {tool_name}\n"
                    f"Action Input: {payload}"
                )

        return (
            "Thought: No matching tool schema was found.\n"
            'Final Answer: {"error": "No matching tool schema"}'
        )

    def _compose_structured_response(self, query: str, upstream_context: str) -> str:
        """Synthesize a PractoSupportResponse JSON object from upstream tool observations."""
        rag_data: Optional[Dict[str, Any]] = None
        apt_data: Optional[Dict[str, Any]] = None

        # Parse JSON objects embedded in upstream task context.
        for line in upstream_context.splitlines():
            line_s = line.strip()
            if not (line_s.startswith("{") and line_s.endswith("}")):
                continue
            try:
                obj = json.loads(line_s)
            except json.JSONDecodeError:
                continue
            if "escalation_score" in obj or ("record_id" in obj and "found" in obj):
                apt_data = obj
            elif "retrieved_doc_ids" in obj or "fallback_triggered" in obj:
                rag_data = obj

        # Fallback regex scan if JSON spans text.
        if rag_data is None and '"retrieved_doc_ids"' in upstream_context:
            m = re.search(r"\{[^{}]*\"retrieved_doc_ids\".*?\}", upstream_context, re.DOTALL)
            if m:
                try:
                    rag_data = json.loads(m.group(0))
                except json.JSONDecodeError:
                    pass
        if apt_data is None and '"record_id"' in upstream_context:
            m = re.search(r"\{[^{}]*\"record_id\".*?\}", upstream_context, re.DOTALL)
            if m:
                try:
                    apt_data = json.loads(m.group(0))
                except json.JSONDecodeError:
                    pass

        sources: List[str] = []
        parts: List[str] = []
        grounded = True
        intent: str = "policy"
        apt_id: Optional[str] = None
        esc_score: Optional[float] = None
        rec_esc: Optional[bool] = None

        has_rag = rag_data is not None and not rag_data.get("skipped")
        has_apt = apt_data is not None and not apt_data.get("skipped")

        if has_apt and apt_data is not None:
            if apt_data.get("found"):
                apt_id = apt_data["record_id"]
                esc_score = float(apt_data["escalation_score"])
                rec_esc = bool(apt_data["recommend_escalation"])
                sources.append(apt_id)
                esc_note = (
                    "Priority care-team escalation is recommended."
                    if rec_esc
                    else "No immediate escalation is required."
                )
                parts.append(
                    f"Appointment {apt_id} ({apt_data['category']}) is currently {apt_data['status']} "
                    f"with a consultation fee of INR {apt_data['consultation_fee_inr']}. "
                    f"It was created {apt_data['days_since_created']} days ago "
                    f"(follow_up_required={apt_data['follow_up_required']}), yielding an escalation score "
                    f"of {esc_score:.4f} (threshold {apt_data['escalation_threshold']}). {esc_note}"
                )
            else:
                apt_id = apt_data.get("record_id")
                parts.append(apt_data.get("error", "Appointment record was not found."))
                grounded = False

        if has_rag and rag_data is not None:
            if rag_data.get("grounded") and not rag_data.get("fallback_triggered"):
                sources.extend(rag_data.get("retrieved_doc_ids", []))
                parts.append(rag_data["answer"])
            elif not has_apt:
                parts.append(rag_data.get("answer", IDK_RESPONSE))
                grounded = False

        if has_apt and has_rag and (rag_data and rag_data.get("grounded")):
            intent = "combined"
        elif has_apt:
            intent = "appointment_status"
        elif not grounded:
            intent = "out_of_scope"
        else:
            intent = "policy"

        if not parts:
            parts.append(IDK_RESPONSE)
            grounded = False
            intent = "out_of_scope"

        response_obj = PractoSupportResponse(
            answer=" ".join(parts),
            intent=intent,  # type: ignore[arg-type]
            appointment_record_id=apt_id,
            escalation_score=esc_score,
            recommend_escalation=rec_esc,
            sources=list(dict.fromkeys(sources)),
            grounded=grounded,
            guardrail_triggered=None,
        )
        return (
            "Thought: I now can give a great answer\n"
            f"Final Answer: {response_obj.model_dump_json()}"
        )

    def call(
        self,
        messages: Union[str, List[Dict[str, str]]],
        tools: Optional[List[dict]] = None,
        callbacks: Optional[List[Any]] = None,
        available_functions: Optional[Dict[str, Any]] = None,
    ) -> str:
        self.call_count += 1
        if isinstance(messages, str):
            msg_list = [{"role": "user", "content": messages}]
        else:
            msg_list = list(messages)

        system_text = next(
            (m.get("content", "") for m in msg_list if m.get("role") == "system"),
            "",
        )
        user_text = next(
            (m.get("content", "") for m in msg_list if m.get("role") == "user"),
            "",
        )
        declared_tools = self._extract_declared_tools(system_text)
        query = self._extract_user_query(user_text)
        observations = self._extract_observations(msg_list)

        if declared_tools:
            return self._handle_tool_agent(declared_tools, query, observations)

        upstream_context = self._extract_upstream_context(user_text)
        return self._compose_structured_response(query, upstream_context)
