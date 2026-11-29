"""LangChain session-based conversational memory (Part 2 Task 8).

Uses ``InMemoryChatMessageHistory`` and ``RunnableWithMessageHistory`` to
preserve multi-turn conversation state per ``session_id`` in memory, and
resolves follow-up references (such as pronouns referring to a previously
mentioned appointment ID or policy topic) before invoking the CrewAI crew.
"""

from __future__ import annotations

import re
from typing import Dict, List

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory

APT_ID_RE = re.compile(r"\bAPT-\d{4}\b", re.IGNORECASE)


class SessionMemoryManager:
    """Manages per-session chat history using LangChain RunnableWithMessageHistory."""

    def __init__(self) -> None:
        self._store: Dict[str, InMemoryChatMessageHistory] = {}
        self._prompt = ChatPromptTemplate.from_messages(
            [
                MessagesPlaceholder(variable_name="history"),
                ("human", "{input}"),
            ]
        )
        self._chain = self._prompt | RunnableLambda(self._enrich_with_history)
        self.with_history = RunnableWithMessageHistory(
            self._chain,
            self._get_session_history,
            input_messages_key="input",
            history_messages_key="history",
        )

    def _get_session_history(self, session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in self._store:
            self._store[session_id] = InMemoryChatMessageHistory()
        return self._store[session_id]

    @staticmethod
    def _enrich_with_history(prompt_value: object) -> str:
        """Resolve follow-up context from prior turns without leaking raw PII."""
        messages: List[BaseMessage] = getattr(prompt_value, "messages", [])
        if not messages:
            return ""
        current_query = str(messages[-1].content)
        prior_messages = messages[:-1]
        if not prior_messages:
            return current_query

        # Extract any appointment ID mentioned in earlier turns if omitted now.
        if not APT_ID_RE.search(current_query):
            for msg in reversed(prior_messages):
                match = APT_ID_RE.search(str(msg.content))
                if match:
                    apt_id = match.group(0).upper()
                    return (
                        f"{current_query} "
                        f"(Conversation context: referring to previously discussed appointment {apt_id})"
                    )

        # Otherwise include a compact topic hint from the immediately preceding human turn.
        prior_human = [
            str(m.content) for m in prior_messages if getattr(m, "type", "") == "human"
        ]
        if prior_human:
            return (
                f"{current_query} "
                f"(Conversation context from earlier turn: {prior_human[-1]})"
            )
        return current_query

    def contextualize_and_record_user(self, session_id: str, masked_query: str) -> str:
        """Contextualize ``masked_query`` using session history and record the turn."""
        contextualized: str = self.with_history.invoke(
            {"input": masked_query},
            config={"configurable": {"session_id": session_id}},
        )
        return contextualized

    def record_assistant_reply(self, session_id: str, reply: str) -> None:
        """Append assistant reply to the session's InMemoryChatMessageHistory."""
        history = self._get_session_history(session_id)
        history.add_ai_message(reply)

    def get_history_messages(self, session_id: str) -> List[Dict[str, str]]:
        """Return serialized message history for inspection or transcripts."""
        history = self._get_session_history(session_id)
        return [
            {"role": getattr(m, "type", "message"), "content": str(m.content)}
            for m in history.messages
        ]

    def reset_session(self, session_id: str) -> None:
        """Clear a session's in-memory history."""
        self._store.pop(session_id, None)
