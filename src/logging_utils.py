"""ELK-style structured JSON-Lines request logger with PII masking (Part 3 Task 12)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from src.config import LOGS_DIR
from src.guardrails import mask_pii


class StructuredJSONLLogger:
    """Writes one JSON-Lines record per request with trace_id, timing, and masked query."""

    def __init__(self, log_file: Optional[Path] = None) -> None:
        self.log_file = log_file or (LOGS_DIR / "requests.jsonl")
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def new_trace_id() -> str:
        return uuid.uuid4().hex

    def log_event(
        self,
        *,
        trace_id: str,
        endpoint: str,
        raw_query: str,
        latency_ms: float,
        status: str,
        session_id: str = "default",
        cache_hit: bool = False,
        intent: Optional[str] = None,
        guardrail_triggered: Optional[str] = None,
        review_approved: Optional[bool] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # Always mask fixed-format PII before touching disk.
        masked_text, pii_count = mask_pii(raw_query)
        entry: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "trace_id": trace_id,
            "endpoint": endpoint,
            "session_id": session_id,
            "masked_query": masked_text,
            "pii_redactions": pii_count,
            "status": status,
            "cache_hit": cache_hit,
            "intent": intent,
            "guardrail_triggered": guardrail_triggered,
            "review_approved": review_approved,
            "latency_ms": round(latency_ms, 2),
        }
        if extra:
            entry["extra"] = extra

        with self.log_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry
