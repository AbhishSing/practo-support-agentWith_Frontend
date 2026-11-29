"""Centralized runtime configuration for the Practo Domain Support Agent.

Sets offline / zero-telemetry defaults before downstream imports so that
CrewAI, OpenTelemetry, and HuggingFace Hub never attempt outbound network
calls when running under ``MOCK_LLM=true``.
"""

from __future__ import annotations

import os
from pathlib import Path

# Disable telemetry and network hubs before importing CrewAI / Transformers.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / ".chroma_db"
LOGS_DIR = BASE_DIR / "logs"
TRANSCRIPTS_DIR = BASE_DIR / "transcripts"

MOCK_LLM: bool = os.environ.get("MOCK_LLM", "true").lower() in {"1", "true", "yes"}
EMBEDDING_MODEL_NAME: str = os.environ.get(
    "EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"
)

# Empirically calibrated in Part 1 Task 4 (between in-scope and out-of-scope clusters).
# Updated after running calibration; see README.md for measured cosine similarities.
SIMILARITY_THRESHOLD: float = float(os.environ.get("SIMILARITY_THRESHOLD", "0.35"))

# Runtime governance cost/token budget (Part 4 Task 15).
MAX_INPUT_TOKENS_PER_REQUEST: int = int(
    os.environ.get("MAX_INPUT_TOKENS_PER_REQUEST", "300")
)
MAX_COST_USD_PER_REQUEST: float = float(
    os.environ.get("MAX_COST_USD_PER_REQUEST", "0.02")
)
COST_PER_1K_TOKENS_USD: float = 0.002

# Escalation threshold derived from dataset distribution (Part 2 Task 6).
ESCALATION_THRESHOLD: float = float(os.environ.get("ESCALATION_THRESHOLD", "0.65"))
