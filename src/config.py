"""Centralized runtime configuration for the Practo Domain Support Agent."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / ".chroma_db"
LOGS_DIR = BASE_DIR / "logs"
TRANSCRIPTS_DIR = BASE_DIR / "transcripts"
os.environ.setdefault("CREWAI_STORAGE_DIR", str(BASE_DIR / ".crewai_storage"))

MOCK_LLM: bool = os.environ.get("MOCK_LLM", "true").lower() in {"1", "true", "yes"}
EMBEDDING_MODEL_NAME: str = os.environ.get(
    "EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"
)

# Calibrated empirically in Task 4:
# in-scope similarity cluster: [0.5736, 0.7639]; out-of-scope cluster: [0.0648, 0.1450].
SIMILARITY_THRESHOLD: float = float(os.environ.get("SIMILARITY_THRESHOLD", "0.38"))

# Runtime governance budget caps (Task 15).
MAX_INPUT_TOKENS_PER_REQUEST: int = int(
    os.environ.get("MAX_INPUT_TOKENS_PER_REQUEST", "300")
)
MAX_COST_USD_PER_REQUEST: float = float(
    os.environ.get("MAX_COST_USD_PER_REQUEST", "0.02")
)
COST_PER_1K_TOKENS_USD: float = 0.002

# Escalation score threshold (Task 6): 80th percentile of escalation_score on APPOINTMENTS.
ESCALATION_THRESHOLD: float = float(os.environ.get("ESCALATION_THRESHOLD", "0.55"))
