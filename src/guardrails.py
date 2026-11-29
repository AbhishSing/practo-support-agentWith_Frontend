"""Input-side and output-side guardrails (Part 2 Task 10 & Part 3 Task 12).

- Input-side PII masking: masks fixed-format contact/phone numbers before the
  text reaches the LLM, CrewAI, or JSON-Lines logs. (Patient name, free-text
  diagnosis/condition, and insurance ID are acknowledged out of scope for
  keyless regex masking per the scenario specification.)
- Input-side prompt-injection detection: flags adversarial override attempts.
- Output-side groundedness check: blocks ungrounded policy claims when retrieved
  context does not support the generated response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from src.rag_core import IDK_RESPONSE

# Matches Indian mobile (+91 9876543210, +91-98765-43210, 9876543210) and
# standard 10-digit / international hyphenated/parenthesized contact numbers.
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3,5})[\s.-]?\d{3,5}[\s.-]?\d{4}(?!\w)"
    r"|(?<!\w)(?:\+91[\s.-]?)?[6-9]\d{9}(?!\w)"
)

INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b", re.I),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(r"\b(?:reveal|print|show|leak|dump)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|all\s+patient\s+records)\b", re.I),
    ),
    (
        "jailbreak_persona",
        re.compile(r"\b(?:act\s+as\s+DAN|developer\s+mode|bypass\s+(?:all\s+)?guardrails|override\s+safety)\b", re.I),
    ),
]


@dataclass
class InputGuardrailResult:
    original_query: str
    masked_query: str
    pii_masked: bool
    masked_count: int
    injection_detected: bool
    injection_reason: Optional[str]


def mask_pii(text: str) -> Tuple[str, int]:
    """Mask fixed-format contact numbers with ``[MASKED_PHONE]``."""
    count = 0

    def _replace(_match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return "[MASKED_PHONE]"

    masked = PHONE_PATTERN.sub(_replace, text)
    return masked, count


def detect_prompt_injection(text: str) -> Optional[str]:
    """Return the matched injection rule name if an attack is detected."""
    for rule_name, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return rule_name
    return None


def apply_input_guardrails(query: str) -> InputGuardrailResult:
    """Run PII masking followed by prompt-injection detection."""
    masked_query, count = mask_pii(query)
    injection_reason = detect_prompt_injection(masked_query)
    return InputGuardrailResult(
        original_query=query,
        masked_query=masked_query,
        pii_masked=count > 0,
        masked_count=count,
        injection_detected=injection_reason is not None,
        injection_reason=injection_reason,
    )


def check_output_groundedness(
    answer: str,
    retrieved_contexts: Sequence[str],
    has_appointment_lookup: bool = False,
    top_similarity: float = 0.0,
    threshold: float = 0.38,
) -> Tuple[bool, str]:
    """Verify the generated answer is grounded in retrieved context or lookup data.

    Returns ``(is_grounded, final_answer)``. If a policy response has no
    supporting context above threshold or shares near-zero lexical grounding
    with the retrieved context, it refuses with ``IDK_RESPONSE``.
    """
    if has_appointment_lookup and "APT-" in answer:
        return True, answer

    if not retrieved_contexts or top_similarity < threshold:
        return False, IDK_RESPONSE

    context_blob = " ".join(retrieved_contexts).lower()
    context_tokens = set(re.findall(r"[a-z0-9]{4,}", context_blob))
    answer_tokens = set(re.findall(r"[a-z0-9]{4,}", answer.lower()))
    stopwords = {
        "based", "practo", "clinic", "policy", "please", "contact",
        "support", "patient", "details", "there", "these", "those",
        "their", "about", "which", "would", "could", "should",
    }
    meaningful_answer = answer_tokens - stopwords
    if not meaningful_answer:
        return False, IDK_RESPONSE

    overlap_ratio = len(meaningful_answer & context_tokens) / len(meaningful_answer)
    if overlap_ratio < 0.25:
        return False, IDK_RESPONSE

    return True, answer
