"""Deterministic, seeded Practo appointment dataset generator (Part 1, Task 1).

Design choices (also documented in README.md for reproducibility):
- SEED = 42
- NUM_RECORDS = 48
- Categories & weights:
    General Medicine (0.28), Cardiology (0.20), Dermatology (0.20),
    Pediatrics (0.16), Orthopedics (0.16)
- Statuses & weights:
    Scheduled (0.35), Completed (0.30), Cancelled (0.15),
    No-Show (0.10), Rescheduled (0.10)
- Consultation fee range:
    INR 400 to INR 1500 (specialty-tiered in INR 50 increments reflecting
    urban Indian outpatient clinic consultation fees on Practo).
- days_since_created: integer uniformly sampled in [0, 30].
- follow_up_required: boolean with p = 0.22 (targeting 10%-30%).
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any, Dict, List

SEED: int = 42
NUM_RECORDS: int = 48

CATEGORIES: List[str] = [
    "General Medicine",
    "Cardiology",
    "Dermatology",
    "Pediatrics",
    "Orthopedics",
]
CATEGORY_WEIGHTS: List[float] = [0.28, 0.20, 0.20, 0.16, 0.16]

STATUSES: List[str] = [
    "Scheduled",
    "Completed",
    "Cancelled",
    "No-Show",
    "Rescheduled",
]
STATUS_WEIGHTS: List[float] = [0.35, 0.30, 0.15, 0.10, 0.10]

SPECIALTY_FEE_RANGES: Dict[str, tuple[int, int]] = {
    "General Medicine": (400, 700),
    "Pediatrics": (500, 850),
    "Dermatology": (600, 1000),
    "Orthopedics": (700, 1200),
    "Cardiology": (900, 1500),
}

FOLLOW_UP_PROBABILITY: float = 0.22


def generate_appointments(
    seed: int = SEED, count: int = NUM_RECORDS
) -> List[Dict[str, Any]]:
    """Generate a deterministic list of Practo appointment records."""
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []

    for idx in range(1, count + 1):
        category = rng.choices(CATEGORIES, weights=CATEGORY_WEIGHTS, k=1)[0]
        status = rng.choices(STATUSES, weights=STATUS_WEIGHTS, k=1)[0]
        low_fee, high_fee = SPECIALTY_FEE_RANGES[category]
        steps = list(range(low_fee, high_fee + 1, 50))
        fee = rng.choice(steps)
        days_since_created = rng.randint(0, 30)
        follow_up_required = rng.random() < FOLLOW_UP_PROBABILITY

        records.append(
            {
                "record_id": f"APT-{1000 + idx}",
                "category": category,
                "status": status,
                "consultation_fee_inr": fee,
                "days_since_created": days_since_created,
                "follow_up_required": follow_up_required,
            }
        )

    return records


APPOINTMENTS: List[Dict[str, Any]] = generate_appointments()


def validate_dataset(records: List[Dict[str, Any]] = APPOINTMENTS) -> Dict[str, Any]:
    """Validate structural constraints and compute summary statistics."""
    if len(records) < 40:
        raise ValueError(f"Expected >= 40 records, got {len(records)}")

    cat_counts = Counter(r["category"] for r in records)
    status_counts = Counter(r["status"] for r in records)
    follow_up_count = sum(1 for r in records if r["follow_up_required"])
    follow_up_pct = (follow_up_count / len(records)) * 100.0
    days_sorted = sorted(r["days_since_created"] for r in records)
    p80_idx = int(0.8 * (len(days_sorted) - 1))
    p80_days = days_sorted[p80_idx]

    for cat in CATEGORIES:
        if cat_counts[cat] < 3:
            raise ValueError(f"Category {cat!r} has < 3 records: {cat_counts[cat]}")
    for st in STATUSES:
        if status_counts[st] < 1:
            raise ValueError(f"Status {st!r} has < 1 record: {status_counts[st]}")
    if not (10.0 <= follow_up_pct <= 30.0):
        raise ValueError(
            f"follow_up_required% {follow_up_pct:.2f}% outside [10%, 30%]"
        )

    return {
        "total_records": len(records),
        "category_counts": dict(cat_counts),
        "status_counts": dict(status_counts),
        "follow_up_count": follow_up_count,
        "follow_up_percentage": round(follow_up_pct, 2),
        "days_since_created_p80": p80_days,
        "fee_min_inr": min(r["consultation_fee_inr"] for r in records),
        "fee_max_inr": max(r["consultation_fee_inr"] for r in records),
    }


if __name__ == "__main__":
    summary = validate_dataset(APPOINTMENTS)
    print("=== Practo Appointment Dataset Validation ===")
    print(f"Total records: {summary['total_records']}")
    print("Counts per category:")
    for cat in CATEGORIES:
        print(f"  - {cat}: {summary['category_counts'][cat]}")
    print("Counts per status:")
    for st in STATUSES:
        print(f"  - {st}: {summary['status_counts'][st]}")
    print(
        f"follow_up_required=True: {summary['follow_up_count']}/{summary['total_records']} "
        f"({summary['follow_up_percentage']:.2f}%)"
    )
    print(f"Fee range: INR {summary['fee_min_inr']} - INR {summary['fee_max_inr']}")
    print(f"80th percentile days_since_created: {summary['days_since_created_p80']}")
