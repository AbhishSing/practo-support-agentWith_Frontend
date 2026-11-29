"""In-memory normalized-query response cache (Part 4 Task 16)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Optional


def normalize_query(query: str) -> str:
    """Normalize whitespace, casing, and trailing punctuation for cache keys."""
    collapsed = re.sub(r"\s+", " ", query.strip().lower())
    return collapsed.rstrip("?.! ")


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0


class QueryResponseCache:
    """In-memory cache keyed by normalized query string."""

    def __init__(self) -> None:
        self._entries: Dict[str, Dict[str, Any]] = {}
        self.stats = CacheStats()

    def get(self, query: str) -> Optional[Dict[str, Any]]:
        key = normalize_query(query)
        if key in self._entries:
            self.stats.hits += 1
            return self._entries[key]
        self.stats.misses += 1
        return None

    def set(self, query: str, payload: Dict[str, Any]) -> None:
        key = normalize_query(query)
        self._entries[key] = payload

    def clear(self) -> None:
        self._entries.clear()
        self.stats = CacheStats()
