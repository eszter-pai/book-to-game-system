from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List


BOOK_GENRES = ["fantasy", "science fiction", "romance", "thriller", "suspense"]


def env_int(name: str, default: int) -> int:
    """Read an integer from an environment variable, falling back to default."""
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def unique(seq: Iterable[Any]) -> List[Any]:
    """De-duplicate a sequence while preserving insertion order."""
    seen: Dict[Any, bool] = {}
    out: List[Any] = []
    for item in seq:
        if item not in seen:
            seen[item] = True
            out.append(item)
    return out


def safe_description(desc: Any) -> str | None:
    """Normalize an Open Library description to a plain string.

    The API sometimes returns a plain string, sometimes a dict like
    {"value": "...", "type": "/type/text"}. Returns None if empty.
    """
    if isinstance(desc, str):
        return desc.strip() or None
    if isinstance(desc, dict) and "value" in desc:
        val = str(desc.get("value", "")).strip()
        return val or None
    return None
