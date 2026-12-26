"""Syntax probe: JSON parseability and syntax-corruption rate (spec section 3)."""

import json

__all__ = ["check_json", "scr"]


def check_json(text: str) -> bool:
    """True iff text parses as JSON. Never raises; empty/non-str is False."""
    if not isinstance(text, str) or text == "":
        return False
    try:
        json.loads(text)
    except Exception:
        return False
    return True


def scr(texts) -> float:
    """Syntax-corruption rate: 1 - valid/total. Empty input yields 0.0."""
    items = list(texts) if texts is not None else []
    if not items:
        return 0.0
    valid = sum(1 for t in items if check_json(t))
    return 1.0 - valid / len(items)
