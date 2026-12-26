"""Python probe (P2a addition): ast-based syntax survival, parallel to syntax.py.

P1B-Spec stays frozen (three probes there); H1 keeps "JSON/Python" via this module.
"""

import ast

__all__ = ["check_py", "scr"]


def check_py(text: str) -> bool:
    """True iff text parses as Python. Never raises; empty-string/non-str is False
    (whitespace-only parses as empty module and yields True)."""
    if not isinstance(text, str) or text == "":
        return False
    try:
        ast.parse(text)
    except Exception:
        return False
    return True


def scr(texts) -> float:
    """Syntax-corruption rate: 1 - valid/total. Empty input yields 0.0."""
    items = list(texts) if texts is not None else []
    if not items:
        return 0.0
    valid = sum(1 for t in items if check_py(t))
    return 1.0 - valid / len(items)
