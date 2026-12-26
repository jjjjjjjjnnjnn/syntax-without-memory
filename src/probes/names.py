"""Name probe: exact tool-name precision (spec section 3)."""

__all__ = ["name_precision", "batch_precision"]


def name_precision(predicted_name: str, gold_name: str) -> float:
    """1.0 on exact case-sensitive match of two strings, else 0.0."""
    if (
        isinstance(predicted_name, str)
        and isinstance(gold_name, str)
        and predicted_name == gold_name
    ):
        return 1.0
    return 0.0


def batch_precision(pairs) -> float:
    """Mean name_precision over (predicted, gold) pairs. Empty yields 0.0."""
    items = list(pairs) if pairs is not None else []
    if not items:
        return 0.0
    return sum(name_precision(p, g) for p, g in items) / len(items)
