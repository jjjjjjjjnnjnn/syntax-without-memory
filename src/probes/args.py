"""Argument probe: required-arg recall and unknown-arg overhang (spec section 3)."""

__all__ = ["args_recall", "unknown_args"]


def args_recall(gold_required: list, call_args: dict) -> float:
    """Share of required args present in call_args.

    Empty call_args (or None) yields 0.0 whenever anything is
    required; vacuous 1.0 when nothing is required.
    """
    required = list(gold_required) if gold_required is not None else []
    if not required:
        return 1.0
    args = call_args if isinstance(call_args, dict) else {}
    if not args:
        return 0.0
    hit = sum(1 for a in required if a in args)
    return hit / len(required)


def unknown_args(gold_properties: list, call_args: dict) -> list:
    """Keys of call_args outside gold_properties, sorted (no dict order)."""
    props = set(gold_properties) if gold_properties is not None else set()
    args = call_args if isinstance(call_args, dict) else {}
    return sorted(k for k in args if k not in props)
