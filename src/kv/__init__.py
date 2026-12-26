"""P5 real KV-cache eviction package (Track B). Self-written from zero.

Import-isolation: ``policies``/``positions`` are stdlib-only and always
importable; ``cache`` needs torch+transformers and is imported best-effort so
that the pure-policy tests run without the ML stack.
"""

from . import artifacts, policies, positions

try:  # pragma: no cover - trivial guard, exercised on every import
    from .cache import (EvictionLedger, EvictingCache, EvictingLayer,
                        make_policy_fn)
    HAS_TORCH = True
except ImportError:  # torch/transformers absent -> policies remain usable
    EvictionLedger = EvictingCache = EvictingLayer = make_policy_fn = None
    HAS_TORCH = False

__all__ = ["HAS_TORCH", "EvictionLedger", "EvictingCache", "EvictingLayer",
           "make_policy_fn", "artifacts", "policies", "positions"]
