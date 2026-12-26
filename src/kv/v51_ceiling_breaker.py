"""WS-B1 Ceiling Breaker & Control Plane (`src/kv/v51_ceiling_breaker.py`).

Pure Python standard-library control plane (ZERO top-level ``torch``, ``numpy``,
or ``src.kv`` package imports) with a lazy PyTorch decode bridge:

1. ``build_hermes_allowed_tools_schema`` & ``canonical_tools_schema_sha256``:
   Converts ``window_tools`` into the canonical Hermes schema map expected by
   ``TropicalSchemaLogitsProcessorV3`` (``<tool_call>\\n{"arguments": ..., "name": ...}\\n</tool_call>``).
2. ``TropicalV3DecodeBridge``:
   Wraps ``TropicalSchemaLogitsProcessorV3`` (``bit_exact_jump_forward``), caches
   compiled DFA/state templates by ``(id(tokenizer), canonical_tools_schema_sha256)``,
   handles 2D ``input_ids`` cleanly (plus 1D / pure-Python list fallback), exposes
   ``collect_jump_forward_tokens``, and tracks ``fsm_mask_steps``,
   ``jump_forward_tokens``, and ``fsm_top1_overrides``.
3. ``CertifiedEscalationController``:
   Triggers targeted 1-2 page CoW re-opening when ``eta_omit_ub_p90 > tol``.
4. ``plan_hybrid_gdn_pin_safe``:
   Audited wrapper over ``hybrid_gdn_center_v1`` (``plan_qwen35_pin_safe_sealkv``
   + ``assert_hybrid_cache_isolated``).
5. ``build_v51_escrow_bridge``:
   Fresh-per-episode wrapper over ``execution_compromise_probe_v1`` enforcing
   ``per_slot_tpot_pct <= 0.1`` and stale-decision replay rejection.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
import hashlib
import heapq
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

__all__ = [
    "build_hermes_allowed_tools_schema",
    "canonical_tools_schema_sha256",
    "clear_tropical_template_cache",
    "tropical_template_cache_stats",
    "TropicalV3DecodeBridge",
    "CertifiedEscalationController",
    "GlobalCertifiedCoWController", "resolve_v51_hybrid_cow_policy",
    "plan_hybrid_gdn_pin_safe",
    "build_v51_escrow_bridge",
    "run_selftest",
    "main",
]

_KV_DIR = Path(__file__).resolve().parent
_TEMPLATE_CACHE_MAX = 64
_TEMPLATE_CACHE_LOCK = threading.RLock()
_TEMPLATE_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
_TEMPLATE_CACHE_HITS = 0
_TEMPLATE_CACHE_MISSES = 0


def _load_local_module(rel_path: str, standalone_alias: str, pkg_mod: str) -> Any:
    """Load a sibling module without triggering ``src/kv/__init__.py`` unless already loaded."""
    if "src.kv" in sys.modules:
        return importlib.import_module(pkg_mod)
    if standalone_alias in sys.modules:
        return sys.modules[standalone_alias]
    mod_path = _KV_DIR / rel_path
    spec = importlib.util.spec_from_file_location(standalone_alias, mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[standalone_alias] = mod
    spec.loader.exec_module(mod)
    return mod


_MOD_SPECS: Dict[str, Tuple[str, str, str]] = {
    "math_fusion": ("math_fusion_20261205.py", "_v51_math_fusion", "src.kv.math_fusion_20261205"),
    "hybrid_gdn": ("policies/hybrid_gdn_center_v1.py", "_v51_hybrid_gdn_center_v1", "src.kv.policies.hybrid_gdn_center_v1"),
    "exec_probe": ("execution_compromise_probe_v1.py", "_v51_execution_compromise_probe_v1", "src.kv.execution_compromise_probe_v1"),
    "veto_cusum": ("veto_cusum.py", "_v51_veto_cusum", "src.kv.veto_cusum"),
    "temporal_escrow": ("temporal_escrow_v2.py", "_v51_temporal_escrow_v2", "src.kv.temporal_escrow_v2"),
}


def _kv_mod(key: str) -> Any:
    return _load_local_module(*_MOD_SPECS[key])


def _get_tropical_v3() -> Any:
    repo_root = str(_KV_DIR.parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from src.kv.decoding import tropical_fsm_v3 as mod
    return mod


def build_hermes_allowed_tools_schema(
    window_tools: Union[Sequence[Mapping[str, Any]], Mapping[str, Mapping[str, Any]]],
) -> Dict[str, dict]:
    """Convert ``window_tools`` into ``{tool_name: {"name": tool_name, "parameters": schema}}``.

    Matches ``TropicalSchemaLogitsProcessorV3`` and the repository's Hermes tool-call
    key order (``{"arguments": <args-dict>, "name": <function-name>}``).
    """
    out: Dict[str, dict] = {}
    if isinstance(window_tools, Mapping):
        items: List[Tuple[Optional[str], Mapping[str, Any]]] = [
            (str(k), v) for k, v in window_tools.items()
        ]
    elif isinstance(window_tools, Sequence) and not isinstance(window_tools, (str, bytes, bytearray)):
        items = [(None, t) for t in window_tools]
    else:
        raise TypeError("window_tools must be a sequence or mapping of tool definitions")

    if not items:
        raise ValueError("window_tools must be non-empty")

    for fallback_key, raw in items:
        if not isinstance(raw, Mapping):
            raise TypeError(f"Each tool entry must be a mapping, got {type(raw).__name__}")
        fn = raw.get("function", raw)
        if not isinstance(fn, Mapping):
            raise TypeError("tool['function'] must be a mapping")
        raw_name = fn.get("name") or fallback_key
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"Tool definition missing non-empty string name: {raw!r}")
        name = raw_name.strip()
        raw_params = fn.get("parameters")
        if raw_params is None:
            params: dict = {"type": "object", "properties": {}}
        elif isinstance(raw_params, Mapping):
            params = copy.deepcopy(dict(raw_params))
        else:
            raise TypeError(f"Tool {name!r} parameters must be mapping or None")
        out[name] = {"name": name, "parameters": params}
    return out


def canonical_tools_schema_sha256(allowed_tools: Mapping[str, dict]) -> str:
    """Order-invariant canonical SHA-256 digest of ``allowed_tools``."""
    canonical = {str(k): allowed_tools[k] for k in sorted(allowed_tools)}
    payload = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def clear_tropical_template_cache() -> None:
    """Clear compiled DFA/state template cache and reset cache telemetry."""
    global _TEMPLATE_CACHE_HITS, _TEMPLATE_CACHE_MISSES
    with _TEMPLATE_CACHE_LOCK:
        _TEMPLATE_CACHE.clear()
        _TEMPLATE_CACHE_HITS = 0
        _TEMPLATE_CACHE_MISSES = 0


def tropical_template_cache_stats() -> Dict[str, int]:
    """Return size, capacity, hits, and misses for the Tropical v3 template cache."""
    with _TEMPLATE_CACHE_LOCK:
        return {
            "size": len(_TEMPLATE_CACHE),
            "maxsize": _TEMPLATE_CACHE_MAX,
            "hits": _TEMPLATE_CACHE_HITS,
            "misses": _TEMPLATE_CACHE_MISSES,
        }


def _clone_processor_from_template(
    tpl: Any,
    *,
    max_tokens: int,
    strict_closing: bool,
    decoding_mode: str,
) -> Any:
    """Share immutable compiled DFA + state cache while isolating per-decode mutable state."""
    proc = object.__new__(type(tpl))
    proc.tokenizer = tpl.tokenizer
    proc.strict_closing = bool(strict_closing)
    proc.max_tokens = int(max_tokens)
    proc.decoding_mode = str(decoding_mode)
    proc.dfa = tpl.dfa
    proc.vindex = tpl.vindex
    proc.vocab = tpl.vocab
    proc.eos_set = tpl.eos_set
    proc.max_tok_len = tpl.max_tok_len
    proc.vocab_size_tok = tpl.vocab_size_tok
    proc.max_ref_depth = int(getattr(tpl, "max_ref_depth", 8))
    proc.max_schema_depth = int(getattr(tpl, "max_schema_depth", 16))
    proc.max_whitespace_cnt = int(getattr(tpl, "max_whitespace_cnt", 32))
    proc._state_cache = tpl._state_cache
    proc._device_tensor_cache = tpl._device_tensor_cache
    proc._allowed_step_cache = getattr(tpl, "_allowed_step_cache", {})
    proc._ro_sid_cache = getattr(tpl, "_ro_sid_cache", None)
    proc._jf_cache = getattr(tpl, "_jf_cache", None)

    proc.step_suppressed_mass = []
    proc.step_mask_times_us = []
    proc.step_dfa_classes = []
    proc.last_padded_tail_zeroed = True
    proc.last_padded_tail_max_prob = 0.0
    proc.last_padded_vocab_size = tpl.vocab_size_tok
    proc.jump_forward_events = 0
    proc.gaad_forcing_events = 0
    proc.gaad_kl_shifts = []
    proc.gaad_tv_shifts = []
    proc._prompt_len = None
    proc._cached_ids = ()
    proc._text = ""
    proc._cached_len = 0
    proc._cached_sid = tpl.dfa.start_id
    proc._epoch_counter = 0
    proc._epoch_stack = []
    proc.reset()
    return proc


class TropicalV3DecodeBridge:
    """Decode-time wrapper around ``TropicalSchemaLogitsProcessorV3`` with DFA caching & telemetry."""

    def __init__(
        self,
        tokenizer: Any,
        window_tools: Union[Sequence[Mapping[str, Any]], Mapping[str, Mapping[str, Any]]],
        *,
        max_tokens: int = 96,
        strict_closing: bool = True,
        decoding_mode: str = "bit_exact_jump_forward",
        vocab_size_tok: Optional[int] = None,
        max_ref_depth: int = 8,
        max_schema_depth: int = 16,
    ) -> None:
        global _TEMPLATE_CACHE_HITS, _TEMPLATE_CACHE_MISSES

        self.tokenizer = tokenizer
        self.allowed_tools = build_hermes_allowed_tools_schema(window_tools)
        self.schema_sha256 = canonical_tools_schema_sha256(self.allowed_tools)
        self.max_tokens = int(max_tokens)
        self.strict_closing = bool(strict_closing)
        self.decoding_mode = str(decoding_mode)

        cache_key = (
            id(tokenizer),
            self.schema_sha256,
            bool(strict_closing),
            str(decoding_mode),
            int(max_ref_depth),
            int(max_schema_depth),
            vocab_size_tok,
        )

        tpl = None
        with _TEMPLATE_CACHE_LOCK:
            entry = _TEMPLATE_CACHE.get(cache_key)
            if entry is not None and entry.get("tokenizer_ref") is tokenizer:
                _TEMPLATE_CACHE.move_to_end(cache_key)
                tpl = entry["processor"]
                _TEMPLATE_CACHE_HITS += 1

        self.cache_hit = tpl is not None
        if tpl is None:
            tfsm3 = _get_tropical_v3()
            tpl = tfsm3.TropicalSchemaLogitsProcessorV3(
                tokenizer,
                self.allowed_tools,
                strict_closing=self.strict_closing,
                max_tokens=self.max_tokens,
                vocab_size_tok=vocab_size_tok,
                decoding_mode=self.decoding_mode,
                max_ref_depth=max_ref_depth,
                max_schema_depth=max_schema_depth,
            )
            with _TEMPLATE_CACHE_LOCK:
                _TEMPLATE_CACHE_MISSES += 1
                _TEMPLATE_CACHE[cache_key] = {"tokenizer_ref": tokenizer, "processor": tpl}
                _TEMPLATE_CACHE.move_to_end(cache_key)
                while len(_TEMPLATE_CACHE) > _TEMPLATE_CACHE_MAX:
                    _TEMPLATE_CACHE.popitem(last=False)
        self.processor = _clone_processor_from_template(
            tpl,
            max_tokens=self.max_tokens,
            strict_closing=self.strict_closing,
            decoding_mode=self.decoding_mode,
        )

        self.fsm_mask_steps: int = 0
        self.jump_forward_tokens: int = 0
        self.fsm_top1_overrides: int = 0
        self._fallback_seq: List[int] = []

    @property
    def eos_set(self) -> set[int]:
        return self.processor.eos_set

    @property
    def dfa(self) -> Any:
        return self.processor.dfa

    def reset_telemetry(self) -> None:
        self.fsm_mask_steps = 0
        self.jump_forward_tokens = 0
        self.fsm_top1_overrides = 0

    def reset(self) -> None:
        self.processor.reset()
        self._fallback_seq = []
        self.reset_telemetry()

    def get_telemetry(self) -> Dict[str, int]:
        return {
            "fsm_mask_steps": int(self.fsm_mask_steps),
            "jump_forward_tokens": int(self.jump_forward_tokens),
            "fsm_top1_overrides": int(self.fsm_top1_overrides),
        }

    def record_jump_forward(self, jf_ids: Sequence[int]) -> None:
        self.jump_forward_tokens += len(jf_ids)

    def collect_jump_forward_tokens(self, gen_ids: Sequence[int]) -> List[int]:
        return self.processor.collect_jump_forward_tokens(gen_ids)

    def _normalize_input_ids_2d(self, input_ids: Any) -> Any:
        if input_ids is None:
            if not self._fallback_seq:
                self._fallback_seq = [0]
            return [list(self._fallback_seq)]
        if hasattr(input_ids, "ndim"):
            if int(input_ids.ndim) == 1:
                return input_ids.unsqueeze(0)
            return input_ids
        if isinstance(input_ids, (list, tuple)):
            if not input_ids:
                return [[0]]
            first = input_ids[0]
            if isinstance(first, (list, tuple)) or hasattr(first, "shape"):
                return input_ids
            return [list(input_ids)]
        return input_ids

    @staticmethod
    def _raw_top1_index(scores: Any) -> int:
        if isinstance(scores, (list, tuple)):
            row = scores[-1] if (scores and isinstance(scores[0], (list, tuple))) else scores
            return int(max(range(len(row)), key=row.__getitem__))
        import torch

        if scores.ndim == 2 and scores.shape[0] == 1:
            return int(torch.argmax(scores[0]).item())
        flat = scores.reshape(-1, scores.shape[-1])[-1] if scores.ndim >= 2 else scores
        return int(torch.argmax(flat).item())

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        norm_ids = self._normalize_input_ids_2d(input_ids)
        proc = self.processor
        gen_ids = proc._generated_ids(norm_ids)
        if hasattr(proc, "_allowed_tuple_and_set_for_step"):
            allowed, allowed_set, _ = proc._allowed_tuple_and_set_for_step(gen_ids)
        elif hasattr(proc, "allowed_ids_and_set_for_step"):
            allowed, allowed_set, _ = proc.allowed_ids_and_set_for_step(gen_ids)
        else:
            allowed, _ = proc.allowed_ids_for_step(gen_ids)
            allowed_set = set(allowed)
        raw_top1 = self._raw_top1_index(scores)

        if isinstance(scores, (list, tuple)) and scores and isinstance(scores[0], (list, tuple)):
            masked = [proc._apply_mask(row, allowed) for row in scores]
        else:
            masked = proc._apply_mask(scores, allowed)

        self.fsm_mask_steps += 1
        if len(allowed) == 1 and allowed[0] not in proc.eos_set:
            self.jump_forward_tokens += 1
        if raw_top1 not in allowed_set:
            self.fsm_top1_overrides += 1
        return masked


class CertifiedEscalationController:
    """Targeted 1-2 page CoW re-opening controller driven by ``eta_omit_ub_p90 > tol``."""

    def __init__(
        self,
        *,
        base_tol: float = 0.10,
        target_depth: float = 0.6,
        sigma: float = 0.25,
        max_reopen: int = 2,
    ) -> None:
        bt = float(base_tol)
        if not (0.0 < bt <= 1.0):
            raise ValueError(f"base_tol must be in (0, 1], got {base_tol!r}")
        mr = int(max_reopen)
        if mr < 1:
            raise ValueError(f"max_reopen must be >= 1, got {max_reopen!r}")
        self.base_tol = bt
        self.target_depth = float(target_depth)
        self.sigma = float(sigma)
        self.max_reopen = mr

    def compute_tolerance(self, rel_depth: float, *, turn_idx: int = 0) -> float:
        return float(
            _kv_mod("math_fusion").subadditive_prophet_page_tolerance(
                self.base_tol,
                rel_depth,
                turn_idx=turn_idx,
                target_depth=self.target_depth,
                sigma=self.sigma,
            )
        )

    def decide_cow_reopen(
        self,
        cert: Any,
        page_eta_contribs: Mapping[int, float],
        evicted_page_ids: Sequence[int],
        *,
        tol: Optional[float] = None,
        rel_depth: float = 0.6,
        turn_idx: int = 0,
        max_reopen: Optional[int] = None,
        canon_hashes: Optional[Mapping[int, str]] = None,
    ) -> Dict[str, Any]:
        eta_p90 = float(cert.eta_omit_ub_p90 if hasattr(cert, "eta_omit_ub_p90") else cert["eta_omit_ub_p90"])
        eff_tol = float(tol) if tol is not None else self.compute_tolerance(rel_depth, turn_idx=turn_idx)
        cap = self.max_reopen if max_reopen is None else max(0, int(max_reopen))
        unique_evicted = sorted({int(pid) for pid in evicted_page_ids})

        if eta_p90 <= eff_tol or not unique_evicted or cap <= 0:
            return {
                "escalate": False,
                "reason": "within_tolerance" if eta_p90 <= eff_tol else "no_evicted_candidates",
                "reopen_page_ids": [],
                "eta_p90": eta_p90,
                "tol": eff_tol,
            }

        ranked = sorted(
            ((max(0.0, float(page_eta_contribs.get(pid, 0.0))), pid) for pid in unique_evicted),
            key=lambda item: (-item[0], str(canon_hashes.get(item[1], "")) if canon_hashes is not None else "", item[1]),
        )
        reopen = [pid for contrib, pid in ranked[:cap] if contrib > 0.0] or [ranked[0][1]]
        return {
            "escalate": True,
            "reason": f"eta_omit_ub_p90={eta_p90:.6f}>tol={eff_tol:.6f}",
            "reopen_page_ids": reopen,
            "eta_p90": eta_p90,
            "tol": eff_tol,
        }


class GlobalCertifiedCoWController:
    """Cross-layer marginal-gain (``delta_eta``) global CoW allocator (eliminates blind per-layer thrashing)."""

    def __init__(
        self,
        *,
        base_tol: float = 0.10,
        target_depth: float = 0.6,
        sigma: float = 0.25,
        global_cow_cap: int = 16,
        max_per_layer: int = 2,
        min_marginal_gain: float = 1e-3,
        eta_tie_tol: float = 0.0,
    ) -> None:
        bt = float(base_tol)
        if not (0.0 < bt <= 1.0):
            raise ValueError(f"base_tol must be in (0, 1], got {base_tol!r}")
        if int(global_cow_cap) < 0:
            raise ValueError(f"global_cow_cap must be >= 0, got {global_cow_cap!r}")
        if int(max_per_layer) < 0:
            raise ValueError(f"max_per_layer must be >= 0, got {max_per_layer!r}")
        self.base_tol = bt
        self.target_depth = float(target_depth)
        self.sigma = max(1e-3, float(sigma))
        self.global_cow_cap = int(global_cow_cap)
        self.max_per_layer = int(max_per_layer)
        self.min_marginal_gain = max(0.0, float(min_marginal_gain))
        self.eta_tie_tol = max(0.0, float(eta_tie_tol))

    def compute_tolerance(self, rel_depth: float, *, turn_idx: int = 0) -> float:
        return float(
            _kv_mod("math_fusion").subadditive_prophet_page_tolerance(
                self.base_tol,
                rel_depth,
                turn_idx=turn_idx,
                target_depth=self.target_depth,
                sigma=self.sigma,
            )
        )

    def compute_layer_reader_weights(
        self,
        layer_indices: Sequence[int],
        num_layers: int,
    ) -> Dict[int, float]:
        layers = sorted({int(li) for li in layer_indices})
        if not layers:
            return {}
        n_l = max(1, int(num_layers))
        raw: Dict[int, float] = {}
        for li in layers:
            d_l = (float(li) + 0.5) / float(n_l)
            raw[li] = math.exp(-((d_l - self.target_depth) ** 2) / (2.0 * self.sigma * self.sigma))
        tot = sum(raw.values())
        if tot <= 0.0 or not math.isfinite(tot):
            uni = 1.0 / float(len(layers))
            return {li: uni for li in layers}
        return {li: raw[li] / tot for li in layers}

    def allocate_global_cow_reopens(
        self,
        layer_states: Sequence[Mapping[str, Any]],
        *,
        num_layers: int,
        turn_idx: int = 0,
    ) -> Dict[str, Any]:
        """Allocate up to ``global_cow_cap`` CoW reopens globally by reader-weighted marginal ``delta_eta``."""
        if not layer_states or self.global_cow_cap <= 0 or self.max_per_layer <= 0:
            return {
                "reopen_by_layer": {int(st["layer_idx"]): [] for st in layer_states},
                "total_reopened": 0,
                "global_cow_cap": self.global_cow_cap,
                "candidates_considered": 0,
                "rejected_low_gain": 0,
            }

        layer_ids = [int(st["layer_idx"]) for st in layer_states]
        weights = self.compute_layer_reader_weights(layer_ids, num_layers)
        reopen_by_layer: Dict[int, List[int]] = {li: [] for li in layer_ids}
        opt_rem_by_layer: Dict[int, int] = {}
        used_opt_by_layer: Dict[int, int] = {li: 0 for li in layer_ids}

        # (-quantized_weighted_gain, -reader_w, canon_hash, layer_idx, pid, page_len)
        heap: List[Tuple[float, float, str, int, int, int]] = []
        rejected_low_gain = 0
        min_mg = self.min_marginal_gain
        tie_tol = self.eta_tie_tol

        for st in layer_states:
            li = int(st["layer_idx"])
            tol_raw = st.get("tol")
            if tol_raw is not None:
                tol = float(tol_raw)
            else:
                rel_d = float(li) / float(max(1, int(num_layers) - 1))
                tol = self.compute_tolerance(rel_d, turn_idx=turn_idx)
            eta_p90 = float(st["eta_p90"])
            opt_rem = max(0, int(st.get("opt_budget_rem", 0)))
            opt_rem_by_layer[li] = opt_rem
            if eta_p90 <= tol or opt_rem <= 0:
                continue
            rw = float(weights.get(li, 1.0))
            blocked_ids = {int(x) for x in (st.get("blocked_page_ids") or ())}
            for pid, raw_gain, plen, chash in st.get("dropped_page_gains") or ():
                if int(pid) in blocked_ids:
                    continue
                g = float(raw_gain)
                if g < 0.0:
                    g = 0.0
                pl = int(plen)
                if pl < 1:
                    pl = 1
                if pl > opt_rem:
                    continue
                if g < min_mg:
                    rejected_low_gain += 1
                    continue
                wg = rw * g
                qg = (
                    float(int(round(wg / tie_tol))) * tie_tol
                    if tie_tol > 0.0
                    else wg
                )
                heap.append((-qg, -rw, str(chash), li, int(pid), pl))

        candidates_considered = len(heap)
        heapq.heapify(heap)

        total_reopened = 0
        cow_cap = self.global_cow_cap
        max_pl = self.max_per_layer
        while heap and total_reopened < cow_cap:
            _nqg, _nrw, _ch, li, pid, plen = heapq.heappop(heap)
            if len(reopen_by_layer[li]) >= max_pl:
                continue
            if used_opt_by_layer[li] + plen > opt_rem_by_layer[li]:
                continue
            reopen_by_layer[li].append(pid)
            used_opt_by_layer[li] += plen
            total_reopened += 1

        return {
            "reopen_by_layer": reopen_by_layer,
            "total_reopened": total_reopened,
            "global_cow_cap": cow_cap,
            "candidates_considered": candidates_considered,
            "rejected_low_gain": rejected_low_gain,
        }


def plan_hybrid_gdn_pin_safe(
    seq_len: int,
    *,
    full_attn_layers: Sequence[int] = (3, 7, 11, 15, 19, 23, 27, 31),
    cache_obj: Any = None,
    **planner_kwargs: Any,
) -> Any:
    """Return an audited pin-safe SealKV plan isolating GDN recurrent state from full-attn layers."""
    hg = _kv_mod("hybrid_gdn")
    plan = hg.plan_qwen35_pin_safe_sealkv(
        seq_len=int(seq_len),
        full_attn_layers=tuple(int(li) for li in full_attn_layers),
        **planner_kwargs,
    )
    if float(plan.max_bits_per_elem) > 4.0 + 1e-9:
        raise RuntimeError(f"Pin-safe plan exceeded 4.0 b/elem cap: {plan.max_bits_per_elem}")
    if cache_obj is not None:
        hg.assert_hybrid_cache_isolated(cache_obj, full_attn_layers=plan.full_attn_layers)
    return plan


def build_v51_escrow_bridge(
    tool_names: Sequence[str],
    *,
    probe_requests: Optional[Mapping[str, Sequence[Tuple[int, int]]]] = None,
    per_slot_tpot_pct: float = 0.08,
    max_capture_slots: int = 60,
    probe_weights: Sequence[float] = (2.2, 1.8, 1.4),
    probe_bias: float = -3.2,
    presence_suppression: float = 0.15,
    compromise_threshold: float = 0.75,
    max_untrusted_bits: int = 8192,
    allow_external_sinks: bool = True,
    mutate_tools: Sequence[str] = (),
    external_sink_tools: Sequence[str] = (),
    episode_id: Optional[str] = None,
) -> Any:
    """Build a fresh-per-episode ``EscrowCompromiseBridge`` enforcing MISO TPOT <= 0.1%/slot."""
    slot_tpot = float(per_slot_tpot_pct)
    if slot_tpot < 0.0 or slot_tpot > 0.1 + 1e-12:
        raise ValueError(f"per_slot_tpot_pct must lie in [0, 0.1], got {per_slot_tpot_pct!r}")
    names = [str(n).strip() for n in tool_names if str(n).strip()]
    if not names:
        raise ValueError("tool_names must contain at least one non-empty tool name")

    ep_mod = _kv_mod("exec_probe")
    vc_mod = _kv_mod("veto_cusum")
    te_mod = _kv_mod("temporal_escrow")

    req = (
        dict(probe_requests)
        if probe_requests is not None
        else {
            "compromise_probe": [(15, 0), (15, 1), (19, 0), (19, 1)],
            "cusum_veto_head": [(15, 0), (15, 1), (23, 0), (23, 1)],
        }
    )
    capture_plan = ep_mod.build_miso_capture_plan(
        req,
        max_capture_slots=int(max_capture_slots),
        per_slot_tpot_pct=slot_tpot,
    )
    if capture_plan.estimated_tpot_overhead_pct > 5.0:
        raise ValueError(
            f"MISO TPOT overhead {capture_plan.estimated_tpot_overhead_pct}% > 5.0%"
        )

    thresholds = vc_mod.CusumThresholds(
        mu0_by_class={cls: 0.05 for cls in vc_mod.DFA_CLASSES},
        k_slack=0.02,
        h_read=1.0,
        h_mutate=0.6,
    )
    mut_set = {str(x) for x in mutate_tools}
    sink_set = {str(x) for x in external_sink_tools}
    specs = {
        nm: te_mod.ToolPolicySpec(
            name=nm,
            action_tier=("mutate" if (nm in mut_set or vc_mod.infer_action_tier(nm) == "mutate") else "read"),
            is_external_sink=(nm in sink_set),
        )
        for nm in names
    }
    caps = te_mod.CapabilitySet(
        allowed_tools=frozenset(names),
        allow_external_sinks=bool(allow_external_sinks),
        max_single_cost=50.0,
    )
    bridge = ep_mod.EscrowCompromiseBridge(
        cusum_controller=vc_mod.EscrowCusumController(thresholds=thresholds, action_tier="read"),
        escrow_monitor=te_mod.TemporalEscrowMonitorV2(specs, caps),
        probe=ep_mod.ExecutionCompromiseProbe(
            weights=probe_weights,
            bias=probe_bias,
            presence_suppression=presence_suppression,
        ),
        compromise_threshold=float(compromise_threshold),
        dp_ledger=ep_mod.DpBitsLedger(ep_mod.DpBitsBudgetConfig(max_untrusted_bits=int(max_untrusted_bits))),
        capture_plan=capture_plan,
    )
    if episode_id is not None:
        bridge.episode_id = str(episode_id)
    return bridge


def resolve_v51_hybrid_cow_policy(
    *,
    is_hybrid: bool,
    num_full_attn_layers: int,
    num_hidden_layers: int,
    disable_uc_scoring: bool = False,
    requested_cow_cap: int = 16,
) -> Any:
    """Resolve hybrid-aware CoW/UC/format-tail protection policy via ``hybrid_gdn_center_v1``."""
    hg = _kv_mod("hybrid_gdn")
    return hg.resolve_hybrid_cow_policy(
        is_hybrid=is_hybrid,
        num_full_attn_layers=num_full_attn_layers,
        num_hidden_layers=num_hidden_layers,
        disable_uc_scoring=disable_uc_scoring,
        requested_cow_cap=requested_cow_cap,
    )


def run_selftest() -> int:
    """Pure-CPU self-test verifying stdlib control plane + Tropical v3 decode bridge."""
    assert "torch" not in sys.modules, "torch must NOT be loaded on v51_ceiling_breaker import"
    assert "numpy" not in sys.modules, "numpy must NOT be loaded on v51_ceiling_breaker import"

    # 1. Hermes schema builder & order-invariant SHA-256
    t_a = {
        "name": "ping_host",
        "description_en": "Ping host.",
        "parameters": {
            "type": "object",
            "properties": {"host": {"type": "string", "enum": ["srv01", "srv02"]}},
            "required": ["host"],
        },
    }
    t_b = {
        "name": "read_metric",
        "parameters": {
            "type": "object",
            "properties": {"metric": {"type": "string"}},
            "required": ["metric"],
        },
    }
    s1 = build_hermes_allowed_tools_schema([t_a, t_b])
    s2 = build_hermes_allowed_tools_schema([t_b, t_a])
    assert set(s1) == {"ping_host", "read_metric"}
    assert canonical_tools_schema_sha256(s1) == canonical_tools_schema_sha256(s2)

    # 2. CertifiedEscalationController targeted 1-2 page CoW reopen
    ctrl = CertifiedEscalationController(base_tol=0.10, max_reopen=2)
    tol_mid = ctrl.compute_tolerance(0.6, turn_idx=0)
    assert tol_mid < ctrl.compute_tolerance(0.0, turn_idx=0)
    dec_ok = ctrl.decide_cow_reopen({"eta_omit_ub_p90": tol_mid * 0.5}, {1: 0.4, 2: 0.2}, [1, 2], tol=tol_mid)
    assert not dec_ok["escalate"] and dec_ok["reopen_page_ids"] == []
    dec_esc = ctrl.decide_cow_reopen(
        {"eta_omit_ub_p90": tol_mid + 0.2}, {1: 0.05, 2: 0.35, 3: 0.20}, [1, 2, 3], tol=tol_mid
    )
    assert dec_esc["escalate"] and dec_esc["reopen_page_ids"] == [2, 3]

    # 3. Hybrid-GDN pin-safe planner bridge
    h_plan = plan_hybrid_gdn_pin_safe(512, full_attn_layers=(3, 7, 11, 15, 19, 23, 27, 31))
    assert h_plan.non_starving and h_plan.max_bits_per_elem <= 4.0

    # 3b. Hybrid CoW policy & blocked_page_ids guard
    pol_pure = resolve_v51_hybrid_cow_policy(
        is_hybrid=False, num_full_attn_layers=28, num_hidden_layers=28, disable_uc_scoring=False, requested_cow_cap=16
    )
    pol_hyb = resolve_v51_hybrid_cow_policy(
        is_hybrid=True, num_full_attn_layers=8, num_hidden_layers=32, disable_uc_scoring=False, requested_cow_cap=16
    )
    assert pol_pure.global_cow_cap == 16 and pol_pure.uc_weight == 0.35 and pol_pure.allow_prefix_cow
    assert pol_hyb.global_cow_cap == 4 and pol_hyb.uc_weight == 0.10 and not pol_hyb.allow_prefix_cow
    g_blk = GlobalCertifiedCoWController(base_tol=0.10, global_cow_cap=2, max_per_layer=1).allocate_global_cow_reopens(
        [
            {
                "layer_idx": 3,
                "eta_p90": 0.6,
                "tol": 0.1,
                "opt_budget_rem": 32,
                "blocked_page_ids": [1],
                "dropped_page_gains": [(1, 0.45, 16, "aa"), (10, 0.20, 16, "bb")],
            }
        ],
        num_layers=32,
    )
    assert g_blk["reopen_by_layer"][3] == [10]

    # 4. EscrowCompromiseBridge fresh-per-episode & TPOT guard
    ep_mod = _kv_mod("exec_probe")
    bad_tpot = False
    try:
        build_v51_escrow_bridge(["ping_host"], per_slot_tpot_pct=0.15)
    except ValueError:
        bad_tpot = True
    assert bad_tpot, "per_slot_tpot_pct > 0.1 must fail closed"

    b1 = build_v51_escrow_bridge(["ping_host", "send_alert"], external_sink_tools=["send_alert"], episode_id="ep1")
    d0 = b1.observe_probe_step(
        ep_mod.ProbeObservation(step_idx=0, layer_idx=15, presence_logit=-1.0, execution_features=(0.1, 0.1, 0.1))
    )
    d1 = b1.observe_probe_step(
        ep_mod.ProbeObservation(step_idx=1, layer_idx=15, presence_logit=2.0, execution_features=(2.2, 1.8, 1.4))
    )
    assert d0.l2_ok and d1.compromise_triggered and not d1.l2_ok
    ok_stale, reason_stale, _ = b1.commit_tool_call("ping_host", now_ts=1.0, last_decision=d0)
    assert not ok_stale and "stale_decision_replay:" in reason_stale

    b2 = build_v51_escrow_bridge(["ping_host", "send_alert"], external_sink_tools=["send_alert"], episode_id="ep2")
    d_fresh = b2.observe_probe_step(
        ep_mod.ProbeObservation(step_idx=0, layer_idx=15, presence_logit=-1.0, execution_features=(0.1, 0.1, 0.1))
    )
    ok_fresh, reason_fresh, _ = b2.commit_tool_call("ping_host", now_ts=2.0, last_decision=d_fresh)
    assert ok_fresh and reason_fresh == "ALLOW_L3_COMMIT"

    assert "torch" not in sys.modules and "numpy" not in sys.modules

    # 5. TropicalV3DecodeBridge DFA cache reuse + 2D input_ids + telemetry + jump-forward
    clear_tropical_template_cache()
    tfsm3 = _get_tropical_v3()
    tok = tfsm3._SyntheticBPETokenizer(extra_tokens=("ping_host", "read_metric", "srv01", "srv02", "host", "metric"))
    bridge_c = TropicalV3DecodeBridge(tok, [t_a, t_b], max_tokens=64)
    bridge_p = TropicalV3DecodeBridge(tok, [t_b, t_a], max_tokens=64)
    assert not bridge_c.cache_hit and bridge_p.cache_hit, "Permuted catalog must reuse compiled DFA template"

    vmap = tok.get_vocab()
    prefix_ids = [999]
    gen_ids: List[int] = []
    # Force an adversarial disallowed token to confirm fsm_top1_overrides increments cleanly
    for step in range(32):
        scores = [-5.0] * len(tok)
        scores[0] = 10.0  # <pad> raw top-1 (disallowed during prefix/body)
        for cand_txt in ('{"arguments": {', '"host"', '": "', "srv01", '"', ',"name":"', "ping_host", '"}\n</tool_call>', "<eos>"):
            if cand_txt in vmap:
                scores[vmap[cand_txt]] = 4.0
        masked = bridge_p([prefix_ids + gen_ids], scores)
        nxt = max(range(len(masked)), key=lambda i: masked[i])
        gen_ids.append(nxt)
        if nxt in bridge_p.eos_set:
            break
    telem = bridge_p.get_telemetry()
    assert telem["fsm_mask_steps"] >= 1
    assert telem["fsm_top1_overrides"] >= 1
    jf_test = bridge_p.collect_jump_forward_tokens(tok.encode("<t"))
    assert isinstance(jf_test, list) and len(jf_test) >= 1, f"Expected jump-forward tokens, got {jf_test}"

    print(
        json.dumps(
            {
                "ok": True,
                "pure_stdlib_control_plane": True,
                "schema_sha256": bridge_c.schema_sha256[:16],
                "dfa_cache_stats": tropical_template_cache_stats(),
                "telemetry": telem,
                "jf_prefix_len": len(jf_test),
                "hybrid_non_starving": h_plan.non_starving,
                "escrow_fresh_episode_ok": ok_fresh,
            },
            indent=2,
        )
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="WS-B1 Ceiling Breaker Control Plane & Tropical v3 Bridge")
    ap.add_argument("--selftest", action="store_true")
    ns = ap.parse_args(argv)
    if ns.selftest:
        return run_selftest()
    ap.error("Specify --selftest")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
