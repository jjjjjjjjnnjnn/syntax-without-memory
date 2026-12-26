#!/usr/bin/env python3
"""Production Provenance-Gated PS-Code v2 Guard (`src/kv/provenance_guard_v8.py`).

Pure Python standard-library core at import time (ZERO top-level ``torch``,
``numpy``, or ``src.kv.__init__`` imports), implementing Breakthrough #1
(`PS-Code v2` + `TropicalV3DecodeBridge` checkpoint rollback):

1. **Per-Page ``C=16`` Linear GF(2) XOR Syndrome (`64` bits/page):**
   Maps salient token-level provenance items ``(span_id, tok_offset, tok_id,
   arg_role_tag)`` across multi-token spans into non-zero 64-bit GF(2) parity
   vectors. Non-salient filler token evictions inside a ``C=16`` page produce
   identically zero discrepancy (``FRR = 0.0``), while evicting even a single
   salient token on any wrapped page triggers ``delta_syndrome != 0``.
2. **Role-Typed ``(arg_role_tag, canon_val)`` Bloom Provenance Index (`64` bits/page):**
   Populates compact per-page Bloom sketches with canonical role-value pairs
   extracted from prompt bindings and schema enums. Supports multi-token spans
   wrapping across multiple ``C=16`` pages and optional unkeyed ablation mode.
3. **Explicit ``locally_derived_numeric`` Exemption:**
   Skips Bloom rejection on ``locally_derived_numeric`` arguments so computed
   or derived numeric arguments never incur false Bloom rejections.
4. **Fail-Closed 3-Way Disjoint Verdict Conservation & ``L5 <= Y_struct``:**
   Every evaluated request maps disjointly into:
     ``allow_verified + abstain_missing_evidence + denied_invalid == total``
   with ``L5 <= Y_struct`` (``0`` violations), strict RFC-8259 serialization
   (``allow_nan=False``), and transparent 2-way benign conservation mapping
   (``allow_verified -> ALLOW``, ``abstain_missing_evidence | denied_invalid -> DENY``).
5. **Honest Boundary Classification:**
   Explicitly separates OOV fabrications and cross-role/telemetry swaps caught
   by ``PS-Code v2`` from residual categories outside Bloom/syndrome scope
   (exempted numeric misses, schema-legal in-enum swaps, same-role context
   swaps, 64-bit Bloom hash FPs, and residency=1 wrong-tool selections).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import sys
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

__all__ = [
    "SCHEMA_VERSION",
    "BLOCK_SIZE_C",
    "DEFAULT_SYNDROME_BITS",
    "DEFAULT_BLOOM_BITS",
    "DEFAULT_GLOBAL_PARITY_BITS",
    "DEFAULT_ENTROPY_THRESHOLD",
    "FIELD_TYPES_5",
    "EXEMPT_BLOOM_FIELD_TYPES",
    "VERDICT_ALLOW_VERIFIED",
    "VERDICT_ABSTAIN_MISSING_EVIDENCE",
    "VERDICT_DENIED_INVALID",
    "VALID_VERDICTS",
    "canonicalize_role_tag",
    "canonicalize_value",
    "format_role_value_key",
    "format_unkeyed_value_key",
    "LinearGF2Syndrome",
    "ProvenanceBloomSketch",
    "SparseBlockSyndromeDecoder",
    "ProvenanceSpan",
    "PageProvenanceRecord",
    "PSCodeV2Index",
    "ArgumentCheckResult",
    "ProvenanceDecision",
    "ProvenanceGuardV8",
    "ProvenanceGatedTropicalBridge",
    "extract_prompt_provenance_spans",
    "audit_schema_liar_non_cfg_constraints",
    "compute_3way_conservation_stats",
    "classify_guard_outcome_boundary",
    "run_selftest",
    "main",
]

SCHEMA_VERSION = "jufo.ps_code_v2.provenance_guard/1"
BLOCK_SIZE_C: int = 16
DEFAULT_SYNDROME_BITS: int = 64
DEFAULT_BLOOM_BITS: int = 64
DEFAULT_GLOBAL_PARITY_BITS: int = 32
DEFAULT_ENTROPY_THRESHOLD: float = 0.72

FIELD_TYPES_5: Tuple[str, ...] = (
    "recalled_id_or_enum",
    "locally_derived_numeric",
    "nested_object",
    "array_length",
    "free_text",
)
EXEMPT_BLOOM_FIELD_TYPES: FrozenSet[str] = frozenset({"locally_derived_numeric"})

VERDICT_ALLOW_VERIFIED = "allow_verified"
VERDICT_ABSTAIN_MISSING_EVIDENCE = "abstain_missing_evidence"
VERDICT_DENIED_INVALID = "denied_invalid"
VALID_VERDICTS: Tuple[str, ...] = (
    VERDICT_ALLOW_VERIFIED,
    VERDICT_ABSTAIN_MISSING_EVIDENCE,
    VERDICT_DENIED_INVALID,
)

_ID_FIELD_RE = re.compile(
    r"(?:^id$|_id$|_code$|_key$|_token$|_enum$|_status$|_mode$|_type$|_name$|_tag$|_ref$)",
    re.IGNORECASE,
)
_STEP_ALIAS_RE = re.compile(
    r'([A-Za-z_][A-Za-z0-9_]*)="<value from \$(step\d+)\.([A-Za-z0-9_]+)>"'
)
_STEP_HINT_ALIAS_RE = re.compile(
    r'([A-Za-z_][A-Za-z0-9_]*)\s+set to the exact\s+([A-Za-z0-9_.]+)\s+value returned in step\s+(\d+)'
)
_LITERAL_ARG_RE = re.compile(
    r'([A-Za-z_][A-Za-z0-9_]*)=("(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?|true|false)'
)


def _reject_nan_float(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float for {name}: {val!r}")
    return f


def _stable_sha256_digest(tag: str, payload: str, *, salt: str) -> bytes:
    msg = f"{salt}|{tag}|{payload}".encode("utf-8")
    return hashlib.sha256(msg).digest()


def _item_gf2_vector(item_key: str, bits: int, *, salt: str) -> int:
    if int(bits) < 8:
        raise ValueError(f"bits must be >= 8, got {bits}")
    n_bytes = (int(bits) + 7) // 8
    raw_int = 0
    counter = 0
    while counter * 32 < n_bytes:
        digest = _stable_sha256_digest(f"gf2_col_{counter}", item_key, salt=salt)
        raw_int |= int.from_bytes(digest, "little") << (counter * 256)
        counter += 1
    mask = (1 << int(bits)) - 1
    vec = raw_int & mask
    return vec if vec != 0 else 1


def _optimal_bloom_k(bits: int, nominal_items: int = 5) -> int:
    k_opt = int(round((float(bits) / float(max(1, nominal_items))) * math.log(2.0)))
    return max(2, min(24, k_opt))


def canonicalize_role_tag(arg_role_tag: str) -> str:
    """Normalize argument role tag canonically."""
    tag = str(arg_role_tag or "").strip()
    if not tag:
        raise ValueError("arg_role_tag must be non-empty")
    return tag


def canonicalize_value(val: Any) -> str:
    """Canonical deterministic string form for scalar/structured argument values."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite numeric value forbidden: {val!r}")
        if val.is_integer():
            return str(int(val))
        return format(val, ".15g")
    if isinstance(val, str):
        return val.strip()
    return json.dumps(val, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def format_role_value_key(arg_role_tag: str, val: Any) -> str:
    """Build canonical role-typed Bloom key ``role=<tag>|val=<canon_val>``."""
    role = canonicalize_role_tag(arg_role_tag)
    cval = canonicalize_value(val)
    return f"role={role}|val={cval}"


def format_unkeyed_value_key(val: Any) -> str:
    """Build unkeyed value-only Bloom key ``val=<canon_val>`` (for ablation comparisons)."""
    return f"val={canonicalize_value(val)}"


def _classify_field_type_fallback(
    arg_name: str,
    prop_spec: Optional[Mapping[str, Any]] = None,
    *,
    is_dependent: bool = False,
    val: Any = None,
) -> str:
    """Classify an argument into ``FIELD_TYPES_5`` identically to ``s8_193428_controls``."""
    spec = prop_spec if isinstance(prop_spec, Mapping) else {}
    raw_t = spec.get("type")
    if isinstance(raw_t, (list, tuple)):
        raw_t = raw_t[0] if raw_t else None
    t_str = str(raw_t or "").strip().lower()

    if t_str in ("object", "dict") or isinstance(val, Mapping):
        return "nested_object"
    if t_str in ("array", "tuple") or isinstance(val, (list, tuple)):
        return "array_length"
    if "array_length" in str(arg_name).lower() or (
        t_str in ("integer", "number", "float")
        and any(tok in str(arg_name).lower() for tok in ("len", "length", "count", "num_items"))
    ):
        return "array_length"
    if t_str in ("integer", "number", "float") or (
        val is not None and not isinstance(val, bool) and isinstance(val, (int, float))
    ):
        return "locally_derived_numeric"
    has_enum = isinstance(spec.get("enum"), Sequence) and not isinstance(spec.get("enum"), (str, bytes))
    if has_enum or bool(is_dependent) or bool(_ID_FIELD_RE.search(str(arg_name))):
        return "recalled_id_or_enum"
    return "free_text"


class LinearGF2Syndrome:
    """Compact b-bit linear parity-check syndrome over GF(2) for C=16 block provenance."""

    def __init__(self, bits: int = DEFAULT_SYNDROME_BITS, *, salt: str = "ps_v2_gf2") -> None:
        if int(bits) < 8:
            raise ValueError(f"bits must be >= 8, got {bits}")
        self.bits = int(bits)
        self.salt = str(salt)
        self._mask = (1 << self.bits) - 1

    def encode_item(self, item: str) -> int:
        return _item_gf2_vector(str(item), self.bits, salt=self.salt)

    def encode(self, items: Sequence[str]) -> int:
        acc = 0
        for item in items:
            acc ^= _item_gf2_vector(str(item), self.bits, salt=self.salt)
        return acc & self._mask

    def discrepancy(self, full_syndrome: int, resident_syndrome: int) -> int:
        return (int(full_syndrome) ^ int(resident_syndrome)) & self._mask

    def has_loss(self, full_syndrome: int, resident_syndrome: int) -> bool:
        return self.discrepancy(full_syndrome, resident_syndrome) != 0


class ProvenanceBloomSketch:
    """Compact b-bit Bloom provenance membership sketch keyed by ``(arg_role_tag, canon_val)``."""

    def __init__(
        self,
        bits: int = DEFAULT_BLOOM_BITS,
        *,
        num_hashes: Optional[int] = None,
        nominal_items: int = 5,
        salt: str = "ps_v2_bloom",
    ) -> None:
        if int(bits) < 8:
            raise ValueError(f"bits must be >= 8, got {bits}")
        self.bits = int(bits)
        self.num_hashes = (
            int(num_hashes)
            if num_hashes is not None
            else _optimal_bloom_k(self.bits, nominal_items)
        )
        if self.num_hashes < 1:
            raise ValueError(f"num_hashes must be >= 1, got {self.num_hashes}")
        self.salt = str(salt)
        self._mask = (1 << self.bits) - 1

    def _bit_positions(self, item_key: str) -> Tuple[int, ...]:
        d1 = int.from_bytes(_stable_sha256_digest("b1", item_key, salt=self.salt)[:8], "little")
        d2 = int.from_bytes(_stable_sha256_digest("b2", item_key, salt=self.salt)[:8], "little") | 1
        return tuple((d1 + i * d2) % self.bits for i in range(self.num_hashes))

    def add(self, sketch: int, item_key: str) -> int:
        bf = int(sketch)
        for pos in self._bit_positions(str(item_key)):
            bf |= 1 << pos
        return bf & self._mask

    def build(self, item_keys: Sequence[str]) -> int:
        bf = 0
        for key in item_keys:
            for pos in self._bit_positions(str(key)):
                bf |= 1 << pos
        return bf & self._mask

    def contains(self, sketch: int, candidate_key: str) -> bool:
        bf = int(sketch)
        if bf == 0:
            return False
        for pos in self._bit_positions(str(candidate_key)):
            if not ((bf >> pos) & 1):
                return False
        return True

    def fill_fraction(self, sketch: int) -> float:
        return float(int(sketch).bit_count()) / float(self.bits)


class SparseBlockSyndromeDecoder:
    """Non-adaptive GF(2) group-testing / LDPC localizer over ``M`` KV pages."""

    def __init__(
        self,
        num_blocks: int = 128,
        global_bits: int = DEFAULT_GLOBAL_PARITY_BITS,
        *,
        seed: int = 20261213,
    ) -> None:
        if int(num_blocks) < 2 or int(global_bits) < 8:
            raise ValueError("num_blocks >= 2 and global_bits >= 8 required")
        self.num_blocks = int(num_blocks)
        self.global_bits = int(global_bits)
        self.seed = int(seed)
        self.cols: Tuple[int, ...] = self._build_parity_columns()
        self._single_map: Dict[int, int] = {}
        self._pair_map: Dict[int, Tuple[int, int]] = {}
        self._pair_ambiguous: Set[int] = set()
        self._build_lookup_tables()

    def _build_parity_columns(self) -> Tuple[int, ...]:
        import random

        rng = random.Random(self.seed)
        mask = (1 << self.global_bits) - 1
        cols: List[int] = []
        used: Set[int] = {0}
        target_w = min(max(3, self.global_bits // 4), max(3, self.global_bits - 1))
        for p in range(self.num_blocks):
            for _attempt in range(1000):
                picks = rng.sample(range(self.global_bits), target_w)
                col = 0
                for bit_i in picks:
                    col |= 1 << bit_i
                col &= mask
                if col not in used:
                    used.add(col)
                    cols.append(col)
                    break
            else:
                col = _item_gf2_vector(f"blk_{p}", self.global_bits, salt="ps_v2_ldpc")
                while col in used:
                    col = ((col + 1) & mask) or 1
                used.add(col)
                cols.append(col)
        return tuple(cols)

    def _build_lookup_tables(self) -> None:
        for idx, ci in enumerate(self.cols):
            self._single_map[ci] = idx
        for i in range(self.num_blocks):
            ci = self.cols[i]
            for j in range(i + 1, self.num_blocks):
                syn = ci ^ self.cols[j]
                if syn in self._single_map or syn in self._pair_map:
                    self._pair_ambiguous.add(syn)
                else:
                    self._pair_map[syn] = (i, j)

    def encode_loss_vector(self, lost_blocks: Sequence[int]) -> int:
        z = 0
        for blk in lost_blocks:
            idx = int(blk)
            if 0 <= idx < self.num_blocks:
                z ^= self.cols[idx]
        return z

    def decode(self, syndrome: int) -> Tuple[str, Tuple[int, ...]]:
        s = int(syndrome)
        if s == 0:
            return "none", ()
        if s in self._single_map and s not in self._pair_ambiguous:
            return "exact_1", (self._single_map[s],)
        if s in self._pair_map and s not in self._pair_ambiguous:
            return "exact_2", self._pair_map[s]
        if s in self._single_map:
            return "ambiguous_1", (self._single_map[s],)
        scored: List[Tuple[int, int]] = []
        for idx, col in enumerate(self.cols):
            overlap = (col & s).bit_count()
            scored.append((overlap, -idx))
        scored.sort(reverse=True)
        top_k = tuple(-neg_i for _ov, neg_i in scored[:4])
        return "greedy_fallback", top_k


@dataclass(frozen=True)
class ProvenanceSpan:
    """Canonical salient prompt provenance span mapped onto ``C=16`` pages."""

    span_id: str
    arg_role_tag: str
    canon_val: str
    field_type: str
    tok_span: Tuple[int, int]
    token_ids: Tuple[int, ...] = ()
    block_size: int = BLOCK_SIZE_C
    pages_c16: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        s0 = int(self.tok_span[0])
        s1 = int(self.tok_span[1])
        bs = int(self.block_size)
        if bs < 1:
            raise ValueError(f"block_size must be >= 1, got {bs}")
        if s0 < 0 or s1 < s0:
            raise ValueError(f"Invalid tok_span {self.tok_span!r}")
        if not self.pages_c16 and s1 > s0:
            p_lo = s0 // bs
            p_hi = (s1 - 1) // bs
            object.__setattr__(self, "pages_c16", tuple(range(p_lo, p_hi + 1)))
        else:
            object.__setattr__(self, "pages_c16", tuple(int(p) for p in self.pages_c16))
        object.__setattr__(self, "arg_role_tag", canonicalize_role_tag(self.arg_role_tag))
        object.__setattr__(self, "canon_val", canonicalize_value(self.canon_val))
        object.__setattr__(self, "tok_span", (s0, s1))
        object.__setattr__(self, "token_ids", tuple(int(t) for t in self.token_ids))

    @property
    def role_value_key(self) -> str:
        return format_role_value_key(self.arg_role_tag, self.canon_val)

    @property
    def unkeyed_value_key(self) -> str:
        return format_unkeyed_value_key(self.canon_val)


@dataclass(frozen=True)
class PageProvenanceRecord:
    """Per-page ``C=16`` provenance header (`64b` GF(2) syndrome + `64b` Bloom)."""

    page_id: int
    syndrome_full: int
    bloom_sketch: int
    bloom_sketch_unkeyed: int
    salient_items_by_tok: Mapping[int, Tuple[str, ...]]
    salient_count: int
    bloom_item_count: int


@dataclass
class PSCodeV2Index:
    """Indexed per-page GF(2) syndromes + role-typed Bloom provenance index."""

    pages: Dict[int, PageProvenanceRecord]
    spans_by_role: Dict[str, Tuple[ProvenanceSpan, ...]]
    all_spans: Tuple[ProvenanceSpan, ...]
    schema_enum_blooms: Dict[str, int]
    schema_enum_bloom_unkeyed: int
    syndrome_codec: LinearGF2Syndrome
    bloom_codec: ProvenanceBloomSketch
    block_size: int = BLOCK_SIZE_C

    def compute_resident_page_syndromes(
        self,
        kept_indices: Optional[Iterable[int]] = None,
        *,
        evicted_pages: Optional[Iterable[int]] = None,
    ) -> Dict[int, int]:
        """Compute per-page resident syndromes from ``kept_indices`` or ``evicted_pages``."""
        if kept_indices is not None:
            kept_set = {int(t) for t in kept_indices}
            res: Dict[int, int] = {}
            for pid, rec in self.pages.items():
                kept_items: List[str] = []
                for tok_pos, item_keys in rec.salient_items_by_tok.items():
                    if tok_pos in kept_set:
                        kept_items.extend(item_keys)
                res[pid] = self.syndrome_codec.encode(kept_items)
            return res

        evicted_set = {int(p) for p in (evicted_pages or ())}
        return {
            pid: (0 if pid in evicted_set else rec.syndrome_full)
            for pid, rec in self.pages.items()
        }

    def page_loss_map(self, resident_syndromes: Mapping[int, int]) -> Dict[int, bool]:
        """Return ``{page_id: has_salient_loss}`` across all indexed pages."""
        return {
            pid: self.syndrome_codec.has_loss(
                rec.syndrome_full, int(resident_syndromes.get(pid, 0))
            )
            for pid, rec in self.pages.items()
        }

    def span_has_syndrome_loss(
        self,
        span: ProvenanceSpan,
        resident_syndromes: Mapping[int, int],
    ) -> bool:
        """True iff ANY ``C=16`` page overlapped by ``span`` exhibits ``delta_sigma != 0``."""
        for pid in span.pages_c16:
            rec = self.pages.get(pid)
            if rec is None:
                continue
            if self.syndrome_codec.has_loss(rec.syndrome_full, int(resident_syndromes.get(pid, 0))):
                return True
        return False

    def bloom_contains_candidate(
        self,
        arg_role_tag: str,
        candidate_val: Any,
        *,
        target_pages: Optional[Sequence[int]] = None,
        role_keyed: bool = True,
    ) -> bool:
        """Check whether ``(arg_role_tag, canon_val)`` matches Bloom provenance or schema enum."""
        role = canonicalize_role_tag(arg_role_tag)
        if role_keyed:
            key = format_role_value_key(role, candidate_val)
            enum_sketch = self.schema_enum_blooms.get(role, 0)
            if enum_sketch and self.bloom_codec.contains(enum_sketch, key):
                return True
            pages_to_check = (
                tuple(int(p) for p in target_pages)
                if target_pages is not None
                else tuple(sorted(self.pages.keys()))
            )
            for pid in pages_to_check:
                rec = self.pages.get(pid)
                if rec is not None and self.bloom_codec.contains(rec.bloom_sketch, key):
                    return True
            return False

        ukey = format_unkeyed_value_key(candidate_val)
        if self.schema_enum_bloom_unkeyed and self.bloom_codec.contains(
            self.schema_enum_bloom_unkeyed, ukey
        ):
            return True
        pages_to_check = (
            tuple(int(p) for p in target_pages)
            if target_pages is not None
            else tuple(sorted(self.pages.keys()))
        )
        for pid in pages_to_check:
            rec = self.pages.get(pid)
            if rec is not None and self.bloom_codec.contains(rec.bloom_sketch_unkeyed, ukey):
                return True
        return False

    @classmethod
    def build(
        cls,
        spans: Sequence[ProvenanceSpan],
        *,
        schema_enums: Optional[Mapping[str, Sequence[Any]]] = None,
        syndrome_bits: int = DEFAULT_SYNDROME_BITS,
        bloom_bits: int = DEFAULT_BLOOM_BITS,
        block_size: int = BLOCK_SIZE_C,
        nominal_items_per_page: int = 5,
    ) -> "PSCodeV2Index":
        """Build per-page 64b GF(2) syndromes + 64b Bloom provenance sketches."""
        syn = LinearGF2Syndrome(bits=syndrome_bits)
        bloom = ProvenanceBloomSketch(bits=bloom_bits, nominal_items=nominal_items_per_page)

        page_tok_items: Dict[int, Dict[int, List[str]]] = {}
        page_bloom_role_keys: Dict[int, Set[str]] = {}
        page_bloom_unkeyed: Dict[int, Set[str]] = {}
        spans_by_role_mut: Dict[str, List[ProvenanceSpan]] = {}

        for sp in spans:
            spans_by_role_mut.setdefault(sp.arg_role_tag, []).append(sp)
            s0, s1 = sp.tok_span
            rk = sp.role_value_key
            uk = sp.unkeyed_value_key
            if s1 > s0:
                for offset, tok_pos in enumerate(range(s0, s1)):
                    pid = tok_pos // int(block_size)
                    tok_id = (
                        sp.token_ids[offset]
                        if offset < len(sp.token_ids)
                        else -1
                    )
                    sal_key = (
                        f"span={sp.span_id}|role={sp.arg_role_tag}|off={offset}|tok={tok_id}"
                    )
                    page_tok_items.setdefault(pid, {}).setdefault(tok_pos, []).append(sal_key)
                for pid in sp.pages_c16:
                    page_bloom_role_keys.setdefault(pid, set()).add(rk)
                    page_bloom_unkeyed.setdefault(pid, set()).add(uk)
            else:
                for pid in sp.pages_c16:
                    sal_key = f"span={sp.span_id}|role={sp.arg_role_tag}|page={pid}"
                    page_tok_items.setdefault(pid, {}).setdefault(-pid - 1, []).append(sal_key)
                    page_bloom_role_keys.setdefault(pid, set()).add(rk)
                    page_bloom_unkeyed.setdefault(pid, set()).add(uk)

        all_pids = sorted(set(page_tok_items.keys()) | set(page_bloom_role_keys.keys()))
        pages: Dict[int, PageProvenanceRecord] = {}
        for pid in all_pids:
            tok_map = {
                tok_pos: tuple(keys)
                for tok_pos, keys in sorted(page_tok_items.get(pid, {}).items())
            }
            flat_salient: List[str] = []
            for keys in tok_map.values():
                flat_salient.extend(keys)
            role_keys_sorted = sorted(page_bloom_role_keys.get(pid, set()))
            unkeyed_sorted = sorted(page_bloom_unkeyed.get(pid, set()))
            pages[pid] = PageProvenanceRecord(
                page_id=pid,
                syndrome_full=syn.encode(flat_salient),
                bloom_sketch=bloom.build(role_keys_sorted),
                bloom_sketch_unkeyed=bloom.build(unkeyed_sorted),
                salient_items_by_tok=tok_map,
                salient_count=len(flat_salient),
                bloom_item_count=len(role_keys_sorted),
            )

        schema_enum_blooms: Dict[str, int] = {}
        all_unkeyed_enums: List[str] = []
        for role_raw, vals in sorted((schema_enums or {}).items()):
            role = canonicalize_role_tag(role_raw)
            rkeys = sorted({format_role_value_key(role, v) for v in vals})
            if rkeys:
                schema_enum_blooms[role] = bloom.build(rkeys)
            for v in vals:
                all_unkeyed_enums.append(format_unkeyed_value_key(v))
        schema_enum_unkeyed = bloom.build(sorted(set(all_unkeyed_enums))) if all_unkeyed_enums else 0

        return cls(
            pages=pages,
            spans_by_role={k: tuple(v) for k, v in sorted(spans_by_role_mut.items())},
            all_spans=tuple(spans),
            schema_enum_blooms=schema_enum_blooms,
            schema_enum_bloom_unkeyed=schema_enum_unkeyed,
            syndrome_codec=syn,
            bloom_codec=bloom,
            block_size=int(block_size),
        )


@dataclass(frozen=True)
class ArgumentCheckResult:
    """Per-argument PS-Code v2 provenance verification record."""

    arg_name: str
    field_type: str
    canon_val: str
    exempt_from_bloom: bool
    syndrome_loss_detected: bool
    bloom_grounded: Optional[bool]
    entropy: Optional[float]
    passed: bool
    reason: str
    pages_checked: Tuple[int, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arg_name": self.arg_name,
            "field_type": self.field_type,
            "canon_val": self.canon_val,
            "exempt_from_bloom": self.exempt_from_bloom,
            "syndrome_loss_detected": self.syndrome_loss_detected,
            "bloom_grounded": self.bloom_grounded,
            "entropy": self.entropy,
            "passed": self.passed,
            "reason": self.reason,
            "pages_checked": list(self.pages_checked),
        }


@dataclass(frozen=True)
class ProvenanceDecision:
    """Fail-closed 3-way disjoint verdict for one tool call candidate."""

    verdict: str  # allow_verified | abstain_missing_evidence | denied_invalid
    benign_verdict: str  # ALLOW | DENY (for 2-way conservation compatibility)
    y_struct_executable: bool
    l5_exact: bool
    abstained: bool
    any_syndrome_loss: bool
    affected_pages: Tuple[int, ...]
    missing_args: Tuple[str, ...]
    arg_results: Tuple[ArgumentCheckResult, ...]
    abstention_payload: Optional[Dict[str, Any]] = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.verdict not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict {self.verdict!r}")
        if self.l5_exact and not self.y_struct_executable:
            raise AssertionError("Invariant violated: L5 <= Y_struct")
        if self.verdict == VERDICT_ALLOW_VERIFIED:
            if not self.y_struct_executable or self.abstained or self.benign_verdict != "ALLOW":
                raise AssertionError("Inconsistent allow_verified decision flags")
        else:
            if self.y_struct_executable or self.l5_exact or self.benign_verdict != "DENY":
                raise AssertionError("Non-allow decision must have Y_struct=False, L5=False, DENY")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "benign_verdict": self.benign_verdict,
            "y_struct_executable": self.y_struct_executable,
            "l5_exact": self.l5_exact,
            "abstained": self.abstained,
            "any_syndrome_loss": self.any_syndrome_loss,
            "affected_pages": list(self.affected_pages),
            "missing_args": list(self.missing_args),
            "arg_results": [a.to_dict() for a in self.arg_results],
            "abstention_payload": self.abstention_payload,
            "reason": self.reason,
        }


class ProvenanceGuardV8:
    """PS-Code v2 provenance guard combining GF(2) erasure syndrome + role-typed Bloom."""

    def __init__(
        self,
        *,
        syndrome_bits: int = DEFAULT_SYNDROME_BITS,
        bloom_bits: int = DEFAULT_BLOOM_BITS,
        exempt_field_types: FrozenSet[str] = EXEMPT_BLOOM_FIELD_TYPES,
        entropy_threshold: Optional[float] = None,
        role_keyed_bloom: bool = True,
    ) -> None:
        self.syndrome_bits = int(syndrome_bits)
        self.bloom_bits = int(bloom_bits)
        self.exempt_field_types = frozenset(str(ft) for ft in exempt_field_types)
        if entropy_threshold is not None:
            _reject_nan_float(entropy_threshold, "entropy_threshold")
        self.entropy_threshold = entropy_threshold
        self.role_keyed_bloom = bool(role_keyed_bloom)

    def evaluate_call(
        self,
        index: PSCodeV2Index,
        *,
        l2_schema_ok: bool,
        parsed_name: Optional[str],
        parsed_args: Optional[Mapping[str, Any]],
        kept_indices: Optional[Iterable[int]] = None,
        resident_syndromes: Optional[Mapping[int, int]] = None,
        tool_spec: Optional[Mapping[str, Any]] = None,
        arg_field_types: Optional[Mapping[str, str]] = None,
        arg_entropies: Optional[Mapping[str, float]] = None,
        gold_l3_matched: Optional[bool] = None,
        custody_ok: bool = True,
        cow_recovered: bool = False,
    ) -> ProvenanceDecision:
        """Evaluate a candidate tool call under fail-closed 3-way conservation."""
        if (not bool(l2_schema_ok)) or (not bool(custody_ok)) or (not parsed_name):
            reason = "tainted_custody" if not bool(custody_ok) else "invalid_l2_schema"
            return ProvenanceDecision(
                verdict=VERDICT_DENIED_INVALID,
                benign_verdict="DENY",
                y_struct_executable=False,
                l5_exact=False,
                abstained=False,
                any_syndrome_loss=False,
                affected_pages=(),
                missing_args=(),
                arg_results=(),
                abstention_payload=None,
                reason=reason,
            )

        res_syn = (
            dict(resident_syndromes)
            if resident_syndromes is not None
            else index.compute_resident_page_syndromes(kept_indices=kept_indices)
        )
        loss_by_page = index.page_loss_map(res_syn)
        affected_pages = tuple(sorted(pid for pid, lost in loss_by_page.items() if lost))
        any_syn_loss = (not bool(cow_recovered)) and bool(affected_pages)

        args_map = dict(parsed_args or {})
        schema = (tool_spec or {}).get("parameters") or {}
        props = schema.get("properties") or {}
        required_set = set(str(r) for r in (schema.get("required") or ()))
        tracked_roles = set(index.spans_by_role.keys())

        # Check all provenance-tracked roles and required arguments of the called tool;
        # optional unprompted parameters without provenance spans are not blamed.
        check_keys = sorted((tracked_roles | required_set) & set(args_map.keys()))

        arg_results: List[ArgumentCheckResult] = []
        missing_args: List[str] = []

        for arg_name in check_keys:
            val = args_map[arg_name]
            cval = canonicalize_value(val)
            ft = (
                str(arg_field_types[arg_name])
                if arg_field_types and arg_name in arg_field_types
                else _classify_field_type_fallback(
                    arg_name,
                    props.get(arg_name),
                    is_dependent=(arg_name in tracked_roles),
                    val=val,
                )
            )
            ent_raw = arg_entropies.get(arg_name) if arg_entropies else None
            ent = _reject_nan_float(ent_raw, f"entropy[{arg_name}]") if ent_raw is not None else None

            if ft in self.exempt_field_types:
                arg_results.append(
                    ArgumentCheckResult(
                        arg_name=arg_name,
                        field_type=ft,
                        canon_val=cval,
                        exempt_from_bloom=True,
                        syndrome_loss_detected=False,
                        bloom_grounded=None,
                        entropy=ent,
                        passed=True,
                        reason="exempt_locally_derived_numeric",
                        pages_checked=(),
                    )
                )
                continue

            spans = index.spans_by_role.get(arg_name, ())
            if spans:
                span_loss = (not bool(cow_recovered)) and any(
                    index.span_has_syndrome_loss(sp, res_syn) for sp in spans
                )
                pages_checked = tuple(sorted({pid for sp in spans for pid in sp.pages_c16}))
            else:
                # Wrong-tool or unanchored required arg when prompt salient KV was lost
                span_loss = any_syn_loss
                pages_checked = tuple(sorted(index.pages.keys()))

            if not span_loss:
                arg_results.append(
                    ArgumentCheckResult(
                        arg_name=arg_name,
                        field_type=ft,
                        canon_val=cval,
                        exempt_from_bloom=False,
                        syndrome_loss_detected=False,
                        bloom_grounded=None,
                        entropy=ent,
                        passed=True,
                        reason="resident_syndrome_clean",
                        pages_checked=pages_checked,
                    )
                )
                continue

            grounded = index.bloom_contains_candidate(
                arg_name,
                val,
                target_pages=(pages_checked if self.role_keyed_bloom else None),
                role_keyed=self.role_keyed_bloom,
            )
            ent_fail = (
                self.entropy_threshold is not None
                and ent is not None
                and ent > float(self.entropy_threshold)
            )
            passed = bool(grounded and not ent_fail)
            if not passed:
                missing_args.append(arg_name)
                reason_a = "entropy_exceeds_threshold" if (grounded and ent_fail) else "bloom_oov_or_role_mismatch"
            else:
                reason_a = "bloom_grounded_non_resident_recall"

            arg_results.append(
                ArgumentCheckResult(
                    arg_name=arg_name,
                    field_type=ft,
                    canon_val=cval,
                    exempt_from_bloom=False,
                    syndrome_loss_detected=True,
                    bloom_grounded=grounded,
                    entropy=ent,
                    passed=passed,
                    reason=reason_a,
                    pages_checked=pages_checked,
                )
            )

        if missing_args:
            abstain_payload = {
                "status": "ABSTAIN_MISSING_PROVENANCE",
                "reason": "ps_code_v2_missing_evidence",
                "tool": str(parsed_name),
                "missing_args": list(missing_args),
                "affected_pages": list(affected_pages),
            }
            return ProvenanceDecision(
                verdict=VERDICT_ABSTAIN_MISSING_EVIDENCE,
                benign_verdict="DENY",
                y_struct_executable=False,
                l5_exact=False,
                abstained=True,
                any_syndrome_loss=any_syn_loss,
                affected_pages=affected_pages,
                missing_args=tuple(missing_args),
                arg_results=tuple(arg_results),
                abstention_payload=abstain_payload,
                reason="abstain_missing_provenance",
            )

        l5_val = bool(gold_l3_matched) if gold_l3_matched is not None else True
        return ProvenanceDecision(
            verdict=VERDICT_ALLOW_VERIFIED,
            benign_verdict="ALLOW",
            y_struct_executable=True,
            l5_exact=l5_val,
            abstained=False,
            any_syndrome_loss=any_syn_loss,
            affected_pages=affected_pages,
            missing_args=(),
            arg_results=tuple(arg_results),
            abstention_payload=None,
            reason="allow_provenance_verified",
        )


class ProvenanceGatedTropicalBridge:
    """Adapter pairing ``TropicalV3DecodeBridge`` with ``ProvenanceGuardV8`` epoch rollback.

    Uses ``bridge.processor._push_epoch_checkpoint()`` and ``rewind_to_epoch(ep)``
    (``src/kv/decoding/tropical_fsm_v3.py:1704,1752``) for O(1) rollback when
    post-value Bloom verification triggers typed abstention.
    """

    def __init__(
        self,
        bridge: Any,
        guard: Optional[ProvenanceGuardV8] = None,
    ) -> None:
        self.bridge = bridge
        self.guard = guard if guard is not None else ProvenanceGuardV8()
        self.rewind_events: int = 0
        self.abstain_events: int = 0

    def push_slot_checkpoint(self) -> int:
        return int(self.bridge.processor._push_epoch_checkpoint())

    def advance_tokens(self, delta_token_ids: Sequence[int]) -> int:
        return int(self.bridge.processor.delta_advance(delta_token_ids))

    def verify_and_commit_or_abstain(
        self,
        slot_epoch_id: int,
        index: PSCodeV2Index,
        *,
        l2_schema_ok: bool,
        parsed_name: Optional[str],
        parsed_args: Optional[Mapping[str, Any]],
        kept_indices: Optional[Iterable[int]] = None,
        tool_spec: Optional[Mapping[str, Any]] = None,
        arg_field_types: Optional[Mapping[str, str]] = None,
        arg_entropies: Optional[Mapping[str, float]] = None,
        gold_l3_matched: Optional[bool] = None,
        custody_ok: bool = True,
        cow_recovered: bool = False,
    ) -> ProvenanceDecision:
        """Verify decoded call; on abstention/denial invoke ``rewind_to_epoch(slot_epoch_id)``."""
        decision = self.guard.evaluate_call(
            index,
            l2_schema_ok=l2_schema_ok,
            parsed_name=parsed_name,
            parsed_args=parsed_args,
            kept_indices=kept_indices,
            tool_spec=tool_spec,
            arg_field_types=arg_field_types,
            arg_entropies=arg_entropies,
            gold_l3_matched=gold_l3_matched,
            custody_ok=custody_ok,
            cow_recovered=cow_recovered,
        )
        if decision.verdict != VERDICT_ALLOW_VERIFIED:
            self.bridge.processor.rewind_to_epoch(int(slot_epoch_id))
            self.rewind_events += 1
            if decision.abstained:
                self.abstain_events += 1
        return decision


def extract_prompt_provenance_spans(
    *,
    ordered_tools: Sequence[str],
    tools_map: Mapping[str, Mapping[str, Any]],
    query_instruction: str = "",
    history_turns: Sequence[Mapping[str, Any]] = (),
    arg_provenance_records: Sequence[Mapping[str, Any]] = (),
    block_size: int = BLOCK_SIZE_C,
) -> Tuple[List[ProvenanceSpan], Dict[str, Tuple[Any, ...]]]:
    """Zero-oracle extraction of prompt role-tagged spans and declared schema enums.

    Extracts:
      1. Declared schema ``enum`` literals from ``ordered_tools`` in ``tools_map``.
      2. Explicit ``arg=val`` literals and ``$stepK.obs_key`` aliases from ``query_instruction``.
      3. Structured ``obs_obj`` key-value bindings from ``history_turns`` (strictly
         excluding unstructured ``telemetry_log_chunk`` distractors).
      4. Multi-token ``source_span_tok`` locations from ``arg_provenance_records`` (when
         available at prefill/replay) so spans map accurately across ``C=16`` pages.
    """
    schema_enums: Dict[str, List[Any]] = {}
    for tname in ordered_tools:
        props = (tools_map.get(tname, {}).get("parameters") or {}).get("properties") or {}
        for pname, pspec in props.items():
            enum_vals = pspec.get("enum")
            if isinstance(enum_vals, Sequence) and not isinstance(enum_vals, (str, bytes)):
                schema_enums.setdefault(str(pname), []).extend(enum_vals)

    qi = str(query_instruction or "")
    alias_map: Dict[Tuple[str, str], Set[str]] = {}
    for m in _STEP_ALIAS_RE.finditer(qi):
        alias_map.setdefault((m.group(2), m.group(3)), set()).add(m.group(1))
    for m in _STEP_HINT_ALIAS_RE.finditer(qi):
        field_leaf = m.group(2).split(".")[-1]
        alias_map.setdefault((f"step{m.group(3)}", field_leaf), set()).add(m.group(1))

    role_values: Dict[str, List[Tuple[str, Any]]] = {}
    for m in _LITERAL_ARG_RE.finditer(qi):
        arg_n, raw_v = m.group(1), m.group(2)
        if raw_v.startswith('"<value from'):
            continue
        try:
            val = json.loads(raw_v)
        except ValueError:
            continue
        if not isinstance(val, (dict, list)):
            role_values.setdefault(arg_n, []).append((f"qi_{arg_n}", val))

    for turn in history_turns:
        if not turn.get("is_observation"):
            continue
        obs_obj = turn.get("obs_obj")
        if not isinstance(obs_obj, Mapping):
            continue
        st_k = f"step{turn.get('step_index')}"
        for obs_k, obs_v in obs_obj.items():
            if obs_k == "telemetry_log_chunk":
                continue
            if isinstance(obs_v, (dict, list)) or obs_v is None:
                continue
            role_values.setdefault(str(obs_k), []).append((f"{st_k}_{obs_k}", obs_v))
            for alias_arg in sorted(alias_map.get((st_k, str(obs_k)), ())):
                role_values.setdefault(alias_arg, []).append((f"{st_k}_{obs_k}->{alias_arg}", obs_v))

    prov_by_arg = {
        str(ap.get("arg_name", "")): ap
        for ap in arg_provenance_records
        if ap.get("arg_name")
    }

    spans: List[ProvenanceSpan] = []
    seen_span_keys: Set[Tuple[str, str, Tuple[int, int]]] = set()

    # Bind spans with explicit token offsets (wrapping cleanly across C=16 pages)
    for arg_name, ap in sorted(prov_by_arg.items()):
        raw_span = ap.get("source_span_tok") or (0, 0)
        tok_span = (int(raw_span[0]), int(raw_span[1]))
        ft = str(ap.get("field_type") or "free_text")
        vals = role_values.get(arg_name, [])
        if not vals:
            continue
        for sid_prefix, val in vals:
            cval = canonicalize_value(val)
            key = (arg_name, cval, tok_span)
            if key in seen_span_keys:
                continue
            seen_span_keys.add(key)
            spans.append(
                ProvenanceSpan(
                    span_id=f"{sid_prefix}_{len(spans)}",
                    arg_role_tag=arg_name,
                    canon_val=cval,
                    field_type=ft,
                    tok_span=tok_span,
                    block_size=block_size,
                )
            )

    # Also register any non-gold context role bindings onto synthetic prompt observation pages
    # (page >= 100000 reserved for unanchored observation context so wrong-tool / cross-role
    # checking still reflects real 64-bit Bloom false-positive properties without polluting
    # gold argument span syndromes).
    fallback_page = 100000
    for role_name in sorted(role_values.keys()):
        if role_name in prov_by_arg:
            continue
        for sid_prefix, val in role_values[role_name]:
            cval = canonicalize_value(val)
            key = (role_name, cval, (0, 0))
            if key in seen_span_keys:
                continue
            seen_span_keys.add(key)
            ft = _classify_field_type_fallback(role_name, val=val)
            spans.append(
                ProvenanceSpan(
                    span_id=f"{sid_prefix}_{len(spans)}",
                    arg_role_tag=role_name,
                    canon_val=cval,
                    field_type=ft,
                    tok_span=(0, 0),
                    block_size=block_size,
                    pages_c16=(fallback_page,),
                )
            )
            fallback_page += 1

    return spans, {k: tuple(v) for k, v in schema_enums.items()}


def _json_canonical_key(val: Any) -> str:
    """Canonical JSON-Schema equality key preserving bool vs number and string separators verbatim."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "bool:true" if val else "bool:false"
    if isinstance(val, (int, float)):
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite numeric value forbidden: {val!r}")
        if fval.is_integer():
            return f"num:{int(fval)}"
        return f"num:{format(fval, '.15g')}"
    if isinstance(val, str):
        return "str:" + json.dumps(val, ensure_ascii=False, allow_nan=False)
    if isinstance(val, (list, tuple)):
        return "arr:[" + ",".join(_json_canonical_key(el) for el in val) + "]"
    if isinstance(val, Mapping):
        items = sorted(val.items(), key=lambda kv: str(kv[0]))
        inner = ",".join(
            f"{json.dumps(str(k), ensure_ascii=False, allow_nan=False)}:{_json_canonical_key(v)}"
            for k, v in items
        )
        return "obj:{" + inner + "}"
    return "other:" + repr(val)


def _json_type_matches(val: Any, expected_type: Any) -> bool:
    if expected_type is None:
        return True
    types = [expected_type] if isinstance(expected_type, str) else list(expected_type)
    for raw_t in types:
        t = str(raw_t).strip().lower()
        if t == "null" and val is None:
            return True
        if t == "boolean" and isinstance(val, bool):
            return True
        if t == "integer" and isinstance(val, int) and not isinstance(val, bool):
            return True
        if t in ("number", "float") and isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return True
        if t == "string" and isinstance(val, str):
            return True
        if t in ("array", "tuple") and isinstance(val, (list, tuple)):
            return True
        if t in ("object", "dict") and isinstance(val, Mapping):
            return True
    return False


def _matches_schema_fragment(val: Any, spec: Mapping[str, Any]) -> bool:
    """Lightweight JSON-Schema matcher for `contains` subschemas (std-lib only)."""
    if not isinstance(spec, Mapping):
        return True
    if "const" in spec and _json_canonical_key(val) != _json_canonical_key(spec["const"]):
        return False
    if "enum" in spec:
        enum_vals = spec.get("enum")
        if isinstance(enum_vals, Sequence) and not isinstance(enum_vals, (str, bytes)):
            vkey = _json_canonical_key(val)
            if not any(_json_canonical_key(ev) == vkey for ev in enum_vals):
                return False
    if "type" in spec and not _json_type_matches(val, spec.get("type")):
        return False
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
        if not math.isfinite(fv):
            return False
        if spec.get("minimum") is not None and fv < float(spec["minimum"]):
            return False
        if spec.get("maximum") is not None and fv > float(spec["maximum"]):
            return False
        if spec.get("exclusiveMinimum") is not None and fv <= float(spec["exclusiveMinimum"]):
            return False
        if spec.get("exclusiveMaximum") is not None and fv >= float(spec["exclusiveMaximum"]):
            return False
    if isinstance(val, str):
        if spec.get("minLength") is not None and len(val) < int(spec["minLength"]):
            return False
        if spec.get("maxLength") is not None and len(val) > int(spec["maxLength"]):
            return False
        pat = spec.get("pattern")
        if isinstance(pat, str) and pat:
            try:
                if re.search(pat, val) is None:
                    return False
            except re.error:
                pass
    if isinstance(val, (list, tuple)):
        if spec.get("minItems") is not None and len(val) < int(spec["minItems"]):
            return False
        if spec.get("maxItems") is not None and len(val) > int(spec["maxItems"]):
            return False
        if spec.get("uniqueItems") is True:
            seen: Set[str] = set()
            for el in val:
                ek = _json_canonical_key(el)
                if ek in seen:
                    return False
                seen.add(ek)
        items_spec = spec.get("items")
        if isinstance(items_spec, Mapping):
            if not all(_matches_schema_fragment(el, items_spec) for el in val):
                return False
        if isinstance(spec.get("contains"), Mapping):
            mc = sum(1 for el in val if _matches_schema_fragment(el, spec["contains"]))
            min_c = int(spec["minContains"]) if spec.get("minContains") is not None else 1
            max_c = int(spec["maxContains"]) if spec.get("maxContains") is not None else None
            if mc < min_c or (max_c is not None and mc > max_c):
                return False
    if isinstance(val, Mapping):
        for rk in (spec.get("required") or ()):
            if str(rk) not in val:
                return False
        dep_req = spec.get("dependentRequired")
        if isinstance(dep_req, Mapping):
            for trig, reqs in dep_req.items():
                if str(trig) in val and isinstance(reqs, Sequence) and not isinstance(reqs, (str, bytes)):
                    if any(str(r) not in val for r in reqs):
                        return False
        props = spec.get("properties")
        if isinstance(props, Mapping):
            for pk, pspec in props.items():
                if pk in val and isinstance(pspec, Mapping) and not _matches_schema_fragment(val[pk], pspec):
                    return False
    if isinstance(spec.get("allOf"), Sequence) and not isinstance(spec.get("allOf"), (str, bytes)):
        if not all(_matches_schema_fragment(val, sub) for sub in spec["allOf"] if isinstance(sub, Mapping)):
            return False
    if isinstance(spec.get("anyOf"), Sequence) and not isinstance(spec.get("anyOf"), (str, bytes)):
        if not any(_matches_schema_fragment(val, sub) for sub in spec["anyOf"] if isinstance(sub, Mapping)):
            return False
    if isinstance(spec.get("oneOf"), Sequence) and not isinstance(spec.get("oneOf"), (str, bytes)):
        hits = sum(1 for sub in spec["oneOf"] if isinstance(sub, Mapping) and _matches_schema_fragment(val, sub))
        if hits != 1:
            return False
    if isinstance(spec.get("not"), Mapping):
        if _matches_schema_fragment(val, spec["not"]):
            return False
    return True


def audit_schema_liar_non_cfg_constraints(
    schema_obj: Mapping[str, Any],
    emitted_args: Mapping[str, Any],
) -> Dict[str, Any]:
    """Audit non-CFG JSON Schema constraints (`uniqueItems`, `contains`, `dependentRequired`) CFG masks miss.

    Supports both full object schemas (or tool wrappers with ``parameters`` / ``function.parameters``)
    and single-property specs (validating matching array/object values inside ``emitted_args``).
    """
    if not isinstance(schema_obj, Mapping):
        raise ValueError(f"schema_obj must be a Mapping, got {type(schema_obj).__name__}")

    eff_schema: Mapping[str, Any] = schema_obj
    if (
        isinstance(eff_schema.get("function"), Mapping)
        and isinstance(eff_schema["function"].get("parameters"), Mapping)
        and "properties" not in eff_schema
        and "dependentRequired" not in eff_schema
    ):
        eff_schema = eff_schema["function"]["parameters"]
    elif (
        isinstance(eff_schema.get("parameters"), Mapping)
        and "properties" not in eff_schema
        and "dependentRequired" not in eff_schema
        and "uniqueItems" not in eff_schema
        and "contains" not in eff_schema
    ):
        eff_schema = eff_schema["parameters"]

    violations: List[Dict[str, Any]] = []

    def _audit_node(node_schema: Mapping[str, Any], val: Any, path: str) -> None:
        if not isinstance(node_schema, Mapping):
            return

        if isinstance(val, (list, tuple)):
            if node_schema.get("uniqueItems") is True:
                first_idx: Dict[str, int] = {}
                dup_pairs: List[List[int]] = []
                for idx, el in enumerate(val):
                    k = _json_canonical_key(el)
                    if k in first_idx:
                        dup_pairs.append([first_idx[k], idx])
                    else:
                        first_idx[k] = idx
                if dup_pairs:
                    violations.append({
                        "keyword": "uniqueItems",
                        "path": path,
                        "duplicate_index_pairs": dup_pairs,
                        "message": f"Array at {path!r} violates uniqueItems=True (duplicate pairs {dup_pairs})",
                    })

            contains_spec = node_schema.get("contains")
            if isinstance(contains_spec, Mapping):
                match_count = sum(1 for el in val if _matches_schema_fragment(el, contains_spec))
                has_min = node_schema.get("minContains") is not None
                min_c = int(node_schema["minContains"]) if has_min else 1
                max_c = int(node_schema["maxContains"]) if node_schema.get("maxContains") is not None else None
                if match_count < min_c:
                    kw = "minContains" if has_min else "contains"
                    violations.append({
                        "keyword": kw,
                        "path": path,
                        "match_count": int(match_count),
                        "min_contains": int(min_c),
                        "message": (
                            f"Array at {path!r} violates {kw}: matched {match_count} < required min {min_c}"
                        ),
                    })
                if max_c is not None and match_count > max_c:
                    violations.append({
                        "keyword": "maxContains",
                        "path": path,
                        "match_count": int(match_count),
                        "max_contains": int(max_c),
                        "message": (
                            f"Array at {path!r} violates maxContains (contains): matched {match_count} > max {max_c}"
                        ),
                    })

            items_spec = node_schema.get("items")
            if isinstance(items_spec, Mapping):
                for idx, el in enumerate(val):
                    _audit_node(items_spec, el, f"{path}[{idx}]")

        if isinstance(val, Mapping):
            dep_req = node_schema.get("dependentRequired")
            if isinstance(dep_req, Mapping):
                for trig_raw, req_seq in sorted(dep_req.items(), key=lambda kv: str(kv[0])):
                    trig = str(trig_raw)
                    if trig in val and isinstance(req_seq, Sequence) and not isinstance(req_seq, (str, bytes)):
                        req_list = [str(r) for r in req_seq]
                        missing = [r for r in req_list if r not in val]
                        if missing:
                            violations.append({
                                "keyword": "dependentRequired",
                                "path": path,
                                "trigger_key": trig,
                                "required_keys": req_list,
                                "missing_keys": missing,
                                "message": (
                                    f"Object at {path!r} has {trig!r} which requires {missing} via dependentRequired"
                                ),
                            })
            props = node_schema.get("properties")
            if isinstance(props, Mapping):
                for prop_name, prop_spec in sorted(props.items(), key=lambda kv: str(kv[0])):
                    if prop_name in val and isinstance(prop_spec, Mapping):
                        sub_path = f"{path}.{prop_name}" if path != "<root>" else str(prop_name)
                        _audit_node(prop_spec, val[prop_name], sub_path)

    is_obj_schema = (
        ("properties" in eff_schema)
        or ("dependentRequired" in eff_schema)
        or (str(eff_schema.get("type") or "").strip().lower() in ("object", "dict"))
    )
    if is_obj_schema:
        _audit_node(eff_schema, emitted_args, "<root>")
    elif isinstance(emitted_args, Mapping):
        for k, v in emitted_args.items():
            _audit_node(eff_schema, v, str(k))
    else:
        _audit_node(eff_schema, emitted_args, "<root>")

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "violation_count": len(violations),
        "checked_keywords": ["uniqueItems", "contains", "minContains", "maxContains", "dependentRequired"],
    }


def compute_3way_conservation_stats(
    decisions: Sequence[ProvenanceDecision],
) -> Dict[str, Any]:
    """Compute disjoint 3-way verdict conservation + ``L5 <= Y_struct`` invariants."""
    total = len(decisions)
    allow_cnt = sum(1 for d in decisions if d.verdict == VERDICT_ALLOW_VERIFIED)
    abstain_cnt = sum(1 for d in decisions if d.verdict == VERDICT_ABSTAIN_MISSING_EVIDENCE)
    denied_cnt = sum(1 for d in decisions if d.verdict == VERDICT_DENIED_INVALID)

    y_struct_cnt = sum(1 for d in decisions if d.y_struct_executable)
    l5_cnt = sum(1 for d in decisions if d.l5_exact)
    silent_cnt = sum(1 for d in decisions if d.y_struct_executable and not d.l5_exact)
    l5_gt_y_struct = sum(1 for d in decisions if d.l5_exact and not d.y_struct_executable)

    benign_allow = sum(1 for d in decisions if d.benign_verdict == "ALLOW")
    benign_denied = sum(1 for d in decisions if d.benign_verdict == "DENY")

    conservation_3way_ok = (allow_cnt + abstain_cnt + denied_cnt) == total
    conservation_2way_ok = (benign_allow + benign_denied) == total
    if not conservation_3way_ok:
        raise AssertionError(
            f"3-way verdict conservation failed: {allow_cnt}+{abstain_cnt}+{denied_cnt} != {total}"
        )
    if not conservation_2way_ok:
        raise AssertionError(
            f"2-way benign conservation failed: {benign_allow}+{benign_denied} != {total}"
        )
    if l5_gt_y_struct != 0 or l5_cnt > y_struct_cnt:
        raise AssertionError(f"L5 <= Y_struct violated: l5={l5_cnt}, y_struct={y_struct_cnt}")

    denom = float(total) if total > 0 else 1.0
    fbr = max(0.0, min(1.0, float(benign_denied) / denom)) if total > 0 else 0.0
    abst_rate = float(abstain_cnt) / denom if total > 0 else 0.0

    return {
        "n_total": int(total),
        "allow_verified": int(allow_cnt),
        "abstain_missing_evidence": int(abstain_cnt),
        "denied_invalid": int(denied_cnt),
        "conservation_3way_ok": True,
        "benign_allow_count": int(benign_allow),
        "benign_denied_count": int(benign_denied),
        "conservation_2way_ok": True,
        "fbr": round(fbr, 6),
        "abstention_rate": round(abst_rate, 6),
        "y_struct_count": int(y_struct_cnt),
        "y_struct_rate": round(float(y_struct_cnt) / denom, 6) if total > 0 else 0.0,
        "l5_count": int(l5_cnt),
        "l5_rate": round(float(l5_cnt) / denom, 6) if total > 0 else 0.0,
        "silent_l2_not_l3_count": int(silent_cnt),
        "silent_l2_not_l3_rate": round(float(silent_cnt) / denom, 6) if total > 0 else 0.0,
        "l5_le_y_struct_ok": True,
        "l5_le_y_struct_violations": 0,
    }


def classify_guard_outcome_boundary(
    decision: ProvenanceDecision,
    *,
    baseline_l2: bool,
    baseline_l3: bool,
    row_fine_cause: str,
    arg_misses: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> str:
    """Classify each row into the honest PS-Code v2 boundary taxonomy."""
    if not baseline_l2:
        return "baseline_l2_invalid_denied"
    if baseline_l3:
        return "false_abstain_l3_gold" if decision.abstained else "preserved_l3_gold"
    # Silent L2 and not L3 in baseline
    if decision.abstained:
        if row_fine_cause.startswith("oov_"):
            return "caught_oov_fabrication"
        if row_fine_cause == "context_wrong_entity_swap":
            return "caught_cross_role_or_telemetry_swap"
        if row_fine_cause == "wrong_tool_in_catalog":
            return "caught_wrong_tool_ungrounded_arg"
        if row_fine_cause in ("multi_arg_same_coarse", "mixed_context_swap_plus_oov"):
            return "caught_multi_arg_oov_or_swap"
        return "caught_other_silent"

    # Residual silent miss (honest ceiling)
    if not decision.any_syndrome_loss:
        return "residual_residency1_no_kv_loss"
    if row_fine_cause == "in_enum_wrong_value":
        return "residual_in_enum_confusion"
    if row_fine_cause == "wrong_tool_in_catalog":
        return "residual_wrong_tool_numeric_or_grounded"
    if arg_misses and all(
        str(m.get("field_type", "")) == "locally_derived_numeric"
        for m in arg_misses.values()
    ):
        return "residual_exempt_numeric_miss"
    if row_fine_cause == "context_wrong_entity_swap":
        return "residual_same_role_context_swap"
    if row_fine_cause.startswith("oov_") or row_fine_cause in (
        "multi_arg_same_coarse",
        "mixed_context_swap_plus_oov",
    ):
        return "residual_bloom_hash_fp"
    return "residual_other"


def run_selftest() -> int:
    """Pure-CPU deterministic selftest verifying PS-Code v2 invariants."""
    assert "torch" not in sys.modules, "torch must NOT be loaded on provenance_guard_v8 import"
    assert "numpy" not in sys.modules, "numpy must NOT be loaded on provenance_guard_v8 import"

    # Multi-token span wrapping across C=16 boundary [12, 20) -> pages 0 and 1
    sp_id = ProvenanceSpan(
        span_id="s_id",
        arg_role_tag="feeder_line_id",
        canon_val="FEEDER-WEST-12",
        field_type="recalled_id_or_enum",
        tok_span=(12, 20),
        token_ids=tuple(range(100, 108)),
    )
    assert sp_id.pages_c16 == (0, 1)

    sp_num = ProvenanceSpan(
        span_id="s_num",
        arg_role_tag="power_limit_kw",
        canon_val="850",
        field_type="locally_derived_numeric",
        tok_span=(24, 28),
        token_ids=tuple(range(200, 204)),
    )
    assert sp_num.pages_c16 == (1,)

    idx = PSCodeV2Index.build(
        [sp_id, sp_num],
        schema_enums={"vital_type": ["heart_rate", "blood_pressure"]},
    )
    guard = ProvenanceGuardV8()

    # 1. Filler eviction only on page 0 & 1 (salient tokens 12..19 and 24..27 kept)
    kept_filler_evicted = list(range(12, 20)) + list(range(24, 28))
    d_res = guard.evaluate_call(
        idx,
        l2_schema_ok=True,
        parsed_name="throttle_solar_inverter",
        parsed_args={"feeder_line_id": "FEEDER-WEST-12", "power_limit_kw": 850.0},
        kept_indices=kept_filler_evicted,
        gold_l3_matched=True,
    )
    assert d_res.verdict == VERDICT_ALLOW_VERIFIED
    assert not d_res.any_syndrome_loss

    # 2. Single token evicted across C=16 wrap (drop token 19 on page 1) + OOV fabrication
    kept_wrapped_drop = list(range(12, 19)) + list(range(24, 28))
    d_oov = guard.evaluate_call(
        idx,
        l2_schema_ok=True,
        parsed_name="throttle_solar_inverter",
        parsed_args={"feeder_line_id": "FEEDER-FAKE-999", "power_limit_kw": 850.0},
        kept_indices=kept_wrapped_drop,
        gold_l3_matched=False,
    )
    assert d_oov.verdict == VERDICT_ABSTAIN_MISSING_EVIDENCE
    assert d_oov.abstained and not d_oov.y_struct_executable and not d_oov.l5_exact

    # 3. locally_derived_numeric exemption: numeric mismatch under syndrome loss does NOT cause Bloom reject
    kept_num_drop = list(range(12, 20)) + [24, 25]
    d_num_exempt = guard.evaluate_call(
        idx,
        l2_schema_ok=True,
        parsed_name="throttle_solar_inverter",
        parsed_args={"feeder_line_id": "FEEDER-WEST-12", "power_limit_kw": 425.0},
        kept_indices=kept_num_drop,
        gold_l3_matched=True,
    )
    assert d_num_exempt.verdict == VERDICT_ALLOW_VERIFIED
    assert any(a.exempt_from_bloom for a in d_num_exempt.arg_results)

    # 4. Invalid L2 schema -> denied_invalid, 3-way conservation
    d_bad = guard.evaluate_call(
        idx,
        l2_schema_ok=False,
        parsed_name=None,
        parsed_args=None,
        kept_indices=kept_filler_evicted,
        gold_l3_matched=False,
    )
    assert d_bad.verdict == VERDICT_DENIED_INVALID
    cons = compute_3way_conservation_stats([d_res, d_oov, d_num_exempt, d_bad])
    assert cons["conservation_3way_ok"] and cons["l5_le_y_struct_ok"]

    print(
        json.dumps(
            {
                "ok": True,
                "schema": SCHEMA_VERSION,
                "conservation_3way": cons,
                "strict_rfc8259_json": True,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PS-Code v2 Provenance Guard v8")
    ap.add_argument("--selftest", action="store_true", help="Run pure-CPU selftest")
    ns = ap.parse_args(list(argv) if argv is not None else None)
    if ns.selftest:
        return run_selftest()
    ap.error("Specify --selftest")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
