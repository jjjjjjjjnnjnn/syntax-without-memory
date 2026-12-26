"""Pure-CPU physical 16-token block KV-byte accounting and 2x2 factorial VRAM model.

Implements deterministic, pure-stdlib accounting for:
1. 16-token physical block occupancy (`C = 16`) across both contiguous/uniform
   caches (`intact`, `StreamingLLM`, `H2O`, `SnapKV`, `v4`) and tool-aligned
   non-16-multiple paged caches (`TightDualSubspacePager` `v5_cert`), billing
   sink (`k_sink = 4`) and pinned/mandatory tokens identically inside `retained`.
2. Physical KV bytes across all Full-Attention layers (`kv_codec_bytes` +
   per-block table metadata `M_meta_block`), plus uncompressed GDN recurrent
   and convolution state bytes for hybrid architectures (`Qwen3.5-4B`).
3. Analytical BF16 vs NF4 weight footprints, physical KV bytes, and runtime
   workspace VRAM across concurrent sessions `K in {1, 2, 4, 8}` against the
   local `6656.0 MiB` WDDM envelope.
4. Strict `2x2` factorial (`Weights in {BF16, NF4}` x `KV Retention in
   {Intact, Evicted@matched physical KV-byte budget}`) within-precision gap
   computation `Delta_evict(P, B_bytes)`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PHYSICAL_BLOCK_SIZE: int = 16
DEFAULT_SINK_TOKENS: int = 4
# Block-table descriptor metadata per physical 16-token block:
# 8B page_id/layer_id + 8B tok_start/tok_end + 8B canon_hash_prefix + 8B flags = 32B
DEFAULT_BLOCK_TABLE_META_BYTES: int = 32
DEFAULT_WDDM_VRAM_CAP_MIB: float = 6656.0
DEFAULT_RUNTIME_WORKSPACE_MIB: float = 420.0
BYTES_PER_MIB: float = 1024.0 * 1024.0

__all__ = [
    "PHYSICAL_BLOCK_SIZE",
    "DEFAULT_SINK_TOKENS",
    "DEFAULT_BLOCK_TABLE_META_BYTES",
    "DEFAULT_WDDM_VRAM_CAP_MIB",
    "DEFAULT_RUNTIME_WORKSPACE_MIB",
    "ModelKVSpec",
    "PhysicalBlockStats",
    "PhysicalKVByteReport",
    "DeploymentVRAMPoint",
    "TwoByTwoCell",
    "TwoByTwoGapReport",
    "get_model_kv_spec",
    "model_spec_from_config",
    "compute_physical_block_stats",
    "compute_tool_aligned_physical_stats",
    "compute_physical_kv_bytes",
    "estimate_model_weight_bytes",
    "compute_deployment_vram_point",
    "compute_within_precision_evict_gaps",
]


@dataclass(frozen=True)
class ModelKVSpec:
    """Architecture and state-size specification for a tracked causal LM."""

    model_key: str
    ckpt_name: str
    num_hidden_layers: int
    num_full_attn_layers: int
    num_linear_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool
    is_hybrid: bool = False
    gdn_recurrent_bytes_per_layer: int = 0
    gdn_conv_bytes_per_layer: int = 0
    # Measured NF4 resident base-weight footprint on local RTX 5060 (MiB) when observed
    measured_nf4_weight_mib: Optional[float] = None
    measured_bf16_weight_mib: Optional[float] = None

    @property
    def total_gdn_state_bytes(self) -> int:
        if not self.is_hybrid or self.num_linear_layers <= 0:
            return 0
        return int(self.num_linear_layers) * int(
            self.gdn_recurrent_bytes_per_layer + self.gdn_conv_bytes_per_layer
        )

    @property
    def kv_elements_per_token_per_layer(self) -> int:
        # Both K and V per token across all KV heads
        return 2 * int(self.num_kv_heads) * int(self.head_dim)

    @property
    def kv_elements_per_token_all_layers(self) -> int:
        return int(self.num_full_attn_layers) * self.kv_elements_per_token_per_layer


_DEFAULT_MODEL_SPECS: Dict[str, ModelKVSpec] = {
    "hermes3b": ModelKVSpec(
        model_key="hermes3b",
        ckpt_name="Hermes-3-Llama-3.2-3B",
        num_hidden_layers=28,
        num_full_attn_layers=28,
        num_linear_layers=0,
        num_attention_heads=24,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=3072,
        intermediate_size=8192,
        vocab_size=128256,
        tie_word_embeddings=True,
        is_hybrid=False,
        measured_nf4_weight_mib=2190.0,
        measured_bf16_weight_mib=6128.0,
    ),
    "qwen35_4b": ModelKVSpec(
        model_key="qwen35_4b",
        ckpt_name="Qwen3.5-4B",
        num_hidden_layers=32,
        num_full_attn_layers=8,
        num_linear_layers=24,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=256,
        hidden_size=2560,
        intermediate_size=9216,
        vocab_size=248320,
        tie_word_embeddings=True,
        is_hybrid=True,
        # Verified against p4_cartridge_bank/qwen35_4b_b64/summary.json:
        # 24 * (1_048_576 + 65_536) = 26_738_688 bytes uncompressed GDN state
        gdn_recurrent_bytes_per_layer=32 * 128 * 128 * 2,
        gdn_conv_bytes_per_layer=4 * (16 * 128 + 16 * 128 + 32 * 128) * 2,
        measured_nf4_weight_mib=3240.0,
        measured_bf16_weight_mib=8040.0,
    ),
    "llama31_8b": ModelKVSpec(
        model_key="llama31_8b",
        ckpt_name="Meta-Llama-3.1-8B-Instruct",
        num_hidden_layers=32,
        num_full_attn_layers=32,
        num_linear_layers=0,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=4096,
        intermediate_size=14336,
        vocab_size=128256,
        tie_word_embeddings=False,
        is_hybrid=False,
        measured_nf4_weight_mib=5650.0,
        measured_bf16_weight_mib=15316.0,
    ),
    "qwen3_8b": ModelKVSpec(
        model_key="qwen3_8b",
        ckpt_name="Qwen3-8B",
        num_hidden_layers=36,
        num_full_attn_layers=36,
        num_linear_layers=0,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=4096,
        intermediate_size=12288,
        vocab_size=151936,
        tie_word_embeddings=False,
        is_hybrid=False,
        measured_nf4_weight_mib=5780.0,
        measured_bf16_weight_mib=15622.0,
    ),
    # Mirrors scripts/eval_v92_mdl_logits_scissor_gpu.py::_QWEN3_4B_KV_SPEC exactly.
    "qwen3_4b": ModelKVSpec(
        model_key="qwen3_4b",
        ckpt_name="Qwen3-4B",
        num_hidden_layers=36,
        num_full_attn_layers=36,
        num_linear_layers=0,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=2560,
        intermediate_size=9728,
        vocab_size=151936,
        tie_word_embeddings=True,
        is_hybrid=False,
    ),
}


def get_model_kv_spec(model_key: str) -> ModelKVSpec:
    """Return canonical KV/state specification for `model_key`."""
    key = str(model_key).strip().lower()
    if key not in _DEFAULT_MODEL_SPECS:
        raise KeyError(f"Unknown model_key {model_key!r}; expected one of {sorted(_DEFAULT_MODEL_SPECS)}")
    return _DEFAULT_MODEL_SPECS[key]


def model_spec_from_config(model_key: str, *, repo_root: Optional[Path] = None) -> ModelKVSpec:
    """Load `ModelKVSpec` verified against `models/<ckpt>/config.json` when present."""
    base = get_model_kv_spec(model_key)
    if repo_root is None:
        return base
    cfg_path = Path(repo_root) / "models" / base.ckpt_name / "config.json"
    if not cfg_path.is_file():
        return base
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = raw.get("text_config") if isinstance(raw.get("text_config"), Mapping) else raw

    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list) and layer_types:
        n_full = sum(1 for t in layer_types if str(t) == "full_attention")
        n_lin = sum(1 for t in layer_types if str(t) == "linear_attention")
    else:
        n_full = int(cfg.get("num_hidden_layers", base.num_full_attn_layers))
        n_lin = 0

    n_hidden = int(cfg.get("num_hidden_layers", base.num_hidden_layers))
    n_heads = int(cfg.get("num_attention_heads", base.num_attention_heads))
    n_kv = int(cfg.get("num_key_value_heads", base.num_kv_heads))
    h_size = int(cfg.get("hidden_size", base.hidden_size))
    h_dim = int(cfg.get("head_dim", h_size // max(1, n_heads)))
    inter_size = int(cfg.get("intermediate_size", base.intermediate_size))
    v_size = int(cfg.get("vocab_size", base.vocab_size))
    tied = bool(raw.get("tie_word_embeddings", cfg.get("tie_word_embeddings", base.tie_word_embeddings)))

    rec_bytes = base.gdn_recurrent_bytes_per_layer
    conv_bytes = base.gdn_conv_bytes_per_layer
    if n_lin > 0 and "linear_num_value_heads" in cfg:
        k_heads = int(cfg["linear_num_key_heads"])
        v_heads = int(cfg["linear_num_value_heads"])
        k_dim = int(cfg["linear_key_head_dim"])
        v_dim = int(cfg["linear_value_head_dim"])
        k_kernel = int(cfg.get("linear_conv_kernel_dim", 4))
        rec_bytes = v_heads * k_dim * v_dim * 2
        conv_dim = k_heads * k_dim * 2 + v_heads * v_dim
        conv_bytes = k_kernel * conv_dim * 2

    return ModelKVSpec(
        model_key=base.model_key,
        ckpt_name=base.ckpt_name,
        num_hidden_layers=n_hidden,
        num_full_attn_layers=n_full,
        num_linear_layers=n_lin,
        num_attention_heads=n_heads,
        num_kv_heads=n_kv,
        head_dim=h_dim,
        hidden_size=h_size,
        intermediate_size=inter_size,
        vocab_size=v_size,
        tie_word_embeddings=tied,
        is_hybrid=(n_lin > 0),
        gdn_recurrent_bytes_per_layer=rec_bytes,
        gdn_conv_bytes_per_layer=conv_bytes,
        measured_nf4_weight_mib=base.measured_nf4_weight_mib,
        measured_bf16_weight_mib=base.measured_bf16_weight_mib,
    )


@dataclass(frozen=True)
class PhysicalBlockStats:
    """Exact 16-token block occupancy and fragmentation decomposition for one sequence/layer."""

    block_size: int
    retained_tokens: int
    packed_blocks: int
    packed_tokens: int
    resident_blocks: int
    physical_footprint_tokens: int
    frag_slack_tokens: int
    inter_page_frag_tokens: int
    intra_block_tail_tokens: int
    fragmentation_overhead_pct: float
    n_spans: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_physical_block_stats(
    span_lengths: Sequence[int],
    *,
    block_size: int = PHYSICAL_BLOCK_SIZE,
) -> PhysicalBlockStats:
    """Compute exact 16-token block occupancy from retained span lengths.

    `span_lengths` lists the retained token counts `|c|` (including sink and
    mandatory/pinned tokens, never zero-billed) across each resident page or
    contiguous buffer `c in S_{l,h}`.

    Exact conservation identities:
    - `retained_tokens = sum_{c in S} |c|`
    - `packed_blocks = ceil(retained_tokens / block_size)`
    - `packed_tokens = packed_blocks * block_size`
    - `resident_blocks = sum_{c in S} ceil(|c| / block_size)`
    - `physical_footprint_tokens = resident_blocks * block_size`
    - `inter_page_frag_tokens = (resident_blocks - packed_blocks) * block_size >= 0`
    - `intra_block_tail_tokens = packed_tokens - retained_tokens >= 0`
    - `frag_slack_tokens = physical_footprint_tokens - retained_tokens`
                         `== inter_page_frag_tokens + intra_block_tail_tokens`
    """
    bs = int(block_size)
    if bs <= 0:
        raise ValueError(f"block_size must be positive, got {bs}")
    clean_spans: List[int] = []
    for ln in span_lengths:
        iv = int(ln)
        if iv < 0:
            raise ValueError(f"span length must be non-negative, got {iv}")
        if iv > 0:
            clean_spans.append(iv)

    retained = sum(clean_spans)
    packed_blocks = int(math.ceil(retained / bs)) if retained > 0 else 0
    packed_tokens = packed_blocks * bs
    resident_blocks = sum(int(math.ceil(ln / bs)) for ln in clean_spans)
    physical_tokens = resident_blocks * bs
    inter_page_frag = (resident_blocks - packed_blocks) * bs
    intra_tail = packed_tokens - retained
    frag_slack = physical_tokens - retained

    if inter_page_frag < 0 or intra_tail < 0 or frag_slack != inter_page_frag + intra_tail:
        raise AssertionError("Physical block conservation invariant violated")

    overhead_pct = (frag_slack / float(retained) * 100.0) if retained > 0 else 0.0
    return PhysicalBlockStats(
        block_size=bs,
        retained_tokens=retained,
        packed_blocks=packed_blocks,
        packed_tokens=packed_tokens,
        resident_blocks=resident_blocks,
        physical_footprint_tokens=physical_tokens,
        frag_slack_tokens=frag_slack,
        inter_page_frag_tokens=inter_page_frag,
        intra_block_tail_tokens=intra_tail,
        fragmentation_overhead_pct=round(overhead_pct, 4),
        n_spans=len(clean_spans),
    )


def compute_tool_aligned_physical_stats(
    pages: Sequence[Any],
    kept_indices: Iterable[int],
    *,
    block_size: int = PHYSICAL_BLOCK_SIZE,
) -> PhysicalBlockStats:
    """Compute physical 16-token block occupancy for kept token indices over tool-aligned pages.

    Each element of `pages` must provide `.tok_start` and `.tok_end` (such as
    `ToolAlignedPageSpan` or dict with those keys). Every kept token index (sink,
    mandatory, or tool-page token) is billed inside `retained_tokens`.
    """
    kept_sorted = sorted({int(idx) for idx in kept_indices if int(idx) >= 0})
    if not kept_sorted:
        return compute_physical_block_stats((), block_size=block_size)

    if not pages:
        return compute_physical_block_stats((len(kept_sorted),), block_size=block_size)

    kept_set = set(kept_sorted)
    span_counts: List[int] = []
    covered: set[int] = set()
    for pg in pages:
        if isinstance(pg, Mapping):
            t0 = int(pg["tok_start"])
            t1 = int(pg["tok_end"])
        else:
            t0 = int(pg.tok_start)
            t1 = int(pg.tok_end)
        cnt = sum(1 for idx in kept_set if t0 <= idx < t1)
        if cnt > 0:
            span_counts.append(cnt)
            for idx in range(t0, t1):
                if idx in kept_set:
                    covered.add(idx)

    uncovered = len(kept_set - covered)
    if uncovered > 0:
        span_counts.append(uncovered)

    return compute_physical_block_stats(span_counts, block_size=block_size)


@dataclass(frozen=True)
class PhysicalKVByteReport:
    """Physical KV-cache and full sequence-state byte accounting across all layers."""

    model_key: str
    block_size: int
    bits_per_elem: float
    meta_bytes_per_block: int
    num_full_attn_layers: int
    retained_tokens_per_layer_mean: float
    packed_blocks_total: int
    resident_blocks_total: int
    physical_footprint_tokens_total: int
    frag_slack_tokens_total: int
    inter_page_frag_tokens_total: int
    intra_block_tail_tokens_total: int
    fragmentation_overhead_pct: float
    packed_kv_bytes: int
    physical_kv_codec_bytes: int
    block_table_meta_bytes: int
    physical_kv_bytes: int
    physical_kv_mib: float
    gdn_state_bytes: int
    total_sequence_state_bytes: int
    total_sequence_state_mib: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_physical_kv_bytes(
    layer_stats: Sequence[PhysicalBlockStats],
    spec: ModelKVSpec,
    *,
    bits_per_elem: float,
    meta_bytes_per_block: int = DEFAULT_BLOCK_TABLE_META_BYTES,
    include_gdn_state: bool = True,
) -> PhysicalKVByteReport:
    """Convert per-layer `PhysicalBlockStats` into exact physical KV & state bytes.

    If `len(layer_stats) == 1` and `spec.num_full_attn_layers > 1`, the single
    profile is broadcast uniformly across all `spec.num_full_attn_layers`
    Full-Attention layers; otherwise `len(layer_stats)` must equal
    `spec.num_full_attn_layers`.
    """
    bpe = float(bits_per_elem)
    if not math.isfinite(bpe) or bpe <= 0.0:
        raise ValueError(f"bits_per_elem must be finite and > 0, got {bits_per_elem}")
    m_meta = int(meta_bytes_per_block)
    if m_meta < 0:
        raise ValueError(f"meta_bytes_per_block must be >= 0, got {m_meta}")

    n_full = int(spec.num_full_attn_layers)
    if len(layer_stats) == 1 and n_full > 1:
        per_layer = [layer_stats[0]] * n_full
    elif len(layer_stats) == n_full:
        per_layer = list(layer_stats)
    else:
        raise ValueError(
            f"Expected 1 or {n_full} layer stats for {spec.model_key}, got {len(layer_stats)}"
        )

    retained_tot = sum(st.retained_tokens for st in per_layer)
    packed_blocks_tot = sum(st.packed_blocks for st in per_layer)
    resident_blocks_tot = sum(st.resident_blocks for st in per_layer)
    phys_tokens_tot = sum(st.physical_footprint_tokens for st in per_layer)
    frag_tot = sum(st.frag_slack_tokens for st in per_layer)
    inter_tot = sum(st.inter_page_frag_tokens for st in per_layer)
    intra_tot = sum(st.intra_block_tail_tokens for st in per_layer)
    bs = per_layer[0].block_size if per_layer else PHYSICAL_BLOCK_SIZE

    elems_per_tok_layer = spec.kv_elements_per_token_per_layer
    bytes_per_tok_layer = elems_per_tok_layer * (bpe / 8.0)

    packed_kv_bytes = int(math.ceil(retained_tot * bytes_per_tok_layer))
    phys_kv_codec_bytes = int(math.ceil(phys_tokens_tot * bytes_per_tok_layer))
    block_meta_bytes = resident_blocks_tot * m_meta
    phys_kv_bytes = phys_kv_codec_bytes + block_meta_bytes

    gdn_bytes = spec.total_gdn_state_bytes if (include_gdn_state and spec.is_hybrid) else 0
    total_state_bytes = phys_kv_bytes + gdn_bytes

    frag_pct = (frag_tot / float(retained_tot) * 100.0) if retained_tot > 0 else 0.0
    return PhysicalKVByteReport(
        model_key=spec.model_key,
        block_size=bs,
        bits_per_elem=round(bpe, 4),
        meta_bytes_per_block=m_meta,
        num_full_attn_layers=n_full,
        retained_tokens_per_layer_mean=round(retained_tot / float(max(1, n_full)), 2),
        packed_blocks_total=packed_blocks_tot,
        resident_blocks_total=resident_blocks_tot,
        physical_footprint_tokens_total=phys_tokens_tot,
        frag_slack_tokens_total=frag_tot,
        inter_page_frag_tokens_total=inter_tot,
        intra_block_tail_tokens_total=intra_tot,
        fragmentation_overhead_pct=round(frag_pct, 4),
        packed_kv_bytes=packed_kv_bytes,
        physical_kv_codec_bytes=phys_kv_codec_bytes,
        block_table_meta_bytes=block_meta_bytes,
        physical_kv_bytes=phys_kv_bytes,
        physical_kv_mib=round(phys_kv_bytes / BYTES_PER_MIB, 4),
        gdn_state_bytes=gdn_bytes,
        total_sequence_state_bytes=total_state_bytes,
        total_sequence_state_mib=round(total_state_bytes / BYTES_PER_MIB, 4),
    )


def estimate_model_weight_bytes(spec: ModelKVSpec, *, quant: str) -> Dict[str, Any]:
    """Analytical + measured parameter & weight memory estimate for BF16 vs NF4."""
    q = str(quant).strip().lower()
    if q not in ("bf16", "nf4"):
        raise ValueError(f"Unsupported quant {quant!r}; expected 'bf16' or 'nf4'")

    h = int(spec.hidden_size)
    inter = int(spec.intermediate_size)
    v = int(spec.vocab_size)
    n_attn_q = int(spec.num_attention_heads) * int(spec.head_dim)
    n_attn_kv = int(spec.num_kv_heads) * int(spec.head_dim)

    # Embeddings + LM head (left in BF16 in bitsandbytes NF4)
    embed_params = v * h * (1 if spec.tie_word_embeddings else 2)
    # Full-attention projections + SwiGLU MLP + norms per FullAttn layer
    full_layer_params = (
        h * n_attn_q
        + 2 * (h * n_attn_kv)
        + n_attn_q * h
        + 3 * (h * inter)
        + 2 * h
    )
    # Linear GDN projections + SwiGLU MLP per GDN layer (for Qwen3.5-4B)
    lin_layer_params = 0
    if spec.num_linear_layers > 0:
        # in_proj_qkv + out_proj + gating + MLP
        lin_layer_params = 6 * h * h + 3 * (h * inter) + 2 * h

    transformer_params = spec.num_full_attn_layers * full_layer_params + spec.num_linear_layers * lin_layer_params
    total_params = embed_params + transformer_params

    if q == "bf16":
        weight_bytes = total_params * 2
        analytical_mib = weight_bytes / BYTES_PER_MIB
        measured_mib = spec.measured_bf16_weight_mib
    else:
        # 4-bit packed weights + ~0.125 bytes/param double-quant scale overhead;
        # embeddings/norms remain BF16 (2 bytes/param).
        weight_bytes = int(math.ceil(embed_params * 2 + transformer_params * (4.5 / 8.0)))
        analytical_mib = weight_bytes / BYTES_PER_MIB
        measured_mib = spec.measured_nf4_weight_mib

    effective_mib = measured_mib if measured_mib is not None else analytical_mib
    return {
        "model_key": spec.model_key,
        "quant": q,
        "total_params_millions": round(total_params / 1e6, 2),
        "analytical_weight_mib": round(analytical_mib, 2),
        "measured_or_calibrated_weight_mib": round(float(effective_mib), 2),
        "weight_source": "measured_calibrated" if measured_mib is not None else "analytical",
    }


@dataclass(frozen=True)
class DeploymentVRAMPoint:
    """Stacked GPU VRAM envelope for K concurrent sessions against 6656 MiB WDDM cap."""

    model_key: str
    quant: str
    arm: str
    k_sessions: int
    weights_mib: float
    per_session_state_mib: float
    total_kv_and_state_mib: float
    runtime_workspace_mib: float
    total_vram_mib: float
    wddm_cap_mib: float
    within_wddm_cap: bool
    headroom_or_excess_mib: float  # unsigned magnitude
    exceeds_cap: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_deployment_vram_point(
    spec: ModelKVSpec,
    *,
    quant: str,
    arm: str,
    kv_report: PhysicalKVByteReport,
    k_sessions: int = 1,
    workspace_mib: float = DEFAULT_RUNTIME_WORKSPACE_MIB,
    wddm_cap_mib: float = DEFAULT_WDDM_VRAM_CAP_MIB,
) -> DeploymentVRAMPoint:
    """Compute stacked Weight + Physical KV/State + Workspace VRAM for `K` sessions."""
    k = int(k_sessions)
    if k < 1:
        raise ValueError(f"k_sessions must be >= 1, got {k}")
    w_info = estimate_model_weight_bytes(spec, quant=quant)
    w_mib = float(w_info["measured_or_calibrated_weight_mib"])
    per_sess_mib = float(kv_report.total_sequence_state_mib)
    tot_state_mib = k * per_sess_mib
    ws_mib = float(workspace_mib)
    tot_vram = w_mib + tot_state_mib + ws_mib
    within = tot_vram <= float(wddm_cap_mib)
    margin = abs(float(wddm_cap_mib) - tot_vram)
    return DeploymentVRAMPoint(
        model_key=spec.model_key,
        quant=str(quant).lower(),
        arm=arm,
        k_sessions=k,
        weights_mib=round(w_mib, 2),
        per_session_state_mib=round(per_sess_mib, 2),
        total_kv_and_state_mib=round(tot_state_mib, 2),
        runtime_workspace_mib=round(ws_mib, 2),
        total_vram_mib=round(tot_vram, 2),
        wddm_cap_mib=round(float(wddm_cap_mib), 2),
        within_wddm_cap=within,
        headroom_or_excess_mib=round(margin, 2),
        exceeds_cap=(not within),
    )


@dataclass(frozen=True)
class TwoByTwoCell:
    """One cell of the 2x2 factorial (`Weights in {BF16, NF4}` x `KV in {Intact, Evicted}`)."""

    precision: str  # "bf16" or "nf4"
    kv_regime: str  # "intact" or "evicted"
    arm: str
    budget_tokens: Optional[int]
    physical_kv_mib: Optional[float]
    y_struct: Optional[float]
    l5: Optional[float]
    n_items: int
    adapter_loaded: Optional[bool]
    hardware: str
    status: str  # "measured" or "missing_in_archive"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TwoByTwoGapReport:
    """Within-precision eviction degradation gaps Delta_evict(P, B_bytes)."""

    model_key: str
    precision: str
    intact_cell: TwoByTwoCell
    evicted_cell: TwoByTwoCell
    delta_evict_y_struct_pp: Optional[float]
    delta_evict_l5_pp: Optional[float]
    comparable: bool
    caveat: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_key": self.model_key,
            "precision": self.precision,
            "intact_cell": self.intact_cell.to_dict(),
            "evicted_cell": self.evicted_cell.to_dict(),
            "delta_evict_y_struct_pp": self.delta_evict_y_struct_pp,
            "delta_evict_l5_pp": self.delta_evict_l5_pp,
            "comparable": self.comparable,
            "caveat": self.caveat,
        }


def compute_within_precision_evict_gaps(
    model_key: str,
    intact_cell: TwoByTwoCell,
    evicted_cell: TwoByTwoCell,
) -> TwoByTwoGapReport:
    """Compute within-precision eviction gap `Delta_evict(P, B_bytes)`.

    Raises `ValueError` if `intact_cell.precision != evicted_cell.precision` so
    cross-precision single-point differences are structurally rejected.
    """
    p_in = str(intact_cell.precision).strip().lower()
    p_ev = str(evicted_cell.precision).strip().lower()
    if p_in != p_ev:
        raise ValueError(
            f"Cross-precision eviction gap is invalid: intact precision {p_in!r} != evicted precision {p_ev!r}. "
            "Define breakdown thresholds strictly within identical weight precision."
        )
    if intact_cell.kv_regime != "intact" or evicted_cell.kv_regime != "evicted":
        raise ValueError(
            f"Expected (intact, evicted) cell regimes, got ({intact_cell.kv_regime!r}, {evicted_cell.kv_regime!r})"
        )

    if (
        intact_cell.status != "measured"
        or evicted_cell.status != "measured"
        or intact_cell.y_struct is None
        or intact_cell.l5 is None
        or evicted_cell.y_struct is None
        or evicted_cell.l5 is None
    ):
        return TwoByTwoGapReport(
            model_key=model_key,
            precision=p_in,
            intact_cell=intact_cell,
            evicted_cell=evicted_cell,
            delta_evict_y_struct_pp=None,
            delta_evict_l5_pp=None,
            comparable=False,
            caveat=(
                f"Cannot evaluate Delta_evict({p_in.upper()}): intact_status={intact_cell.status}, "
                f"evicted_status={evicted_cell.status}; cross-precision substitution forbidden."
            ),
        )

    if intact_cell.l5 > intact_cell.y_struct + 1e-9 or evicted_cell.l5 > evicted_cell.y_struct + 1e-9:
        raise ValueError("Invariant violated: L5 > Y_struct")

    dy = round((float(evicted_cell.y_struct) - float(intact_cell.y_struct)) * 100.0, 2)
    dl5 = round((float(evicted_cell.l5) - float(intact_cell.l5)) * 100.0, 2)
    caveat_parts: List[str] = []
    if intact_cell.adapter_loaded != evicted_cell.adapter_loaded:
        caveat_parts.append(
            f"adapter_loaded mismatch ({intact_cell.adapter_loaded} vs {evicted_cell.adapter_loaded})"
        )
    if intact_cell.hardware != evicted_cell.hardware:
        caveat_parts.append(f"hardware mismatch ({intact_cell.hardware} vs {evicted_cell.hardware})")

    return TwoByTwoGapReport(
        model_key=model_key,
        precision=p_in,
        intact_cell=intact_cell,
        evicted_cell=evicted_cell,
        delta_evict_y_struct_pp=dy,
        delta_evict_l5_pp=dl5,
        comparable=(len(caveat_parts) == 0),
        caveat="; ".join(caveat_parts) if caveat_parts else "Matched weight precision, hardware, and adapter state.",
    )
