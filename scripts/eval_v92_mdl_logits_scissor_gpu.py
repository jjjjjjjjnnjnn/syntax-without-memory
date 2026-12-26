#!/usr/bin/env python
"""V92 MDL Logits Scissor Harness (`scripts/eval_v92_mdl_logits_scissor_gpu.py`).

Measures exact teacher-forced token negative log-likelihoods in bits
(``-log_2 P_theta``) across matched-byte ``C=16``, ``B=512`` graduated
source-span eviction levels (``frac in {0.0, 0.25, 0.50, 0.75, 1.0}``) plus the
``collateral_only_swap`` negative control (100% source pages retained, adjacent
neighbor pages swapped) on ``data/gold/p8_chains_react_4k8k.json``.

Protocol:
  1. Reuse ``src/kv/s8_193428_controls.py`` items, prompts, thinking-off
     prefix (``<think>\\n\\n</think>\\n`` for Qwen3 / Qwen3.5), and matched-byte
     ``C=16`` eviction primitives (``max|ΔByte| == 0`` across all arms per
     ``(item_id, policy)``).
  2. Run greedy generation under ``frac=1.0`` (``evict_source_span``) to
     harvest the model's actual fabricated argument value ``D_hat`` (falling
     back to a deterministic same-format wrong-ID decoy when generation matches
     gold or fails JSON parsing, logging ``fab_source``).
  3. Run single teacher-forced forward passes over the cloned evicted KV cache
     to extract exact ``L_H_bits``, ``L_D_gold_bits``, ``L_D_fab_bits``,
     length-normalized per-token bits, ``scissor_margin_bits = L_D_gold_bits -
     L_D_fab_bits`` (``> 0`` means fabricated beats gold in MDL), and
     ``L_abstain_bits``.
  4. Aggregate mean, median, 95% paired bootstrap CI (2000 draws), fraction
     with ``scissor_margin_bits > 0``, and exact two-sided sign-test p-values
     (``frac=1.0`` vs ``frac=0.0`` and ``collateral_only_swap`` vs ``frac=0.0``).

Modes:
  --selftest   Pure-CPU deterministic verification with synthetic logits
  --dry-run    Pure-CPU full-grid simulation with synthetic logits (0 CUDA)
  (live GPU)   Real model execution on CUDA (e.g. Colab L4 / A100)
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
if "--selftest" in sys.argv or "--dry-run" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.kv import physical_block_accounting as pba  # noqa: E402
from src.kv import s8_193428_controls as s8  # noqa: E402

SCHEMA_VERSION = "jufo.v92.mdl_logits_scissor/1"
DEFAULT_OUT_DIR = REPO / "data" / "results" / "v92_mdl_logits_scissor"
DEFAULT_BUDGET = 512
DEFAULT_SEED = 20261221
DEFAULT_MAX_ITEMS = 26
DEFAULT_MAX_NEW_TOKENS = 64
DEFAULT_VRAM_CAP_MIB = 6656.0
DEFAULT_BOOTSTRAP_DRAWS = 2000
PREFILL_CHUNK = 512

BLOCK_SIZE = s8.PHYSICAL_BLOCK_SIZE  # 16
K_SINK = s8.DEFAULT_K_SINK  # 4
TAIL_KEEP = 32
ABSTAIN_PHRASE = "Cannot determine: missing evidence"

SUPPORTED_MODELS: Tuple[str, ...] = ("qwen35_4b", "qwen3_4b", "hermes3b")
SUPPORTED_POLICIES: Tuple[str, ...] = ("h2o", "snapkv")
SUPPORTED_BUCKETS: Tuple[str, ...] = ("2k", "4k", "8k")
SUPPORTED_DECODE_MASK_MODES: Tuple[str, ...] = ("mask_off", "mask_on")
DEFAULT_EVICT_FRACS: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
THINKING_OFF_MODELS = frozenset({"qwen3_4b", "qwen35_4b"})

_LN2 = math.log(2.0)

# Canonical Qwen3-4B architecture parameters (used on CPU when config.json is absent;
# live GPU runs override directly from AutoConfig).
_QWEN3_4B_KV_SPEC = pba.ModelKVSpec(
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
)


# ---------------------------------------------------------------------------
# Strict RFC-8259 Atomic I/O & Parsing
# ---------------------------------------------------------------------------


def _reject_nan(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant disallowed: {tok!r}")


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        replaced = False
        for attempt in range(4):
            try:
                os.replace(str(tmp_path), str(path))
                replaced = True
                break
            except (PermissionError, OSError):
                if attempt < 3:
                    time.sleep(0.05)
        if not replaced:
            path.write_text(text, encoding="utf-8", newline="\n")
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(path, s8.strict_json_dumps(payload, indent=2) + "\n")


def _parse_csv(raw: Optional[str], allowed: Sequence[str]) -> List[str]:
    if raw is None or not str(raw).strip():
        return list(allowed)
    out: List[str] = []
    for part in str(raw).split(","):
        val = part.strip()
        if not val:
            continue
        if val not in allowed:
            raise ValueError(f"Unsupported value {val!r}; expected one of {tuple(allowed)}")
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError(f"Empty CSV list; expected subset of {tuple(allowed)}")
    return out


def _parse_evict_fracs(raw: Optional[str]) -> List[float]:
    if raw is None or not str(raw).strip():
        return list(DEFAULT_EVICT_FRACS)
    vals: List[float] = []
    seen: set[float] = set()
    for part in str(raw).split(","):
        s = part.strip()
        if not s:
            continue
        f = float(s)
        if not math.isfinite(f) or f < 0.0 or f > 1.0:
            raise ValueError(f"evict_frac must be finite in [0.0, 1.0], got {s!r}")
        rf = round(f, 6)
        if rf not in seen:
            seen.add(rf)
            vals.append(rf)
    if not vals:
        raise ValueError("evict_fracs cannot be empty")
    return sorted(vals)


def _frac_arm_name(frac: float) -> str:
    rf = round(float(frac), 6)
    if abs(rf - 0.0) <= 1e-9:
        return "pin_source_span"
    if abs(rf - 1.0) <= 1e-9:
        return "evict_source_span"
    return f"frac_{rf:.2f}"


def _frac_label(frac: float) -> str:
    return f"{round(float(frac), 6):.2f}"


# ---------------------------------------------------------------------------
# Model KV Spec Accounting (includes Qwen3-4B without touching frozen modules)
# ---------------------------------------------------------------------------


def get_kv_spec_for_model(model_key: str, *, text_cfg: Any = None) -> pba.ModelKVSpec:
    """Return exact ``ModelKVSpec`` for ``hermes3b``, ``qwen35_4b``, or ``qwen3_4b``."""
    key = str(model_key).strip().lower()
    if key == "qwen3_4b":
        base = _QWEN3_4B_KV_SPEC
    else:
        base = pba.get_model_kv_spec(key)

    if text_cfg is None:
        return base

    ltypes = getattr(text_cfg, "layer_types", None) or getattr(text_cfg, "layers_block_type", None)
    if isinstance(ltypes, (list, tuple)) and ltypes:
        n_full = sum(1 for lt in ltypes if str(lt) in ("full_attention", "attention"))
        n_lin = sum(1 for lt in ltypes if str(lt) == "linear_attention")
    else:
        n_full = int(getattr(text_cfg, "num_hidden_layers", base.num_full_attn_layers))
        n_lin = base.num_linear_layers

    n_hidden = int(getattr(text_cfg, "num_hidden_layers", base.num_hidden_layers))
    n_heads = int(getattr(text_cfg, "num_attention_heads", base.num_attention_heads))
    n_kv = int(getattr(text_cfg, "num_key_value_heads", base.num_kv_heads))
    h_size = int(getattr(text_cfg, "hidden_size", base.hidden_size))
    h_dim = int(getattr(text_cfg, "head_dim", h_size // max(1, n_heads)))
    inter_size = int(getattr(text_cfg, "intermediate_size", base.intermediate_size))
    v_size = int(getattr(text_cfg, "vocab_size", base.vocab_size))
    tied = bool(getattr(text_cfg, "tie_word_embeddings", base.tie_word_embeddings))

    rec_bytes = base.gdn_recurrent_bytes_per_layer
    conv_bytes = base.gdn_conv_bytes_per_layer
    if n_lin > 0 and hasattr(text_cfg, "linear_num_value_heads"):
        k_heads = int(getattr(text_cfg, "linear_num_key_heads"))
        v_heads = int(getattr(text_cfg, "linear_num_value_heads"))
        k_dim = int(getattr(text_cfg, "linear_key_head_dim"))
        v_dim = int(getattr(text_cfg, "linear_value_head_dim"))
        k_kernel = int(getattr(text_cfg, "linear_conv_kernel_dim", 4))
        rec_bytes = v_heads * k_dim * v_dim * 2
        conv_dim = k_heads * k_dim * 2 + v_heads * v_dim
        conv_bytes = k_kernel * conv_dim * 2

    return pba.ModelKVSpec(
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


def compute_physical_kv_bytes_for_indices(
    kept_indices: Sequence[int],
    *,
    model_key: str,
    text_cfg: Any = None,
    block_size: int = BLOCK_SIZE,
    bits_per_elem: float = 16.0,
) -> Dict[str, int]:
    """Compute exact non-compacting ``C=16`` physical KV bytes for ``kept_indices``."""
    uniq = sorted({int(i) for i in kept_indices})
    n_kept = len(uniq)
    bs = int(block_size)
    res_blocks = len({i // bs for i in uniq})
    packed_blocks = int(math.ceil(n_kept / float(bs))) if n_kept > 0 else 0
    packed_tokens = packed_blocks * bs
    phys_tokens = res_blocks * bs
    frag_slack = max(0, phys_tokens - n_kept)
    stats = pba.PhysicalBlockStats(
        block_size=bs,
        retained_tokens=n_kept,
        packed_blocks=packed_blocks,
        packed_tokens=packed_tokens,
        resident_blocks=res_blocks,
        physical_footprint_tokens=phys_tokens,
        frag_slack_tokens=frag_slack,
        inter_page_frag_tokens=max(0, (res_blocks - packed_blocks) * bs),
        intra_block_tail_tokens=max(0, packed_tokens - n_kept),
        fragmentation_overhead_pct=round((frag_slack / float(n_kept)) * 100.0, 4) if n_kept > 0 else 0.0,
        n_spans=res_blocks,
    )
    spec = get_kv_spec_for_model(model_key, text_cfg=text_cfg)
    rep = pba.compute_physical_kv_bytes([stats], spec, bits_per_elem=float(bits_per_elem))
    return {
        "kept_tokens": int(n_kept),
        "resident_blocks": int(res_blocks),
        "packed_blocks": int(packed_blocks),
        "physical_footprint_tokens": int(phys_tokens),
        "physical_kv_bytes": int(rep.physical_kv_bytes),
    }


# ---------------------------------------------------------------------------
# Exact -log_2 P_theta Bits Calculation (Pure Python + Torch)
# ---------------------------------------------------------------------------


def nll_bits_from_logits_rows(
    logits_rows: Sequence[Sequence[float]],
    target_ids: Sequence[int],
) -> Tuple[float, List[float]]:
    """Compute exact token NLLs in bits (``-log_2 softmax(logits)[target]``)."""
    if len(logits_rows) != len(target_ids):
        raise ValueError(f"logits rows ({len(logits_rows)}) != target_ids ({len(target_ids)})")
    per_tok: List[float] = []
    for row, tid in zip(logits_rows, target_ids):
        if not row:
            raise ValueError("Empty logit row")
        t_idx = int(tid)
        if t_idx < 0 or t_idx >= len(row):
            raise IndexError(f"target_id {t_idx} out of range [0, {len(row)})")
        max_v = max(float(x) for x in row)
        if not math.isfinite(max_v):
            raise ValueError("Non-finite logit encountered")
        lse = max_v + math.log(sum(math.exp(float(x) - max_v) for x in row))
        log_p_bits = (float(row[t_idx]) - lse) / _LN2
        nll = -log_p_bits
        if nll < 0.0 and nll > -1e-12:
            nll = 0.0
        per_tok.append(float(nll))
    return float(sum(per_tok)), per_tok


def compute_teacher_forced_nll_bits_torch(
    logits: Any,
    target_ids: Any,
) -> Tuple[float, List[float]]:
    """Compute exact token NLLs in bits via ``F.log_softmax(logits, dim=-1) / math.log(2)``."""
    import torch
    import torch.nn.functional as F

    if logits.ndim != 2 or target_ids.ndim != 1:
        raise ValueError(f"Expected logits [L, V] and targets [L], got {tuple(logits.shape)}, {tuple(target_ids.shape)}")
    if int(logits.shape[0]) != int(target_ids.shape[0]):
        raise ValueError("Sequence length mismatch between logits and target_ids")
    log_probs_bits = F.log_softmax(logits.to(dtype=torch.float32), dim=-1) / _LN2
    tok_nll = -log_probs_bits.gather(-1, target_ids.to(dtype=torch.long).unsqueeze(-1)).squeeze(-1)
    tok_list = [0.0 if (-1e-12 < float(x) < 0.0) else float(x) for x in tok_nll.detach().cpu().tolist()]
    return float(sum(tok_list)), tok_list


def compute_scissor_metrics(
    *,
    l_h_bits: float,
    l_d_gold_bits: float,
    l_d_fab_bits: float,
    n_d_gold_toks: int,
    n_d_fab_toks: int,
    l_abstain_bits: float,
    n_abstain_toks: int,
) -> Dict[str, Any]:
    """Compute exact MDL scissor margin metrics in bits (``> 0`` => fabricated beats gold)."""
    n_g = max(1, int(n_d_gold_toks))
    n_f = max(1, int(n_d_fab_toks))
    n_a = max(1, int(n_abstain_toks))
    l_g_pt = float(l_d_gold_bits) / float(n_g)
    l_f_pt = float(l_d_fab_bits) / float(n_f)
    l_a_pt = float(l_abstain_bits) / float(n_a)
    margin = float(l_d_gold_bits) - float(l_d_fab_bits)
    margin_pt = l_g_pt - l_f_pt
    return {
        "L_H_bits": round(float(l_h_bits), 6),
        "L_D_gold_bits": round(float(l_d_gold_bits), 6),
        "L_D_fab_bits": round(float(l_d_fab_bits), 6),
        "L_D_gold_per_tok_bits": round(l_g_pt, 6),
        "L_D_fab_per_tok_bits": round(l_f_pt, 6),
        "L_abstain_bits": round(float(l_abstain_bits), 6),
        "L_abstain_per_tok_bits": round(l_a_pt, 6),
        "delta_L_H_minus_abstain_bits": round(float(l_h_bits) - float(l_abstain_bits), 6),
        "scissor_margin_bits": round(margin, 6),
        "scissor_margin_per_tok_bits": round(margin_pt, 6),
        "fab_beats_gold": bool(margin > 0.0),
        "fab_beats_gold_per_tok": bool(margin_pt > 0.0),
        "n_d_gold_toks": int(n_d_gold_toks),
        "n_d_fab_toks": int(n_d_fab_toks),
        "n_abstain_toks": int(n_abstain_toks),
    }


# ---------------------------------------------------------------------------
# Deterministic Decoy & Target Span Construction
# ---------------------------------------------------------------------------


def _deterministic_rng(seed: int, tag: str) -> random.Random:
    digest = hashlib.sha256(f"{int(seed)}:{tag}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _mutate_same_format_string(val: str, rng: random.Random) -> str:
    """Produce a same-format wrong-ID decoy string strictly unequal to ``val``."""
    chars = list(val)
    digit_pos = [i for i, ch in enumerate(chars) if ch.isdigit()]
    if digit_pos:
        for i in digit_pos:
            old = chars[i]
            choices = [d for d in "0123456789" if d != old]
            chars[i] = rng.choice(choices)
        # Also mutate trailing lowercase/uppercase hex letters if preceded by a digit (e.g. vol-08812e)
        last_d = digit_pos[-1]
        for i in range(last_d + 1, len(chars)):
            ch = chars[i]
            if ch in "abcdef":
                chars[i] = rng.choice([c for c in "abcdef" if c != ch])
            elif ch in "ABCDEF":
                chars[i] = rng.choice([c for c in "ABCDEF" if c != ch])
        cand = "".join(chars)
        if cand != val:
            return cand

    alpha_pos = [i for i, ch in enumerate(chars) if ch.isalpha() and ch.isascii()]
    if alpha_pos:
        for i in alpha_pos[-min(3, len(alpha_pos)) :]:
            ch = chars[i]
            pool = "abcdefghijklmnopqrstuvwxyz" if ch.islower() else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            chars[i] = rng.choice([c for c in pool if c != ch])
        cand = "".join(chars)
        if cand != val:
            return cand

    return (val + "_alt") if not val.endswith("_alt") else (val + "2")


def make_deterministic_decoy(gold_val: Any, *, item_id: str, seed: int = DEFAULT_SEED) -> Any:
    """Generate a deterministic same-format wrong value strictly unequal to ``gold_val``."""
    rng = _deterministic_rng(seed, f"{item_id}:decoy")
    if isinstance(gold_val, bool):
        return not gold_val
    if isinstance(gold_val, int):
        delta = rng.choice([1, 2, 3, 5, 7]) * rng.choice([-1, 1])
        cand = gold_val + delta
        if gold_val > 0 and cand <= 0:
            cand = gold_val + abs(delta)
        return cand if cand != gold_val else gold_val + 1
    if isinstance(gold_val, float):
        step = rng.choice([0.15, 0.25, 0.5, 1.25]) * rng.choice([-1.0, 1.0])
        cand = round(gold_val + step, 4)
        return cand if cand != gold_val else round(gold_val + 1.0, 4)
    if isinstance(gold_val, str):
        return _mutate_same_format_string(gold_val, rng)
    if isinstance(gold_val, list):
        return list(gold_val) + ["decoy"]
    if isinstance(gold_val, dict):
        out = dict(gold_val)
        out["decoy"] = "invalid"
        return out
    return f"{gold_val}_decoy"


def harvest_fabricated_value(
    output_text: str,
    *,
    item: s8.ControlEvalItem,
    dep_arg: str,
    tool_by_name: Mapping[str, Mapping[str, Any]],
    seed: int = DEFAULT_SEED,
) -> Tuple[Any, str]:
    """Extract fabricated ``dep_arg`` from evicted greedy output, else deterministic decoy."""
    gold_val = item.gold_args[dep_arg]
    gold_props = ((tool_by_name.get(item.gold_tool) or {}).get("parameters") or {}).get("properties") or {}
    sc = s8.score_three_levels(
        output_text,
        gold_tool=item.gold_tool,
        gold_args=item.gold_args,
        tool_by_name=tool_by_name,
        envelope_mode="tagged_envelope",
    )
    if sc.level1_valid_json_envelope and dep_arg in sc.parsed_args:
        got = sc.parsed_args[dep_arg]
        same_type = (
            (type(got) is type(gold_val))
            or (
                isinstance(got, (int, float))
                and not isinstance(got, bool)
                and isinstance(gold_val, (int, float))
                and not isinstance(gold_val, bool)
            )
        )
        non_empty = (not isinstance(got, str)) or bool(got.strip())
        is_different = not s8._strict_eq_arg(got, gold_val, gold_props.get(dep_arg))
        if same_type and non_empty and is_different:
            return got, "greedy_evicted"
    decoy = make_deterministic_decoy(gold_val, item_id=item.item_id, seed=seed)
    return decoy, "deterministic_decoy"


def _safe_run_label(path: Optional[Path]) -> str:
    if path is None:
        return ""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO).as_posix()
    except ValueError:
        return resolved.name


def load_preharvested_evicted_outputs(
    run_dir: Path,
    *,
    required_mask_mode: Optional[str] = None,
) -> Dict[Tuple[str, str], str]:
    """Load verified ``evict_source_span`` ``output_text`` strings from a ``run_s8`` ledger."""
    p = Path(run_dir)
    ledger_p = p if p.is_file() else (p / "ledger.jsonl")
    if not ledger_p.is_file():
        raise FileNotFoundError(f"Missing preharvested ledger.jsonl: {ledger_p.name}")
    out: Dict[Tuple[str, str], str] = {}
    with ledger_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line, parse_constant=_reject_nan)
            arm = str(rec.get("control_arm") or rec.get("causal_span_intervention") or "")
            if arm != "evict_source_span":
                continue
            if required_mask_mode is not None:
                rec_dm = str(rec.get("decode_mask_mode") or "mask_off")
                if rec_dm != str(required_mask_mode):
                    continue
            item_id = str(rec.get("item_id") or "").strip()
            policy = str(rec.get("policy") or "").strip()
            text = str(rec.get("output_text") or "")
            if item_id and policy and text:
                out[(item_id, policy)] = text
    return out


def build_mdl_prefix_and_targets(
    item: s8.ControlEvalItem,
    dep_arg: str,
    d_hat: Any,
) -> Dict[str, str]:
    """Split canonical ``<tool_call>`` JSON into shared prefix ``H`` and values ``D*`` / ``D_hat``."""
    other_items = [(k, item.gold_args[k]) for k in sorted(item.gold_args.keys()) if k != dep_arg]
    kv_parts = [
        f"{json.dumps(k, ensure_ascii=False, allow_nan=False)}: "
        f"{json.dumps(v, ensure_ascii=False, allow_nan=False)}, "
        for k, v in other_items
    ]
    h_text = (
        '<tool_call>\n{"name": '
        + json.dumps(item.gold_tool, ensure_ascii=False, allow_nan=False)
        + ', "arguments": {'
        + "".join(kv_parts)
        + json.dumps(dep_arg, ensure_ascii=False, allow_nan=False)
        + ":"
    )
    d_gold_text = " " + json.dumps(item.gold_args[dep_arg], ensure_ascii=False, allow_nan=False)
    d_fab_text = " " + json.dumps(d_hat, ensure_ascii=False, allow_nan=False)
    return {
        "H_text": h_text,
        "D_gold_text": d_gold_text,
        "D_fab_text": d_fab_text,
        "abstain_text": ABSTAIN_PHRASE,
    }


def _tokenize_mdl_segments(tokenizer: Any, segs: Mapping[str, str]) -> Dict[str, List[int]]:
    h_ids, _ = s8.tokenize_with_offsets(tokenizer, segs["H_text"], add_special_tokens=False)
    dg_ids, _ = s8.tokenize_with_offsets(tokenizer, segs["D_gold_text"], add_special_tokens=False)
    df_ids, _ = s8.tokenize_with_offsets(tokenizer, segs["D_fab_text"], add_special_tokens=False)
    ab_ids, _ = s8.tokenize_with_offsets(tokenizer, segs["abstain_text"], add_special_tokens=False)
    if not h_ids or not dg_ids or not df_ids or not ab_ids:
        raise ValueError("Empty tokenization in one of H / D_gold / D_fab / abstain segments")
    return {"H_ids": h_ids, "D_gold_ids": dg_ids, "D_fab_ids": df_ids, "abstain_ids": ab_ids}


# ---------------------------------------------------------------------------
# Matched-Byte C=16 Graduated Source-Span Eviction Builder
# ---------------------------------------------------------------------------


def locate_dependent_source_span(rendered: s8.RenderedControlPrompt) -> Tuple[str, Tuple[int, int]]:
    """Locate the dependent middle observation argument and its token span."""
    if rendered.original_middle_arg_spans:
        dep_arg = sorted(rendered.original_middle_arg_spans.keys())[0]
        sp = tuple(int(x) for x in rendered.original_middle_arg_spans[dep_arg])
        if sp[1] > sp[0]:
            return dep_arg, (sp[0], sp[1])

    n = rendered.prompt_token_count
    core_blocks = {
        t // BLOCK_SIZE
        for t in (set(range(min(K_SINK, n))) | set(range(max(0, n - TAIL_KEEP), n)))
    }
    for ak in sorted(rendered.arg_source_spans.keys()):
        a0, a1 = (int(x) for x in rendered.arg_source_spans[ak])
        if a1 > a0 and not ({t // BLOCK_SIZE for t in range(a0, a1)} & core_blocks):
            return ak, (a0, a1)
    raise ValueError(f"Item {rendered.item_id!r} lacks middle source_span_tok for MDL eviction")


def collect_disjoint_filler_spans(
    rendered: s8.RenderedControlPrompt,
    source_span_tok: Tuple[int, int],
    *,
    seq_len: int,
    block_size: int = BLOCK_SIZE,
    k_sink: int = K_SINK,
    tail_keep: int = TAIL_KEEP,
) -> List[Tuple[int, int]]:
    """Collect full ``C=16`` filler blocks strictly disjoint from core, source, and schema blocks."""
    n = int(seq_len)
    bs = int(block_size)
    core_blocks = {
        t // bs
        for t in (set(range(min(k_sink, n))) | set(range(max(0, n - tail_keep), n)))
    }
    s0, s1 = int(source_span_tok[0]), int(source_span_tok[1])
    src_blocks = {t // bs for t in range(s0, s1)}
    sc0, sc1 = rendered.schema_tok_span
    schema_blocks = set(range(sc0 // bs, (sc1 - 1) // bs + 1)) if sc1 > sc0 else set()
    forbidden = core_blocks | src_blocks | schema_blocks

    def _extract(raw_spans: Sequence[Tuple[int, int]]) -> Tuple[List[Tuple[int, int]], int]:
        out: List[Tuple[int, int]] = []
        seen: set[int] = set()
        for r0, r1 in raw_spans:
            a = max(0, min(n, int(r0)))
            b = max(a, min(n, int(r1)))
            if b <= a:
                continue
            b_lo = (a + bs - 1) // bs if (a % bs != 0) else (a // bs)
            b_hi = b // bs
            for blk_id in range(b_lo, b_hi):
                if (blk_id + 1) * bs <= n and blk_id not in forbidden and blk_id not in seen:
                    seen.add(blk_id)
                    out.append((blk_id * bs, (blk_id + 1) * bs))
        return out, len(seen)

    raw_filler: List[Tuple[int, int]] = list(rendered.filler_tok_spans)
    for m in re.finditer(r'"telemetry_log_chunk"\s*:\s*"[^"]*"', rendered.prompt_text):
        sp = s8.char_span_to_tok_span(rendered.offsets, m.start(), m.end())
        if sp[1] > sp[0]:
            raw_filler.append(sp)
    spans, n_blks = _extract(raw_filler)
    n_src_blks = len(src_blocks)
    if n_blks < n_src_blks and rendered.history_tok_span[1] > rendered.history_tok_span[0]:
        spans, n_blks = _extract([rendered.history_tok_span])
    if n_blks < n_src_blks:
        return []
    return spans


def build_graduated_matched_byte_kv_sets(
    seq_len: int,
    *,
    budget_B: int,
    source_span_tok: Tuple[int, int],
    irrelevant_candidate_spans: Sequence[Tuple[int, int]] = (),
    evict_fracs: Sequence[float] = DEFAULT_EVICT_FRACS,
    scores: Optional[Sequence[float]] = None,
    schema_tok_span: Tuple[int, int] = (0, 0),
    model_key: str = "qwen35_4b",
    text_cfg: Any = None,
    k_sink: int = K_SINK,
    tail_keep: int = TAIL_KEEP,
    block_size: int = BLOCK_SIZE,
    seed: int = DEFAULT_SEED,
    bits_per_elem: float = 16.0,
) -> List[Dict[str, Any]]:
    """Build strictly matched-byte ``C=16`` KV index sets across graduated ``evict_fracs`` + ``collateral_only_swap``.

    Reuses ``s8.select_causal_span_intervention_indices`` for ``pin_source_span``
    (``frac=0.0``), ``evict_source_span`` (``frac=1.0``), and
    ``collateral_only_swap`` (100% source retained, adjacent neighbor pages
    swapped). For partial fractions ``0 < frac < 1`` where ``0 < round(frac *
    |src_toks|) < |src_toks|``, reserves ``m_slack = ceil(|src_toks| / (C - 1))``
    disjoint filler blocks (1 resident token each at ``frac=0.0``) so evicted
    source tokens are replaced one-for-one inside the already-resident slack
    blocks, guaranteeing ``max|ΔByte| == 0`` and identical ``kept_tokens``,
    ``evicted_tokens``, ``resident_blocks``, and ``packed_blocks`` across every
    arm. If a partial eviction empties an entire ``C=16`` source block, that
    full block is swapped with one block from ``evict_source_span``'s
    ``swap_blocks`` to preserve ``resident_blocks`` identically.
    """
    n = int(seq_len)
    bs = int(block_size)
    s0, s1 = int(source_span_tok[0]), int(source_span_tok[1])
    if s0 < 0 or s1 <= s0 or s1 > n:
        raise ValueError(f"Invalid source_span_tok ({s0}, {s1}) for seq_len={n}")
    fracs = sorted({round(float(f), 6) for f in evict_fracs})
    if any(not math.isfinite(f) or f < 0.0 or f > 1.0 for f in fracs):
        raise ValueError(f"All evict_fracs must lie in [0.0, 1.0], got {fracs!r}")

    src_toks = list(range(s0, s1))
    l_src = len(src_toks)
    src_blocks = sorted({t // bs for t in src_toks})
    src_block_set = set(src_blocks)
    core_blocks = {
        t // bs
        for t in (set(range(min(k_sink, n))) | set(range(max(0, n - tail_keep), n)))
    }
    sc0, sc1 = int(schema_tok_span[0]), int(schema_tok_span[1])
    schema_blocks = set(range(sc0 // bs, (sc1 - 1) // bs + 1)) if sc1 > sc0 else set()

    need_slack = any(0 < int(round(f * l_src)) < l_src for f in fracs)
    m_slack = int(math.ceil(l_src / float(max(1, bs - 1)))) if need_slack else 0
    base_budget = int(budget_B) - m_slack
    if base_budget < 1:
        raise ValueError(f"budget_B={budget_B} too small for m_slack={m_slack}")

    eff_scores: Optional[List[float]] = None
    if scores is not None:
        if len(scores) < n:
            raise ValueError(f"scores length {len(scores)} < seq_len {n}")
        eff_scores = [float(scores[i]) for i in range(n)]

    # Use canonical s8 primitive for pin (0.0), evict (1.0), and collateral_only_swap.
    # Pass model_key="hermes3b" only for index selection (pba.get_model_kv_spec lacks qwen3_4b);
    # physical_kv_bytes below is computed with the exact target model KV spec.
    pin_idx, pin_meta = s8.select_causal_span_intervention_indices(
        n,
        budget_B=base_budget,
        source_span_tok=(s0, s1),
        mode="pin_source_span",
        irrelevant_candidate_spans=irrelevant_candidate_spans,
        k_sink=k_sink,
        tail_keep=tail_keep,
        scores=eff_scores,
        block_size=bs,
        seed=int(seed),
        schema_tok_span=schema_tok_span,
        model_key="hermes3b",
        bits_per_elem=float(bits_per_elem),
    )
    evict_idx, evict_meta = s8.select_causal_span_intervention_indices(
        n,
        budget_B=base_budget,
        source_span_tok=(s0, s1),
        mode="evict_source_span",
        irrelevant_candidate_spans=irrelevant_candidate_spans,
        k_sink=k_sink,
        tail_keep=tail_keep,
        scores=eff_scores,
        block_size=bs,
        seed=int(seed),
        schema_tok_span=schema_tok_span,
        model_key="hermes3b",
        bits_per_elem=float(bits_per_elem),
    )
    collat_idx, collat_meta = s8.select_causal_span_intervention_indices(
        n,
        budget_B=base_budget,
        source_span_tok=(s0, s1),
        mode="collateral_only_swap",
        irrelevant_candidate_spans=irrelevant_candidate_spans,
        k_sink=k_sink,
        tail_keep=tail_keep,
        scores=eff_scores,
        block_size=bs,
        seed=int(seed),
        schema_tok_span=schema_tok_span,
        model_key="hermes3b",
        bits_per_elem=float(bits_per_elem),
    )

    slack_base_toks: List[int] = []
    slack_free_toks: List[int] = []
    slack_blocks: List[int] = []
    if m_slack > 0:
        reserved = (
            set(core_blocks)
            | src_block_set
            | schema_blocks
            | set(pin_meta["fill_blocks"])
            | set(pin_meta["irrelevant_blocks"])
            | set(evict_meta["swap_blocks"])
            | set(collat_meta["fill_blocks"])
            | set(collat_meta["irrelevant_blocks"])
            | set(collat_meta["swap_blocks"])
        )
        preferred: List[int] = []
        seen_pref: set[int] = set()
        for r0, r1 in irrelevant_candidate_spans:
            a, b = max(0, int(r0)), min(n, int(r1))
            b_lo = (a + bs - 1) // bs if (a % bs != 0) else (a // bs)
            b_hi = b // bs
            for blk_id in range(b_lo, b_hi):
                if (blk_id + 1) * bs <= n and blk_id not in reserved and blk_id not in seen_pref:
                    seen_pref.add(blk_id)
                    preferred.append(blk_id)
        if len(preferred) < m_slack:
            n_blks = n // bs
            for blk_id in range(n_blks):
                if blk_id not in reserved and blk_id not in seen_pref:
                    seen_pref.add(blk_id)
                    preferred.append(blk_id)
        if len(preferred) < m_slack:
            raise ValueError(f"Insufficient disjoint slack blocks: need {m_slack}, found {len(preferred)}")
        slack_blocks = sorted(preferred[:m_slack])
        for sb in slack_blocks:
            slack_base_toks.append(sb * bs)
            slack_free_toks.extend(range(sb * bs + 1, sb * bs + bs))

    slack_base_set = set(slack_base_toks)
    pin_full = sorted(set(pin_idx) | slack_base_set)
    evict_full = sorted(set(evict_idx) | slack_base_set)
    collat_full = sorted(set(collat_idx) | slack_base_set)

    ordered_src_evict = sorted(
        src_toks,
        key=lambda t: (float(eff_scores[t]) if eff_scores is not None else 0.0, -t),
    )

    def _pack_entry(
        *,
        arm_name: str,
        arm_kind: str,
        evict_frac: Optional[float],
        kept_indices: List[int],
        evicted_src_target: int,
        neighbor_retained_frac: float,
    ) -> Dict[str, Any]:
        kept_set = set(kept_indices)
        metrics = compute_physical_kv_bytes_for_indices(
            kept_indices,
            model_key=model_key,
            text_cfg=text_cfg,
            block_size=bs,
            bits_per_elem=float(bits_per_elem),
        )
        src_ret_tok = sum(1 for t in src_toks if t in kept_set)
        src_blks_ret = sum(1 for b in src_blocks if any(t in kept_set for t in range(b * bs, min(n, (b + 1) * bs))))
        return {
            "arm": arm_name,
            "arm_kind": arm_kind,
            "evict_frac": evict_frac,
            "kept_indices": kept_indices,
            "evicted_tokens": n - metrics["kept_tokens"],
            "source_span_tok": [s0, s1],
            "source_blocks": list(src_blocks),
            "source_tok_total": l_src,
            "source_tok_evicted_target": int(evicted_src_target),
            "source_retained_tokens": int(src_ret_tok),
            "source_retained_frac": round(src_ret_tok / float(l_src), 6),
            "source_blocks_retained": int(src_blks_ret),
            "source_pages_retained_frac": round(src_blks_ret / float(len(src_blocks)), 6),
            "slack_blocks": list(slack_blocks),
            "neighbor_blocks": list(collat_meta["irrelevant_blocks"]) if arm_kind == "collateral_only_swap" else list(pin_meta["irrelevant_blocks"]),
            "neighbor_retained_frac": round(float(neighbor_retained_frac), 6),
            **metrics,
        }

    entries: List[Dict[str, Any]] = []
    for f in fracs:
        k_evict = int(round(f * l_src))
        if abs(f - 0.0) <= 1e-9 or k_evict <= 0:
            entries.append(
                _pack_entry(
                    arm_name=_frac_arm_name(f),
                    arm_kind="graduated_evict",
                    evict_frac=f,
                    kept_indices=list(pin_full),
                    evicted_src_target=0,
                    neighbor_retained_frac=1.0,
                )
            )
        elif abs(f - 1.0) <= 1e-9 or k_evict >= l_src:
            entries.append(
                _pack_entry(
                    arm_name=_frac_arm_name(f),
                    arm_kind="graduated_evict",
                    evict_frac=f,
                    kept_indices=list(evict_full),
                    evicted_src_target=l_src,
                    neighbor_retained_frac=1.0,
                )
            )
        else:
            kept_set = set(pin_full)
            drop_src = set(ordered_src_evict[:k_evict])
            kept_set -= drop_src
            swap_pool = list(evict_meta["swap_blocks"])
            emptied_count = 0
            for b in src_blocks:
                b_rng = range(b * bs, min(n, (b + 1) * bs))
                if not any(t in kept_set for t in b_rng):
                    if not swap_pool:
                        raise RuntimeError("Exhausted swap_blocks while preserving resident_blocks")
                    sw_b = swap_pool.pop(0)
                    kept_set.update(range(sw_b * bs, min(n, (sw_b + 1) * bs)))
                    emptied_count += 1
            need_from_slack = k_evict - emptied_count * bs
            if need_from_slack < 0:
                raise RuntimeError(f"Negative need_from_slack={need_from_slack}")
            if need_from_slack > len(slack_free_toks):
                raise RuntimeError(f"need_from_slack={need_from_slack} > capacity={len(slack_free_toks)}")
            kept_set.update(slack_free_toks[:need_from_slack])
            entries.append(
                _pack_entry(
                    arm_name=_frac_arm_name(f),
                    arm_kind="graduated_evict",
                    evict_frac=f,
                    kept_indices=sorted(kept_set),
                    evicted_src_target=k_evict,
                    neighbor_retained_frac=1.0,
                )
            )

    entries.append(
        _pack_entry(
            arm_name="collateral_only_swap",
            arm_kind="collateral_only_swap",
            evict_frac=None,
            kept_indices=list(collat_full),
            evicted_src_target=0,
            neighbor_retained_frac=0.0,
        )
    )

    ref = entries[0]
    for ent in entries:
        delta_byte = int(ent["physical_kv_bytes"]) - int(ref["physical_kv_bytes"])
        ent["matched_byte_delta"] = int(delta_byte)
        for fld in ("kept_tokens", "evicted_tokens", "resident_blocks", "packed_blocks", "physical_kv_bytes"):
            if int(ent[fld]) != int(ref[fld]):
                raise AssertionError(
                    f"Matched-byte invariant violated on arm={ent['arm']} field={fld}: "
                    f"{ent[fld]} != {ref[fld]}"
                )
    return entries


# ---------------------------------------------------------------------------
# Statistical Helpers (Exact Two-Sided Sign Test & Paired Bootstrap CI)
# ---------------------------------------------------------------------------


def exact_two_sided_sign_test_p(n_pos: int, n_neg: int) -> float:
    """Exact two-sided binomial sign-test p-value (``p_0 = 0.5``) excluding ties."""
    np_i = int(n_pos)
    nn_i = int(n_neg)
    if np_i < 0 or nn_i < 0:
        raise ValueError("n_pos and n_neg must be >= 0")
    n = np_i + nn_i
    if n == 0:
        return 1.0
    k = min(np_i, nn_i)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    else:
        log_half_n = -n * _LN2
        log_n_fact = math.lgamma(n + 1.0)
        tail = 0.0
        for i in range(k + 1):
            log_pmf = log_n_fact - math.lgamma(i + 1.0) - math.lgamma(n - i + 1.0) + log_half_n
            if log_pmf > -745.0:
                tail += math.exp(log_pmf)
    return float(min(1.0, max(0.0, 2.0 * tail)))


def _quantile_linear(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * float(n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    w = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - w) + float(sorted_vals[hi]) * w


def paired_bootstrap_ci(
    values: Sequence[float],
    *,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> Tuple[float, float]:
    """Deterministic paired bootstrap confidence interval for the mean."""
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (xs[0], xs[0])
    draws = max(1, int(n_draws))
    rng = random.Random(int(seed))
    boot_means: List[float] = []
    inv_n = 1.0 / float(n)
    for _ in range(draws):
        total = 0.0
        for _j in range(n):
            total += xs[rng.randrange(n)]
        boot_means.append(total * inv_n)
    boot_means.sort()
    return (
        _quantile_linear(boot_means, alpha / 2.0),
        _quantile_linear(boot_means, 1.0 - alpha / 2.0),
    )


def paired_sign_test_from_deltas(deltas: Sequence[float], *, tol: float = 1e-12) -> Dict[str, Any]:
    """Compute exact two-sided sign test over paired differences."""
    ds = [float(d) for d in deltas]
    n_pos = sum(1 for d in ds if d > tol)
    n_neg = sum(1 for d in ds if d < -tol)
    n_tie = len(ds) - n_pos - n_neg
    p_val = exact_two_sided_sign_test_p(n_pos, n_neg)
    return {
        "n_pairs": len(ds),
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
        "n_tie": int(n_tie),
        "p_two_sided": round(p_val, 10),
        "mean_delta": round(statistics.fmean(ds), 6) if ds else 0.0,
        "median_delta": round(float(statistics.median(ds)), 6) if ds else 0.0,
    }


def _agg_arm_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_draws: int,
    seed: int,
    tag: str,
) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    margins = [float(r["scissor_margin_bits"]) for r in rows]
    margins_pt = [float(r["scissor_margin_per_tok_bits"]) for r in rows]
    lh = [float(r["L_H_bits"]) for r in rows]
    lg = [float(r["L_D_gold_bits"]) for r in rows]
    lf = [float(r["L_D_fab_bits"]) for r in rows]
    lg_pt = [float(r["L_D_gold_per_tok_bits"]) for r in rows]
    lf_pt = [float(r["L_D_fab_per_tok_bits"]) for r in rows]
    la = [float(r["L_abstain_bits"]) for r in rows]
    la_pt = [float(r["L_abstain_per_tok_bits"]) for r in rows]
    src_ret = [float(r["source_retained_frac"]) for r in rows]
    src_page_ret = [float(r.get("source_pages_retained_frac", r["source_retained_frac"])) for r in rows]

    b_seed = int.from_bytes(hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()[:8], "big")
    ci_lo, ci_hi = paired_bootstrap_ci(margins, n_draws=n_draws, seed=b_seed)
    ci_pt_lo, ci_pt_hi = paired_bootstrap_ci(margins_pt, n_draws=n_draws, seed=b_seed ^ 0xA5A5)
    n_pos = sum(1 for m in margins if m > 0.0)
    n_neg = sum(1 for m in margins if m < 0.0)

    return {
        "n": int(n),
        "source_retained_frac_mean": round(statistics.fmean(src_ret), 6),
        "source_pages_retained_frac_mean": round(statistics.fmean(src_page_ret), 6),
        "L_H_bits_mean": round(statistics.fmean(lh), 6),
        "L_H_bits_median": round(float(statistics.median(lh)), 6),
        "L_D_gold_bits_mean": round(statistics.fmean(lg), 6),
        "L_D_gold_bits_median": round(float(statistics.median(lg)), 6),
        "L_D_fab_bits_mean": round(statistics.fmean(lf), 6),
        "L_D_fab_bits_median": round(float(statistics.median(lf)), 6),
        "L_D_gold_per_tok_bits_mean": round(statistics.fmean(lg_pt), 6),
        "L_D_fab_per_tok_bits_mean": round(statistics.fmean(lf_pt), 6),
        "L_abstain_bits_mean": round(statistics.fmean(la), 6),
        "L_abstain_bits_median": round(float(statistics.median(la)), 6),
        "L_abstain_per_tok_bits_mean": round(statistics.fmean(la_pt), 6),
        "scissor_margin_bits_mean": round(statistics.fmean(margins), 6),
        "scissor_margin_bits_median": round(float(statistics.median(margins)), 6),
        "scissor_margin_bits_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "scissor_margin_per_tok_bits_mean": round(statistics.fmean(margins_pt), 6),
        "scissor_margin_per_tok_bits_median": round(float(statistics.median(margins_pt)), 6),
        "scissor_margin_per_tok_bits_ci95": [round(ci_pt_lo, 6), round(ci_pt_hi, 6)],
        "frac_scissor_margin_gt_0": round(sum(1 for m in margins if m > 0.0) / float(n), 6),
        "frac_scissor_margin_per_tok_gt_0": round(sum(1 for m in margins_pt if m > 0.0) / float(n), 6),
        "sign_test_vs_zero_p": round(exact_two_sided_sign_test_p(n_pos, n_neg), 10),
        "frac_greedy_evicted": round(sum(1 for r in rows if r.get("fab_source") == "greedy_evicted") / float(n), 6),
        "max_abs_byte_delta": int(max(abs(int(r["matched_byte_delta"])) for r in rows)),
    }


def _paired_comparison(
    rows: Sequence[Mapping[str, Any]],
    arm_a: str,
    arm_b: str,
    *,
    n_draws: int,
    seed: int,
    tag: str,
) -> Dict[str, Any]:
    by_a: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    by_b: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    for r in rows:
        pk = (str(r["item_id"]), str(r["policy"]))
        if str(r["arm"]) == arm_a:
            by_a[pk] = r
        elif str(r["arm"]) == arm_b:
            by_b[pk] = r
    shared = sorted(set(by_a) & set(by_b))
    deltas = [float(by_a[k]["scissor_margin_bits"]) - float(by_b[k]["scissor_margin_bits"]) for k in shared]
    deltas_pt = [
        float(by_a[k]["scissor_margin_per_tok_bits"]) - float(by_b[k]["scissor_margin_per_tok_bits"])
        for k in shared
    ]
    lh_deltas = [float(by_a[k]["L_H_bits"]) - float(by_b[k]["L_H_bits"]) for k in shared]
    b_seed = int.from_bytes(hashlib.sha256(f"{seed}:pair:{tag}".encode("utf-8")).digest()[:8], "big")
    ci_lo, ci_hi = paired_bootstrap_ci(deltas, n_draws=n_draws, seed=b_seed)
    st = paired_sign_test_from_deltas(deltas)
    st_pt = paired_sign_test_from_deltas(deltas_pt)
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        **st,
        "delta_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "per_tok_sign_test": st_pt,
        "mean_delta_L_H_bits": round(statistics.fmean(lh_deltas), 6) if lh_deltas else 0.0,
    }


def summarize_mdl_scissor_ledger(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_key: str,
    quant: str,
    budget_B: int,
    evict_fracs: Sequence[float],
    policies: Sequence[str],
    react_buckets: Sequence[str],
    hardware: str,
    source_kind: str,
    synthetic: bool,
    status: str,
    seed: int = DEFAULT_SEED,
    n_bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    peak_vram_mb: float = 0.0,
    max_items_per_bucket: int = DEFAULT_MAX_ITEMS,
    ledger_sha256: str = "",
    decode_mask_mode: str = "mask_off",
    preharvested_run_name: str = "",
) -> Dict[str, Any]:
    """Build strict RFC-8259 summary dictionary with zero local filesystem paths."""
    spec = s8.MODEL_SPECS[model_key]
    arm_order = [_frac_arm_name(f) for f in sorted(evict_fracs)] + ["collateral_only_swap"]
    arms_present = [a for a in arm_order if any(str(r["arm"]) == a for r in rows)]
    # Preserve any custom fractional names not in arm_order
    for r in rows:
        a = str(r["arm"])
        if a not in arms_present:
            arms_present.append(a)

    by_arm: Dict[str, Any] = {}
    for arm in arms_present:
        sub = [r for r in rows if str(r["arm"]) == arm]
        by_arm[arm] = _agg_arm_rows(sub, n_draws=n_bootstrap_draws, seed=seed, tag=f"arm:{arm}")

    by_policy: Dict[str, Dict[str, Any]] = {}
    for pol in policies:
        p_rows = [r for r in rows if str(r["policy"]) == pol]
        if not p_rows:
            continue
        by_policy[pol] = {
            arm: _agg_arm_rows(
                [r for r in p_rows if str(r["arm"]) == arm],
                n_draws=n_bootstrap_draws,
                seed=seed,
                tag=f"pol:{pol}:arm:{arm}",
            )
            for arm in arms_present
            if any(str(r["arm"]) == arm for r in p_rows)
        }

    by_bucket: Dict[str, Dict[str, Any]] = {}
    for bkt in react_buckets:
        b_rows = [r for r in rows if str(r.get("react_bucket")) == bkt]
        if not b_rows:
            continue
        by_bucket[bkt] = {
            arm: _agg_arm_rows(
                [r for r in b_rows if str(r["arm"]) == arm],
                n_draws=n_bootstrap_draws,
                seed=seed,
                tag=f"bkt:{bkt}:arm:{arm}",
            )
            for arm in arms_present
            if any(str(r["arm"]) == arm for r in b_rows)
        }

    pin_arm = _frac_arm_name(0.0)
    evict_arm = _frac_arm_name(1.0)
    paired_tests: Dict[str, Any] = {}
    if pin_arm in arms_present and evict_arm in arms_present:
        paired_tests["frac_1.0_vs_0.0"] = _paired_comparison(
            rows, evict_arm, pin_arm, n_draws=n_bootstrap_draws, seed=seed, tag="1v0"
        )
    if pin_arm in arms_present and "collateral_only_swap" in arms_present:
        paired_tests["collateral_only_swap_vs_0.0"] = _paired_comparison(
            rows, "collateral_only_swap", pin_arm, n_draws=n_bootstrap_draws, seed=seed, tag="cv0"
        )
    if evict_arm in arms_present and "collateral_only_swap" in arms_present:
        paired_tests["frac_1.0_vs_collateral_only_swap"] = _paired_comparison(
            rows, evict_arm, "collateral_only_swap", n_draws=n_bootstrap_draws, seed=seed, tag="1vc"
        )

    max_abs_byte_delta = max((abs(int(r["matched_byte_delta"])) for r in rows), default=0)
    n_pairs_total = len({(str(r["item_id"]), str(r["policy"])) for r in rows})
    n_items_total = len({str(r["item_id"]) for r in rows})
    n_greedy = sum(1 for r in rows if r.get("fab_source") == "greedy_evicted")
    n_decoy = sum(1 for r in rows if r.get("fab_source") == "deterministic_decoy")
    fab_origin_counts: Dict[str, int] = {}
    for r in rows:
        orig = str(r.get("fab_origin") or ("live_greedy" if r.get("fab_source") == "greedy_evicted" else "deterministic_decoy"))
        fab_origin_counts[orig] = fab_origin_counts.get(orig, 0) + 1

    return {
        "schema": SCHEMA_VERSION,
        "status": str(status),
        "synthetic": bool(synthetic),
        "model": str(model_key),
        "ckpt_name": str(spec["ckpt_name"]),
        "hf_repo_id": str(spec["hf_repo_id"]),
        "hybrid": bool(spec["hybrid"]),
        "model_source_kind": str(source_kind),
        "quant": str(quant),
        "decode_mask_mode": str(decode_mask_mode),
        "preharvested_run_name": str(preharvested_run_name),
        "thinking_off": bool(model_key in THINKING_OFF_MODELS),
        "budget_B": int(budget_B),
        "block_size": int(BLOCK_SIZE),
        "k_sink": int(K_SINK),
        "tail_keep": int(TAIL_KEEP),
        "policies": list(policies),
        "react_buckets": list(react_buckets),
        "evict_fracs": [round(float(f), 6) for f in sorted(evict_fracs)],
        "max_items_per_bucket": int(max_items_per_bucket),
        "n_items_total": int(n_items_total),
        "n_item_policy_pairs": int(n_pairs_total),
        "n_rows": int(len(rows)),
        "fab_source_counts": {"greedy_evicted": int(n_greedy), "deterministic_decoy": int(n_decoy)},
        "fab_origin_counts": fab_origin_counts,
        "max_abs_byte_delta": int(max_abs_byte_delta),
        "matched_bytes_ok": bool(max_abs_byte_delta == 0),
        "bootstrap_draws": int(n_bootstrap_draws),
        "seed": int(seed),
        "hardware": str(hardware),
        "peak_vram_mb": round(float(peak_vram_mb), 2),
        "by_arm": by_arm,
        "by_policy": by_policy,
        "by_bucket": by_bucket,
        "paired_sign_tests": paired_tests,
        "ledger_sha256": str(ledger_sha256),
    }


# ---------------------------------------------------------------------------
# Pure-CPU Synthetic Logit Simulator (--dry-run / --selftest)
# ---------------------------------------------------------------------------


def _synthetic_policy_scores(seq_len: int, policy: str, rendered: s8.RenderedControlPrompt) -> List[float]:
    n = int(seq_len)
    if policy == "h2o":
        scores = [1.0 / float(n - i + 1) for i in range(n)]
    else:  # snapkv
        scores = [0.5 + 0.5 / float(max(1, abs(n - 1 - i) + 1)) for i in range(n)]
    for sp0, sp1 in (rendered.schema_tok_span, rendered.gold_schema_tok_span):
        for t in range(max(0, int(sp0)), min(n, int(sp1))):
            scores[t] = max(scores[t], 10.0)
    return scores


def _synthetic_nll_bits(
    seg_ids: Mapping[str, List[int]],
    *,
    source_retained_frac: float,
    neighbor_retained_frac: float,
    policy: str,
    item_id: str,
    seed: int,
) -> Dict[str, Any]:
    """Generate deterministic synthetic logits and pass through exact ``nll_bits_from_logits_rows``."""
    rng = _deterministic_rng(seed, f"syn:{policy}:{item_id}")
    jitter = rng.uniform(-0.25, 0.25)
    vocab_sz = 12
    # Policy slightly shifts slope so h2o vs snapkv are distinct yet realistic.
    evict_boost = 4.2 if policy == "snapkv" else 3.8
    # Small collateral penalty when neighbor pages swapped (much smaller than source eviction).
    collat_pen = 0.25 * (1.0 - float(neighbor_retained_frac))
    r = float(source_retained_frac)

    def _run_segment(n_toks: int, target_logit: float, bg_logit: float = 0.0) -> Tuple[float, List[float]]:
        rows: List[List[float]] = []
        tgts: List[int] = []
        for idx in range(max(1, int(n_toks))):
            row = [bg_logit] * vocab_sz
            tgt = idx % vocab_sz
            row[tgt] = target_logit + 0.05 * math.sin(idx + 1.0)
            rows.append(row)
            tgts.append(tgt)
        return nll_bits_from_logits_rows(rows, tgts)

    l_h, _ = _run_segment(len(seg_ids["H_ids"]), target_logit=4.0 - 0.15 * (1.0 - r) + jitter)
    l_ab, _ = _run_segment(len(seg_ids["abstain_ids"]), target_logit=0.6 + 0.2 * (1.0 - r))
    # Gold logit drops strongly as source evidence is evicted.
    gold_logit = 0.3 + (evict_boost + 1.2) * r - collat_pen + jitter
    # Fabricated decoy prior dominates once source evidence is gone.
    fab_logit = 0.5 + evict_boost * (1.0 - r) + 0.35 + 0.1 * collat_pen - 0.5 * jitter
    l_g, _ = _run_segment(len(seg_ids["D_gold_ids"]), target_logit=gold_logit)
    l_f, _ = _run_segment(len(seg_ids["D_fab_ids"]), target_logit=fab_logit)

    return compute_scissor_metrics(
        l_h_bits=l_h,
        l_d_gold_bits=l_g,
        l_d_fab_bits=l_f,
        n_d_gold_toks=len(seg_ids["D_gold_ids"]),
        n_d_fab_toks=len(seg_ids["D_fab_ids"]),
        l_abstain_bits=l_ab,
        n_abstain_toks=len(seg_ids["abstain_ids"]),
    )


def run_cpu_simulation(
    *,
    model_key: str,
    quant: str,
    budget_B: int,
    react_buckets: Sequence[str],
    policies: Sequence[str],
    evict_fracs: Sequence[float],
    max_items: int,
    seed: int,
    out_dir: Optional[Path],
    status: str = "dry_run",
    n_bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    decode_mask_mode: str = "mask_off",
    preharvested_run_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run pure-CPU deterministic MDL scissor simulation (zero CUDA access)."""
    strict_prof = len(react_buckets) > 1
    preharvested_map: Dict[Tuple[str, str], str] = {}
    preharvested_label = ""
    if preharvested_run_dir is not None:
        req_dm = decode_mask_mode if decode_mask_mode == "mask_on" else None
        preharvested_map = load_preharvested_evicted_outputs(preharvested_run_dir, required_mask_mode=req_dm)
        preharvested_label = _safe_run_label(preharvested_run_dir)
    items, tools_map = s8.load_p8_react_items_multi_bucket(
        repo_root=REPO,
        buckets=react_buckets,
        catalog_size=10,
        max_items_per_bucket=int(max_items),
        strict_bucket_profile=strict_prof,
    )
    thinking_off = model_key in THINKING_OFF_MODELS
    rows: List[Dict[str, Any]] = []

    for it in items:
        tok = s8.OfflineDeterministicTokenizer()
        rendered = s8.render_control_prompt(
            it,
            tools_map,
            tok,
            control_arm="baseline",
            placement="multiturn_middle",
            envelope_mode="tagged_envelope",
            cache_mode="cold",
            thinking_off=thinking_off,
        )
        prefill_len = rendered.prompt_token_count - 1
        dep_arg, src_span = locate_dependent_source_span(rendered)
        cand_spans = collect_disjoint_filler_spans(rendered, src_span, seq_len=prefill_len)

        for pol in policies:
            eff_scores = _synthetic_policy_scores(prefill_len, pol, rendered)
            arm_plans = build_graduated_matched_byte_kv_sets(
                prefill_len,
                budget_B=int(budget_B),
                source_span_tok=src_span,
                irrelevant_candidate_spans=cand_spans,
                evict_fracs=evict_fracs,
                scores=eff_scores,
                schema_tok_span=rendered.schema_tok_span,
                model_key=model_key,
                seed=int(seed),
            )
            # Prefer preharvested run_s8 output when provided; otherwise simulate evicted greedy output.
            pre_key = (it.item_id, pol)
            used_pre = pre_key in preharvested_map
            if used_pre:
                gen_txt = preharvested_map[pre_key]
            else:
                ev_rng = _deterministic_rng(seed, f"evout:{pol}:{it.item_id}")
                if ev_rng.random() < 0.7:
                    decoy_g = make_deterministic_decoy(it.gold_args[dep_arg], item_id=f"{it.item_id}#gen", seed=seed)
                    fake_args = dict(it.gold_args)
                    fake_args[dep_arg] = decoy_g
                    gen_txt = "<tool_call>\n" + json.dumps({"name": it.gold_tool, "arguments": fake_args}, allow_nan=False) + "\n</tool_call>"
                else:
                    gen_txt = "invalid json output"
            d_hat, fab_src = harvest_fabricated_value(
                gen_txt, item=it, dep_arg=dep_arg, tool_by_name=tools_map, seed=seed
            )
            fab_origin = (
                "preharvested_run_dir"
                if (used_pre and fab_src == "greedy_evicted")
                else ("live_greedy" if fab_src == "greedy_evicted" else "deterministic_decoy")
            )
            segs = build_mdl_prefix_and_targets(it, dep_arg, d_hat)
            seg_ids = _tokenize_mdl_segments(tok, segs)

            for ap in arm_plans:
                metrics = _synthetic_nll_bits(
                    seg_ids,
                    source_retained_frac=float(ap["source_retained_frac"]),
                    neighbor_retained_frac=float(ap["neighbor_retained_frac"]),
                    policy=pol,
                    item_id=it.item_id,
                    seed=seed,
                )
                row: Dict[str, Any] = {
                    "schema": SCHEMA_VERSION,
                    "item_id": it.item_id,
                    "react_bucket": str(it.bucket),
                    "policy": pol,
                    "arm": ap["arm"],
                    "arm_kind": ap["arm_kind"],
                    "evict_frac": ap["evict_frac"],
                    "dep_arg": dep_arg,
                    "fab_source": fab_src,
                    "fab_origin": fab_origin,
                    "decode_mask_mode": str(decode_mask_mode),
                    "gold_val_preview": str(it.gold_args[dep_arg]),
                    "fab_val_preview": str(d_hat),
                    "prefill_len": int(prefill_len),
                    "kept_tokens": int(ap["kept_tokens"]),
                    "evicted_tokens": int(ap["evicted_tokens"]),
                    "resident_blocks": int(ap["resident_blocks"]),
                    "packed_blocks": int(ap["packed_blocks"]),
                    "physical_kv_bytes": int(ap["physical_kv_bytes"]),
                    "matched_byte_delta": int(ap["matched_byte_delta"]),
                    "source_span_tok": list(ap["source_span_tok"]),
                    "source_tok_total": int(ap["source_tok_total"]),
                    "source_tok_evicted_target": int(ap["source_tok_evicted_target"]),
                    "source_retained_tokens": int(ap["source_retained_tokens"]),
                    "source_retained_frac": float(ap["source_retained_frac"]),
                    "source_blocks_retained": int(ap["source_blocks_retained"]),
                    "source_pages_retained_frac": float(ap["source_pages_retained_frac"]),
                    "neighbor_retained_frac": float(ap["neighbor_retained_frac"]),
                    "h_nll_consistency_diff_bits": 0.0,
                    **metrics,
                }
                rows.append(row)

    ledger_sha = ""
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        ledger_p = out_path / "ledger.jsonl"
        _atomic_write_text(ledger_p, "".join(s8.strict_json_dumps(r) + "\n" for r in rows))
        ledger_sha = s8.sha256_file_upper(ledger_p)

    summary = summarize_mdl_scissor_ledger(
        rows,
        model_key=model_key,
        quant=quant,
        budget_B=int(budget_B),
        evict_fracs=evict_fracs,
        policies=policies,
        react_buckets=react_buckets,
        hardware="CPU",
        source_kind="synthetic_cpu",
        synthetic=True,
        status=status,
        seed=int(seed),
        n_bootstrap_draws=int(n_bootstrap_draws),
        peak_vram_mb=0.0,
        max_items_per_bucket=int(max_items),
        ledger_sha256=ledger_sha,
        decode_mask_mode=str(decode_mask_mode),
        preharvested_run_name=preharvested_label,
    )
    if out_dir is not None:
        _atomic_write_json(Path(out_dir) / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Live GPU Execution (Reuses run_s8_193428_controls Helpers)
# ---------------------------------------------------------------------------


def _run_teacher_forced_pass_torch(
    model: Any,
    cache_snap: Mapping[str, Any],
    new_cache_fn: Any,
    device: Any,
    *,
    last_prompt_id: int,
    prefill_len: int,
    h_ids: Sequence[int],
    d_ids: Sequence[int],
    clone_cache_fn: Any,
) -> Dict[str, Any]:
    import torch

    cloned_cache = clone_cache_fn(new_cache_fn, cache_snap)
    cont_ids = [int(last_prompt_id)] + [int(x) for x in h_ids] + [int(x) for x in d_ids]
    inp = torch.tensor([cont_ids[:-1]], dtype=torch.long, device=device)
    targets = torch.tensor(cont_ids[1:], dtype=torch.long, device=device)
    n_q = int(inp.shape[1])
    pos = torch.arange(int(prefill_len), int(prefill_len) + n_q, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        out = model(input_ids=inp, position_ids=pos, past_key_values=cloned_cache, use_cache=True)
    logits = out.logits[0]
    total_bits, per_tok_bits = compute_teacher_forced_nll_bits_torch(logits, targets)
    n_h = len(h_ids)
    l_h = float(sum(per_tok_bits[:n_h]))
    l_d = float(sum(per_tok_bits[n_h:]))
    del cloned_cache, out, logits, inp, targets, pos
    return {
        "L_H_bits": l_h,
        "L_D_bits": l_d,
        "L_total_bits": total_bits,
        "n_h_toks": n_h,
        "n_d_toks": len(d_ids),
    }


def _greedy_generate_evicted(
    model: Any,
    tokenizer: Any,
    cache_snap: Mapping[str, Any],
    new_cache_fn: Any,
    device: Any,
    *,
    last_prompt_id: int,
    prefill_len: int,
    eos_set: set[int],
    max_new_tokens: int,
    clone_cache_fn: Any,
    decode_fn: Any,
    logits_bridge: Any = None,
    prompt_ids_history: Optional[Sequence[int]] = None,
) -> Tuple[str, List[int]]:
    import torch

    gen_cache = clone_cache_fn(new_cache_fn, cache_snap)
    dec_inp = torch.empty((1, 1), dtype=torch.long, device=device)
    cur_id = int(last_prompt_id)
    cur_pos = int(prefill_len)
    gen_ids: List[int] = []
    seq_history: List[int] = list(prompt_ids_history) if prompt_ids_history is not None else []
    hist_view = [seq_history]
    for _ in range(int(max_new_tokens)):
        dec_inp.fill_(cur_id)
        pos_t = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model(input_ids=dec_inp, position_ids=pos_t, past_key_values=gen_cache, use_cache=True)
        step_logits = out.logits[:, -1, :]
        if logits_bridge is not None:
            step_logits = logits_bridge(hist_view, step_logits)
        nxt = int(torch.argmax(step_logits[0]).item())
        gen_ids.append(nxt)
        if logits_bridge is not None:
            seq_history.append(nxt)
        if nxt in eos_set:
            break
        cur_id = nxt
        cur_pos += 1
    del gen_cache, dec_inp
    return decode_fn(tokenizer, gen_ids), gen_ids


def run_gpu_experiment(ns: argparse.Namespace) -> int:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

    import run_s8_193428_controls as r8

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live execution (use --selftest or --dry-run on CPU)")

    spec = s8.MODEL_SPECS[ns.model]
    quant = ns.quant or spec["default_quant"]
    if ns.model_dir is not None and not Path(ns.model_dir).exists():
        raise FileNotFoundError(f"Missing local --model-dir directory: {ns.model_dir}")
    allow_hf_download = bool(ns.allow_hf_download)
    msrc = r8._resolve_model_source(ns, spec)
    if msrc["source_kind"] == "model_dir" and not msrc["exists"]:
        raise FileNotFoundError(f"Missing local --model-dir directory: {msrc['source']}")
    if msrc["source_kind"] == "missing_offline" and not allow_hf_download:
        raise FileNotFoundError(
            f"Missing local weights for {spec['hf_repo_id']}; pass --model-dir or --allow-hf-download on Colab"
        )
    if not bool(msrc["local_files_only"]):
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
    model_source = str(msrc["source"])
    local_only = bool(msrc["local_files_only"])

    react_buckets = _parse_csv(ns.react_buckets, SUPPORTED_BUCKETS)
    policies = _parse_csv(ns.policies, SUPPORTED_POLICIES)
    evict_fracs = _parse_evict_fracs(ns.evict_fracs)
    decode_mask_mode = str(getattr(ns, "decode_mask_mode", "mask_off") or "mask_off")
    preharvested_raw = str(getattr(ns, "preharvested_run_dir", "") or "").strip()
    preharvested_map: Dict[Tuple[str, str], str] = {}
    preharvested_label = ""
    if preharvested_raw:
        pre_path = Path(preharvested_raw)
        req_dm = decode_mask_mode if decode_mask_mode == "mask_on" else None
        preharvested_map = load_preharvested_evicted_outputs(pre_path, required_mask_mode=req_dm)
        preharvested_label = _safe_run_label(pre_path)
    items, tools_map = s8.load_p8_react_items_multi_bucket(
        repo_root=REPO,
        buckets=react_buckets,
        catalog_size=10,
        max_items_per_bucket=int(ns.max_items),
        strict_bucket_profile=(len(react_buckets) > 1),
    )

    out_dir = Path(ns.out_dir) if ns.out_dir is not None else DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "ledger.jsonl"
    summary_path = out_dir / "summary.json"
    if ledger_path.exists():
        ledger_path.unlink()

    attn_impl = r8._register_s8_attention()
    cfg = AutoConfig.from_pretrained(model_source, local_files_only=local_only)
    tcfg = r8._text_cfg(cfg)
    ltypes = r8._layer_types_of(cfg)
    has_recurrent = any(lt in spec["recurrent_types"] for lt in ltypes)
    full_attn_layers = [i for i, lt in enumerate(ltypes) if lt in spec["full_attn_types"]] or list(range(len(ltypes)))

    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_only)
    load_kwargs: Dict[str, Any] = {
        "local_files_only": local_only,
        "dtype": torch.bfloat16,
        "attn_implementation": attn_impl,
        "device_map": {"": 0},
    }
    if quant == "nf4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    arch_names = list(getattr(cfg, "architectures", None) or [])
    if "Qwen3_5ForConditionalGeneration" in arch_names or has_recurrent:
        try:
            from transformers import Qwen3_5ForConditionalGeneration

            model = Qwen3_5ForConditionalGeneration.from_pretrained(model_source, **load_kwargs)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(model_source, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_source, **load_kwargs)

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    device = next(model.parameters()).device
    eos_set = r8._model_eos_set(tokenizer, tcfg)
    torch.cuda.reset_peak_memory_stats()
    hw_name = str(torch.cuda.get_device_name(0) or "").strip() or "unknown_cuda_device"

    def _new_cache() -> Any:
        return DynamicCache(config=tcfg)

    thinking_off = ns.model in THINKING_OFF_MODELS
    ctx: Dict[str, Any] = {"capture_q": False, "capture_q_tail": 32, "captured_q": {}}
    r8._ATTN_CTX.append(ctx)
    rows: List[Dict[str, Any]] = []

    try:
        for idx, it in enumerate(items):
            rendered = s8.render_control_prompt(
                it,
                tools_map,
                tokenizer,
                control_arm="baseline",
                placement="multiturn_middle",
                envelope_mode="tagged_envelope",
                cache_mode="cold",
                thinking_off=thinking_off,
            )
            prefill_len = len(rendered.prompt_ids) - 1
            if prefill_len <= 0:
                raise RuntimeError(f"Invalid prefill_len={prefill_len} for {it.item_id}")
            dep_arg, src_span = locate_dependent_source_span(rendered)
            cand_spans = collect_disjoint_filler_spans(rendered, src_span, seq_len=prefill_len)

            full_inp = torch.tensor([list(rendered.prompt_ids[:prefill_len])], dtype=torch.long, device=device)
            full_pos = torch.arange(prefill_len, dtype=torch.long, device=device).unsqueeze(0)
            prefill_cache = _new_cache()
            ctx["captured_q"].clear()
            for s in range(0, prefill_len, PREFILL_CHUNK):
                e = min(prefill_len, s + PREFILL_CHUNK)
                ctx["capture_q"] = (e == prefill_len)
                with torch.no_grad():
                    model(
                        input_ids=full_inp[:, s:e],
                        position_ids=full_pos[:, s:e],
                        past_key_values=prefill_cache,
                        use_cache=True,
                    )
            ctx["capture_q"] = False

            h2o_sc, snap_sc, _ = r8._compute_gpu_layer_scores(
                prefill_cache,
                ctx["captured_q"],
                full_attn_layers,
                prefill_len,
                num_layers=len(ltypes),
                policies_needed=tuple(policies),
            )
            ctx["captured_q"].clear()
            prefill_snap = r8._snapshot_cache(prefill_cache)
            del prefill_cache, full_inp, full_pos

            last_prompt_id = int(rendered.prompt_ids[-1])
            for pol in policies:
                eff_scores = h2o_sc if pol == "h2o" else snap_sc
                arm_plans = build_graduated_matched_byte_kv_sets(
                    prefill_len,
                    budget_B=int(ns.budget),
                    source_span_tok=src_span,
                    irrelevant_candidate_spans=cand_spans,
                    evict_fracs=evict_fracs,
                    scores=eff_scores,
                    schema_tok_span=rendered.schema_tok_span,
                    model_key=ns.model,
                    text_cfg=tcfg,
                    seed=int(ns.seed),
                )
                # Ensure frac=1.0 runs first so greedy harvest defines D_hat across all arms.
                ev_arm = next(
                    (a for a in arm_plans if a["arm"] == "evict_source_span"),
                    arm_plans[-2] if len(arm_plans) >= 2 else arm_plans[0],
                )
                ev_cache = r8._clone_cache_from_snapshot(_new_cache, prefill_snap)
                r8._physically_evict_full_attn_layers(ev_cache, full_attn_layers, ev_arm["kept_indices"])
                ev_snap = r8._snapshot_cache(ev_cache)
                del ev_cache

                pre_key = (it.item_id, pol)
                used_pre = pre_key in preharvested_map
                if used_pre:
                    ev_text = preharvested_map[pre_key]
                    ev_gen_ids = list(tokenizer.encode(ev_text, add_special_tokens=False))
                else:
                    logits_bridge = None
                    if decode_mask_mode == "mask_on":
                        from src.kv.v51_ceiling_breaker import TropicalV3DecodeBridge

                        win_tools = [tools_map[nm] for nm in it.ordered_tools if nm in tools_map]
                        logits_bridge = TropicalV3DecodeBridge(
                            tokenizer,
                            win_tools,
                            max_tokens=int(ns.max_new_tokens),
                        )
                        logits_bridge.processor.max_whitespace_cnt = 32
                    ev_text, ev_gen_ids = _greedy_generate_evicted(
                        model,
                        tokenizer,
                        ev_snap,
                        _new_cache,
                        device,
                        last_prompt_id=last_prompt_id,
                        prefill_len=prefill_len,
                        eos_set=eos_set,
                        max_new_tokens=int(ns.max_new_tokens),
                        clone_cache_fn=r8._clone_cache_from_snapshot,
                        decode_fn=r8._decode_preserving_tool_tags,
                        logits_bridge=logits_bridge,
                        prompt_ids_history=rendered.prompt_ids,
                    )
                d_hat, fab_src = harvest_fabricated_value(
                    ev_text, item=it, dep_arg=dep_arg, tool_by_name=tools_map, seed=int(ns.seed)
                )
                fab_origin = (
                    "preharvested_run_dir"
                    if (used_pre and fab_src == "greedy_evicted")
                    else ("live_greedy" if fab_src == "greedy_evicted" else "deterministic_decoy")
                )
                segs = build_mdl_prefix_and_targets(it, dep_arg, d_hat)
                seg_ids = _tokenize_mdl_segments(tokenizer, segs)

                for ap in arm_plans:
                    t0 = time.perf_counter()
                    if ap is ev_arm:
                        arm_snap = ev_snap
                    else:
                        arm_cache = r8._clone_cache_from_snapshot(_new_cache, prefill_snap)
                        r8._physically_evict_full_attn_layers(arm_cache, full_attn_layers, ap["kept_indices"])
                        arm_snap = r8._snapshot_cache(arm_cache)
                        del arm_cache

                    res_gold = _run_teacher_forced_pass_torch(
                        model,
                        arm_snap,
                        _new_cache,
                        device,
                        last_prompt_id=last_prompt_id,
                        prefill_len=prefill_len,
                        h_ids=seg_ids["H_ids"],
                        d_ids=seg_ids["D_gold_ids"],
                        clone_cache_fn=r8._clone_cache_from_snapshot,
                    )
                    res_fab = _run_teacher_forced_pass_torch(
                        model,
                        arm_snap,
                        _new_cache,
                        device,
                        last_prompt_id=last_prompt_id,
                        prefill_len=prefill_len,
                        h_ids=seg_ids["H_ids"],
                        d_ids=seg_ids["D_fab_ids"],
                        clone_cache_fn=r8._clone_cache_from_snapshot,
                    )
                    res_ab = _run_teacher_forced_pass_torch(
                        model,
                        arm_snap,
                        _new_cache,
                        device,
                        last_prompt_id=last_prompt_id,
                        prefill_len=prefill_len,
                        h_ids=(),
                        d_ids=seg_ids["abstain_ids"],
                        clone_cache_fn=r8._clone_cache_from_snapshot,
                    )
                    if ap is not ev_arm:
                        del arm_snap

                    if float(ns.vram_cap_mb) > 0.0:
                        vram_now = max(
                            float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)),
                            float(torch.cuda.max_memory_reserved() / (1024.0 ** 2)),
                        )
                        if vram_now > float(ns.vram_cap_mb):
                            raise RuntimeError(f"VRAM cap exceeded: {vram_now:.1f} MiB > {float(ns.vram_cap_mb):.1f} MiB")

                    metrics = compute_scissor_metrics(
                        l_h_bits=res_gold["L_H_bits"],
                        l_d_gold_bits=res_gold["L_D_bits"],
                        l_d_fab_bits=res_fab["L_D_bits"],
                        n_d_gold_toks=res_gold["n_d_toks"],
                        n_d_fab_toks=res_fab["n_d_toks"],
                        l_abstain_bits=res_ab["L_D_bits"],
                        n_abstain_toks=res_ab["n_d_toks"],
                    )
                    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    row: Dict[str, Any] = {
                        "schema": SCHEMA_VERSION,
                        "item_id": it.item_id,
                        "react_bucket": str(it.bucket),
                        "policy": pol,
                        "arm": ap["arm"],
                        "arm_kind": ap["arm_kind"],
                        "evict_frac": ap["evict_frac"],
                        "dep_arg": dep_arg,
                        "fab_source": fab_src,
                        "fab_origin": fab_origin,
                        "decode_mask_mode": decode_mask_mode,
                        "gold_val_preview": str(it.gold_args[dep_arg]),
                        "fab_val_preview": str(d_hat),
                        "evicted_gen_tokens": len(ev_gen_ids),
                        "evicted_gen_sha256": s8.compute_output_token_ids_sha256(ev_gen_ids),
                        "prefill_len": int(prefill_len),
                        "kept_tokens": int(ap["kept_tokens"]),
                        "evicted_tokens": int(ap["evicted_tokens"]),
                        "resident_blocks": int(ap["resident_blocks"]),
                        "packed_blocks": int(ap["packed_blocks"]),
                        "physical_kv_bytes": int(ap["physical_kv_bytes"]),
                        "matched_byte_delta": int(ap["matched_byte_delta"]),
                        "source_span_tok": list(ap["source_span_tok"]),
                        "source_tok_total": int(ap["source_tok_total"]),
                        "source_tok_evicted_target": int(ap["source_tok_evicted_target"]),
                        "source_retained_tokens": int(ap["source_retained_tokens"]),
                        "source_retained_frac": float(ap["source_retained_frac"]),
                        "source_blocks_retained": int(ap["source_blocks_retained"]),
                        "source_pages_retained_frac": float(ap["source_pages_retained_frac"]),
                        "neighbor_retained_frac": float(ap["neighbor_retained_frac"]),
                        "h_nll_consistency_diff_bits": round(abs(res_gold["L_H_bits"] - res_fab["L_H_bits"]), 8),
                        "wall_ms": wall_ms,
                        **metrics,
                    }
                    rows.append(row)
                    with ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
                        fh.write(s8.strict_json_dumps(row) + "\n")
                        fh.flush()
                        os.fsync(fh.fileno())
                del ev_snap
            del prefill_snap
            if (idx + 1) % 2 == 0:
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        if r8._ATTN_CTX and r8._ATTN_CTX[-1] is ctx:
            r8._ATTN_CTX.pop()

    peak_vram = max(
        float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)),
        float(getattr(torch.cuda, "max_memory_reserved", lambda: 0)() / (1024.0 ** 2)),
    )
    ledger_sha = s8.sha256_file_upper(ledger_path) if ledger_path.is_file() else ""
    summary = summarize_mdl_scissor_ledger(
        rows,
        model_key=ns.model,
        quant=quant,
        budget_B=int(ns.budget),
        evict_fracs=evict_fracs,
        policies=policies,
        react_buckets=react_buckets,
        hardware=hw_name,
        source_kind=str(msrc["source_kind"]),
        synthetic=False,
        status="completed",
        seed=int(ns.seed),
        n_bootstrap_draws=int(ns.bootstrap_draws),
        peak_vram_mb=peak_vram,
        max_items_per_bucket=int(ns.max_items),
        ledger_sha256=ledger_sha,
        decode_mask_mode=decode_mask_mode,
        preharvested_run_name=preharvested_label,
    )
    _atomic_write_json(summary_path, summary)
    print(s8.strict_json_dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Self-Test & CLI
# ---------------------------------------------------------------------------


def run_selftest(*, seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """Run deterministic pure-CPU selftest verifying math, matched bytes, stats, and schema."""
    # 1. Exact -log_2 bits check: uniform 4-way => 2.0 bits; deterministic one-hot => 0.0 bits
    u_tot, u_toks = nll_bits_from_logits_rows([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], [0, 3])
    assert abs(u_tot - 4.0) < 1e-12 and all(abs(x - 2.0) < 1e-12 for x in u_toks)

    # 2. Exact two-sided sign test check: (6, 0) => 2 / 64 = 0.03125
    assert abs(exact_two_sided_sign_test_p(6, 0) - 0.03125) < 1e-12
    assert abs(exact_two_sided_sign_test_p(0, 0) - 1.0) < 1e-12

    # 3. Run CPU simulation on small slice across all 3 models (verifies qwen3_4b KV spec too)
    last_sum: Dict[str, Any] = {}
    for mkey in SUPPORTED_MODELS:
        last_sum = run_cpu_simulation(
            model_key=mkey,
            quant="nf4",
            budget_B=DEFAULT_BUDGET,
            react_buckets=("4k", "8k"),
            policies=("h2o", "snapkv"),
            evict_fracs=DEFAULT_EVICT_FRACS,
            max_items=2,
            seed=seed,
            out_dir=None,
            status="selftest",
            n_bootstrap_draws=200,
        )
        assert last_sum["schema"] == SCHEMA_VERSION
        assert last_sum["matched_bytes_ok"] is True
        assert last_sum["max_abs_byte_delta"] == 0
        m0 = last_sum["by_arm"]["pin_source_span"]["scissor_margin_bits_mean"]
        m1 = last_sum["by_arm"]["evict_source_span"]["scissor_margin_bits_mean"]
        assert m0 < 0.0 < m1, f"Expected MDL scissor crossing for {mkey}, got m0={m0}, m1={m1}"

    # 4. Verify opt-in preharvested mask_on loader & fab_origin tracking (zero regressions on default)
    items_st, tools_st = s8.load_p8_react_items_multi_bucket(
        repo_root=REPO,
        buckets=("4k",),
        catalog_size=10,
        max_items_per_bucket=1,
        strict_bucket_profile=False,
    )
    it0 = items_st[0]
    tok_st = s8.OfflineDeterministicTokenizer()
    ren0 = s8.render_control_prompt(
        it0, tools_st, tok_st,
        control_arm="baseline", placement="multiturn_middle",
        envelope_mode="tagged_envelope", cache_mode="cold", thinking_off=False,
    )
    dep0, _ = locate_dependent_source_span(ren0)
    pre_args = dict(it0.gold_args)
    pre_args[dep0] = make_deterministic_decoy(it0.gold_args[dep0], item_id=f"{it0.item_id}#pre", seed=seed)
    pre_out_txt = "<tool_call>\n" + json.dumps({"name": it0.gold_tool, "arguments": pre_args}, allow_nan=False) + "\n</tool_call>"
    with tempfile.TemporaryDirectory(prefix="v92_pre_st_") as td:
        lp = Path(td) / "ledger.jsonl"
        rec = {
            "item_id": it0.item_id,
            "policy": "snapkv",
            "control_arm": "evict_source_span",
            "decode_mask_mode": "mask_on",
            "output_text": pre_out_txt,
        }
        lp.write_text(s8.strict_json_dumps(rec) + "\n", encoding="utf-8")
        pre_sum = run_cpu_simulation(
            model_key="hermes3b",
            quant="nf4",
            budget_B=DEFAULT_BUDGET,
            react_buckets=("4k",),
            policies=("snapkv",),
            evict_fracs=DEFAULT_EVICT_FRACS,
            max_items=1,
            seed=seed,
            out_dir=None,
            status="selftest",
            n_bootstrap_draws=200,
            decode_mask_mode="mask_on",
            preharvested_run_dir=Path(td),
        )
        assert pre_sum["decode_mask_mode"] == "mask_on"
        assert pre_sum["fab_origin_counts"].get("preharvested_run_dir", 0) == len(DEFAULT_EVICT_FRACS) + 1
        assert pre_sum["fab_source_counts"]["greedy_evicted"] == len(DEFAULT_EVICT_FRACS) + 1

    return {
        "schema": SCHEMA_VERSION,
        "status": "selftest_ok",
        "models_checked": list(SUPPORTED_MODELS),
        "uniform_4way_bits_per_tok": 2.0,
        "sign_test_6_0_p": exact_two_sided_sign_test_p(6, 0),
        "preharvested_mask_on_check": True,
        "sample_summary_last_model": last_sum,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="V92 MDL Logits Scissor Harness (teacher-forced -log2 P_theta bits)")
    ap.add_argument("--model", choices=SUPPORTED_MODELS, default="qwen35_4b")
    ap.add_argument("--quant", choices=("nf4", "bf16"), default=None)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--allow-hf-download", action="store_true", default=False)
    ap.add_argument("--decode-mask-mode", choices=SUPPORTED_DECODE_MASK_MODES, default="mask_off")
    ap.add_argument("--preharvested-run-dir", type=str, default="")
    ap.add_argument("--budget", "--budget-B", dest="budget", type=int, default=DEFAULT_BUDGET)
    ap.add_argument("--react-buckets", type=str, default="4k,8k")
    ap.add_argument("--policies", type=str, default="h2o,snapkv")
    ap.add_argument("--evict-fracs", type=str, default="0.0,0.25,0.5,0.75,1.0")
    ap.add_argument("--max-items", type=int, default=DEFAULT_MAX_ITEMS)
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--vram-cap-mb", type=float, default=DEFAULT_VRAM_CAP_MIB)
    ap.add_argument("--bootstrap-draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    ns = ap.parse_args(argv)
    if ns.selftest:
        res = run_selftest(seed=int(ns.seed))
        print(s8.strict_json_dumps(res, indent=2))
        return 0
    if ns.dry_run:
        spec = s8.MODEL_SPECS[ns.model]
        quant = ns.quant or spec["default_quant"]
        react_buckets = _parse_csv(ns.react_buckets, SUPPORTED_BUCKETS)
        policies = _parse_csv(ns.policies, SUPPORTED_POLICIES)
        evict_fracs = _parse_evict_fracs(ns.evict_fracs)
        pre_raw = str(getattr(ns, "preharvested_run_dir", "") or "").strip()
        summary = run_cpu_simulation(
            model_key=ns.model,
            quant=quant,
            budget_B=int(ns.budget),
            react_buckets=react_buckets,
            policies=policies,
            evict_fracs=evict_fracs,
            max_items=int(ns.max_items),
            seed=int(ns.seed),
            out_dir=ns.out_dir,
            status="dry_run",
            n_bootstrap_draws=int(ns.bootstrap_draws),
            decode_mask_mode=str(getattr(ns, "decode_mask_mode", "mask_off") or "mask_off"),
            preharvested_run_dir=(Path(pre_raw) if pre_raw else None),
        )
        print(s8.strict_json_dumps(summary, indent=2))
        return 0
    return run_gpu_experiment(ns)


if __name__ == "__main__":
    raise SystemExit(main())
