import os as _os_env
"""Single source of truth for the P8 model families (WP4a, 2026-11-04).

Why this module exists
----------------------
Before WP4a the family configuration was duplicated in five scripts
(``build_p8_prompts.FAMILIES``, ``benchmark_p8_real_pareto.FAMILIES``,
``analyze_p8_real.PROMPT_ARTIFACTS``, ``analyze_p8_real.catalog_sizes``,
``make_p8_real_tables.MODEL_LABELS`` and the defaults of
``check_p8_identifiability``).  Adding one family therefore meant editing five
places, and a missed entry fails silently (a missing prompt artifact is a
``KeyError``, a missing label is a wrong table).

This module is **stdlib only** (no torch, no transformers): every script can
import it on the CPU-only path, and the dry-run stays torch-free.

The three surfaces
------------------
``hermes_literal``  the frozen P5/B2 literal surface (no chat template);
                    ``hermes3b`` only.
``hermes_framed``   the same Hermes XML/JSON envelope rendered through the
                    family's own chat template; the primary surface of
                    ``llama31`` and the **protocol control** of the native
                    families (``mistral_framed``/``granite_framed``).
``native``          the family's own tool-call protocol (``[TOOL_CALLS]`` for
                    Mistral, ``<tool_call>`` for Qwen3, ``<|tool_call|>`` for
                    Granite), rendered by its own template with ``tools=``.

The family x protocol confound
------------------------------
A native run changes **family and protocol at the same time**.  The framed
controls (same model, Hermes envelope) are the only way to attribute a
difference to the family rather than to the protocol; they are part of
``docs/P8_SPEC.md`` §7.22.

Catalog tags
------------
``catalog_tags`` locates the tool catalog in the *rendered* prompt, which the
per-head policies need (``src/kv/tracer.tool_catalog_token_span``).  The
Hermes and Qwen3 templates use ``<tools>...</tools>``; Mistral uses
``[AVAILABLE_TOOLS] ... [/AVAILABLE_TOOLS]``; Granite uses
``<|start_of_role|>tools<|end_of_role|> ... <|end_of_text|>``.

Arms
----
The constrained-decoding arm (``src/kv/decoding/constrained.py``) hard-codes
the **Hermes envelope**, so it is defined for the literal/framed surfaces
only.  Native families run the eight eviction arms without it; the framed
controls carry the repair comparison.
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "FAMILIES",
    "MODELS_ROOT",
    "ARMS",
    "ARMS_GRANITE",
    "family",
    "prompt_path",
    "sidecar_path",
    "family_keys",
    "base_families",
]

#: where the local checkpoints live (outside the repo, never moved mid-round)
MODELS_ROOT = Path(_os_env.environ.get("MODELS_ROOT", "models"))

#: the eight eviction arms of the reported block (``none`` has no budget)
ARMS = ("none", "sink", "h2o", "snapkv", "scissor", "guard-struct",
        "duo", "hasp_gqa")
#: Granite native: the catalog does not fit at $B=1536$ (margin -1 for one
#: item), so the per-head arms are not identifiable and are not measured.
ARMS_GRANITE = ("none", "sink", "h2o", "snapkv", "scissor", "guard-struct")

#: ``key -> configuration``.  Keys are the ``--family`` values of the scripts;
#: a framed control gets its own key and shares ``base_family`` with the model
#: it controls (the meta-analysis must not count it as a second family).
FAMILIES = {
    "hermes3b": {
        "model_dir": str(MODELS_ROOT / "Hermes-3-Llama-3.2-3B"),
        "label": "hermes3b", "display": "Hermes-3-Llama-3.2-3B", "quant": "nf4",
        "surface": "hermes_literal", "protocol": "hermes",
        "template_key": None, "template_kwargs": {}, "tools_shape": "hermes",
        "catalog_tags": ("<tools>", "</tools>"),
        "base_family": "hermes3b", "constrained": True,
        "role": "reported block (frozen surface)",
    },
    "llama31": {
        "model_dir": str(MODELS_ROOT / "Meta-Llama-3.1-8B-Instruct"),
        "label": "llama31", "display": "Meta-Llama-3.1-8B-Instruct", "quant": "nf4",
        "surface": "hermes_framed", "protocol": "hermes",
        "template_key": "llama31", "template_kwargs": {}, "tools_shape": "hermes",
        "catalog_tags": ("<tools>", "</tools>"),
        "base_family": "llama31", "constrained": True,
        "role": "second family (frozen envelope, own template)",
    },
    # §7.31 F4 (2026-11-08): the *tuned 8B* checkpoint of the same lineage, for
    # the checkpoint pair Hermes-3-8B vs. Llama-3.1-8B.  ``meta_analysis=False``
    # keeps it out of ``base_families()``: the §7.22 multifamily artefact has
    # five base models and must not change because a new control was added.
    "hermes3_8b": {
        "model_dir": str(MODELS_ROOT / "Hermes-3-Llama-3.1-8B"),
        "label": "hermes3_8b", "display": "Hermes-3-Llama-3.1-8B", "quant": "nf4",
        "surface": "hermes_literal", "protocol": "hermes",
        "template_key": None, "template_kwargs": {}, "tools_shape": "hermes",
        "catalog_tags": ("<tools>", "</tools>"),
        "base_family": "hermes3_8b", "constrained": True,
        "meta_analysis": False,
        "role": "§7.31 F4 checkpoint pair: tuned 8B (vs. untuned llama31)",
    },
    # §7.33 F4b (2026-11-11): the untuned 3B checkpoint of the second pair.
    # ``meta_analysis=False`` keeps it out of ``base_families()``: the §7.22
    # artefact keeps its five base models.  The tuned side of the pair is the
    # already measured ``hermes3b`` block (§7.24), not a second surface.
    "llama32_3b": {
        "model_dir": str(MODELS_ROOT / "Llama-3.2-3B-Instruct"),
        "label": "llama32_3b", "display": "Llama-3.2-3B-Instruct",
        "quant": "nf4",
        "surface": "hermes_framed", "protocol": "hermes",
        "template_key": "llama32_3b", "template_kwargs": {},
        "tools_shape": "hermes",
        "catalog_tags": ("<tools>", "</tools>"),
        "base_family": "llama32_3b", "constrained": True,
        "meta_analysis": False,
        "role": "§7.33 F4b: untuned 3B checkpoint of the 3B pair",
    },
    "mistral": {
        "model_dir": str(MODELS_ROOT / "Mistral-7B-Instruct-v0.3"),
        "label": "mistral", "display": "Mistral-7B-Instruct-v0.3", "quant": "nf4",
        "surface": "native", "protocol": "mistral",
        "template_key": "mistral", "template_kwargs": {}, "tools_shape": "openai",
        "catalog_tags": ("[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]"),
        # Amendment A1 (§7.22.8): Mistral's template lists the tools but gives
        # no output-format instruction; without one the model continues the
        # schema filler or answers in prose.  Qwen3/Granite inject their own
        # instruction via the template, so they need no system message.
        "native_system": (
            "You are a helpful AI assistant with access to the tools in "
            "[AVAILABLE_TOOLS]. When a tool is needed, respond with "
            "[TOOL_CALLS] followed by a JSON list of the calls, e.g. "
            '[TOOL_CALLS] [{"name": "tool_name", "arguments": '
            '{"arg": "value"}}].'),
        "base_family": "mistral", "constrained": False,
        "role": "native protocol (token marker), the P6 counter-case",
    },
    "mistral_framed": {
        "model_dir": str(MODELS_ROOT / "Mistral-7B-Instruct-v0.3"),
        "label": "mistral_framed",
        "display": "Mistral-7B-Instruct-v0.3 (Hermes envelope)", "quant": "nf4",
        "surface": "hermes_framed", "protocol": "hermes",
        "template_key": "mistral", "template_kwargs": {}, "tools_shape": "hermes",
        "catalog_tags": ("<tools>", "</tools>"),
        "base_family": "mistral", "constrained": True,
        "role": "protocol control for mistral (same model, Hermes envelope)",
    },
    "qwen3": {
        "model_dir": str(MODELS_ROOT / "Qwen3-8B"),
        "label": "qwen3", "display": "Qwen3-8B", "quant": "nf4",
        "surface": "native", "protocol": "qwen3",
        "template_key": "qwen3", "template_kwargs": {"enable_thinking": False},
        "tools_shape": "openai",
        "catalog_tags": ("<tools>", "</tools>"),
        "base_family": "qwen3", "constrained": False,
        "role": "native protocol (tool-tuned, thinking disabled)",
    },
    "granite": {
        "model_dir": str(MODELS_ROOT / "granite-3.1-8b-instruct"),
        "label": "granite", "display": "Granite-3.1-8B-Instruct", "quant": "nf4",
        "surface": "native", "protocol": "granite",
        "template_key": "granite", "template_kwargs": {}, "tools_shape": "plain",
        "catalog_tags": ("<|start_of_role|>tools<|end_of_role|>",
                         "<|end_of_text|>"),
        "base_family": "granite", "constrained": False,
        "role": "native protocol (tag format, JSON list payload)",
    },
    "granite_framed": {
        "model_dir": str(MODELS_ROOT / "granite-3.1-8b-instruct"),
        "label": "granite_framed",
        "display": "Granite-3.1-8B-Instruct (Hermes envelope)", "quant": "nf4",
        "surface": "hermes_framed", "protocol": "hermes",
        "template_key": "granite", "template_kwargs": {}, "tools_shape": "hermes",
        "catalog_tags": ("<tools>", "</tools>"),
        "base_family": "granite", "constrained": True,
        "role": "protocol control for granite (same model, Hermes envelope)",
    },
}


#: The pre-registered arm set of each family.  The table generator and GATE
#: S8.7 use it as the **completeness** rule: a block is reportable only when
#: every arm of the family's set was measured with the same n.  The constrained
#: arm is added separately for the Hermes surfaces (``constrained=True``).
for _key, _cfg in FAMILIES.items():
    _cfg.setdefault("arms", ARMS)
FAMILIES["granite"]["arms"] = ARMS_GRANITE


def family(key):
    """A defensive copy of one family configuration."""
    if key not in FAMILIES:
        raise KeyError(f"unknown family {key!r}; known: {sorted(FAMILIES)}")
    return dict(FAMILIES[key])


def family_keys():
    """All family keys, sorted (the ``argparse`` choices)."""
    return sorted(FAMILIES)


def base_families():
    """The distinct models of the meta-analysis (framed controls collapse).

    ``meta_analysis=False`` marks a control that is deliberately kept out of the
    §7.22 five-model artefact (the §7.31 F4 checkpoint pair): adding such a
    control must not change a frozen artefact.
    """
    return sorted({cfg["base_family"] for cfg in FAMILIES.values()
                   if cfg.get("meta_analysis", True)})


def prompt_path(key, repo_root=None):
    """The prompt artifact of ``key`` (``data/gold/p8_prompts_b2_<key>.jsonl``)."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    return root / "data" / "gold" / f"p8_prompts_b2_{key}.jsonl"


def sidecar_path(key, repo_root=None):
    """The sidecar of ``key``'s prompt artifact."""
    return prompt_path(key, repo_root).with_suffix(".sidecar.json")
