#!/usr/bin/env python3
"""PaperOrchestra x Jufo/Q1 clean-room paper workflow & verification engine.

Fuses Google Cloud AI Research's PaperOrchestra 5-stage multi-agent workflow
(arXiv:2604.05018, Apache 2.0: Outline -> Parallel Literature & Plotting ->
Macro-Locked Section Writing -> Dual-Reviewer Refinement & Format Gate) with
this repository's strict scientific-integrity and offline-Tectonic invariants.

Strictly pure Python stdlib and CPU-only (NEVER imports torch or numpy).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"

REPO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import scan_public_pii as spp  # noqa: E402

SCHEMA_EVIDENCE = "jufo.paper_orchestra.evidence_manifest/1"
SCHEMA_OUTLINE = "jufo.paper_orchestra.outline/1"
SCHEMA_PREFLIGHT = "jufo.paper_orchestra.outline_preflight/1"
SCHEMA_CITATION_MAP = "jufo.paper_orchestra.citation_map/1"
SCHEMA_REFINEMENT = "jufo.paper_orchestra.refinement_decision/1"
SCHEMA_PROMPTS = "jufo.paper_orchestra.prompt_bundle/1"

REQUIRED_PREFLIGHT_PERSPECTIVES: Tuple[str, ...] = (
    "reviewer",
    "theorist",
    "systems_engineer",
    "reproducibility_auditor",
)

VALID_HYPOTHESIS_STATUSES: Tuple[str, ...] = (
    "measured",
    "falsified",
    "pending_gpu",
    "deferred",
)

VALID_ASPECT_RATIOS: Tuple[str, ...] = (
    "1:1",
    "1:4",
    "2:3",
    "3:2",
    "3:4",
    "4:1",
    "4:3",
    "4:5",
    "5:4",
    "9:16",
    "16:9",
    "21:9",
)

BANNED_ONLINE_TEX_PACKAGES: Tuple[str, ...] = (
    "algorithm2e",
    "algorithm",
    "algpseudocode",
    "tikz",
    "pgfplots",
    "listings",
    "minted",
)

VENUE_PROFILES: Dict[str, Dict[str, Any]] = {
    "staged_en_offline": {
        "description": "Standalone English staged paper S1-S7 for offline `tectonic -X compile -C`.",
        "ban_online_packages": True,
        "require_anonymous": True,
        "forbid_appendix": False,
        "appendix_only_after_bib": True,
        "max_main_pages": 12,
        "required_layout_tokens": (),
    },
    "staged_en_intermediate_unlimited": {
        "description": (
            "Unlimited-length intermediate English technical draft (zero page/word limits, "
            "offline `tectonic -X compile -C` and all integrity gates preserved)."
        ),
        "ban_online_packages": True,
        "require_anonymous": False,
        "forbid_appendix": False,
        "appendix_only_after_bib": True,
        "max_main_pages": None,
        "required_layout_tokens": (),
    },
    "jufo_de_v4": {
        "description": "Living German Jugend forscht v4 manuscript (<=15 Arabic pages, zero appendix).",
        "ban_online_packages": False,
        "require_anonymous": False,
        "forbid_appendix": True,
        "appendix_only_after_bib": False,
        "max_main_pages": 15,
        "required_layout_tokens": (
            "10pt",
            "a4paper",
            "texgyretermes",
            r"\onehalfspacing",
            "left=2.5cm",
            "right=2.5cm",
            "top=2.5cm",
            "bottom=2.0cm",
        ),
    },
}

# Exact retired errata patterns aligned with verify_papers_2_3_consistency.py + Grade-D isolation
RETIRED_ERRATA_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("retired_progent_2404_11703", re.compile(r"\b2404\.11703\b")),
    ("retired_random_attn_2609_02000", re.compile(r"\b2609\.02000\b")),
    ("retired_s4_ratio_19_2x", re.compile(r"19\.2\s*(?:×|\\times|x)")),
    ("retired_s4_baseline_0_0488", re.compile(r"\b0\.0488\b")),
    ("retired_infiloop_wk_4", re.compile(r"\bW_K\s*=\s*4\b")),
    (
        "retired_manifest_52_30_287",
        re.compile(r"(?:52.{0,24}artifacts.{0,24}30.{0,24}sources.{0,24}287|\b52\s*/\s*30\s*/\s*287\b)"),
    ),
    ("retired_infiloop_ok_loop", re.compile(r"\$?\\?(?:mathcal\{)?O\}?\(K\)\$?\s*loop\b")),
    (
        "retired_infiloop_ok_state_history",
        re.compile(r"(?:O|\\mathcal\{O\})\(K\)[^.\n]{0,40}(?:loop|state)\s+history", re.IGNORECASE),
    ),
    ("grade_d_exotic_4_sphere", re.compile(r"\bexotic\s+4-?spheres?\b", re.IGNORECASE)),
    ("grade_d_family_381", re.compile(r"\bFamily\s+381\b", re.IGNORECASE)),
    ("grade_d_family_380", re.compile(r"\bFamily\s+380\b", re.IGNORECASE)),
)

AI_SLOP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("ai_slop_revolutionary", re.compile(r"\brevolutionary\b", re.IGNORECASE)),
    ("ai_slop_groundbreaking", re.compile(r"\bgroundbreaking\b", re.IGNORECASE)),
    ("ai_slop_game_changing", re.compile(r"\bgame-changing\b", re.IGNORECASE)),
    ("ai_slop_unlocks_unprecedented", re.compile(r"\bunlocks\s+unprecedented\b", re.IGNORECASE)),
    ("ai_slop_delve_into", re.compile(r"\bdelve\s+into\b", re.IGNORECASE)),
    ("ai_slop_seamlessly_integrates", re.compile(r"\bseamlessly\s+integrates?\b", re.IGNORECASE)),
    ("ai_slop_meticulously_crafted", re.compile(r"\bmeticulously\s+crafted\b", re.IGNORECASE)),
)

ANTHROPOMORPHISM_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("anthro_model_feels", re.compile(r"\bthe\s+model\s+feels\b", re.IGNORECASE)),
    ("anthro_emotional_understanding", re.compile(r"\bemotional\s+understanding\b", re.IGNORECASE)),
    ("anthro_conscious_reasoning", re.compile(r"\bconscious\s+reasoning\b", re.IGNORECASE)),
    ("anthro_believes_emotionally", re.compile(r"\bmodel\s+believes\s+emotionally\b", re.IGNORECASE)),
)

BUILTIN_TEX_COMMANDS: Set[str] = {
    "section",
    "subsection",
    "subsubsection",
    "paragraph",
    "setlength",
    "setcounter",
    "setmainfont",
    "setmonofont",
    "setlist",
    "sisetup",
    "subcaption",
    "small",
    "scriptsize",
    "vspace",
    "verbatim",
    "vfill",
    "toprule",
    "midrule",
    "bottomrule",
    "textbf",
    "textit",
    "texttt",
    "text",
    "tabular",
    "tabularx",
    "table",
    "title",
    "usepackage",
    "underline",
    "url",
}

DEFAULT_BIB_SOURCES: Tuple[str, ...] = (
    "_archive/20261212_paper_drafts_shelved/s4_conformal_runtime/s4_refs.bib",
    "paper/q1_refs.bib",
    "paper/apex_zero_refs.bib",
    "paper/jufo2026_v4/refs_v4.bib",
    "paper/refs.bib",
)

_YEAR_RE = re.compile(r"^\d{4}-\d{2}$")
_USEPKG_RE = re.compile(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}")
_CITE_RE = re.compile(r"\\cite(?:[a-zA-Z]*)\*?(?:\[[^\]]*\]){0,2}\{([^}]+)\}")
_INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")
_NEWCMD_RE = re.compile(r"\\(?:newcommand|renewcommand|providecommand)\*?\{\\([A-Za-z]+)\}")
_NEWIF_RE = re.compile(r"\\newif\\if([A-Za-z]+)")
_TEX_TABULAR_RE = re.compile(r"\\begin\{tabular\*?\}(?:\{[^}]*\}){1,2}(.*?)\\end\{tabular\*?\}", re.DOTALL)
_BARE_FLOAT_PCT_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+\.\d+)\s*\\%")
_STANDALONE_METRIC_CELL_RE = re.compile(
    r"^[+-]?\d+\.\d{2,}(?:\s*(?:pp|ms|s|MB|MiB|GB|GiB|b/elem|bits/elem|\\%))?$"
)
_INCGRAPHICS_RE = re.compile(r"\\includegraphics(?:\[([^\]]*)\])?\{([^}]+)\}")
_CONCLUSION_HEADING_RE = re.compile(
    r"\\section\*?\{[^}]*(?:Conclusion|Conclusions|Fazit|Zusammenfassung\s+und\s+Ausblick)[^}]*\}",
    re.IGNORECASE,
)


def _reject_nan_constant(tok: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {tok!r}")


def _load_json_strict(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    return json.loads(text, parse_constant=_reject_nan_constant)


def _sha256_lf_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper()


def _strip_tex_comments(text: str) -> str:
    out_lines: List[str] = []
    for line in text.splitlines():
        i = 0
        cut = len(line)
        while i < len(line):
            if line[i] == "%":
                bs = 0
                j = i - 1
                while j >= 0 and line[j] == "\\":
                    bs += 1
                    j -= 1
                if (bs % 2) == 0:
                    cut = i
                    break
            i += 1
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def _rel_posix(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.name


def _infer_prefix_from_macros(macros: Sequence[str]) -> Optional[str]:
    counts: Dict[str, int] = {}
    for name in macros:
        m = re.match(r"^([a-z]{1,6}[A-Z][A-Za-z]{1,10}?)[A-Z]", name)
        if m:
            pref = m.group(1)
            counts[pref] = counts.get(pref, 0) + 1
    if not counts:
        return None
    best = max(counts.items(), key=lambda kv: (kv[1], len(kv[0])))[0]
    return best if counts[best] >= 2 else None


def _parse_numbers_tex(numbers_tex_path: Optional[Path]) -> Tuple[List[str], Dict[str, bool]]:
    if numbers_tex_path is None or not numbers_tex_path.is_file():
        return [], {}
    clean = _strip_tex_comments(numbers_tex_path.read_text(encoding="utf-8"))
    macros = sorted(set(_NEWCMD_RE.findall(clean)))
    guards: Dict[str, bool] = {}
    for flag in _NEWIF_RE.findall(clean):
        if re.search(rf"\\{re.escape(flag)}true\b", clean):
            guards[flag] = True
        elif re.search(rf"\\{re.escape(flag)}false\b", clean):
            guards[flag] = False
        else:
            guards[flag] = False
    return macros, guards


def _resolve_tex_input_path(raw_target: str, *, current_dir: Path, paper_dir: Path) -> Optional[Path]:
    rel_name = raw_target.strip()
    if not rel_name:
        return None
    for base in (current_dir, paper_dir):
        cand = base / rel_name
        if cand.suffix == "":
            cand = cand.with_suffix(".tex")
        if cand.is_file():
            return cand.resolve()
    return None


def _collect_local_tex_bundle(
    tex_path: Path,
    *,
    paper_dir: Path,
    numbers_tex_path: Optional[Path],
) -> Dict[str, Any]:
    """Collect deduplicated main, \\input, and companion/*.tex units for audits."""
    main_resolved = tex_path.resolve()
    numbers_resolved = (
        numbers_tex_path.resolve()
        if (numbers_tex_path is not None and numbers_tex_path.is_file())
        else None
    )
    main_clean = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    visited: Set[Path] = {main_resolved}
    non_numbers_docs: List[Tuple[Path, str]] = [(main_resolved, main_clean)]
    companion_docs: List[Tuple[Path, str]] = []
    all_unit_docs: List[Tuple[Path, str]] = [(main_resolved, main_clean)]
    extra_macros: Set[str] = set()

    def _visit(cur_path: Path, clean_text: str, *, in_companion: bool = False) -> None:
        for raw_target in _INPUT_RE.findall(clean_text):
            rcand = _resolve_tex_input_path(raw_target, current_dir=cur_path.parent, paper_dir=paper_dir)
            if rcand is None or rcand in visited:
                continue
            visited.add(rcand)
            sub_clean = _strip_tex_comments(rcand.read_text(encoding="utf-8"))
            all_unit_docs.append((rcand, sub_clean))
            if numbers_resolved is not None and rcand == numbers_resolved:
                continue
            extra_macros.update(_NEWCMD_RE.findall(sub_clean))
            non_numbers_docs.append((rcand, sub_clean))
            if in_companion:
                companion_docs.append((rcand, sub_clean))
            _visit(rcand, sub_clean, in_companion=in_companion)

    _visit(main_resolved, main_clean, in_companion=False)

    companion_dir = paper_dir / "companion"
    if companion_dir.is_dir():
        for comp_p in sorted(companion_dir.glob("*.tex")):
            rcand = comp_p.resolve()
            if rcand in visited:
                continue
            visited.add(rcand)
            comp_clean = _strip_tex_comments(comp_p.read_text(encoding="utf-8"))
            all_unit_docs.append((rcand, comp_clean))
            if numbers_resolved is not None and rcand == numbers_resolved:
                continue
            extra_macros.update(_NEWCMD_RE.findall(comp_clean))
            non_numbers_docs.append((rcand, comp_clean))
            companion_docs.append((rcand, comp_clean))
            _visit(rcand, comp_clean, in_companion=True)

    if numbers_resolved is not None and numbers_resolved not in visited:
        visited.add(numbers_resolved)
        num_clean = _strip_tex_comments(numbers_resolved.read_text(encoding="utf-8"))
        all_unit_docs.append((numbers_resolved, num_clean))

    return {
        "combined_tex": "\n".join(txt for _, txt in non_numbers_docs),
        "extra_macros": extra_macros,
        "non_numbers_docs": non_numbers_docs,
        "companion_docs": companion_docs,
        "all_unit_docs": all_unit_docs,
    }


def _collect_local_tex_inputs(
    tex_path: Path,
    *,
    paper_dir: Path,
    numbers_tex_path: Optional[Path],
) -> Tuple[str, Set[str]]:
    """Collect target tex + local \\input + companion/*.tex files for citation coverage & extra macro defs."""
    bundle = _collect_local_tex_bundle(
        tex_path,
        paper_dir=paper_dir,
        numbers_tex_path=numbers_tex_path,
    )
    return bundle["combined_tex"], bundle["extra_macros"]


# ---------------------------------------------------------------------------
# Stage 0: Evidence & Macro Manifest
# ---------------------------------------------------------------------------


def build_evidence_manifest(
    artifact_paths: Sequence[Path],
    numbers_tex_path: Optional[Path] = None,
    *,
    repo_root: Path = REPO,
) -> Dict[str, Any]:
    """Build deterministic evidence manifest from RFC-8259 artifacts and optional numbers TeX."""
    artifacts: List[Dict[str, Any]] = []
    for raw_p in artifact_paths:
        p = Path(raw_p)
        if not p.is_absolute():
            p = repo_root / p
        rel = _rel_posix(p, repo_root)
        if not p.is_file():
            artifacts.append(
                {
                    "path": rel,
                    "state": "pending_or_unmeasured",
                    "status": "missing",
                    "sha256_lf": None,
                    "row_count": None,
                    "eval_overlap": None,
                }
            )
            continue
        obj = _load_json_strict(p)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object in artifact {rel}, got {type(obj).__name__}")
        status = str(obj.get("status", "unmeasured"))
        state = "measured" if status == "measured" else "pending_or_unmeasured"
        row_count = obj.get("row_count")
        if row_count is None and isinstance(obj.get("counts"), dict):
            counts = obj["counts"]
            if "lm_rows" in counts or "alg_rows" in counts:
                row_count = int(counts.get("lm_rows", 0)) + int(counts.get("alg_rows", 0))
        artifacts.append(
            {
                "path": rel,
                "state": state,
                "status": status,
                "sha256_lf": _sha256_lf_upper(p),
                "row_count": row_count,
                "eval_overlap": obj.get("eval_overlap"),
            }
        )

    macros, guards = _parse_numbers_tex(numbers_tex_path)
    return {
        "schema": SCHEMA_EVIDENCE,
        "artifacts": artifacts,
        "macros": macros,
        "guards": guards,
        "torch_loaded": "torch" in sys.modules,
    }


# ---------------------------------------------------------------------------
# Stage 1: Outline Blueprint & Validation
# ---------------------------------------------------------------------------


def create_outline_template(
    *,
    stage_slug: str,
    title: str,
    venue_profile: str = "staged_en_offline",
    cutoff_date: str = "2026-12",
    measured_models: Sequence[str] = ("Hermes-3-Llama-3.2-3B",),
    falsified_claims: Sequence[str] = (),
    macro_prefix: str = "stagedPaper",
) -> Dict[str, Any]:
    """Generate a compliant Outline JSON skeleton fusing PaperOrchestra + Jufo/Q1 rules."""
    if venue_profile not in VENUE_PROFILES:
        raise ValueError(f"Unknown venue_profile {venue_profile!r}")
    unlimited_budget = venue_profile == "staged_en_intermediate_unlimited"
    return {
        "schema": SCHEMA_OUTLINE,
        "stage_slug": stage_slug,
        "title": title,
        "venue_profile": venue_profile,
        "max_main_pages": VENUE_PROFILES[venue_profile]["max_main_pages"],
        "cutoff_date": cutoff_date,
        "macro_prefix": macro_prefix,
        "epistemic_scope": {
            "eval_overlap_zero": True,
            "measured_models": list(measured_models),
            "falsified_claims_disclosed": list(falsified_claims),
            "grade_d_isolated": True,
        },
        "plotting_plan": [
            {
                "figure_id": f"{stage_slug}_main_tradeoff",
                "title": "Measured Execution Rate vs. Budget Trade-off",
                "plot_type": "plot",
                "generator_mode": "deterministic_python",
                "script_path": f"scripts/make_{stage_slug}_figures.py",
                "data_artifacts": ["data/results/pending.json"],
                "aspect_ratio": "16:9",
                "objective": "Bar/line comparison generated deterministically from RFC-8259 artifacts.",
            },
            {
                "figure_id": f"{stage_slug}_system_overview",
                "title": "Conceptual System Architecture",
                "plot_type": "diagram",
                "conceptual_only": True,
                "no_fabricated_metrics": True,
                "aspect_ratio": "16:9",
                "objective": "Block diagram illustrating module interfaces with zero numeric claims.",
            },
        ],
        "research_graph": {
            "intro_macro_directions": [
                "Long-context tool-calling fragility under edge KV eviction",
                "Decoupled syntactic grammar vs. semantic execution reliability",
            ],
            "related_work_micro_directions": [
                {
                    "topic": "Attention-based KV eviction policies (StreamingLLM, H2O, SnapKV, Scissorhands)",
                    "evaluated_in_experiments": True,
                    "note": "Direct experimental comparators in ledger.",
                },
                {
                    "topic": "Constrained finite-state decoding & conformal risk monitors (TRACE, CARM)",
                    "evaluated_in_experiments": False,
                    "note": "Concurrent/orthogonal framing unless directly benchmarked.",
                },
            ],
        },
        "sections": [
            {
                "name": "Abstract",
                "required_macros": [f"{macro_prefix}Status", f"{macro_prefix}RowCount"],
                "citation_candidates": [],
                "word_budget": None if unlimited_budget else 220,
            },
            {
                "name": "Introduction",
                "required_macros": [],
                "citation_candidates": [],
                "word_budget": None if unlimited_budget else 650,
            },
            {
                "name": "Related Work",
                "required_macros": [],
                "citation_candidates": [],
                "word_budget": None if unlimited_budget else 600,
            },
            {
                "name": "Methodology",
                "required_macros": [],
                "citation_candidates": [],
                "word_budget": None if unlimited_budget else 1100,
            },
            {
                "name": "Experiments",
                "required_macros": [f"{macro_prefix}Status", f"{macro_prefix}RowCount"],
                "citation_candidates": [],
                "word_budget": None if unlimited_budget else 1400,
            },
            {
                "name": "Limitations and Reproducibility",
                "required_macros": [f"{macro_prefix}Status"],
                "citation_candidates": [],
                "word_budget": None if unlimited_budget else 350,
            },
        ],
    }


def validate_outline_blueprint(outline: Dict[str, Any]) -> List[Dict[str, str]]:
    """Validate an Outline JSON blueprint against structural and scientific-integrity rules."""
    findings: List[Dict[str, str]] = []

    def _add(code: str, detail: str) -> None:
        findings.append({"code": code, "detail": detail})

    if not isinstance(outline, dict):
        _add("OUTLINE_NOT_DICT", "Outline root must be a JSON object")
        return findings

    venue = outline.get("venue_profile")
    if venue not in VENUE_PROFILES:
        _add("INVALID_VENUE_PROFILE", f"venue_profile {venue!r} not in {sorted(VENUE_PROFILES)}")

    cutoff = str(outline.get("cutoff_date", ""))
    if not _YEAR_RE.fullmatch(cutoff):
        _add("INVALID_CUTOFF_DATE", f"cutoff_date {cutoff!r} must match YYYY-MM")

    scope = outline.get("epistemic_scope")
    if not isinstance(scope, dict):
        _add("MISSING_EPISTEMIC_SCOPE", "epistemic_scope dictionary is required")
    else:
        if scope.get("eval_overlap_zero") is not True:
            _add("EVAL_OVERLAP_NOT_ZERO", "epistemic_scope.eval_overlap_zero must strictly be True")
        models = scope.get("measured_models")
        if not isinstance(models, list) or not models:
            _add("MISSING_MEASURED_MODELS", "epistemic_scope.measured_models must be a non-empty list")
        if not isinstance(scope.get("falsified_claims_disclosed"), list):
            _add("MISSING_FALSIFIED_DISCLOSURE", "epistemic_scope.falsified_claims_disclosed must be a list")

    plot_plan = outline.get("plotting_plan")
    if not isinstance(plot_plan, list) or not plot_plan:
        _add("MISSING_PLOTTING_PLAN", "plotting_plan must be a non-empty list")
    else:
        for idx, fig in enumerate(plot_plan):
            if not isinstance(fig, dict):
                _add("INVALID_PLOT_ENTRY", f"plotting_plan[{idx}] must be a dict")
                continue
            fig_id = str(fig.get("figure_id", ""))
            if not fig_id or "figure" in fig_id.lower():
                _add("INVALID_FIGURE_ID", f"figure_id {fig_id!r} must be non-empty and exclude 'figure'")
            ptype = fig.get("plot_type")
            if ptype not in ("plot", "diagram"):
                _add("INVALID_PLOT_TYPE", f"plotting_plan[{idx}].plot_type {ptype!r} must be 'plot' or 'diagram'")
            aspect = fig.get("aspect_ratio")
            if aspect not in VALID_ASPECT_RATIOS:
                _add("INVALID_ASPECT_RATIO", f"plotting_plan[{idx}].aspect_ratio {aspect!r} unsupported")
            if ptype == "plot":
                if fig.get("generator_mode") != "deterministic_python":
                    _add("PLOT_REQUIRES_DETERMINISTIC_PYTHON", f"plot {fig_id!r} must set generator_mode='deterministic_python'")
                script_p = str(fig.get("script_path", ""))
                if not script_p.endswith(".py"):
                    _add("PLOT_MISSING_SCRIPT", f"plot {fig_id!r} requires a non-empty .py script_path")
                arts = fig.get("data_artifacts")
                if not isinstance(arts, list) or not arts:
                    _add("PLOT_MISSING_ARTIFACTS", f"plot {fig_id!r} requires non-empty data_artifacts")
            elif ptype == "diagram":
                if fig.get("conceptual_only") is not True or fig.get("no_fabricated_metrics") is not True:
                    _add("DIAGRAM_UNBOUNDED_METRICS", f"diagram {fig_id!r} must set conceptual_only=True and no_fabricated_metrics=True")

    rgraph = outline.get("research_graph")
    if not isinstance(rgraph, dict):
        _add("MISSING_RESEARCH_GRAPH", "research_graph dict is required")
    else:
        intro_dirs = rgraph.get("intro_macro_directions")
        rw_dirs = rgraph.get("related_work_micro_directions")
        if not isinstance(intro_dirs, list) or not intro_dirs:
            _add("MISSING_INTRO_DIRECTIONS", "research_graph.intro_macro_directions must be non-empty")
        if not isinstance(rw_dirs, list) or not rw_dirs:
            _add("MISSING_RW_DIRECTIONS", "research_graph.related_work_micro_directions must be non-empty")
        if isinstance(intro_dirs, list) and isinstance(rw_dirs, list):
            intro_norm = {
                (d.get("topic", "") if isinstance(d, dict) else str(d)).strip().lower()
                for d in intro_dirs
            }
            for idx, item in enumerate(rw_dirs):
                if isinstance(item, dict):
                    topic = str(item.get("topic", "")).strip().lower()
                    if not isinstance(item.get("evaluated_in_experiments"), bool):
                        _add("RW_MISSING_EVAL_FLAG", f"related_work_micro_directions[{idx}] requires bool evaluated_in_experiments")
                else:
                    topic = str(item).strip().lower()
                    _add("RW_ITEM_NOT_DICT", f"related_work_micro_directions[{idx}] must be a dict with evaluated_in_experiments")
                if topic and topic in intro_norm:
                    _add("RESEARCH_GRAPH_OVERLAP", f"Intro and Related Work directions overlap on {topic!r}")

    sections = outline.get("sections")
    if not isinstance(sections, list) or not sections:
        _add("MISSING_SECTIONS", "outline.sections must be a non-empty list")
    else:
        for idx, sec in enumerate(sections):
            if not isinstance(sec, dict):
                _add("INVALID_SECTION", f"sections[{idx}] must be a dict")
                continue
            if not str(sec.get("name", "")).strip():
                _add("MISSING_SECTION_NAME", f"sections[{idx}] missing name")
            if not isinstance(sec.get("required_macros"), list):
                _add("MISSING_REQUIRED_MACROS", f"sections[{idx}] missing list required_macros")
            if not isinstance(sec.get("citation_candidates"), list):
                _add("MISSING_CITATION_CANDIDATES", f"sections[{idx}] missing list citation_candidates")
            wb = sec.get("word_budget")
            if venue == "staged_en_intermediate_unlimited":
                if wb is not None and (not isinstance(wb, (int, float)) or isinstance(wb, bool) or wb <= 0):
                    _add("INVALID_WORD_BUDGET", f"sections[{idx}].word_budget must be None or > 0 for unlimited profile")
            else:
                if not isinstance(wb, (int, float)) or isinstance(wb, bool) or wb <= 0:
                    _add("INVALID_WORD_BUDGET", f"sections[{idx}].word_budget must be > 0")

    return findings


def create_outline_preflight(
    *,
    stage_slug: str,
    venue_profile: str = "staged_en_intermediate_unlimited",
    cutoff_date: str = "2026-12",
    falsified_claims: Sequence[str] = (),
) -> Dict[str, Any]:
    """Build STORM/PaperQA2/Co-Scientist pre-writing preflight artifact."""
    if venue_profile not in VENUE_PROFILES:
        raise ValueError(f"Unknown venue_profile {venue_profile!r}")
    if not _YEAR_RE.fullmatch(cutoff_date):
        raise ValueError(f"Invalid cutoff_date {cutoff_date!r}")
    contradiction_log: List[Dict[str, str]] = [
        {
            "citation_key": "local_falsification_baseline",
            "claim_summary": "Pre-registered falsified claims must remain explicitly disclosed against literature expectations.",
            "empirical_contradiction_or_gap": (
                "; ".join(str(c) for c in falsified_claims)
                if falsified_claims
                else "Track any negative transfer, saturation, or unconstrained worst-decile gaps explicitly."
            ),
            "falsification_register_ref": "docs/FALSIFICATION_REGISTER.md",
        }
    ]
    return {
        "schema": SCHEMA_PREFLIGHT,
        "stage_slug": stage_slug,
        "venue_profile": venue_profile,
        "cutoff_date": cutoff_date,
        "multi_perspective_questions": {
            "reviewer": [
                "Which unverified baseline assumptions or missing negative controls could invalidate the central claim?"
            ],
            "theorist": [
                "Which finite-sample or IEEE-754 preconditions separate machine-checked guarantees from heuristic bounds?"
            ],
            "systems_engineer": [
                "What are the measured latency, VRAM, and worst-decile failure modes under realistic edge budgets?"
            ],
            "reproducibility_auditor": [
                "Are every empirical rate, CI, and ablation table row bound to RFC-8259 artifacts with eval_overlap == 0?"
            ],
        },
        "literature_contradiction_log": contradiction_log,
        "hypothesis_tournament": [
            {
                "hypothesis_id": f"{stage_slug}_primary_hypothesis",
                "statement": "Primary mechanistic hypothesis bound to disk-verified artifacts and explicit failure regimes.",
                "discriminative_falsifiability": "Falsified if unconstrained or certified metric falls below pre-registered gate.",
                "kill_criterion": "Abort or mark falsified if primary metric < gate threshold or eval_overlap != 0.",
                "status": "pending_gpu",
            }
        ],
    }


def validate_outline_preflight(preflight: Dict[str, Any]) -> List[Dict[str, str]]:
    """Validate pre-writing STORM/PaperQA2/Co-Scientist preflight JSON."""
    findings: List[Dict[str, str]] = []

    def _add(code: str, detail: str) -> None:
        findings.append({"code": code, "detail": detail})

    if not isinstance(preflight, dict):
        _add("PREFLIGHT_NOT_DICT", "Preflight root must be a JSON object")
        return findings

    if preflight.get("schema") != SCHEMA_PREFLIGHT:
        _add("PREFLIGHT_INVALID_SCHEMA", f"schema must be {SCHEMA_PREFLIGHT!r}")

    if not str(preflight.get("stage_slug", "")).strip():
        _add("PREFLIGHT_MISSING_STAGE", "stage_slug must be non-empty")

    venue = preflight.get("venue_profile")
    if venue not in VENUE_PROFILES:
        _add("PREFLIGHT_INVALID_VENUE", f"venue_profile {venue!r} not in {sorted(VENUE_PROFILES)}")

    cutoff = str(preflight.get("cutoff_date", ""))
    if not _YEAR_RE.fullmatch(cutoff):
        _add("PREFLIGHT_INVALID_CUTOFF", f"cutoff_date {cutoff!r} must match YYYY-MM")

    mpq = preflight.get("multi_perspective_questions")
    if not isinstance(mpq, dict):
        _add("PREFLIGHT_MISSING_PERSPECTIVES", "multi_perspective_questions dict is required")
    else:
        for role in REQUIRED_PREFLIGHT_PERSPECTIVES:
            qs = mpq.get(role)
            if not isinstance(qs, list) or not qs or not all(isinstance(q, str) and q.strip() for q in qs):
                _add("PREFLIGHT_MISSING_PERSPECTIVE_ROLE", f"multi_perspective_questions[{role!r}] must be a non-empty list of strings")

    clog = preflight.get("literature_contradiction_log")
    if not isinstance(clog, list):
        _add("PREFLIGHT_MISSING_CONTRADICTION_LOG", "literature_contradiction_log must be a list")
    else:
        for idx, item in enumerate(clog):
            if not isinstance(item, dict):
                _add("PREFLIGHT_INVALID_CONTRADICTION_ITEM", f"literature_contradiction_log[{idx}] must be a dict")
                continue
            for req_k in ("citation_key", "claim_summary", "empirical_contradiction_or_gap", "falsification_register_ref"):
                if not str(item.get(req_k, "")).strip():
                    _add("PREFLIGHT_CONTRADICTION_MISSING_FIELD", f"literature_contradiction_log[{idx}] missing {req_k}")
            ref_val = str(item.get("falsification_register_ref", ""))
            if ref_val.strip() and "FALSIFICATION_REGISTER" not in ref_val:
                _add("PREFLIGHT_BAD_FALSIFICATION_REF", f"literature_contradiction_log[{idx}].falsification_register_ref must reference FALSIFICATION_REGISTER.md")

    htour = preflight.get("hypothesis_tournament")
    if not isinstance(htour, list) or not htour:
        _add("PREFLIGHT_MISSING_HYPOTHESES", "hypothesis_tournament must be a non-empty list")
    else:
        for idx, hyp in enumerate(htour):
            if not isinstance(hyp, dict):
                _add("PREFLIGHT_INVALID_HYPOTHESIS", f"hypothesis_tournament[{idx}] must be a dict")
                continue
            for req_k in ("hypothesis_id", "statement", "discriminative_falsifiability", "kill_criterion"):
                if not str(hyp.get(req_k, "")).strip():
                    _add("PREFLIGHT_HYPOTHESIS_MISSING_FIELD", f"hypothesis_tournament[{idx}] missing {req_k}")
            status = hyp.get("status")
            if status not in VALID_HYPOTHESIS_STATUSES:
                _add("PREFLIGHT_INVALID_HYPOTHESIS_STATUS", f"hypothesis_tournament[{idx}].status {status!r} invalid")

    return findings


# ---------------------------------------------------------------------------
# Stage 2a: Offline-First BibTeX & Citation Bank
# ---------------------------------------------------------------------------


def _parse_bib_fields(body: str) -> Dict[str, str]:
    fields: Dict[str, str] = {}
    pos = 0
    n = len(body)
    while pos < n:
        m = re.search(r"([A-Za-z][A-Za-z0-9_-]*)\s*=\s*", body[pos:])
        if not m:
            break
        fname = m.group(1).lower()
        val_start = pos + m.end()
        if val_start >= n:
            break
        ch = body[val_start]
        if ch == "{":
            depth = 0
            j = val_start
            while j < n:
                if body[j] == "{":
                    depth += 1
                elif body[j] == "}":
                    depth -= 1
                    if depth == 0:
                        val = body[val_start + 1 : j]
                        pos = j + 1
                        break
                j += 1
            else:
                val = body[val_start + 1 :]
                pos = n
        elif ch == '"':
            j = val_start + 1
            while j < n and body[j] != '"':
                j += 1
            val = body[val_start + 1 : j]
            pos = j + 1
        else:
            m_bare = re.match(r"([^,\s}]+)", body[val_start:])
            val = m_bare.group(1) if m_bare else ""
            pos = val_start + len(val)
        fields[fname] = re.sub(r"\s+", " ", val).strip()
    return fields


def parse_bib_entries(bib_text: str) -> List[Dict[str, Any]]:
    """Parse BibTeX entries with exact key, line number, fields, and raw text."""
    entries: List[Dict[str, Any]] = []
    n = len(bib_text)
    i = 0
    while i < n:
        m = re.search(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", bib_text[i:])
        if not m:
            break
        start = i + m.start()
        entry_type = m.group(1).lower()
        key = m.group(2).strip()
        line_no = bib_text.count("\n", 0, start) + 1
        open_brace = bib_text.find("{", i + m.start())
        depth = 0
        j = open_brace
        while j < n:
            c = bib_text[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    j += 1
                    break
            j += 1
        raw = bib_text[start:j]
        body_start = i + m.end()
        body = bib_text[body_start : max(body_start, j - 1)]
        entries.append(
            {
                "entry_type": entry_type,
                "key": key,
                "line": line_no,
                "fields": _parse_bib_fields(body),
                "raw": raw,
            }
        )
        i = max(j, i + m.end())
    return entries


def build_local_citation_bank(
    bib_paths: Sequence[Path],
    *,
    cutoff_date: str = "2026-12",
    evaluated_keys: Sequence[str] = (),
    p0_keys: Sequence[str] = (),
    repo_root: Path = REPO,
) -> Dict[str, Any]:
    """Harvest deduplicated verified local .bib files into a PaperOrchestra citation map."""
    if not _YEAR_RE.fullmatch(cutoff_date):
        raise ValueError(f"Invalid cutoff_date {cutoff_date!r}")
    cutoff_year = int(cutoff_date.split("-", 1)[0])
    eval_set = set(evaluated_keys)
    p0_set = set(p0_keys) | eval_set
    bank: Dict[str, Dict[str, Any]] = {}
    sources: List[str] = []

    for bp in bib_paths:
        p = Path(bp)
        if not p.is_absolute():
            p = repo_root / p
        if not p.is_file():
            continue
        rel = _rel_posix(p, repo_root)
        sources.append(rel)
        for ent in parse_bib_entries(p.read_text(encoding="utf-8")):
            key = ent["key"]
            if key in bank:
                continue
            fields = ent["fields"]
            year_raw = re.sub(r"[^0-9]", "", fields.get("year", ""))
            year_val = int(year_raw) if len(year_raw) == 4 else None
            rel_cut = "prior" if (year_val is not None and year_val <= cutoff_year) else "concurrent"
            if year_val is None:
                rel_cut = "unknown"
            venue = fields.get("booktitle") or fields.get("journal") or fields.get("note") or ""
            bank[key] = {
                "key": key,
                "title": fields.get("title", ""),
                "author": fields.get("author", ""),
                "year": year_val,
                "venue": venue,
                "eprint": fields.get("eprint", ""),
                "source_bib": rel,
                "priority": "P0" if key in p0_set else "P1",
                "cutoff_relation": rel_cut,
                "evaluated_in_experiments": key in eval_set,
                "epistemic_tag": "[L-B]",
            }
    return {
        "schema": SCHEMA_CITATION_MAP,
        "cutoff_date": cutoff_date,
        "sources": sources,
        "count": len(bank),
        "entries": bank,
    }


def extract_cited_keys(tex_text: str) -> Set[str]:
    clean = _strip_tex_comments(tex_text)
    cited: Set[str] = set()
    for grp in _CITE_RE.findall(clean):
        for part in grp.split(","):
            k = part.strip()
            if k:
                cited.add(k)
    return cited


def audit_bibtex_and_citations(
    tex_text: str,
    bib_text: str,
    citation_map: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    """Verify 0 duplicate keys, 0 unused keys, 0 undefined \\cite, 0 year=2027/and others, P0 coverage."""
    findings: List[Dict[str, str]] = []
    entries = parse_bib_entries(bib_text)
    seen: Set[str] = set()
    bib_keys: Set[str] = set()
    for ent in entries:
        key = ent["key"]
        if key in seen:
            findings.append({"code": "BIB_DUPLICATE_KEY", "detail": f"Duplicate BibTeX key {key!r} at line {ent['line']}"})
        seen.add(key)
        bib_keys.add(key)

    if re.search(r"\band\s+others\b", bib_text, re.IGNORECASE):
        findings.append({"code": "BIB_AND_OTHERS", "detail": "BibTeX contains forbidden 'and others' truncation"})
    if re.search(r"\byear\s*=\s*\{?2027\}?", bib_text, re.IGNORECASE):
        findings.append({"code": "BIB_FORBIDDEN_YEAR_2027", "detail": "BibTeX contains forbidden future year 2027"})

    cited = extract_cited_keys(tex_text)
    unused = sorted(bib_keys - cited)
    if unused:
        findings.append({"code": "BIB_UNUSED_KEYS", "detail": f"Unused BibTeX keys: {unused}"})
    undefined = sorted(cited - bib_keys)
    if undefined:
        findings.append({"code": "TEX_UNDEFINED_CITE", "detail": f"Undefined \\cite keys in TeX: {undefined}"})

    if citation_map is not None:
        map_entries = citation_map.get("entries", citation_map) if isinstance(citation_map, dict) else {}
        if isinstance(map_entries, dict):
            missing_p0 = sorted(
                k for k in bib_keys
                if isinstance(map_entries.get(k), dict)
                and map_entries[k].get("priority") == "P0"
                and k not in cited
            )
            if missing_p0:
                findings.append({"code": "MISSING_P0_CITATIONS", "detail": f"Required P0 keys omitted from TeX: {missing_p0}"})

    return findings


# ---------------------------------------------------------------------------
# Stage 2b & 3: Figure Layout & Macro-Locked TeX Audit
# ---------------------------------------------------------------------------


def audit_figures_in_tex(tex_text: str) -> List[Dict[str, str]]:
    """Audit relative scaling and pre-Conclusion placement of figures/tables."""
    clean = _strip_tex_comments(tex_text)
    findings: List[Dict[str, str]] = []

    for m in _INCGRAPHICS_RE.finditer(clean):
        opts = m.group(1) or ""
        target = m.group(2).strip()
        has_abs_w = bool(re.search(r"\bwidth\s*=\s*\d+(?:\.\d+)?\s*(?:cm|mm|in|pt|em|px)\b", opts))
        has_abs_h = bool(re.search(r"\bheight\s*=\s*\d+(?:\.\d+)?\s*(?:cm|mm|in|pt|em|px)\b", opts))
        if has_abs_w and has_abs_h:
            findings.append(
                {
                    "code": "FIG_DISTORTED_ABS_BOX",
                    "detail": f"\\includegraphics{{{target}}} sets fixed width AND fixed height (distorts aspect ratio)",
                }
            )

    m_conc = _CONCLUSION_HEADING_RE.search(clean)
    if m_conc:
        tail_start = m_conc.end()
        tail_end = len(clean)
        for boundary_re in (r"\\bibliography\{", r"\\appendix\b", r"\\end\{document\}"):
            mb = re.search(boundary_re, clean[tail_start:])
            if mb:
                tail_end = min(tail_end, tail_start + mb.start())
        after_conc = clean[tail_start:tail_end]
        if re.search(r"\\begin\{(?:figure|table)\*?\}", after_conc):
            findings.append(
                {
                    "code": "FLOAT_AFTER_CONCLUSION",
                    "detail": "Found figure/table environment between Conclusion and References/Appendix",
                }
            )
    return findings


def _find_tabular_hardcoded_numbers(clean_tex: str) -> List[Dict[str, str]]:
    findings: List[Dict[str, str]] = []
    for t_idx, block in enumerate(_TEX_TABULAR_RE.findall(clean_tex), start=1):
        for raw_row in re.split(r"\\\\(?:\[[^\]]*\])?", block):
            row = raw_row.strip()
            if not row:
                continue
            for raw_cell in row.split("&"):
                cell = re.sub(r"\\(?:toprule|midrule|bottomrule|hline|cline\{[^}]*\}|newline|scriptsize|tiny|footnotesize)\b", " ", raw_cell).strip()
                if not cell:
                    continue
                for m_pct in _BARE_FLOAT_PCT_RE.finditer(cell):
                    num = m_pct.group(1)
                    if num in ("95.0", "99.0"):
                        continue
                    findings.append(
                        {
                            "code": "HARDCODED_TABLE_NUMBER",
                            "detail": f"tabular[{t_idx}] contains bare floating percentage {m_pct.group(0)!r}",
                        }
                    )
                unwrapped = re.sub(r"\\(?:textbf|emph|texttt|mathrm)\{([^{}]*)\}", r"\1", cell).strip()
                if "\\" not in unwrapped.replace("\\%", "") and _STANDALONE_METRIC_CELL_RE.fullmatch(unwrapped):
                    findings.append(
                        {
                            "code": "HARDCODED_TABLE_NUMBER",
                            "detail": f"tabular[{t_idx}] contains unmacroed metric cell {unwrapped!r}",
                        }
                    )
    return findings


def _parse_macro_values(numbers_tex_path: Optional[Path]) -> Dict[str, str]:
    if numbers_tex_path is None or not numbers_tex_path.is_file():
        return {}
    clean = _strip_tex_comments(numbers_tex_path.read_text(encoding="utf-8"))
    vals: Dict[str, str] = {}
    for m in re.finditer(
        r"\\(?:newcommand|renewcommand|providecommand)\*?\{\\([A-Za-z]+)\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",
        clean,
    ):
        vals[m.group(1)] = m.group(2).strip()
    return vals


def _extract_latex_command_arg(text: str, cmd_name: str) -> str:
    m = re.search(rf"\\{re.escape(cmd_name)}\*?(?:\[[^\]]*\])?\s*\{{", text)
    if not m:
        return ""
    start = m.end()
    depth = 1
    i = start
    n = len(text)
    while i < n and depth > 0:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
        i += 1
    return text[start:]


def _iter_tex_sentence_units(clean_tex: str) -> List[Tuple[int, str]]:
    """Split LaTeX text into sentence/caption/row units paired with 1-based start line numbers."""
    units: List[Tuple[int, str]] = []
    lines = clean_tex.splitlines()
    buf: List[str] = []
    start_line = 1

    def _flush() -> None:
        if not buf:
            return
        para = " ".join(s.strip() for s in buf if s.strip())
        buf.clear()
        if not para:
            return
        # Split sentences while preserving LaTeX abbreviations like vs.\ or e.g.\
        parts = re.split(r"(?<!\bvs)(?<!\be\.g)(?<!\bi\.e)(?<!\bal)(?<=[a-z0-9\}\)\$])\.\s+(?=[A-Z\\$])", para)
        for p in parts:
            ps = p.strip()
            if ps:
                units.append((start_line, ps))

    for lineno, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            _flush()
            continue
        if stripped.startswith(("\\item", "\\caption", "\\section", "\\subsection", "\\paragraph")) or "\\\\" in stripped:
            _flush()
            start_line = lineno
            buf.append(stripped)
            if "\\\\" in stripped:
                _flush()
            continue
        if not buf:
            start_line = lineno
        buf.append(stripped)
    _flush()
    return units


_S8_TABLE_BLOCK_RE = re.compile(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", re.DOTALL)
_S8_SECTION_SPLIT_RE = re.compile(r"\\((?:sub){0,2}section)\*?\{([^}]*)\}")
_S8_Y_EXEC_RE = re.compile(r"(?:Y_\{(?:\\mathrm\{)?exec\}?\}|\\texttt\{y\\?_exec\}|\by_exec\b)(?!_exact)")
_S8_BITS_PREFILL_RE = re.compile(r"bits\s*/\s*prefill|bits\s+per\s+prefill", re.IGNORECASE)

_ALIGNMENT_ENVIRONMENTS: Set[str] = {
    "tabular",
    "tabular*",
    "tabularx",
    "longtable",
    "array",
    "align",
    "align*",
    "aligned",
    "split",
    "cases",
    "matrix",
    "bmatrix",
    "pmatrix",
    "gather",
    "gather*",
    "eqnarray",
    "eqnarray*",
    "flalign",
    "flalign*",
    "alignat",
    "alignat*",
    "vmatrix",
    "Vmatrix",
    "Bmatrix",
    "smallmatrix",
}
_AMP_TOKEN_RE = re.compile(r"\\begin\{([^}]+)\}|\\end\{([^}]+)\}|&")
_NEWCMD_STRICT_RE = re.compile(
    r"\\(?:newcommand|DeclareRobustCommand)\*?\s*(?:\{\\([A-Za-z@]+)\}|\\([A-Za-z@]+)(?=[\s\[\{]))"
)
_S8_AUC_DISQUALIFIER_RE = re.compile(
    r"(?:insufficient(?:\\?_|\s+)pos(?:\\?_|\s+)n(?:\\?_|\s+)lt(?:\\?_|\s+)5"
    r"|\b(?:invalid|quarantined|non-claim|non\s+claim|retired|deprecated|purged|withdrawn|cherry-picked|spurious|not\s+valid|do\s+not\s+use|disqualified|excluded|non-headline|unreliable)\b)",
    re.IGNORECASE,
)
_S8_AUC_MENTION_RE = re.compile(
    r"(?:\b(?:ROC|PR)[\s~-]+AUC\b|\bAUROC\b|\\mathrm\{AUC\}|\bAUC\b|\\sEight[A-Za-z]*Auc\b)",
    re.IGNORECASE,
)
_S8_SMALL_N_FAIL_RE = re.compile(
    r"(?:n(?:\\?_|\s*_\s*\{?(?:\\mathrm\{|\\text\{)?)\s*(?:fail|pos)(?:\s*\})*\s*(?:=|\\approx|\\le)\s*([0-4])(?![0-9.])"
    r"|\bfail(?:\\?_)?(?:Y|L5)\s*=\s*([0-4])(?![0-9.])"
    r"|(?<![0-9.])([0-4])\s*/\s*\d+\s*(?:fail(?:ure)?s?|positives?)\b"
    r"|\b([0-4])\s+failures?\b)",
    re.IGNORECASE,
)
_S8_TITLE_ABSTRACT_JARGON_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("Wave_E1_E2", re.compile(r"\bWave[\s~]*E[12]\b", re.IGNORECASE)),
    ("M7", re.compile(r"\bM7\b")),
    ("L655", re.compile(r"\bL655\b")),
    ("P1_1a", re.compile(r"\bP1[-–—]1a\b", re.IGNORECASE)),
    ("M13_v3", re.compile(r"\bM13[\s~]*v3\b", re.IGNORECASE)),
    ("v4_k3", re.compile(r"\bv4\\?_k3\b", re.IGNORECASE)),
    ("uc_off", re.compile(r"\buc\\?_off\b", re.IGNORECASE)),
    ("y_exec_ge_0_90", re.compile(r"\by\\?_exec\\?_ge\\?_0\\?_90\b", re.IGNORECASE)),
    ("tight_r2", re.compile(r"\btight\\?_r2\b", re.IGNORECASE)),
    ("e3_joint", re.compile(r"\be3\\?_joint\b", re.IGNORECASE)),
    ("M2_dot", re.compile(r"\bM2\.[123]\b")),
    ("Lane_L", re.compile(r"\bLane[-–—]L\b", re.IGNORECASE)),
)


def _blank_preserving_newlines(s: str) -> str:
    return "".join("\n" if ch == "\n" else " " for ch in s)


def _mask_verbatim_and_urls(clean_tex: str, *, mask_urls: bool = True) -> str:
    """Mask verbatim blocks, \\verb, and optionally \\url/\\nolinkurl/\\href URLs while preserving newlines."""
    masked = re.sub(
        r"\\begin\{verbatim\*?\}.*?\\end\{verbatim\*?\}",
        lambda m: _blank_preserving_newlines(m.group(0)),
        clean_tex,
        flags=re.DOTALL,
    )
    masked = re.sub(
        r"\\verb\*?(.)([^\n]*?)\1",
        lambda m: _blank_preserving_newlines(m.group(0)),
        masked,
    )
    if not mask_urls:
        return masked

    url_cmd_re = re.compile(r"\\(?:url|nolinkurl|href)\s*\{")
    out: List[str] = []
    pos = 0
    n = len(masked)
    while pos < n:
        m = url_cmd_re.search(masked, pos)
        if not m:
            out.append(masked[pos:])
            break
        out.append(masked[pos : m.start()])
        out.append(_blank_preserving_newlines(masked[m.start() : m.end()]))
        depth = 1
        j = m.end()
        while j < n and depth > 0:
            ch = masked[j]
            if ch == "\\" and j + 1 < n:
                out.append(_blank_preserving_newlines(masked[j : j + 2]))
                j += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            out.append("\n" if ch == "\n" else " ")
            j += 1
        pos = j
    return "".join(out)


def _audit_bare_ampersands(clean_tex: str, *, source_label: str = "") -> List[Dict[str, str]]:
    """Rule (a): Detect bare unescaped & outside tabular/array/align/matrix/cases environments."""
    masked = _mask_verbatim_and_urls(clean_tex, mask_urls=True)
    findings: List[Dict[str, str]] = []
    env_stack: List[str] = []
    prefix = f"{source_label} " if source_label else ""
    for lineno, line in enumerate(masked.splitlines(), start=1):
        for m in _AMP_TOKEN_RE.finditer(line):
            if m.group(1):
                env_stack.append(m.group(1).strip())
            elif m.group(2):
                end_env = m.group(2).strip()
                if env_stack and env_stack[-1] == end_env:
                    env_stack.pop()
                elif end_env in env_stack:
                    while env_stack and env_stack.pop() != end_env:
                        pass
            else:
                idx = m.start()
                bs = 0
                j = idx - 1
                while j >= 0 and line[j] == "\\":
                    bs += 1
                    j -= 1
                if (bs % 2) == 1:
                    continue
                if not any(env in _ALIGNMENT_ENVIRONMENTS for env in env_stack):
                    findings.append(
                        {
                            "code": "S8_BARE_AMPERSAND",
                            "detail": (
                                f"{prefix}Line {lineno}: bare unescaped '&' outside tabular/alignment environment: "
                                f"{line.strip()[:120]!r}"
                            ),
                        }
                    )
    return findings


def _audit_duplicate_newcommand_defs(
    unit_files: Sequence[Tuple[Path, str]],
    *,
    repo_root: Optional[Path] = None,
) -> List[Dict[str, str]]:
    """Rule (b): Detect duplicate \\newcommand / \\DeclareRobustCommand definitions across deduplicated files."""
    seen_defs: Dict[str, List[str]] = {}
    for fpath, clean_text in unit_files:
        masked = _mask_verbatim_and_urls(clean_text, mask_urls=False)
        label = _rel_posix(fpath, repo_root) if repo_root is not None else fpath.name
        for m in _NEWCMD_STRICT_RE.finditer(masked):
            name = m.group(1) or m.group(2)
            if not name:
                continue
            lineno = masked.count("\n", 0, m.start()) + 1
            seen_defs.setdefault(name, []).append(f"{label}:{lineno}")
    findings: List[Dict[str, str]] = []
    for name in sorted(seen_defs):
        locs = seen_defs[name]
        if len(locs) > 1:
            findings.append(
                {
                    "code": "S8_DUPLICATE_NEWCOMMAND",
                    "detail": (
                        f"Duplicate \\newcommand/\\DeclareRobustCommand definition for \\{name} "
                        f"({len(locs)} occurrences: {', '.join(locs)})"
                    ),
                }
            )
    return findings


def _audit_s8_small_pos_roc_auc(
    clean_tex: str,
    *,
    macro_values: Optional[Dict[str, str]] = None,
    source_label: str = "",
) -> List[Dict[str, str]]:
    """Rule (c): Detect 0.9831 / \\sEightRTwoHermesFiveOneTwoEtaAuc or n_fail < 5 ROC-AUC claims."""
    findings: List[Dict[str, str]] = []
    mvals = macro_values or {}
    prefix = f"{source_label} " if source_label else ""
    banned_auc_macros: Set[str] = {"sEightRTwoHermesFiveOneTwoEtaAuc"}
    small_fail_macros: Set[str] = set()
    for mname, mval in mvals.items():
        if re.search(r"(?<![0-9.])0\.9831(?![0-9])", mval):
            banned_auc_macros.add(mname)
        if re.search(r"(?:NFail|FailCount|FailY|FailLFive)$", mname) and re.fullmatch(r"[0-4]", mval.strip()):
            small_fail_macros.add(mname)

    banned_macro_re = re.compile(
        r"\\(" + "|".join(re.escape(k) for k in sorted(banned_auc_macros)) + r")\b"
    )
    small_fail_macro_re = (
        re.compile(r"\\(" + "|".join(re.escape(k) for k in sorted(small_fail_macros)) + r")\b")
        if small_fail_macros
        else None
    )

    for lineno, unit in _iter_tex_sentence_units(clean_tex):
        if _S8_AUC_DISQUALIFIER_RE.search(unit):
            continue
        has_09831 = bool(re.search(r"(?<![0-9.])0\.9831(?![0-9])", unit))
        m_banned = banned_macro_re.search(unit)
        if has_09831 or m_banned:
            findings.append(
                {
                    "code": "S8_SMALL_POS_ROC_AUC_CLAIM",
                    "detail": (
                        f"{prefix}Line ~{lineno}: unqualified small-positive (n_fail=1) ROC-AUC 0.9831 claim "
                        f"({m_banned.group(0) if m_banned else '0.9831'}): {unit[:140]!r}"
                    ),
                }
            )
            continue
        has_auc = bool(_S8_AUC_MENTION_RE.search(unit))
        has_small_n = bool(_S8_SMALL_N_FAIL_RE.search(unit)) or (
            small_fail_macro_re is not None and bool(small_fail_macro_re.search(unit))
        )
        if has_auc and has_small_n:
            findings.append(
                {
                    "code": "S8_SMALL_POS_ROC_AUC_CLAIM",
                    "detail": (
                        f"{prefix}Line ~{lineno}: unqualified ROC-AUC claim paired with n_fail < 5: "
                        f"{unit[:140]!r}"
                    ),
                }
            )

    # Also check tabular blocks where AUC and n_fail sit in separate columns of the same row
    for t_idx, block in enumerate(_TEX_TABULAR_RE.findall(clean_tex), start=1):
        rows = [r.strip() for r in re.split(r"\\\\(?:\[[^\]]*\])?", block) if r.strip()]
        if len(rows) < 2:
            continue
        header_cells = [c.strip() for c in re.split(r"(?<!\\)&", rows[0])]
        auc_cols = [
            idx
            for idx, hdr in enumerate(header_cells)
            if _S8_AUC_MENTION_RE.search(hdr)
        ]
        nfail_cols = [
            idx
            for idx, hdr in enumerate(header_cells)
            if re.search(r"(?:n(?:\\?_|\s*_\s*\{?(?:\\mathrm\{|\\text\{)?)\s*(?:fail|pos)|^\s*fail(?:s|\s*count)?\s*$)", hdr, re.IGNORECASE)
        ]
        if not auc_cols or not nfail_cols:
            continue
        for r_idx, row in enumerate(rows[1:], start=2):
            if _S8_AUC_DISQUALIFIER_RE.search(row):
                continue
            cells = [c.strip() for c in re.split(r"(?<!\\)&", row)]
            has_small_fail_cell = False
            for ci in nfail_cols:
                if ci >= len(cells):
                    continue
                cell_txt = re.sub(r"\\(?:textbf|emph|texttt|mathrm|text)\{([^{}]*)\}", r"\1", cells[ci]).strip()
                cell_txt = cell_txt.replace("$", "").strip()
                if re.fullmatch(r"[0-4](?:\s*/\s*\d+)?", cell_txt):
                    has_small_fail_cell = True
                    break
                if small_fail_macro_re is not None and small_fail_macro_re.search(cells[ci]):
                    has_small_fail_cell = True
                    break
            if not has_small_fail_cell:
                continue
            for ai in auc_cols:
                if ai >= len(cells):
                    continue
                acell = cells[ai]
                if re.search(r"(?:\bn/a\b|--+|---+|\\text\{--\}|insufficient)", acell, re.IGNORECASE):
                    continue
                if re.search(r"\d+\.\d+", acell) or re.search(r"\\sEight[A-Za-z]+", acell):
                    findings.append(
                        {
                            "code": "S8_SMALL_POS_ROC_AUC_CLAIM",
                            "detail": (
                                f"{prefix}tabular[{t_idx}] row {r_idx}: unqualified ROC-AUC cell {acell!r} "
                                f"paired with n_fail < 5"
                            ),
                        }
                    )
                    break
    return findings


def _count_latex_abstract_words(abstract_tex: str) -> int:
    s = _strip_tex_comments(abstract_tex)
    s = re.sub(r"\\cite(?:[a-zA-Z]*)\*?(?:\[[^\]]*\]){0,2}\{[^}]*\}", " ", s)
    s = re.sub(r"\\(?:ref|eqref|pageref|autoref)\*?\{[^}]*\}", " 1 ", s)
    s = re.sub(r"\\(?:sEight|demoPaper|vFour|sFour|stagedPaper)[A-Za-z]+\s*(?:\{\s*\})?", " VAL ", s)
    for _ in range(4):
        s = re.sub(
            r"\\(?:texttt|textbf|textit|emph|mathrm|mathbf|mathit|text|mbox|underline|nolinkurl|url)\{([^{}]*)\}",
            r" \1 ",
            s,
        )
    s = s.replace("~", " ").replace("\\\\", " ").replace("\\,", " ").replace("\\;", " ").replace("\\:", " ")
    s = s.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_")
    s = s.replace("---", " ").replace("--", " ")
    s = re.sub(r"\\[A-Za-z@]+\*?", " ", s)
    s = re.sub(r"[${}\[\]()]+", " ", s)
    words = [tok for tok in s.split() if re.search(r"[A-Za-z0-9]", tok)]
    return len(words)


def _audit_s8_title_abstract(clean_tex: str) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Rule (d): Abstract word count (<=200 target warn, <=220 hard limit) & Title/Abstract jargon guard."""
    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []

    title_text = _extract_latex_command_arg(clean_tex, "title")
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", clean_tex, re.DOTALL)
    abstract_text = m_abs.group(1) if m_abs else ""

    if m_abs is not None:
        wcount = _count_latex_abstract_words(abstract_text)
        if wcount > 220:
            errors.append(
                {
                    "code": "S8_ABSTRACT_WORD_LIMIT_EXCEEDED",
                    "detail": f"Abstract has {wcount} words, exceeding hard limit of 220 words (target <= 200).",
                }
            )
        elif wcount > 200:
            warnings.append(
                {
                    "code": "S8_ABSTRACT_WORD_LIMIT_WARN",
                    "detail": f"Abstract has {wcount} words, exceeding target of 200 words (hard limit 220).",
                }
            )

    for scope_name, scope_text in (("title", title_text), ("abstract", abstract_text)):
        if not scope_text:
            continue
        for jtag, jpat in _S8_TITLE_ABSTRACT_JARGON_PATTERNS:
            m = jpat.search(scope_text)
            if m:
                errors.append(
                    {
                        "code": "S8_TITLE_ABSTRACT_JARGON",
                        "detail": f"Banned internal ticket/run jargon {m.group(0)!r} ({jtag}) in {scope_name}.",
                    }
                )

    return errors, warnings


_MARKDOWN_BOLD_RE = re.compile(r"(?<![\^\{*])\*\*(?=\S)(?!\*)([^\n]*?\S)\*\*(?!\*)")


def _audit_markdown_bold(clean_tex: str, *, source_label: str = "") -> List[Dict[str, str]]:
    """Rule (e): Detect raw Markdown bold markers (**...**) outside verbatim/url/nolinkurl/comments."""
    masked = _mask_verbatim_and_urls(clean_tex, mask_urls=True)
    findings: List[Dict[str, str]] = []
    prefix = f"{source_label} " if source_label else ""
    for lineno, line in enumerate(masked.splitlines(), start=1):
        for m in _MARKDOWN_BOLD_RE.finditer(line):
            findings.append(
                {
                    "code": "S8_MARKDOWN_BOLD",
                    "detail": (
                        f"{prefix}Line {lineno}: raw Markdown bold marker found in TeX prose "
                        f"(use \\textbf{{...}}): {m.group(0)[:120]!r}"
                    ),
                }
            )
    return findings


def audit_s8_consistency_in_tex(
    clean_tex: str,
    *,
    macro_values: Optional[Dict[str, str]] = None,
) -> List[Dict[str, str]]:
    """Run S8-specific anti-recurrence consistency lints (pure stdlib, CPU-only)."""
    findings: List[Dict[str, str]] = []
    mvals = macro_values or {}
    units = _iter_tex_sentence_units(clean_tex)

    # 1a. Section-vs-section R2 eta_omit_ub_p90 de-saturation contradiction check
    r2_eta_macros = re.findall(r"\\(sEightRTwo[A-Za-z]*EtaPninety)\b", clean_tex)
    r2_has_desat_val = False
    for mname in r2_eta_macros:
        if mname in mvals:
            try:
                if float(mvals[mname]) < 0.5:
                    r2_has_desat_val = True
                    break
            except ValueError:
                pass
        else:
            r2_has_desat_val = True
            break
    has_r2_desat = r2_has_desat_val or bool(re.search(r"\bde-?saturat", clean_tex, re.IGNORECASE))

    if has_r2_desat:
        for lineno, unit in units:
            mentions_sat = bool(re.search(r"(?:saturat|remains\s+saturated)", unit, re.IGNORECASE))
            mentions_one = bool(re.search(r"(?:(?<![0-9.])1\.00(?![0-9])|\\sEight(?:EOne|MSeven)[A-Za-z]*EtaPninety\b)", unit))
            if not (mentions_sat and mentions_one):
                continue
            is_desat_transition = bool(
                re.search(
                    r"(?:\bde-?saturat|\bfrom\s+(?:\$?1\.00\$?|\\sEightEOne[A-Za-z]*EtaPninety)\b"
                    r"|resolved\s+in\s+R2|R2\s+(?:remediat|tighten|reduc))",
                    unit,
                    re.IGNORECASE,
                )
            )
            if is_desat_transition:
                continue
            has_legacy_scope = bool(
                re.search(
                    r"(?:legacy|Wave[\s~]+E1|\bE1\b|\bR1\b|pre-?R2|before\s+R2|prior\s+to\s+R2|unremediated|v5\.1|\bM7\b|Burst)",
                    unit,
                    re.IGNORECASE,
                )
            )
            has_global_ongoing = bool(
                re.search(
                    r"(?:remains\s+saturated|still\s+saturated|across\s+all\s+runs|open\s+bottlenecks?[^.\n]{0,350}saturat)",
                    unit,
                    re.IGNORECASE,
                )
            )
            if (not has_legacy_scope) or has_global_ongoing:
                findings.append(
                    {
                        "code": "S8_CONTRADICTION_ETA_SATURATION",
                        "detail": (
                            f"Line ~{lineno}: unscoped eta_omit_ub_p90=1.00 saturation claim conflicts with R2 de-saturation: "
                            f"{unit[:140]!r}"
                        ),
                    }
                )

    # 1b. Native tool-role / <tool_response> 0.00% benign allow / 100% FBR conflation check
    for lineno, unit in units:
        mentions_native_diag = bool(
            re.search(
                r"(?:native\s+tool-?role|native\\?_tool\\?_role|ban\\?_tool\\?_response|\\sEightTierBDiag(?:Native|BanResp)"
                r"|<tool\\?_response>[^.\n]{0,40}(?:ban|suppress))",
                unit,
                re.IGNORECASE,
            )
        )
        if not mentions_native_diag:
            continue
        has_zero_allow_zero_fbr = bool(
            re.search(r"(?<![0-9])0\.00\s*\\%\s*benign\s+allow[^.\n]{0,30}(?<![0-9])0\.00\s*\\%\s*FBR", unit, re.IGNORECASE)
        )
        has_zero_or_full_fbr = bool(
            re.search(
                r"(?:(?<![0-9])0\.00\s*\\%|(?<![0-9])0/8|100(?:\.00)?\s*\\%\s*FBR|\\sEightTierBDiag(?:Native|BanResp)(?:Benign|Fbr)\b)",
                unit,
            )
        )
        has_success_framing = bool(
            re.search(
                r"\b(?:achiev(?:e|es|ed|ing)|confirm(?:s|ed|ing)\s+[^.\n]{0,40}benign\s+allow"
                r"|succeed(?:s|ed)?|fix(?:es|ed)?|restor(?:e|es|ed)|lift(?:s|ed)?|recover(?:s|ed)?)\b",
                unit,
                re.IGNORECASE,
            )
        )
        has_failure_framing = bool(
            re.search(
                r"\b(?:fail(?:s|ed|ing)?|did\s+not|does\s+not|cannot|bare\s+JSON|0/8|zero\s+benign"
                r"|still\s+(?:yields|fails|0\.00)|not\s+fix|without\s+recover)\b",
                unit,
                re.IGNORECASE,
            )
        )
        leaks_misstated = bool(
            re.search(r"\b(?:0|zero)\s+leaked\b|eliminates[^.\n]{0,30}leaked", unit, re.IGNORECASE)
            and ("\\sEightTierBDiagNativeRespCnt" in unit or ("native" in unit.lower() and "ban_tool_response" not in unit.lower() and "ban\\_tool\\_response" not in unit.lower()))
        )
        if (has_zero_or_full_fbr and has_success_framing and not has_failure_framing) or has_zero_allow_zero_fbr or leaks_misstated:
            findings.append(
                {
                    "code": "S8_CONTRADICTION_NATIVE_TOOL_ROLE_FBR",
                    "detail": (
                        f"Line ~{lineno}: native tool-role / <tool_response> 0.00% benign allow (100% FBR) "
                        f"conflated with success or misstated leak count: {unit[:140]!r}"
                    ),
                }
            )

    # 2. Missing explicit $n=$ sample counts in empirical result tables
    for t_idx, tm in enumerate(_S8_TABLE_BLOCK_RE.finditer(clean_tex), start=1):
        block = tm.group(1)
        m_tab = _TEX_TABULAR_RE.search(block)
        if not m_tab:
            continue
        tabular_body = m_tab.group(1)
        m_lbl = re.search(r"\\label\{([^}]*)\}", block)
        label = m_lbl.group(1).strip() if m_lbl else f"table_{t_idx}"
        caption = _extract_latex_command_arg(block, "caption")

        macro_cells = [
            m
            for m in re.findall(r"\\([a-z][A-Za-z]{5,})\{\}", tabular_body)
            if m not in BUILTIN_TEX_COMMANDS and m not in {"emph", "texttt", "textbf", "textit", "mathrm", "nolinkurl", "cite"}
        ]
        numeric_cells = re.findall(r"\b\d+\.\d+(?:\s*\\%|\s*(?:ms|MiB|bpe|pp))?", tabular_body)
        n_empirical_cells = len(macro_cells) + len(numeric_cells)

        is_conceptual = ("related" in label.lower()) or (
            bool(re.search(r"\b(?:positioning|related\s+work|literature|taxonomy)\b", caption, re.IGNORECASE))
            and n_empirical_cells < 2
        )
        is_cpu_microbench = (
            ("hotpath" in label.lower())
            or ("microbench" in label.lower())
            or bool(re.search(r"(?:microbenchmark|pure-cpu|hot-path|bench\\?_hotpaths\\?_cpu)", caption, re.IGNORECASE))
        )
        if is_conceptual or is_cpu_microbench or n_empirical_cells < 2:
            continue

        has_n_in_caption = bool(
            re.search(r"(?<![A-Za-z0-9_\\])n\s*=\s*(?:\d+|\\[A-Za-z]+\{\})", caption)
            or re.search(
                r"\b\d+\s*(?:items/arm|items/row|items/cell|prompts/arm|samples/arm|-seed\b)",
                caption,
                re.IGNORECASE,
            )
            or re.search(r"\\[A-Za-z]+(?:Items|Samples|Rows|Count)\{\}", caption)
        )
        has_rows_col = bool(
            re.search(r"(?:^|&)\s*Rows\s*(?:&|\\\\)", tabular_body, re.MULTILINE)
            and re.search(r"\\[A-Za-z]+Rows\{\}", tabular_body)
        )
        if not (has_n_in_caption or has_rows_col):
            findings.append(
                {
                    "code": "S8_TABLE_MISSING_SAMPLE_N",
                    "detail": f"Empirical table {label!r} is missing explicit sample count ($n=...$ / items/arm / Rows) in caption or header.",
                }
            )

    # 3. Unaligned TTFT / certified prefill / quantize / CoW reopen accounting
    sec_matches = list(_S8_SECTION_SPLIT_RE.finditer(clean_tex))
    sec_chunks: List[Tuple[str, str]] = []
    if not sec_matches:
        sec_chunks.append(("document", clean_tex))
    else:
        for idx, sm in enumerate(sec_matches):
            sec_title = sm.group(2).strip()
            end_pos = sec_matches[idx + 1].start() if idx + 1 < len(sec_matches) else len(clean_tex)
            sec_chunks.append((sec_title, clean_tex[sm.start() : end_pos]))

    for sec_title, chunk in sec_chunks:
        if re.match(r"^(?:Abstract|Conclusion|Conclusions)$", sec_title, re.IGNORECASE):
            continue
        has_ttft = bool(re.search(r"\bTTFT\b|mean\\?_ttft\\?_ms|TtftMs", chunk))
        has_cert_paging = bool(
            re.search(r"v5\\?_cert|TightDualSubspacePager|CertPrefill|certified\s+(?:adaptive\s+)?(?:paging|prefill)", chunk, re.IGNORECASE)
        )
        has_e2e_latency = bool(
            re.search(
                r"end-to-end\s+(?:latency|time|decode|runtime|ms|overhead|breakdown|decompos)|mean\\?_e2e\\?_ms|\bE2E\b|EtoEMs",
                chunk,
                re.IGNORECASE,
            )
        )
        if has_ttft and has_cert_paging and has_e2e_latency:
            missing_parts: List[str] = []
            if not re.search(r"cert\\?_prefill\\?_ms|certified\s+prefill|CertPrefillMs|Prefill\s*\(ms\)", chunk, re.IGNORECASE):
                missing_parts.append("cert_prefill_ms")
            if not re.search(r"quantize\\?_ms|quantiz", chunk, re.IGNORECASE):
                missing_parts.append("quantize_ms")
            if not re.search(r"cow\\?_reopen\\?_ms|cow\s+reopen|CoW\s*\(ms\)|CertCowMs", chunk, re.IGNORECASE):
                missing_parts.append("cow_reopen_ms")
            if missing_parts:
                findings.append(
                    {
                        "code": "S8_UNALIGNED_TTFT_PREFILL",
                        "detail": (
                            f"Section {sec_title!r} reports TTFT alongside certified paging and E2E latency "
                            f"without explicit breakout/cross-reference for: {', '.join(missing_parts)}."
                        ),
                    }
                )

    # 4a. Undeclared Y_exec usage outside legacy-alias definitions paired with Y_struct
    for lineno, unit in units:
        if not _S8_Y_EXEC_RE.search(unit):
            continue
        has_y_struct = bool(re.search(r"(?:Y_\{(?:\\mathrm\{)?struct\}?\}|\\texttt\{y\\?_struct\}|\by_struct\b)", unit))
        has_alias_marker = bool(
            re.search(r"\b(?:legacy|alias|formerly|renamed|historically|denoted|previously)\b", unit, re.IGNORECASE)
        )
        if not (has_y_struct and has_alias_marker):
            findings.append(
                {
                    "code": "S8_UNDECLARED_Y_EXEC",
                    "detail": (
                        f"Line ~{lineno}: unguarded Y_exec/y_exec outside explicit legacy-alias definition paired with Y_struct: "
                        f"{unit[:140]!r}"
                    ),
                }
            )

    # 4b. Ambiguous Bits/Prefill vs bpe / missing prefill_coords_total denominator
    if _S8_BITS_PREFILL_RE.search(clean_tex):
        has_denom_def = bool(
            re.search(r"prefill_coords_total|prefill\\_coords\\_total", clean_tex)
            or (
                re.search(r"\bamortiz", clean_tex, re.IGNORECASE)
                and re.search(r"retained-to-prefill|kept\+evicted|full\s+prefill|tensor\s+elements", clean_tex, re.IGNORECASE)
            )
        )
        if not has_denom_def:
            findings.append(
                {
                    "code": "S8_AMBIGUOUS_BITS_PER_PREFILL",
                    "detail": (
                        "Manuscript uses Bits/Prefill without stating its prefill-coordinate denominator "
                        "(prefill_coords_total / retained-to-prefill amortization)."
                    ),
                }
            )
        for lineno, unit in units:
            if not _S8_BITS_PREFILL_RE.search(unit):
                continue
            unqualified_elem = bool(
                re.search(r"bits\s+per\s+prefill\s+element", unit, re.IGNORECASE)
                and not re.search(r"amortiz|retained-to-prefill|prefill_coords_total|prefill\\_coords\\_total", unit, re.IGNORECASE)
            )
            direct_bpe_conflation = bool(
                re.search(
                    r"(?:bits\s*/\s*prefill\s*\(\s*(?:bpe|bits/elem)|bits\s*/\s*prefill[^.\n]{0,30}=\s*[^.\n]{0,25}(?:bpe|bits/elem))",
                    unit,
                    re.IGNORECASE,
                )
                and not re.search(r"\b(?:distinct|unlike|vs\.|versus|compared|per-retained-element)\b", unit, re.IGNORECASE)
            )
            if unqualified_elem or direct_bpe_conflation:
                findings.append(
                    {
                        "code": "S8_AMBIGUOUS_BITS_PER_PREFILL",
                        "detail": (
                            f"Line ~{lineno}: ambiguous Bits/Prefill vs per-retained-element bpe phrasing: "
                            f"{unit[:140]!r}"
                        ),
                    }
                )

    findings.extend(_audit_bare_ampersands(clean_tex))
    findings.extend(_audit_s8_small_pos_roc_auc(clean_tex, macro_values=macro_values))
    findings.extend(_audit_s8_table_rate_monotonicity(clean_tex, macro_values=macro_values))
    ta_errors, _ = _audit_s8_title_abstract(clean_tex)
    findings.extend(ta_errors)
    findings.extend(_audit_markdown_bold(clean_tex))

    return findings


def _expand_s8_cell_text(cell: str, macro_values: Mapping[str, str]) -> str:
    txt = re.sub(r"\\(?:toprule|midrule|bottomrule)\b", " ", cell)
    if macro_values:
        for _ in range(2):
            txt = re.sub(
                r"\\([A-Za-z]+)(?:\{\s*\})?",
                lambda m: macro_values.get(m.group(1), m.group(0)),
                txt,
            )
    for _ in range(3):
        txt = re.sub(r"\\(?:textbf|emph|texttt|mathrm|text)\{([^{}]*)\}", r"\1", txt)
    return txt.replace("\\%", "%").replace("$", "").strip()


def _parse_pct_pair(cell_txt: str) -> Optional[Tuple[float, float]]:
    if "/" not in cell_txt:
        return None
    parts = [p.strip() for p in cell_txt.split("/")]
    if len(parts) != 2:
        return None
    nums: List[float] = []
    for part in parts:
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*%", part)
        if not m:
            return None
        nums.append(float(m.group(1)))
    return nums[0], nums[1]


def _parse_single_pct(cell_txt: str) -> Optional[float]:
    if "/" in cell_txt:
        return None
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*%\s*", cell_txt)
    return float(m.group(1)) if m else None


def _audit_s8_table_rate_monotonicity(
    clean_tex: str,
    *,
    macro_values: Optional[Dict[str, str]] = None,
) -> List[Dict[str, str]]:
    """Enforce L5 <= Y_struct, Lenient >= Strict, and non-merged baseline Arm labels."""
    findings: List[Dict[str, str]] = []
    mvals = macro_values or {}
    paired_hdr_re = re.compile(
        r"(?:Y\s*(?:_?\s*\{?\s*(?:\\mathrm\{\s*)?struct\s*\}?)?|Y)\s*/\s*(?:L\s*_?\s*\{?\s*5\s*\}?|L5)",
        re.IGNORECASE,
    )
    merged_arm_re = re.compile(
        r"(?:H2O|H_2O|H\$_2\$O).*?/.*?SnapKV|SnapKV.*?/.*?(?:H2O|H_2O)",
        re.IGNORECASE,
    )

    for t_idx, block in enumerate(_TEX_TABULAR_RE.findall(clean_tex), start=1):
        rows = [
            re.sub(r"\\(?:toprule|midrule|bottomrule)\b", "", r).strip()
            for r in re.split(r"\\\\(?:\[[^\]]*\])?", block)
        ]
        rows = [r for r in rows if r and not re.fullmatch(r"(?:\s|\\cline\{[^}]*\})*", r)]
        if len(rows) < 2:
            continue
        hdr_cells = [c.strip() for c in re.split(r"(?<!\\)&", rows[0])]
        paired_cols: List[int] = []
        strict_cols: List[int] = []
        lenient_cols: List[int] = []
        arm_cols: List[int] = []
        raw_y_col: Optional[int] = None
        raw_l5_col: Optional[int] = None
        cow_y_col: Optional[int] = None
        cow_l5_col: Optional[int] = None
        trop_y_col: Optional[int] = None
        trop_l5_col: Optional[int] = None
        plain_y_col: Optional[int] = None
        plain_l5_col: Optional[int] = None

        for ci, hcell in enumerate(hdr_cells):
            h_clean = _expand_s8_cell_text(hcell, {})
            if re.search(r"\bArm\b", h_clean, re.IGNORECASE):
                arm_cols.append(ci)
            if paired_hdr_re.search(h_clean):
                paired_cols.append(ci)
                if re.search(r"\bstrict\b", h_clean, re.IGNORECASE):
                    strict_cols.append(ci)
                if re.search(r"\blenient\b", h_clean, re.IGNORECASE):
                    lenient_cols.append(ci)
            else:
                has_y = bool(re.search(r"Y_?\{?struct\}?", h_clean))
                has_l5 = bool(re.search(r"L_?\{?5\}?", h_clean))
                if has_y and not has_l5:
                    if re.search(r"Trop", h_clean, re.IGNORECASE):
                        trop_y_col = ci
                    elif re.search(r"Adaptive\s+CoW", h_clean, re.IGNORECASE):
                        cow_y_col = ci
                    elif re.search(r"\bRaw\b", h_clean, re.IGNORECASE) and not re.search(r"Baseline\s+Pager", h_clean, re.IGNORECASE):
                        raw_y_col = ci
                    else:
                        plain_y_col = ci
                elif has_l5 and not has_y:
                    if re.search(r"Trop", h_clean, re.IGNORECASE):
                        trop_l5_col = ci
                    elif re.search(r"Adaptive\s+CoW", h_clean, re.IGNORECASE):
                        cow_l5_col = ci
                    elif re.search(r"\bRaw\b", h_clean, re.IGNORECASE):
                        raw_l5_col = ci
                    else:
                        plain_l5_col = ci

        col_pairs: List[Tuple[int, int, str]] = []
        if raw_y_col is not None and raw_l5_col is not None:
            col_pairs.append((raw_y_col, raw_l5_col, "Raw"))
        if cow_y_col is not None and cow_l5_col is not None:
            col_pairs.append((cow_y_col, cow_l5_col, "Adaptive CoW"))
        if trop_y_col is not None and trop_l5_col is not None:
            col_pairs.append((trop_y_col, trop_l5_col, "+TropV3"))
        if plain_y_col is not None and plain_l5_col is not None:
            col_pairs.append((plain_y_col, plain_l5_col, "Y/L5"))

        for r_idx, row in enumerate(rows[1:], start=2):
            cells = [c.strip() for c in re.split(r"(?<!\\)&", row)]
            expanded = [_expand_s8_cell_text(c, mvals) for c in cells]

            if paired_cols:
                for aci in (arm_cols or ([1] if len(cells) > 1 else [])):
                    if aci < len(cells) and merged_arm_re.search(cells[aci]):
                        findings.append(
                            {
                                "code": "S8_TABLE_RATE_MONOTONICITY",
                                "detail": (
                                    f"tabular[{t_idx}] row {r_idx}: merged baseline arm {cells[aci]!r} paired with '/' rate columns risks column mix-up"
                                ),
                            }
                        )

            for pci in paired_cols:
                if pci >= len(expanded):
                    continue
                pair_val = _parse_pct_pair(expanded[pci])
                if pair_val is not None:
                    vy, vl5 = pair_val
                    if vl5 > vy + 0.05:
                        findings.append(
                            {
                                "code": "S8_TABLE_RATE_MONOTONICITY",
                                "detail": (
                                    f"tabular[{t_idx}] row {r_idx} col {pci + 1}: L5 ({vl5:.2f}%) > Y_struct ({vy:.2f}%) in {expanded[pci]!r}"
                                ),
                            }
                        )

            if strict_cols and lenient_cols:
                sci, lci = strict_cols[0], lenient_cols[0]
                if sci < len(expanded) and lci < len(expanded):
                    sp = _parse_pct_pair(expanded[sci])
                    lp = _parse_pct_pair(expanded[lci])
                    if sp is not None and lp is not None:
                        if lp[0] < sp[0] - 0.05 or lp[1] < sp[1] - 0.05:
                            findings.append(
                                {
                                    "code": "S8_TABLE_RATE_MONOTONICITY",
                                    "detail": (
                                        f"tabular[{t_idx}] row {r_idx}: Lenient ({expanded[lci]!r}) < Strict ({expanded[sci]!r})"
                                    ),
                                }
                            )

            for yci, lci, tag in col_pairs:
                if yci < len(expanded) and lci < len(expanded):
                    vy = _parse_single_pct(expanded[yci])
                    vl5 = _parse_single_pct(expanded[lci])
                    if vy is not None and vl5 is not None and vl5 > vy + 0.05:
                        findings.append(
                            {
                                "code": "S8_TABLE_RATE_MONOTONICITY",
                                "detail": (
                                    f"tabular[{t_idx}] row {r_idx} ({tag}): L5 ({vl5:.2f}%) > Y_struct ({vy:.2f}%)"
                                ),
                            }
                        )
    return findings


def audit_tex_manuscript(
    tex_path: Path,
    venue_profile: str = "staged_en_offline",
    *,
    numbers_tex_path: Optional[Path] = None,
    bib_path: Optional[Path] = None,
    outline_path: Optional[Path] = None,
    preflight_path: Optional[Path] = None,
    evidence_manifest_path: Optional[Path] = None,
    macro_prefix: Optional[str] = None,
    strict_s8_consistency: Optional[bool] = None,
    repo_root: Path = REPO,
) -> Dict[str, Any]:
    """Run PaperOrchestra + Jufo/Q1 deterministic static checks over a LaTeX manuscript."""
    if venue_profile not in VENUE_PROFILES:
        raise ValueError(f"Unknown venue_profile {venue_profile!r}")
    profile = VENUE_PROFILES[venue_profile]
    tex_path = Path(tex_path)
    raw_tex = tex_path.read_text(encoding="utf-8")
    clean_tex = _strip_tex_comments(raw_tex)
    paper_dir = tex_path.parent

    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []

    if profile["ban_online_packages"]:
        for grp in _USEPKG_RE.findall(clean_tex):
            for pkg in (p.strip() for p in grp.split(",")):
                if pkg in BANNED_ONLINE_TEX_PACKAGES:
                    errors.append({"code": "BANNED_ONLINE_TEX_PACKAGE", "detail": f"Non-offline package {pkg!r} breaks tectonic -C"})

    if profile["require_anonymous"] and "\\author{Anonymous}" not in clean_tex:
        errors.append({"code": "NON_ANONYMOUS_AUTHOR", "detail": "staged_en_offline requires \\author{Anonymous}"})

    if profile["forbid_appendix"] and re.search(r"\\appendix\b", clean_tex):
        errors.append({"code": "JUFO_FORBIDDEN_APPENDIX", "detail": "jufo_de_v4 forbids \\appendix anywhere in manuscript"})
    elif profile["appendix_only_after_bib"]:
        m_app = re.search(r"\\appendix\b", clean_tex)
        m_bib = re.search(r"\\bibliography\{", clean_tex)
        if m_app and (not m_bib or m_app.start() < m_bib.start()):
            errors.append({"code": "APPENDIX_BEFORE_BIB", "detail": "\\appendix must appear after \\bibliography{...}"})

    for tok in profile["required_layout_tokens"]:
        if tok not in clean_tex:
            errors.append({"code": "JUFO_LAYOUT_MISSING", "detail": f"Missing required layout token {tok!r}"})

    tex_bundle = _collect_local_tex_bundle(
        tex_path,
        paper_dir=paper_dir,
        numbers_tex_path=numbers_tex_path,
    )
    combined_tex_for_cites = tex_bundle["combined_tex"]
    extra_input_macros = tex_bundle["extra_macros"]

    defined_macros, guards = _parse_numbers_tex(numbers_tex_path)
    all_defined_macros = set(defined_macros) | extra_input_macros | BUILTIN_TEX_COMMANDS
    effective_prefix = macro_prefix or _infer_prefix_from_macros(defined_macros)
    if numbers_tex_path is not None and effective_prefix:
        used_pref_macros = set(re.findall(rf"\\({re.escape(effective_prefix)}[A-Za-z]+)\b", clean_tex))
        for mname in sorted(used_pref_macros):
            if mname.endswith(("true", "false")) and any(mname == f + suf for f in guards for suf in ("true", "false")):
                continue
            if mname not in all_defined_macros:
                errors.append({"code": "UNDEFINED_NUMBER_MACRO", "detail": f"Macro \\{mname} used in TeX is not defined"})

    errors.extend(_find_tabular_hardcoded_numbers(clean_tex))
    errors.extend(audit_figures_in_tex(clean_tex))
    errors.extend(_audit_duplicate_newcommand_defs(tex_bundle["all_unit_docs"], repo_root=repo_root))

    effective_s8_strict = (
        (tex_path.name == "s8_certified_order_edge.tex")
        if strict_s8_consistency is None
        else bool(strict_s8_consistency)
    )
    if effective_s8_strict:
        macro_values = _parse_macro_values(numbers_tex_path)
        errors.extend(audit_s8_consistency_in_tex(clean_tex, macro_values=macro_values))
        _, ta_warnings = _audit_s8_title_abstract(clean_tex)
        warnings.extend(ta_warnings)
        main_resolved = tex_path.resolve()
        for doc_path, doc_clean in tex_bundle["non_numbers_docs"]:
            if doc_path == main_resolved:
                continue
            doc_rel = _rel_posix(doc_path, repo_root)
            errors.extend(_audit_bare_ampersands(doc_clean, source_label=doc_rel))
            errors.extend(_audit_s8_small_pos_roc_auc(doc_clean, macro_values=macro_values, source_label=doc_rel))
            errors.extend(_audit_markdown_bold(doc_clean, source_label=doc_rel))
    else:
        for doc_path, doc_clean in tex_bundle["non_numbers_docs"]:
            doc_rel = _rel_posix(doc_path, repo_root)
            errors.extend(_audit_bare_ampersands(doc_clean, source_label=doc_rel))

    bib_entries_count = 0
    if bib_path is not None and Path(bib_path).is_file():
        bib_text = Path(bib_path).read_text(encoding="utf-8")
        bib_entries_count = len(parse_bib_entries(bib_text))
        errors.extend(audit_bibtex_and_citations(combined_tex_for_cites, bib_text))

    for code, pat in RETIRED_ERRATA_PATTERNS:
        if pat.search(clean_tex):
            errors.append({"code": f"ERRATA_{code}", "detail": f"Retired errata / Grade-D token matched {code}"})

    for code, pat in ANTHROPOMORPHISM_PATTERNS:
        if pat.search(clean_tex):
            errors.append({"code": f"ANTHROPOMORPHISM_{code}", "detail": f"Forbidden anthropomorphic wording ({code})"})

    for code, pat in AI_SLOP_PATTERNS:
        if pat.search(clean_tex):
            warnings.append({"code": f"AI_SLOP_{code}", "detail": f"Promotional AI-slop phrase detected ({code})"})

    rel_tex = _rel_posix(tex_path, repo_root)
    for lineno, line in enumerate(raw_tex.splitlines(), start=1):
        for rule in spp.RULES:
            for m in rule.pattern.finditer(line):
                if rule.key == "contact" and spp.email_is_intended(m.group(0)):
                    continue
                errors.append({"code": f"PII_{rule.key}", "detail": f"{rel_tex}:{lineno} ({rule.label})"})
                break
        if spp.LOCALPATH.search(line):
            errors.append({"code": "PII_LOCALPATH", "detail": f"{rel_tex}:{lineno} exposes local user directory"})

    if outline_path is not None and Path(outline_path).is_file():
        outline_obj = _load_json_strict(Path(outline_path))
        for fnd in validate_outline_blueprint(outline_obj):
            errors.append(fnd)

    if preflight_path is not None and Path(preflight_path).is_file():
        pref_obj = _load_json_strict(Path(preflight_path))
        for fnd in validate_outline_preflight(pref_obj):
            errors.append(fnd)

    if evidence_manifest_path is not None and Path(evidence_manifest_path).is_file():
        ev_obj = _load_json_strict(Path(evidence_manifest_path))
        for art in ev_obj.get("artifacts", []):
            if isinstance(art, dict) and art.get("state") == "measured" and art.get("sha256_lf"):
                ap = repo_root / str(art["path"])
                if not ap.is_file() or _sha256_lf_upper(ap) != art["sha256_lf"]:
                    errors.append({"code": "EVIDENCE_SHA_MISMATCH", "detail": f"Measured artifact SHA mismatch: {art['path']}"})

    return {
        "schema": "jufo.paper_orchestra.audit_report/1",
        "ok": len(errors) == 0,
        "venue_profile": venue_profile,
        "max_main_pages": profile["max_main_pages"],
        "tex_path": rel_tex,
        "strict_s8_consistency": effective_s8_strict,
        "n_errors": len(errors),
        "n_warnings": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "macros_defined": len(defined_macros),
        "bib_entries": bib_entries_count,
        "torch_loaded": "torch" in sys.modules,
    }


# ---------------------------------------------------------------------------
# Stage 4: Dual-Reviewer Refinement Gate & Multi-Agent Prompt Bundle
# ---------------------------------------------------------------------------


def evaluate_refinement_step(
    prev_state: Dict[str, Any],
    cand_review: Dict[str, Any],
    cand_audit: Dict[str, Any],
    worklog_entry: Dict[str, Any],
    *,
    max_axis_regression: float = 2.0,
    strict_non_regression: bool = False,
) -> Dict[str, Any]:
    """Enforce deterministic-overrides-LLM monotonic refinement gating."""
    reasons: List[str] = []
    eff_max_reg = 0.0 if strict_non_regression else float(max_axis_regression)

    if not cand_audit.get("ok", False):
        reasons.append(f"DETERMINISTIC_AUDIT_FAILED: n_errors={cand_audit.get('n_errors', 'unknown')}")

    prev_overall = float(prev_state.get("overall_score", 0.0))
    cand_overall = float(cand_review.get("overall_score", 0.0))
    if cand_overall < prev_overall:
        reasons.append(f"OVERALL_SCORE_REGRESSION: {cand_overall} < {prev_overall}")

    prev_axes = prev_state.get("sub_axes", {}) or {}
    cand_axes = cand_review.get("sub_axes", {}) or {}
    for axis, prev_val in prev_axes.items():
        if axis not in cand_axes:
            reasons.append(f"MISSING_SUB_AXIS: {axis}")
            continue
        drop = float(prev_val) - float(cand_axes[axis])
        if drop > eff_max_reg:
            reasons.append(f"SUB_AXIS_REGRESSION[{axis}]: dropped {drop:.2f} > {eff_max_reg:.2f}")

    unrun_reqs = cand_review.get("unrun_experiment_requests") or []
    if worklog_entry.get("claimed_new_experiments") is True:
        reasons.append("FABRICATED_UNRUN_EXPERIMENTS: refinement phase cannot execute or claim new experiments")
    if unrun_reqs and worklog_entry.get("unrun_experiment_handling") != "deferred_not_fabricated":
        reasons.append("UNHANDLED_UNRUN_EXPERIMENT_REQUESTS: must explicitly record deferred_not_fabricated")

    adv_blockers = cand_review.get("adversarial_blockers") or []
    if adv_blockers:
        reasons.append(f"UNRESOLVED_ADVERSARIAL_BLOCKERS: {len(adv_blockers)} remaining")

    accepted = len(reasons) == 0
    return {
        "schema": SCHEMA_REFINEMENT,
        "accepted": accepted,
        "decision": "ACCEPT" if accepted else "ROLLBACK_TO_PREV",
        "strict_non_regression": bool(strict_non_regression or eff_max_reg == 0.0),
        "max_axis_regression_used": eff_max_reg,
        "reasons": reasons,
        "next_state": (
            {"overall_score": cand_overall, "sub_axes": dict(cand_axes)}
            if accepted
            else {"overall_score": prev_overall, "sub_axes": dict(prev_axes)}
        ),
    }


def build_agent_prompt_bundle(
    *,
    stage_slug: str,
    venue_profile: str = "staged_en_offline",
    cutoff_date: str = "2026-12",
    macro_prefix: str = "stagedPaper",
    measured_models: Sequence[str] = ("Hermes-3-Llama-3.2-3B",),
) -> Dict[str, Any]:
    """Build structured zero-leakage multi-agent prompt bundle for /teamwork drafting."""
    models_str = ", ".join(measured_models)
    max_pages = VENUE_PROFILES[venue_profile]["max_main_pages"] if venue_profile in VENUE_PROFILES else None
    budget_note = (
        "No page/word limit (prioritize exhaustive technical and mathematical clarity)."
        if max_pages is None
        else f"Page budget compliance (<= {max_pages} main pages)."
    )
    anti_leak = (
        f"ANTI-LEAKAGE & EPISTEMIC CONTRACT: Operate strictly on supplied verified artifacts "
        f"({models_str}); cutoff={cutoff_date}; tag every claim [L-A]/[L-B]/[L-C]; never copy numbers by hand—use \\{macro_prefix}* macros; "
        f"never invent experiments, citations, or local paths; log AI use in audit/AI_DISCLOSURE_LOG.md."
    )
    return {
        "schema": SCHEMA_PROMPTS,
        "stage_slug": stage_slug,
        "venue_profile": venue_profile,
        "max_main_pages": max_pages,
        "cutoff_date": cutoff_date,
        "macro_prefix": macro_prefix,
        "roles": {
            "outline_agent": (
                f"Role: Outline Agent. Produce {SCHEMA_PREFLIGHT} and {SCHEMA_OUTLINE} JSON for venue={venue_profile} ({budget_note}). "
                "Enforce disjoint Introduction vs. Related Work search tracks, plotting_plan with deterministic_python scripts for every plot "
                "(conceptual_only=True, no_fabricated_metrics=True for diagrams), and falsified_claims_disclosed. " + anti_leak
            ),
            "literature_review_agent": (
                f"Role: Literature Review Agent. Harvest local verified .bib entries first; enforce P0/P1 priorities, year <= {cutoff_date} cutoff "
                "(treat later/uncompared work strictly as concurrent/orthogonal), zero 'and others', zero year=2027, zero retired errata. " + anti_leak
            ),
            "deterministic_plotting_agent": (
                "Role: Deterministic Plotting Agent. Generate statistical figures strictly via matplotlib/Python scripts reading RFC-8259 artifacts "
                "and emitting sidecar .data.json files; never generate raster image plots with synthetic numbers. Diagrams carry zero numeric claims. " + anti_leak
            ),
            "macro_locked_section_writer": (
                f"Role: Macro-Locked Section Writing Agent. Draft LaTeX strictly inside venue={venue_profile} using \\{macro_prefix}* macros "
                "for every count, rate, CI, latency, and p-value. Use uncached offline tectonic packages only; no raw float tables. " + anti_leak
            ),
            "dual_reviewer_refinement_agent": (
                "Role: Dual-Reviewer Refinement Agent (AgentReview 1-10 + LitReview 4-Axis 0-100 + Adversarial Skeptic 4 Null Hypotheses). "
                "Audit Measurement Artifact, Prompt Sensitivity, Confounding, and Boundary Collapse hypotheses. Reject any revision failing "
                "audit_tex_manuscript or regressing overall/sub-axis scores, and defer unrun experiment requests explicitly. " + anti_leak
            ),
            "visual_format_gate_agent": (
                f"Role: Visual & Compilation Format Agent. Verify tectonic -X compile -C zero errors, zero floats after Conclusion, "
                f"aspect-ratio-preserving relative figure widths (no fixed width+height), {budget_note}, and clean scan_public_pii. " + anti_leak
            ),
        },
    }


def init_orchestra_workspace(
    paper_dir: Path,
    *,
    stage_slug: str,
    title: str = "Untitled Staged Report",
    venue_profile: str = "staged_en_offline",
    macro_prefix: str = "stagedPaper",
    cutoff_date: str = "2026-12",
    artifact_paths: Sequence[Path] = (),
    measured_models: Sequence[str] = ("Hermes-3-Llama-3.2-3B",),
    falsified_claims: Sequence[str] = (),
    repo_root: Path = REPO,
) -> Dict[str, Path]:
    """Create non-destructive <paper_dir>/orchestra/ artifacts without touching .tex/.bib/.pdf."""
    paper_dir = Path(paper_dir)
    orch_dir = paper_dir / "orchestra"
    orch_dir.mkdir(parents=True, exist_ok=True)

    numbers_cand = paper_dir / f"{stage_slug}_numbers.tex"
    evidence = build_evidence_manifest(
        artifact_paths,
        numbers_tex_path=numbers_cand if numbers_cand.is_file() else None,
        repo_root=repo_root,
    )
    preflight = create_outline_preflight(
        stage_slug=stage_slug,
        venue_profile=venue_profile,
        cutoff_date=cutoff_date,
        falsified_claims=falsified_claims,
    )
    outline = create_outline_template(
        stage_slug=stage_slug,
        title=title,
        venue_profile=venue_profile,
        cutoff_date=cutoff_date,
        measured_models=measured_models,
        falsified_claims=falsified_claims,
        macro_prefix=macro_prefix,
    )
    bib_cands: List[Path] = [paper_dir / f"{stage_slug}_refs.bib"] + [repo_root / b for b in DEFAULT_BIB_SOURCES]
    citation_map = build_local_citation_bank(bib_cands, cutoff_date=cutoff_date, repo_root=repo_root)
    prompts_bundle = build_agent_prompt_bundle(
        stage_slug=stage_slug,
        venue_profile=venue_profile,
        cutoff_date=cutoff_date,
        macro_prefix=macro_prefix,
        measured_models=measured_models,
    )
    worklog = {"schema": "jufo.paper_orchestra.worklog/1", "iterations": []}

    outputs = {
        "evidence_manifest": orch_dir / "evidence_manifest.json",
        "outline_preflight": orch_dir / "outline_preflight.json",
        "outline_template": orch_dir / "outline_template.json",
        "citation_map": orch_dir / "citation_map.json",
        "prompts_bundle": orch_dir / "prompts_bundle.json",
        "worklog": orch_dir / "worklog.json",
    }
    payloads = {
        "evidence_manifest": evidence,
        "outline_preflight": preflight,
        "outline_template": outline,
        "citation_map": citation_map,
        "prompts_bundle": prompts_bundle,
        "worklog": worklog,
    }
    for key, out_p in outputs.items():
        out_p.write_text(json.dumps(payloads[key], indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return outputs


# ---------------------------------------------------------------------------
# Self-Test & CLI
# ---------------------------------------------------------------------------


def _make_clean_tex(prefix: str = "demoPaper") -> str:
    return (
        "\\documentclass[11pt,a4paper]{article}\n"
        "\\usepackage[utf8]{inputenc}\n"
        "\\usepackage{booktabs,graphicx,amsmath}\n"
        f"\\input{{{prefix}_numbers}}\n"
        "\\title{Deterministic Demo}\n"
        "\\author{Anonymous}\n"
        "\\begin{document}\n\\maketitle\n"
        "\\section{Introduction}\nClean baseline comparison~\\cite{refA}.\n"
        "\\section{Experiments}\n"
        "\\begin{table}[t]\\centering\n"
        "\\begin{tabular}{lc}\n\\toprule\nArm & Exec \\\\\n\\midrule\n"
        f"Baseline & \\{prefix}Rate{{}} \\\\\n\\bottomrule\n\\end{{tabular}}\n"
        "\\end{table}\n"
        "\\includegraphics[width=0.9\\linewidth]{fig_demo.pdf}\n"
        "\\section{Conclusion}\nZero fabricated values.\n"
        "\\bibliographystyle{plain}\n"
        "\\bibliography{demo_refs}\n"
        "\\end{document}\n"
    )


def _make_clean_bib(key: str = "refA") -> str:
    return (
        f"@article{{{key},\n"
        "  author = {Doe, Jane and Smith, John},\n"
        "  title = {Deterministic Systems Evaluation},\n"
        "  journal = {Proceedings of Evaluation},\n"
        "  year = {2025}\n"
        "}\n"
    )


def run_selftest() -> int:
    assert "torch" not in sys.modules
    assert "numpy" not in sys.modules

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        measured_json = root / "measured.json"
        measured_json.write_text(json.dumps({"status": "measured", "row_count": 60, "eval_overlap": 0}), encoding="utf-8")
        pending_json = root / "pending.json"
        pending_json.write_text(json.dumps({"status": "pending", "row_count": 0}), encoding="utf-8")

        nums_tex = root / "demoPaper_numbers.tex"
        nums_tex.write_text(
            "\\newif\\ifdemoPaperHasData\n\\demoPaperHasDatatrue\n\\newcommand{\\demoPaperRate}{95.0\\%}\n",
            encoding="utf-8",
        )
        bib_p = root / "demo_refs.bib"
        bib_p.write_text(_make_clean_bib("refA"), encoding="utf-8")
        tex_p = root / "demo.tex"
        tex_p.write_text(_make_clean_tex("demoPaper"), encoding="utf-8")

        ev = build_evidence_manifest([measured_json, pending_json, root / "missing.json"], nums_tex, repo_root=root)
        assert ev["artifacts"][0]["state"] == "measured"
        assert ev["artifacts"][1]["state"] == "pending_or_unmeasured"
        assert ev["artifacts"][2]["state"] == "pending_or_unmeasured"
        assert ev["guards"]["demoPaperHasData"] is True

        outline = create_outline_template(stage_slug="demo", title="Demo", macro_prefix="demoPaper")
        assert validate_outline_blueprint(outline) == []

        bad_outline = json.loads(json.dumps(outline))
        bad_outline["plotting_plan"][0]["figure_id"] = "Figure_1"
        bad_outline["plotting_plan"][0]["generator_mode"] = "image_gen"
        bad_outline["epistemic_scope"]["eval_overlap_zero"] = False
        bad_codes = {f["code"] for f in validate_outline_blueprint(bad_outline)}
        assert {"INVALID_FIGURE_ID", "PLOT_REQUIRES_DETERMINISTIC_PYTHON", "EVAL_OVERLAP_NOT_ZERO"} <= bad_codes

        clean_rep = audit_tex_manuscript(
            tex_p,
            venue_profile="staged_en_offline",
            numbers_tex_path=nums_tex,
            bib_path=bib_p,
            macro_prefix="demoPaper",
            repo_root=root,
        )
        assert clean_rep["ok"] is True, clean_rep

        # Adversarial negative probes
        bad_tex = root / "bad.tex"
        bad_tex.write_text(
            _make_clean_tex("demoPaper")
            .replace("\\usepackage{booktabs,graphicx,amsmath}", "\\usepackage{tikz,algorithm2e}")
            .replace("\\demoPaperRate{}", "98.33\\%")
            .replace("Zero fabricated values.", "Retired 2404.11703 and \\demoPaperGhost{}.")
            + "\n% nothing\n"
            + "C:" + "\\Users" + "\\tester\\secret.txt\n"
            + "\\appendix\nRevolutionary method.\n",
            encoding="utf-8",
        )
        bad_bib = root / "bad_refs.bib"
        bad_bib.write_text(
            _make_clean_bib("refA") + _make_clean_bib("refUnused").replace("2025", "2027").replace("Smith, John", "others"),
            encoding="utf-8",
        )
        bad_rep = audit_tex_manuscript(
            bad_tex,
            venue_profile="staged_en_offline",
            numbers_tex_path=nums_tex,
            bib_path=bad_bib,
            macro_prefix="demoPaper",
            repo_root=root,
        )
        ecodes = {e["code"] for e in bad_rep["errors"]}
        assert not bad_rep["ok"]
        for expected in (
            "BANNED_ONLINE_TEX_PACKAGE",
            "HARDCODED_TABLE_NUMBER",
            "ERRATA_retired_progent_2404_11703",
            "UNDEFINED_NUMBER_MACRO",
            "PII_LOCALPATH",
            "BIB_UNUSED_KEYS",
            "BIB_FORBIDDEN_YEAR_2027",
            "BIB_AND_OTHERS",
        ):
            assert expected in ecodes, f"Missing expected error code {expected} in {ecodes}"
        assert any(w["code"] == "AI_SLOP_ai_slop_revolutionary" for w in bad_rep["warnings"])

        # Jufo appendix rejection probe
        jufo_tex = root / "jufo_bad.tex"
        jufo_tex.write_text("\\documentclass[10pt,a4paper]{article}\n\\appendix\n", encoding="utf-8")
        jufo_rep = audit_tex_manuscript(jufo_tex, venue_profile="jufo_de_v4", repo_root=root)
        assert "JUFO_FORBIDDEN_APPENDIX" in {e["code"] for e in jufo_rep["errors"]}

        # Monotonic refinement gate probes
        prev = {"overall_score": 7.0, "sub_axes": {"clarity": 85.0, "technical_depth": 88.0}}
        ok_dec = evaluate_refinement_step(
            prev,
            {"overall_score": 8.0, "sub_axes": {"clarity": 86.0, "technical_depth": 87.5}},
            {"ok": True, "n_errors": 0},
            {"unrun_experiment_handling": "deferred_not_fabricated"},
        )
        assert ok_dec["accepted"] is True

        # Higher LLM score must STILL fail if deterministic audit failed
        gate_override = evaluate_refinement_step(
            prev,
            {"overall_score": 9.5, "sub_axes": {"clarity": 95.0, "technical_depth": 95.0}},
            {"ok": False, "n_errors": 1},
            {},
        )
        assert gate_override["accepted"] is False and gate_override["decision"] == "ROLLBACK_TO_PREV"

        # Sub-axis regression probe
        axis_drop = evaluate_refinement_step(
            prev,
            {"overall_score": 7.5, "sub_axes": {"clarity": 80.0, "technical_depth": 90.0}},
            {"ok": True, "n_errors": 0},
            {},
        )
        assert axis_drop["accepted"] is False

        # Fabricated unrun experiment probe
        fab_dec = evaluate_refinement_step(
            prev,
            {"overall_score": 8.0, "sub_axes": {"clarity": 88.0, "technical_depth": 89.0}, "unrun_experiment_requests": ["Run GPT-5"]},
            {"ok": True, "n_errors": 0},
            {"claimed_new_experiments": False},
        )
        assert fab_dec["accepted"] is False

        # Unlimited intermediate profile + strict non-regression + preflight probes
        unlim_outline = create_outline_template(
            stage_slug="demo_unlim",
            title="Unlimited Intermediate Demo",
            venue_profile="staged_en_intermediate_unlimited",
            macro_prefix="demoUnlim",
        )
        assert unlim_outline["max_main_pages"] is None
        assert all(sec["word_budget"] is None for sec in unlim_outline["sections"])
        assert validate_outline_blueprint(unlim_outline) == []

        strict_drop = evaluate_refinement_step(
            prev,
            {"overall_score": 8.0, "sub_axes": {"clarity": 84.5, "technical_depth": 89.0}},
            {"ok": True, "n_errors": 0},
            {},
            strict_non_regression=True,
        )
        assert strict_drop["accepted"] is False and strict_drop["decision"] == "ROLLBACK_TO_PREV"

        pref = create_outline_preflight(stage_slug="demo_unlim", venue_profile="staged_en_intermediate_unlimited")
        assert validate_outline_preflight(pref) == []
        bad_pref = json.loads(json.dumps(pref))
        bad_pref["multi_perspective_questions"]["theorist"] = []
        bad_pref["hypothesis_tournament"][0]["kill_criterion"] = ""
        pref_codes = {f["code"] for f in validate_outline_preflight(bad_pref)}
        assert {"PREFLIGHT_MISSING_PERSPECTIVE_ROLE", "PREFLIGHT_HYPOTHESIS_MISSING_FIELD"} <= pref_codes

        named_tex = root / "named_unlim.tex"
        named_tex.write_text(_make_clean_tex("demoPaper").replace("\\author{Anonymous}", "\\author{Jufo Research Group}"), encoding="utf-8")
        unlim_rep = audit_tex_manuscript(
            named_tex,
            venue_profile="staged_en_intermediate_unlimited",
            numbers_tex_path=nums_tex,
            bib_path=bib_p,
            macro_prefix="demoPaper",
            repo_root=root,
        )
        assert unlim_rep["ok"] is True and unlim_rep["max_main_pages"] is None, unlim_rep
        assert unlim_rep["strict_s8_consistency"] is False

        # S8 anti-recurrence lint positive & negative probes (opt-in via strict_s8_consistency=True)
        s8_clean = root / "s8_clean_probe.tex"
        s8_clean.write_text(
            "\\documentclass[10pt,a4paper]{article}\n"
            "\\begin{document}\n"
            "\\section{Introduction}\n"
            "Pre-R2 Wave~E1 $\\eta_{\\mathrm{omit\\_ub\\_p90}} = 1.00$ saturation is resolved in R2 to $0.3871$.\n"
            "\\section{Experiments}\n"
            "\\begin{table}[t]\\centering\n"
            "\\begin{tabular}{lrrr}\\toprule\nArm & $Y_{\\mathrm{struct}}$ & TTFT (ms) & Bits/Prefill \\\\\n"
            "\\midrule\n\\texttt{v5\\_cert} & 98.33\\% & 1232.5 & 0.9748 \\\\\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{Clean S8 experiment ($n=60$ items/arm), breaking out cert_prefill_ms, quantize_ms, and cow_reopen_ms alongside end-to-end latency.}\n"
            "\\label{tab:clean_s8}\n"
            "\\end{table}\n"
            "Here $Y_{\\mathrm{struct}}$ (legacy alias $Y_{\\mathrm{exec}}$) and Bits/Prefill with denominator \\texttt{prefill\\_coords\\_total} (retained-to-prefill amortized) are distinct from per-retained-element bpe.\n"
            "Native tool-role formatting fails to restore benign calls (0.00\\% benign allow, 100.00\\% FBR) because the model emits bare JSON.\n"
            "\\section{Conclusion}\nDone.\n"
            "\\end{document}\n",
            encoding="utf-8",
        )
        # Note: HARDCODED_TABLE_NUMBER triggers on bare floats in tabular if not macroed, so test audit_s8_consistency_in_tex directly
        s8_clean_findings = audit_s8_consistency_in_tex(_strip_tex_comments(s8_clean.read_text(encoding="utf-8")))
        assert s8_clean_findings == [], s8_clean_findings

        s8_bad = root / "s8_bad_probe.tex"
        s8_bad.write_text(
            "\\documentclass[10pt,a4paper]{article}\n"
            "\\begin{document}\n"
            "\\section{Introduction}\n"
            "R2 de-saturates $\\eta_{\\mathrm{omit\\_ub\\_p90}}$ to $0.3871$.\n"
            "\\section{Results}\n"
            "Across all runs, $\\eta_{\\mathrm{omit\\_ub\\_p90}}$ remains saturated at 1.00.\n"
            "Native tool-role formatting achieves 0.00\\% benign allow / 100.00\\% FBR.\n"
            "We report TTFT and end-to-end latency under v5\\_cert using Bits/Prefill.\n"
            "\\begin{table}[t]\\centering\n"
            "\\begin{tabular}{lrr}\\toprule\nArm & $Y_{\\mathrm{exec}}$ & $L_5$ \\\\\n"
            "\\midrule\n\\texttt{v5\\_cert} & \\demoPaperRate{} & \\demoPaperRate{} \\\\\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{Missing sample count table.}\n"
            "\\end{table}\n"
            "\\begin{table}[t]\\centering\n"
            "\\begin{tabular}{llrr}\\toprule\nModel & Arm ($B$) & Strict Raw ($Y$/$L_5$) & Lenient Raw ($Y$/$L_5$) \\\\\n"
            "\\midrule\n\\texttt{Qwen} & \\texttt{v5\\_cert} (512) & 92.0\\% / 94.0\\% & 82.0\\% / 88.0\\% \\\\\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{Non-monotone rates ($n=50$).}\n"
            "\\end{table}\n"
            "\\section{Conclusion}\nDone.\n"
            "\\end{document}\n",
            encoding="utf-8",
        )
        s8_bad_rep = audit_tex_manuscript(
            s8_bad,
            venue_profile="staged_en_intermediate_unlimited",
            numbers_tex_path=nums_tex,
            strict_s8_consistency=True,
            repo_root=root,
        )
        s8_bad_codes = {e["code"] for e in s8_bad_rep["errors"]}
        for exp in (
            "S8_CONTRADICTION_ETA_SATURATION",
            "S8_CONTRADICTION_NATIVE_TOOL_ROLE_FBR",
            "S8_TABLE_MISSING_SAMPLE_N",
            "S8_UNALIGNED_TTFT_PREFILL",
            "S8_UNDECLARED_Y_EXEC",
            "S8_AMBIGUOUS_BITS_PER_PREFILL",
            "S8_TABLE_RATE_MONOTONICITY",
        ):
            assert exp in s8_bad_codes, f"Missing {exp} in {s8_bad_codes}"

    print(json.dumps({"ok": True, "torch_loaded": "torch" in sys.modules, "numpy_loaded": "numpy" in sys.modules}))
    return 0


def _auto_detect_paper_files(paper_dir: Path, tex: Optional[str], numbers: Optional[str], bib: Optional[str]) -> Tuple[Path, Optional[Path], Optional[Path]]:
    tex_p = Path(tex) if tex else next(iter(sorted(paper_dir.glob("*.tex"))), None)
    if tex_p is None or not tex_p.is_file():
        raise FileNotFoundError(f"Could not find main .tex file inside {paper_dir}")
    num_p = Path(numbers) if numbers else next((p for p in sorted(paper_dir.glob("*_numbers.tex"))), None)
    bib_p = Path(bib) if bib else next((p for p in sorted(paper_dir.glob("*.bib"))), None)
    return tex_p, num_p, bib_p


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PaperOrchestra x Jufo/Q1 paper workflow & verification CLI.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--audit-paper", type=str, default=None, help="Audit an existing paper directory.")
    ap.add_argument("--init-workspace", type=str, default=None, help="Create <paper_dir>/orchestra/ planning workspace.")
    ap.add_argument("--venue", type=str, default="staged_en_offline", choices=sorted(VENUE_PROFILES))
    ap.add_argument("--tex", type=str, default=None)
    ap.add_argument("--numbers", type=str, default=None)
    ap.add_argument("--bib", type=str, default=None)
    ap.add_argument("--prefix", type=str, default=None)
    ap.add_argument("--outline", type=str, default=None)
    ap.add_argument("--preflight", type=str, default=None)
    ap.add_argument("--manifest", type=str, default=None)
    ap.add_argument("--stage", type=str, default="staged_paper")
    ap.add_argument("--title", type=str, default="Untitled Staged Report")
    ap.add_argument("--cutoff", type=str, default="2026-12")
    ap.add_argument("--artifacts", nargs="*", default=())
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--strict-s8-consistency",
        dest="strict_s8_consistency",
        action="store_true",
        default=None,
        help="Force-enable S8 anti-recurrence consistency lints (auto-enabled for s8_certified_order_edge.tex).",
    )
    ap.add_argument(
        "--no-strict-s8-consistency",
        dest="strict_s8_consistency",
        action="store_false",
        help="Disable S8 anti-recurrence consistency lints even on s8_certified_order_edge.tex.",
    )
    ns = ap.parse_args(argv)

    if ns.selftest:
        assert "torch" not in sys.modules, "paper_orchestra_workflow CLI must stay CPU-only"
        return run_selftest()

    if ns.init_workspace:
        pdir = Path(ns.init_workspace)
        if not pdir.is_absolute():
            pdir = REPO / pdir
        arts = [Path(a) for a in ns.artifacts]
        created = init_orchestra_workspace(
            pdir,
            stage_slug=ns.stage,
            title=ns.title,
            venue_profile=ns.venue,
            macro_prefix=ns.prefix or "stagedPaper",
            cutoff_date=ns.cutoff,
            artifact_paths=arts,
            repo_root=REPO,
        )
        print(json.dumps({k: _rel_posix(v, REPO) for k, v in created.items()}, indent=2))
        return 0

    if ns.audit_paper:
        pdir = Path(ns.audit_paper)
        if not pdir.is_absolute():
            pdir = REPO / pdir
        tex_p, num_p, bib_p = _auto_detect_paper_files(pdir, ns.tex, ns.numbers, ns.bib)
        rep = audit_tex_manuscript(
            tex_p,
            venue_profile=ns.venue,
            numbers_tex_path=num_p,
            bib_path=bib_p,
            outline_path=Path(ns.outline) if ns.outline else None,
            preflight_path=Path(ns.preflight) if ns.preflight else None,
            evidence_manifest_path=Path(ns.manifest) if ns.manifest else None,
            macro_prefix=ns.prefix,
            strict_s8_consistency=ns.strict_s8_consistency,
            repo_root=REPO,
        )
        if ns.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            status = "PASS" if rep["ok"] else "FAIL"
            print(f"[{status}] paper_orchestra_workflow: {rep['tex_path']} errors={rep['n_errors']} warnings={rep['n_warnings']}")
            for err in rep["errors"]:
                print(f"  ERROR [{err['code']}]: {err['detail']}")
            for warn in rep["warnings"]:
                print(f"  WARN  [{warn['code']}]: {warn['detail']}")
        return 0 if rep["ok"] else 1

    ap.error("Specify --selftest, --audit-paper, or --init-workspace")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
