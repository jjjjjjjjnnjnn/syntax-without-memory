#!/usr/bin/env python3
"""Offline Jufo / PaperFit / sciwrite verification gate for V6 Super-Causal-Guard.

Checks ``paper/jufo2026_v6_causal_guard/`` against strict Jugend forscht 2027,
Single-Thesis PaperOrchestra, macro-locked numbers (``\\vSix*``), anti-slop,
anti-anthropomorphism, out-of-scope isolation, zero body weblinks, exact T2 title,
BibTeX hygiene, and compiled PDF layout/page-budget rules.

Strictly CPU-only and torch-free (NEVER imports ``torch`` or ``numpy``).

Usage
-----
    .\\.venv-p5\\Scripts\\python.exe -B -X utf8 scripts\\check_jufo_v6_paper.py --tex-only
    .\\.venv-p5\\Scripts\\python.exe -B -X utf8 scripts\\check_jufo_v6_paper.py --strict
    .\\.venv-p5\\Scripts\\python.exe -B -X utf8 scripts\\check_jufo_v6_paper.py --selftest
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_submission_pdf  # noqa: E402
import paper_orchestra_workflow as powf  # noqa: E402
import scan_public_pii as spp  # noqa: E402

DEFAULT_PAPER_DIR = REPO / "paper" / "jufo2026_v6_causal_guard"
DEFAULT_MAIN_TEX = "jufo2026_v6_causal_guard.tex"
DEFAULT_NUMBERS_TEX = "v6_numbers.tex"
DEFAULT_TABLES_TEX = "v6_tables.tex"
DEFAULT_BIB_FILE = "references.bib"
DEFAULT_OUTLINE_FILE = "outline_contract.json"
DEFAULT_PDF_FILE = "jufo2026_v6_causal_guard.pdf"
DEFAULT_MACRO_GEN = REPO / "scripts" / "make_jufo_v6_causal_guard.py"

EXACT_MAIN_TITLE = (
    "Syntax ohne Gedächtnis: Kausale Abwehr stiller Parameter-Fabrikation unter KV-Eviktion"
)
EXACT_PROJECT_ID = "126724"

MAX_PDF_BYTES = 30 * 1024 * 1024
MAIN_TEXT_LIMIT_PAGES = 15
SCOPE_BOUNDARY_MAX_CHARS = 900
OVERFULL_STRICT_MAX_PT = 2.0

JUFO_REQUIRED_LAYOUT_TOKENS: Tuple[str, ...] = (
    "10pt",
    "a4paper",
    "texgyretermes",
    r"\onehalfspacing",
    "left=2.5cm",
    "right=2.5cm",
    "top=2.5cm",
    "bottom=2.0cm",
)

JUFO_TITLE_PAGE_REQUIRED: Tuple[str, ...] = (
    "Jugend forscht 2026/2027",
    "Fachgebiet Mathematik / Informatik",
    "Projekt-ID: 126724",
    "Erklärung der eigenständigen Anfertigung",
    "Unterschrift",
)

JUFO_FRONTMATTER_REQUIRED: Tuple[str, ...] = (
    "Projektüberblick",
)

GERMAN_SLOP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("de_slop_bahnbrechend", re.compile(r"\bbahnbrechend\w*", re.IGNORECASE)),
    (
        "de_slop_revolutionaer",
        re.compile(r"\brevolution(?:ä|a|\\\"a|\{\\\"a\})r\w*", re.IGNORECASE),
    ),
    (
        "de_slop_oekosystem",
        re.compile(r"\b(?:ö|o|\\\"o|\{\\\"o\}|\\\"O|\{\\\"O\})kosystem\w*", re.IGNORECASE),
    ),
    ("de_slop_entfesselt", re.compile(r"\bentfesselt\w*", re.IGNORECASE)),
    ("de_slop_nahtlos", re.compile(r"\bnahtlos\w*", re.IGNORECASE)),
    (
        "de_slop_ueberwaeltigend",
        re.compile(
            r"\b(?:ü|u|\\\"u|\{\\\"u\}|\\\"U|\{\\\"U\})berw(?:ä|a|\\\"a|\{\\\"a\})ltigend\w*",
            re.IGNORECASE,
        ),
    ),
)

EXTRA_EN_SLOP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("ai_slop_tapestry", re.compile(r"\btapestry\b", re.IGNORECASE)),
    ("ai_slop_testament_to", re.compile(r"\btestament\s+to\b", re.IGNORECASE)),
    ("ai_slop_watershed_moment", re.compile(r"\bwatershed\s+moment\b", re.IGNORECASE)),
)

GERMAN_ANTHROPOMORPHISM_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("de_anthro_modell_versteht", re.compile(r"\bdas\s+Modell\s+versteht\b", re.IGNORECASE)),
    (
        "de_anthro_modell_weiss",
        re.compile(r"\bdas\s+Modell\s+wei(?:ß|ss|\{\\ss\})\b", re.IGNORECASE),
    ),
    (
        "de_anthro_modell_taeuschen",
        re.compile(
            r"\bdas\s+Modell\s+versucht\s+zu\s+t(?:ä|a|\\\"a|\{\\\"a\})uschen\b",
            re.IGNORECASE,
        ),
    ),
    (
        "de_anthro_guard_intelligent",
        re.compile(r"\bder\s+Guard\s+erkennt\s+intelligent\b", re.IGNORECASE),
    ),
)

EXTRA_ERRATA_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("errata_hilbert2025", re.compile(r"\bhilbert2025\b")),
    ("errata_placeholder_token", re.compile(r"\b(?:PENDING|TODO|FIXME)\b")),
)

V61_REGRESSION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("v61_double_neg_uebersieht", re.compile(r"übersieht\s+es\s+(?:0/|\\vSixVEightSevenSEightGfTwoPermK)")),
    ("v61_double_neg_verfehlte", re.compile(r"verfehlt\w*\s+[^.\n]{0,55}\s+(?:0/|\\vSixVEightSevenSEightGfTwoPermK)")),
    ("v61_double_neg_verpasst", re.compile(r"verpasst\w*\s+0/")),
    ("v61_double_neg_ignoriert", re.compile(r"ignoriert\w*\s+0/")),
    ("v61_double_neg_uebersehen", re.compile(r"übersehen\s+0/")),
    ("v61_babel_quote_corruption", re.compile(r"(?:Ä[A-Z]|ärgs|äcc|äccount)")),
    ("v61_wrong_term_richtrate", re.compile(r"\bRichtrate\b")),
    ("v61_wrong_fp_denom_224", re.compile(r"0/224\s*L_?2|0/224\b|\\vSixVEightTwoGuardFPLTwoK\b")),
)

INTERNAL_DEV_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:V71|V80|V81|V82|V83|V87|V88|V89|V90|V6\.1|V6\.2|S8|S8_L4|S8-Tr\.?|S8-Track|G3\+G6|P-06|V6-Linie|ApexOmega)(?![A-Za-z0-9_])"
)
_PUA_GLYPH_RE = re.compile(r"[\uE000-\uF8FF]")

DEFAULT_OUT_OF_SCOPE_SPECS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("StateTier", re.compile(r"\bstatetier\b", re.IGNORECASE)),
    ("REACH", re.compile(r"\bREACH\b")),
    ("Two-Thin-QR", re.compile(r"two[\s_-]*thin[\s_-]*qr", re.IGNORECASE)),
    ("TwoThinQR", re.compile(r"\btwothinqr\b", re.IGNORECASE)),
    ("Cauchy", re.compile(r"\bcauchy\b", re.IGNORECASE)),
    ("SM120", re.compile(r"\bsm[\s_-]*120\b", re.IGNORECASE)),
    ("sinkstate", re.compile(r"sinkstate", re.IGNORECASE)),
    ("live_factored", re.compile(r"live(?:\\?_|\s*)factored", re.IGNORECASE)),
    ("Omega-1", re.compile(r"\bomega[\s_-]*1\b", re.IGNORECASE)),
    ("Omega-2", re.compile(r"\bomega[\s_-]*2\b", re.IGNORECASE)),
    ("OmegaV29", re.compile(r"\bomegav29\b", re.IGNORECASE)),
    ("statetrack_s4", re.compile(r"statetrack(?:\\?_|\s*)s4", re.IGNORECASE)),
    ("475/530", re.compile(r"475\s*/\s*530")),
    ("89,6", re.compile(r"(?<![0-9])89(?:[.,]|\{,\})6(?:2)?(?![0-9])")),
    ("Omega-Unity", re.compile(r"omega[\s_-]*unity", re.IGNORECASE)),
    ("InfiLoop", re.compile(r"\binfiloop\b", re.IGNORECASE)),
    ("TALA", re.compile(r"\bTALA\b")),
    ("FLM", re.compile(r"\bFLM\b")),
    ("MuonQ", re.compile(r"\bmuonq\b", re.IGNORECASE)),
    ("NVFP4", re.compile(r"\bnvfp4\b", re.IGNORECASE)),
)

_POSIX_HOME_RE = re.compile(r"(?:/Users/|/home/)[A-Za-z0-9._-]+/")
_WIN_HOME_RE = re.compile(r"[A-Za-z]:\\Users\\|\brongj\b", re.IGNORECASE)
_BODY_WEBLINK_RE = re.compile(r"\\(?:url|href)\s*\{|https?://|www\.", re.IGNORECASE)
_BARE_DEC_PCT_OR_PP_RE = re.compile(
    r"(?<![A-Za-z0-9_\\])(\d+(?:[.,]|\{,\})\d+)\s*(?:\\,|~|\s)*(?:\\%|%|pp\b)"
)
_BARE_INT_PP_RE = re.compile(r"(?<![A-Za-z0-9_\\])(\d+)\s*(?:\\,|~|\s)*\bpp\b")
_SIUNITX_DEC_RE = re.compile(r"\\(?:num|SI|qty)\s*\{\s*(\d+(?:[.,]|\{,\})\d+)\s*\}")
_TABULAR_FLOAT_CELL_RE = re.compile(
    r"^[+-]?\d+(?:[.,]|\{,\})\d+(?:\s*(?:\\,|~)*(?:pp|ms|s|B|KB|MB|MiB|GB|GiB|b/elem|bits/elem|\\%|x|\\times))?$"
)
_LENGTH_ARG_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:cm|mm|pt|em|ex|in|\\textwidth|\\linewidth|\\columnwidth|\\textheight|\\paperwidth|\\paperheight)\b"
)
_GRAPHICSPATH_RE = re.compile(r"\\graphicspath\{((?:\{[^}]+\})+)\}")
_SCOPE_START = "% SCOPE_BOUNDARY_START"
_SCOPE_END = "% SCOPE_BOUNDARY_END"


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize_tex_umlauts(text: str) -> str:
    repls = (
        (r'{\"a}', "ä"), (r'\"a', "ä"),
        (r'{\"A}', "Ä"), (r'\"A', "Ä"),
        (r'{\"o}', "ö"), (r'\"o', "ö"),
        (r'{\"O}', "Ö"), (r'\"O', "Ö"),
        (r'{\"u}', "ü"), (r'\"u', "ü"),
        (r'{\"U}', "Ü"), (r'\"U', "Ü"),
        (r"{\ss}", "ß"),
    )
    out = text
    for src, dst in repls:
        out = out.replace(src, dst)
    out = re.sub(r"\\ss(?:\{\}|\b)", "ß", out)
    return out


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _compile_oos_specs(patterns: Optional[Sequence[str]]) -> List[Tuple[str, re.Pattern[str]]]:
    base = dict(DEFAULT_OUT_OF_SCOPE_SPECS)
    specs: List[Tuple[str, re.Pattern[str]]] = []
    seen: Set[str] = set()
    for pat in patterns or [k for k, _ in DEFAULT_OUT_OF_SCOPE_SPECS]:
        if pat in seen:
            continue
        seen.add(pat)
        if pat in base:
            specs.append((pat, base[pat]))
        else:
            escaped = re.escape(pat).replace(r"\_", r"(?:\\?_|\s*)")
            specs.append((pat, re.compile(escaped, re.IGNORECASE)))
    for pat, rgx in DEFAULT_OUT_OF_SCOPE_SPECS:
        if pat not in seen:
            specs.append((pat, rgx))
    return specs


def _split_scope_boundary(raw_tex: str, *, label: str) -> Tuple[str, List[Tuple[str, int]], List[str]]:
    lines = raw_tex.splitlines()
    outside_lines: List[str] = []
    blocks: List[Tuple[str, int]] = []
    errors: List[str] = []

    in_block = False
    block_start_line = 0
    buf: List[str] = []

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped == _SCOPE_START:
            if in_block:
                errors.append(f"{label}:{lineno}: nested {_SCOPE_START} inside open scope boundary")
            else:
                in_block = True
                block_start_line = lineno
                buf = []
            outside_lines.append("")
            continue
        if stripped == _SCOPE_END:
            if not in_block:
                errors.append(f"{label}:{lineno}: unmatched {_SCOPE_END} without {_SCOPE_START}")
            else:
                blocks.append(("\n".join(buf), block_start_line))
                in_block = False
                buf = []
            outside_lines.append("")
            continue
        if in_block:
            buf.append(line)
            outside_lines.append("")
        else:
            outside_lines.append(line)

    if in_block:
        errors.append(f"{label}:{block_start_line}: unclosed {_SCOPE_START} missing {_SCOPE_END}")

    return "\n".join(outside_lines), blocks, errors


def validate_scope_boundary_blocks(
    blocks_by_file: Sequence[Tuple[str, str, int]],
    *,
    allowed_section_id: str = "sec6_formal_grenzen",
) -> List[str]:
    errors: List[str] = []
    if len(blocks_by_file) > 1:
        locs = ", ".join(f"{lbl}:{ln}" for lbl, _, ln in blocks_by_file)
        errors.append(f"Multiple SCOPE_BOUNDARY blocks found ({len(blocks_by_file)} > 1): {locs}")
    for lbl, raw_block, lineno in blocks_by_file:
        fname = Path(lbl).name
        if fname.startswith("sec") and not fname.startswith(allowed_section_id):
            errors.append(
                f"{lbl}:{lineno}: SCOPE_BOUNDARY block only allowed in {allowed_section_id}, found in {fname}"
            )
        clean_block = powf._strip_tex_comments(raw_block).strip()
        if not clean_block:
            errors.append(f"{lbl}:{lineno}: empty SCOPE_BOUNDARY block")
            continue
        if re.search(r"\n\s*\n", clean_block) or re.search(r"\\par\b", clean_block):
            errors.append(f"{lbl}:{lineno}: SCOPE_BOUNDARY block must be at most 1 compact paragraph")
        if re.search(r"\\(?:sub){0,2}section\b|\\paragraph\b|\\begin\{(?:table|figure|itemize|enumerate)\}", clean_block):
            errors.append(f"{lbl}:{lineno}: SCOPE_BOUNDARY block must not contain headings, lists, or floats")
        if len(clean_block) > SCOPE_BOUNDARY_MAX_CHARS:
            errors.append(
                f"{lbl}:{lineno}: SCOPE_BOUNDARY block has {len(clean_block)} chars > {SCOPE_BOUNDARY_MAX_CHARS}"
            )
    return errors


def check_bib_hygiene(bib_text: str, oos_specs: Sequence[Tuple[str, re.Pattern[str]]]) -> Tuple[List[str], Set[str]]:
    errors: List[str] = []
    if "\t" in bib_text:
        errors.append("references.bib: contains literal TAB character")

    non_ascii = sorted({ch for ch in bib_text if ord(ch) > 127})
    if non_ascii:
        errors.append(f"references.bib: contains non-ASCII character(s): {non_ascii[:10]}")

    entries = powf.parse_bib_entries(bib_text)
    seen: Set[str] = set()
    dup_keys: List[str] = []
    for ent in entries:
        key = ent["key"]
        if key in seen and key not in dup_keys:
            dup_keys.append(key)
        seen.add(key)
    if dup_keys:
        errors.append(f"references.bib: duplicate BibTeX keys: {dup_keys}")

    if re.search(r"\band\s+others\b", bib_text, re.IGNORECASE):
        errors.append("references.bib: contains forbidden 'and others'")
    if re.search(r"\byear\s*=\s*\{?2027\}?", bib_text, re.IGNORECASE):
        errors.append("references.bib: contains forbidden year=2027")

    for code, pat in powf.RETIRED_ERRATA_PATTERNS:
        if pat.search(bib_text):
            errors.append(f"references.bib: retired errata pattern matched ({code})")

    clean_bib = powf._strip_tex_comments(bib_text)
    for oos_name, oos_re in oos_specs:
        if oos_re.search(clean_bib):
            errors.append(f"references.bib: out-of-scope pattern {oos_name!r} detected")

    return errors, seen


def _scan_pii_in_text(text: str, label: str) -> List[str]:
    errors: List[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        # Allow legitimate project metadata lines ("Projekt-ID: 126724")
        sanitized = line.replace("Projekt-ID: 126724", "Projekt-ID: [ID]")
        if spp.LOCALPATH.search(sanitized) or _POSIX_HOME_RE.search(sanitized) or _WIN_HOME_RE.search(sanitized):
            errors.append(f"{label}:{lineno}: local filesystem user path or username exposed")
        for rule in spp.RULES:
            if not spp._line_might_match(rule.key, sanitized):
                continue
            for m in rule.pattern.finditer(sanitized):
                if rule.key == "contact" and spp.email_is_intended(m.group(0)):
                    continue
                errors.append(f"{label}:{lineno}: PII rule {rule.key!r} matched")
                break
    return errors


def _strip_preamble(clean_tex: str) -> str:
    m = re.search(r"\\begin\{document\}", clean_tex)
    return clean_tex[m.end() :] if m else clean_tex


def _mask_layout_lengths(body_tex: str) -> str:
    masked = powf._mask_verbatim_and_urls(body_tex, mask_urls=True)
    masked = re.sub(
        r"\\includegraphics\s*\[[^\]]*\]",
        lambda m: " " * len(m.group(0)),
        masked,
    )
    masked = re.sub(
        r"\\(?:vspace|hspace|setlength|addtolength|rule)\*?\s*(?:\{[^{}]*\})+",
        lambda m: " " * len(m.group(0)),
        masked,
    )
    masked = _LENGTH_ARG_RE.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def check_bare_numbers_in_tex(
    clean_tex: str,
    *,
    label: str,
    is_numbers_file: bool = False,
    is_tables_file: bool = False,
    tables_macro_verified: bool = False,
) -> List[str]:
    if is_numbers_file:
        return []

    errors: List[str] = []
    body = _strip_preamble(clean_tex)
    masked_body = _mask_layout_lengths(body)

    if is_tables_file:
        if tables_macro_verified:
            return []
        for t_idx, block in enumerate(powf._TEX_TABULAR_RE.findall(masked_body), start=1):
            for raw_row in re.split(r"\\\\(?:\[[^\]]*\])?", block):
                for raw_cell in raw_row.split("&"):
                    cell = re.sub(
                        r"\\(?:toprule|midrule|bottomrule|hline|cline\{[^}]*\}|scriptsize|tiny|footnotesize)\b",
                        " ",
                        raw_cell,
                    ).strip()
                    if not cell or re.search(r"\\vSix[A-Za-z0-9]+", cell):
                        continue
                    unwrapped = re.sub(r"\\(?:textbf|emph|texttt|mathrm|text)\{([^{}]*)\}", r"\1", cell).strip()
                    if _BARE_DEC_PCT_OR_PP_RE.search(cell) or _TABULAR_FLOAT_CELL_RE.fullmatch(unwrapped):
                        errors.append(f"{label}: tabular[{t_idx}] contains bare unmacroed cell {cell!r}")
        return errors

    prose_no_title = re.sub(
        r"\\begin\{titlepage\}.*?\\end\{titlepage\}",
        lambda m: "\n" * m.group(0).count("\n"),
        masked_body,
        flags=re.DOTALL,
    )

    for lineno, line in enumerate(prose_no_title.splitlines(), start=1):
        for m in _BARE_DEC_PCT_OR_PP_RE.finditer(line):
            errors.append(f"{label}: bare handwritten decimal %/pp {m.group(0)!r} in prose: {line.strip()[:100]!r}")
        for m in _BARE_INT_PP_RE.finditer(line):
            errors.append(f"{label}: bare handwritten pp figure {m.group(0)!r} in prose: {line.strip()[:100]!r}")
        for m in _SIUNITX_DEC_RE.finditer(line):
            errors.append(f"{label}: bare handwritten siunitx float {m.group(0)!r} in prose: {line.strip()[:100]!r}")

    for t_idx, block in enumerate(powf._TEX_TABULAR_RE.findall(prose_no_title), start=1):
        for raw_row in re.split(r"\\\\(?:\[[^\]]*\])?", block):
            for raw_cell in raw_row.split("&"):
                cell = re.sub(
                    r"\\(?:toprule|midrule|bottomrule|hline|cline\{[^}]*\}|scriptsize|tiny|footnotesize)\b",
                    " ",
                    raw_cell,
                ).strip()
                if not cell or re.search(r"\\vSix[A-Za-z0-9]+", cell):
                    continue
                unwrapped = re.sub(r"\\(?:textbf|emph|texttt|mathrm|text)\{([^{}]*)\}", r"\1", cell).strip()
                if _TABULAR_FLOAT_CELL_RE.fullmatch(unwrapped):
                    errors.append(f"{label}: hand-written tabular[{t_idx}] contains bare float cell {cell!r}")

    return errors


def check_style_and_errata(clean_tex: str, *, label: str) -> List[str]:
    errors: List[str] = []
    squashed = _squash(_normalize_tex_umlauts(clean_tex))

    for code, pat in powf.AI_SLOP_PATTERNS + EXTRA_EN_SLOP_PATTERNS + GERMAN_SLOP_PATTERNS:
        m = pat.search(squashed)
        if m:
            errors.append(f"{label}: banned AI/marketing slop ({code}): {m.group(0)!r}")

    for code, pat in powf.ANTHROPOMORPHISM_PATTERNS + GERMAN_ANTHROPOMORPHISM_PATTERNS:
        m = pat.search(squashed)
        if m:
            errors.append(f"{label}: forbidden anthropomorphism ({code}): {m.group(0)!r}")

    for code, pat in powf.RETIRED_ERRATA_PATTERNS + EXTRA_ERRATA_PATTERNS + V61_REGRESSION_PATTERNS:
        m = pat.search(clean_tex)
        if m:
            errors.append(f"{label}: retired errata / placeholder ({code}): {m.group(0)!r}")

    return errors


def _mask_formal_artifacts_table(clean_tex: str) -> str:
    """Strip ONLY the \\vSixTableFormalAndArtifacts table block up to its matching \\end{table}."""
    marker = r"\newcommand{\vSixTableFormalAndArtifacts}"
    idx = clean_tex.find(marker)
    if idx < 0:
        return clean_tex
    end_tok = r"\end{table}"
    end_idx = clean_tex.find(end_tok, idx)
    if end_idx < 0:
        return clean_tex[:idx]
    close_brace = clean_tex.find("}", end_idx + len(end_tok))
    cut_end = (close_brace + 1) if close_brace >= 0 else (end_idx + len(end_tok))
    return clean_tex[:idx] + clean_tex[cut_end:]


def check_v61_dev_code_hygiene(clean_tex: str, *, label: str, is_numbers_file: bool = False, is_tables_file: bool = False) -> List[str]:
    if is_numbers_file:
        return []
    body = _mask_formal_artifacts_table(clean_tex) if is_tables_file else clean_tex
    # Ignore LaTeX \label{...} / \ref{...} / \cite{...} keys
    body_no_keys = re.sub(r"\\(?:label|ref|eqref|cite|input|include)\{[^{}]*\}", " ", body)
    errors: List[str] = []
    for m in INTERNAL_DEV_CODE_RE.finditer(body_no_keys):
        errors.append(f"{label}: internal dev code {m.group(0)!r} in prose/table (map only in tab:v6-formal-artifacts)")
    return errors


def _resolve_graphics_target(raw_target: str, *, paper_dir: Path, graphics_dirs: Sequence[Path]) -> Optional[Path]:
    t = raw_target.strip()
    if not t:
        return None
    exts = ("",) if Path(t).suffix else (".pdf", ".png", ".jpg", ".jpeg", "")
    search_bases = [paper_dir] + list(graphics_dirs)
    for base in search_bases:
        for ext in exts:
            cand = base / (t + ext)
            if cand.is_file():
                return cand.resolve()
    return None


def check_tex_tree(
    paper_dir: Path,
    *,
    main_tex_name: str = DEFAULT_MAIN_TEX,
    numbers_tex_name: str = DEFAULT_NUMBERS_TEX,
    tables_tex_name: str = DEFAULT_TABLES_TEX,
    bib_name: str = DEFAULT_BIB_FILE,
    outline_name: str = DEFAULT_OUTLINE_FILE,
    skip_macro_check: bool = False,
    strict: bool = False,
    macro_gen_script: Path = DEFAULT_MACRO_GEN,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []

    if not paper_dir.is_dir():
        return {"ok": False, "errors": [f"Missing paper directory: {paper_dir}"], "warnings": [], "src_paths": []}

    tables_macro_verified = False
    if not skip_macro_check:
        if not macro_gen_script.is_file():
            errors.append(f"Missing macro generator script: {_rel(macro_gen_script)} (pass --skip-macro-check to bypass)")
        else:
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(macro_gen_script), "--check"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0:
                detail = (proc.stdout + "\n" + proc.stderr).strip()
                errors.append(f"{macro_gen_script.name} --check failed (exit {proc.returncode}): {detail[:400]}")
            else:
                tables_macro_verified = True

    outline_path = paper_dir / outline_name
    outline_obj: Optional[Dict[str, Any]] = None
    oos_patterns: Optional[List[str]] = None
    allowed_boundary_sec = "sec6_formal_grenzen"
    macro_prefix = "vSix"
    if not outline_path.is_file():
        errors.append(f"Missing outline contract: {_rel(outline_path)}")
    else:
        try:
            outline_obj = powf._load_json_strict(outline_path)
            for fnd in powf.validate_outline_blueprint(outline_obj):
                errors.append(f"outline_contract [{fnd['code']}]: {fnd['detail']}")
            if outline_obj.get("title") != EXACT_MAIN_TITLE:
                errors.append(
                    f"outline_contract title mismatch: got {outline_obj.get('title')!r}, expected {EXACT_MAIN_TITLE!r}"
                )
            secs = outline_obj.get("sections", [])
            page_sum = sum(float(s.get("page_budget", 0.0)) for s in secs if isinstance(s, dict))
            if page_sum > MAIN_TEXT_LIMIT_PAGES:
                errors.append(f"outline_contract page_budget sum {page_sum:.2f} > {MAIN_TEXT_LIMIT_PAGES}")
            for s in secs:
                if isinstance(s, dict):
                    for ev in s.get("evidence_sources", []):
                        ev_p = REPO / str(ev)
                        if not ev_p.is_file():
                            errors.append(f"outline_contract missing evidence_source {ev!r}")
            macro_prefix = str(outline_obj.get("macro_prefix") or "vSix")
            oos_patterns = outline_obj.get("forbidden_out_of_scope_patterns")
            sbp = outline_obj.get("scope_boundary_policy") or {}
            if isinstance(sbp, dict) and sbp.get("allowed_section_id"):
                allowed_boundary_sec = str(sbp["allowed_section_id"])
            errors.extend(_scan_pii_in_text(outline_path.read_text(encoding="utf-8"), outline_name))
        except Exception as exc:
            errors.append(f"Failed to parse {_rel(outline_path)}: {exc}")

    oos_specs = _compile_oos_specs(oos_patterns)

    bib_path = paper_dir / bib_name
    bib_keys: Set[str] = set()
    if not bib_path.is_file():
        errors.append(f"Missing BibTeX file: {_rel(bib_path)}")
    else:
        bib_text = bib_path.read_text(encoding="utf-8")
        bib_errs, bib_keys = check_bib_hygiene(bib_text, oos_specs)
        errors.extend(bib_errs)
        errors.extend(_scan_pii_in_text(bib_text, bib_name))

    if outline_obj is not None and bib_keys:
        for sec in outline_obj.get("sections", []):
            if isinstance(sec, dict):
                missing_cands = [k for k in sec.get("citation_candidates", []) if k not in bib_keys]
                if missing_cands:
                    errors.append(
                        f"outline_contract section {sec.get('id', sec.get('name'))} references unknown citation_candidates: {missing_cands}"
                    )

    main_tex_path = paper_dir / main_tex_name
    if not main_tex_path.is_file():
        errors.append(f"Missing main TeX file: {_rel(main_tex_path)}")
        return {
            "ok": False,
            "errors": errors,
            "warnings": warnings,
            "src_paths": [p for p in (outline_path, bib_path) if p.is_file()],
            "bib_keys": sorted(bib_keys),
            "oos_specs": oos_specs,
        }

    tex_paths = sorted(p for p in paper_dir.rglob("*.tex") if p.is_file())
    defined_macros: Set[str] = set()
    newif_flags: Set[str] = set()
    cited_keys: Set[str] = set()
    used_pref_macros: Set[str] = set()
    all_unit_docs: List[Tuple[Path, str]] = []
    scope_blocks: List[Tuple[str, str, int]] = []
    graphics_dirs: List[Path] = [paper_dir / "figures"]
    src_paths: List[Path] = list(tex_paths)
    if bib_path.is_file():
        src_paths.append(bib_path)

    main_clean = powf._strip_tex_comments(main_tex_path.read_text(encoding="utf-8"))
    for gp_grp in _GRAPHICSPATH_RE.findall(main_clean):
        for sub in re.findall(r"\{([^}]+)\}", gp_grp):
            graphics_dirs.append((paper_dir / sub.strip()).resolve())

    for tok in JUFO_REQUIRED_LAYOUT_TOKENS:
        if tok not in main_clean:
            errors.append(f"{main_tex_name}: missing required Jufo layout token {tok!r}")
    main_squashed = _squash(_normalize_tex_umlauts(main_clean))
    for req_tp in JUFO_TITLE_PAGE_REQUIRED + JUFO_FRONTMATTER_REQUIRED:
        if _squash(req_tp) not in main_squashed:
            errors.append(f"{main_tex_name}: missing required Jufo title/frontmatter string {req_tp!r}")
    if _squash(EXACT_MAIN_TITLE) not in main_squashed:
        errors.append(f"{main_tex_name}: missing exact T2 title {EXACT_MAIN_TITLE!r}")

    visited_inputs: Set[Path] = {main_tex_path.resolve()}

    def _check_inputs_recursive(cur_path: Path, clean_txt: str) -> None:
        for raw_target in powf._INPUT_RE.findall(clean_txt):
            resolved = powf._resolve_tex_input_path(raw_target, current_dir=cur_path.parent, paper_dir=paper_dir)
            if resolved is None:
                errors.append(f"{_rel(cur_path)}: unresolved \\input / \\include target {raw_target!r}")
                continue
            if resolved in visited_inputs:
                continue
            visited_inputs.add(resolved)
            sub_clean = powf._strip_tex_comments(resolved.read_text(encoding="utf-8"))
            _check_inputs_recursive(resolved, sub_clean)

    _check_inputs_recursive(main_tex_path, main_clean)

    pref_use_re = re.compile(rf"\\({re.escape(macro_prefix)}[A-Za-z0-9]+)\b")

    for tp in tex_paths:
        rel_tp = _rel(tp)
        raw_bytes = tp.read_bytes()
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            errors.append(f"{rel_tp}: contains UTF-8 BOM")
        if b"\r\n" in raw_bytes:
            errors.append(f"{rel_tp}: contains CRLF line endings (expected LF)")
        raw_txt = raw_bytes.decode("utf-8")
        if "\t" in raw_txt:
            errors.append(f"{rel_tp}: contains literal TAB character")
        errors.extend(_scan_pii_in_text(raw_txt, rel_tp))

        outside_raw, blocks, split_errs = _split_scope_boundary(raw_txt, label=rel_tp)
        errors.extend(split_errs)
        for blk_txt, blk_ln in blocks:
            scope_blocks.append((rel_tp, blk_txt, blk_ln))

        clean_full = powf._strip_tex_comments(raw_txt)
        clean_outside = powf._strip_tex_comments(outside_raw)
        all_unit_docs.append((tp.resolve(), clean_full))

        # No body weblinks allowed in any .tex file
        m_url = _BODY_WEBLINK_RE.search(_strip_preamble(clean_full))
        if m_url:
            errors.append(f"{rel_tp}: forbidden body weblink detected ({m_url.group(0)!r})")

        defined_macros.update(powf._NEWCMD_RE.findall(clean_full))
        defined_macros.update(m1 or m2 for m1, m2 in powf._NEWCMD_STRICT_RE.findall(clean_full) if (m1 or m2))
        newif_flags.update(powf._NEWIF_RE.findall(clean_full))

        if "exttt" in clean_full.replace("\\texttt", ""):
            errors.append(f"{rel_tp}: contains corrupted 'exttt' sequence")
        if "\\vFive" in clean_full:
            errors.append(f"{rel_tp}: contains stale \\vFive macro (expected \\{macro_prefix})")

        for grp in powf._USEPKG_RE.findall(clean_full):
            for pkg in (p.strip() for p in grp.split(",")):
                if pkg in powf.BANNED_ONLINE_TEX_PACKAGES:
                    errors.append(f"{rel_tp}: banned non-offline package {pkg!r}")

        if re.search(r"\\appendix\b|\\begin\{appendix\}", clean_full):
            errors.append(f"{rel_tp}: forbidden \\appendix detected (Jugend forscht forbids appendices)")

        for grp in powf._CITE_RE.findall(clean_full):
            for part in grp.split(","):
                k = part.strip()
                if k:
                    cited_keys.add(k)
                    if bib_keys and k not in bib_keys:
                        errors.append(f"{rel_tp}: undefined \\cite key {k!r}")

        for m_inc in powf._INCGRAPHICS_RE.finditer(clean_full):
            tgt = m_inc.group(2).strip()
            resolved_fig = _resolve_graphics_target(tgt, paper_dir=paper_dir, graphics_dirs=graphics_dirs)
            if resolved_fig is None:
                errors.append(f"{rel_tp}: missing \\includegraphics target {tgt!r}")
            else:
                src_paths.append(resolved_fig)

        is_num = tp.name == numbers_tex_name
        is_tab = tp.name == tables_tex_name
        errors.extend(
            check_bare_numbers_in_tex(
                clean_full,
                label=rel_tp,
                is_numbers_file=is_num,
                is_tables_file=is_tab,
                tables_macro_verified=tables_macro_verified,
            )
        )

        used_pref_macros.update(pref_use_re.findall(clean_full))
        errors.extend(check_style_and_errata(clean_full, label=rel_tp))
        errors.extend(
            check_v61_dev_code_hygiene(
                clean_full,
                label=rel_tp,
                is_numbers_file=is_num,
                is_tables_file=is_tab,
            )
        )

        for oos_name, oos_re in oos_specs:
            if oos_re.search(clean_outside):
                errors.append(f"{rel_tp}: forbidden out-of-scope keyword {oos_name!r} outside SCOPE_BOUNDARY")

        for fnd in powf._audit_bare_ampersands(clean_full, source_label=rel_tp):
            errors.append(f"{fnd['code']}: {fnd['detail']}")
        for fnd in powf._audit_markdown_bold(clean_full, source_label=rel_tp):
            errors.append(f"{fnd['code']}: {fnd['detail']}")
        for fnd in powf.audit_figures_in_tex(clean_full):
            errors.append(f"{rel_tp} [{fnd['code']}]: {fnd['detail']}")

    errors.extend(validate_scope_boundary_blocks(scope_blocks, allowed_section_id=allowed_boundary_sec))

    for fnd in powf._audit_duplicate_newcommand_defs(all_unit_docs, repo_root=REPO):
        errors.append(f"{fnd['code']}: {fnd['detail']}")

    for mname in sorted(used_pref_macros):
        if mname.endswith(("true", "false")) and any(mname == f + suf for f in newif_flags for suf in ("true", "false")):
            continue
        if mname.startswith("if") and mname[2:] in newif_flags:
            continue
        if mname not in defined_macros:
            errors.append(f"Undefined \\{macro_prefix} macro used in TeX: \\{mname}")

    if bib_keys:
        unused = sorted(bib_keys - cited_keys)
        if unused:
            msg = f"references.bib has {len(unused)} uncited key(s): {unused}"
            if strict:
                errors.append(msg)
            else:
                warnings.append(msg)

    if strict and outline_obj is not None:
        for sec in outline_obj.get("sections", []):
            if not isinstance(sec, dict):
                continue
            for req_m in sec.get("required_macros", []):
                mclean = str(req_m).lstrip("\\")
                if mclean not in defined_macros:
                    errors.append(f"outline_contract macro \\{mclean} (section {sec.get('id')}) is not defined in TeX")
                elif mclean not in used_pref_macros:
                    errors.append(f"outline_contract macro \\{mclean} (section {sec.get('id')}) is never referenced in TeX")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "src_paths": src_paths,
        "bib_keys": sorted(bib_keys),
        "cited_keys": sorted(cited_keys),
        "defined_macros": len(defined_macros),
        "oos_specs": oos_specs,
    }


def find_jufo_v6_page_bounds(page_texts: Sequence[str]) -> Tuple[Optional[int], Optional[int], List[Dict[str, Any]]]:
    first_main: Optional[int] = None
    bib_page: Optional[int] = None
    page_map: List[Dict[str, Any]] = []

    for idx, raw_txt in enumerate(page_texts):
        pnum = idx + 1
        lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
        is_toc = "Inhaltsverzeichnis" in raw_txt
        role = "body"
        if idx == 0:
            role = "titlepage"
        elif is_toc:
            role = "toc"
        elif first_main is None and idx > 0 and re.search(r"(?m)^\s*1\s+Einleitung\b", raw_txt):
            first_main = pnum
            role = "main_start"
        elif first_main is not None and pnum > first_main and bib_page is None and re.search(
            r"(?m)^\s*(?:Literatur|Literaturverzeichnis)\b", raw_txt
        ):
            bib_page = pnum
            role = "bibliography"
        elif idx > 0 and first_main is None:
            role = "frontmatter"
        elif bib_page is not None and pnum > bib_page:
            role = "backmatter"

        page_map.append(
            {
                "page": pnum,
                "role": role,
                "chars": len(raw_txt),
                "head": lines[0][:80] if lines else "",
                "tail": lines[-1][:40] if lines else "",
            }
        )
    return first_main, bib_page, page_map


def check_pdf_artifact(
    page_texts: Sequence[str],
    all_fonts: Sequence[str],
    unembedded_fonts: Sequence[str],
    size_bytes: int,
    *,
    oos_specs: Optional[Sequence[Tuple[str, re.Pattern[str]]]] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    errors: List[str] = []

    if size_bytes <= 0:
        errors.append(f"PDF file is empty ({size_bytes} bytes)")
    elif size_bytes > MAX_PDF_BYTES:
        errors.append(f"PDF size {size_bytes / 1e6:.2f} MB exceeds 30 MB limit")

    if not all_fonts:
        errors.append("PDF reports zero font resources")
    elif unembedded_fonts:
        errors.append(f"PDF has non-embedded fonts: {list(unembedded_fonts)}")

    title_txt = _squash(page_texts[0]) if page_texts else ""
    for req in JUFO_TITLE_PAGE_REQUIRED:
        if _squash(req) not in title_txt:
            errors.append(f"PDF title page missing required string {req!r}")
    if _squash("Kausale Abwehr stiller Parameter-Fabrikation") not in title_txt:
        errors.append("PDF title page missing T2 main title phrase")

    front_txt = _squash(" ".join(page_texts[1:3])) if len(page_texts) > 1 else ""
    front_raw = "\n".join(page_texts[1:3]) if len(page_texts) > 1 else ""
    for req in JUFO_FRONTMATTER_REQUIRED:
        if _squash(req) not in front_txt:
            errors.append(f"PDF frontmatter missing required heading {req!r}")
    if re.search(r"C\s*=\s*1(?:\s*\n\s*6|\s+6)\b", front_raw):
        errors.append("PDF Projektüberblick splits 'C=16' across a line break ('C=1 / 6')")
    if not re.search(r"C\s*=\s*16\b", front_txt):
        errors.append("PDF Projektüberblick missing intact 'C=16' token")

    first_main, bib_page, page_map = find_jufo_v6_page_bounds(page_texts)
    main_text_pages: Optional[int] = None
    if first_main is None:
        errors.append("PDF missing '1 Einleitung' main-text start marker (excluding TOC)")
    if bib_page is None:
        errors.append("PDF missing 'Literatur' bibliography start marker")
    if first_main is not None and bib_page is not None:
        bib_lines = [ln.strip() for ln in page_texts[bib_page - 1].splitlines() if ln.strip()]
        bib_starts_page = bool(bib_lines and re.match(r"^(?:Literatur|Literaturverzeichnis)\b", bib_lines[0]))
        main_text_pages = (bib_page - first_main) if bib_starts_page else (bib_page - first_main + 1)
        if main_text_pages <= 0:
            errors.append(f"Invalid main-text span: first_main={first_main}, bib_page={bib_page}")
        elif main_text_pages > MAIN_TEXT_LIMIT_PAGES:
            errors.append(
                f"Main text spans {main_text_pages} pages (pages {first_main}..{first_main + main_text_pages - 1}), "
                f"exceeding Jugend forscht limit of {MAIN_TEXT_LIMIT_PAGES}"
            )

    full_text = "\n".join(page_texts)
    pua_hits = sorted({f"U+{ord(ch):04X}" for ch in _PUA_GLYPH_RE.findall(full_text)})
    if pua_hits:
        errors.append(f"PDF contains forbidden PUA/tofu glyph(s): {pua_hits[:10]}")
    if "??" in full_text or "[?]" in full_text:
        errors.append("PDF contains unresolved reference marker ('??' or '[?]')")
    if re.search(r"\bUndefined\b", full_text):
        errors.append("PDF contains 'Undefined' text marker")
    if re.search(r"(?m)^\s*(?:Anhang|Appendix)\b", full_text):
        errors.append("PDF contains forbidden Appendix / Anhang heading")
    for code, pat in V61_REGRESSION_PATTERNS:
        m = pat.search(full_text)
        if m:
            errors.append(f"PDF regression gate ({code}) matched: {m.group(0)!r}")
    # Scan PDF text for leaked bare S8 / S8-Tr. / ApexOmega outside the formal artifacts table
    for p_idx, p_txt in enumerate(page_texts, start=1):
        # Allow internal ID mapping solely inside the page containing tab:v6-formal-artifacts
        if "SHA-256 (Dateirolle)" in p_txt and "JufoV6.SL2Prop41" in p_txt:
            # Even on the formal artifacts page, disallow bare S8 prose leaks like "S8-Permut."
            if re.search(r"\bS8-(?:Permut|Reihenfolge|Lauf|Track)\b", p_txt):
                errors.append(f"PDF p.{p_idx}: bare S8 prose leak inside formal artifacts page")
            continue
        m_dev = INTERNAL_DEV_CODE_RE.search(p_txt)
        if m_dev:
            errors.append(f"PDF p.{p_idx}: internal dev code {m_dev.group(0)!r} leaked outside tab:v6-formal-artifacts")
    errors.extend(_scan_pii_in_text(full_text, "PDF"))

    for oos_name, oos_re in oos_specs or DEFAULT_OUT_OF_SCOPE_SPECS:
        matches = oos_re.findall(full_text)
        if len(matches) > 0:
            errors.append(
                f"PDF contains {len(matches)} occurrence(s) of out-of-scope term {oos_name!r}"
            )

    info = {
        "total_pages": len(page_texts),
        "size_bytes": size_bytes,
        "first_main_page": first_main,
        "bib_page": bib_page,
        "main_text_pages": main_text_pages,
        "fonts_total": len(all_fonts),
        "fonts_unembedded": list(unembedded_fonts),
        "page_map": page_map,
    }
    return errors, info


def check_tectonic_log(log_path: Path, *, strict: bool = False) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    if not log_path.is_file():
        return errors, warnings

    raw_bytes = log_path.read_bytes()
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw_bytes.decode("utf-16", errors="replace")
    else:
        text = raw_bytes.decode("utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.startswith("!") or "Undefined control sequence" in line or "Emergency stop" in line:
            errors.append(f"{log_path.name}:{lineno}: LaTeX error: {line.strip()}")
        if re.search(
            r"(?:Reference|Citation)\s+`[^']+'\s+on\s+page\s+\d+\s+undefined|"
            r"There were undefined (?:references|citations)|"
            r"There were multiply-defined labels",
            line,
        ):
            errors.append(f"{log_path.name}:{lineno}: {line.strip()}")
        m_ov = re.search(r"Overfull \\hbox \(([0-9]+(?:\.[0-9]+)?)pt too wide\)", line)
        if m_ov:
            pts = float(m_ov.group(1))
            if strict and pts > OVERFULL_STRICT_MAX_PT:
                errors.append(f"{log_path.name}:{lineno}: Overfull \\hbox {pts:.2f}pt > {OVERFULL_STRICT_MAX_PT:.1f}pt")
            else:
                warnings.append(f"{log_path.name}:{lineno}: Overfull \\hbox {pts:.2f}pt")
    return errors, warnings


def run_check(
    paper_dir: Path,
    *,
    pdf_path: Optional[Path] = None,
    tex_only: bool = False,
    strict: bool = False,
    skip_macro_check: bool = False,
    json_out: bool = False,
) -> int:
    res = check_tex_tree(paper_dir, skip_macro_check=skip_macro_check, strict=strict)
    errors: List[str] = list(res["errors"])
    warnings: List[str] = list(res["warnings"])
    pdf_info: Optional[Dict[str, Any]] = None

    if not tex_only:
        target_pdf = pdf_path or (paper_dir / DEFAULT_PDF_FILE)
        if not target_pdf.is_file():
            errors.append(f"Compiled PDF not found: {_rel(target_pdf)} (run with --tex-only before compilation)")
        else:
            if strict:
                pdf_mtime = target_pdf.stat().st_mtime
                for sp in res.get("src_paths", []):
                    if sp.exists() and sp.stat().st_mtime > pdf_mtime + 0.05:
                        errors.append(f"Stale PDF: {sp.name} is newer than {target_pdf.name}")

            import pypdf

            reader = pypdf.PdfReader(str(target_pdf))
            page_texts = [(p.extract_text() or "") for p in reader.pages]
            all_fonts, unembedded = check_submission_pdf.embedded_fonts(reader)
            pdf_errs, pdf_info = check_pdf_artifact(
                page_texts,
                all_fonts,
                unembedded,
                target_pdf.stat().st_size,
                oos_specs=res.get("oos_specs"),
            )
            errors.extend(pdf_errs)
            # Scan individual figure PDFs for PUA glyphs and leaked internal dev codes
            fig_dir = paper_dir / "figures"
            if fig_dir.is_dir():
                for fpdf in sorted(fig_dir.glob("*.pdf")):
                    f_reader = pypdf.PdfReader(str(fpdf))
                    f_txt = "\n".join((fp.extract_text() or "") for fp in f_reader.pages)
                    f_pua = sorted({f"U+{ord(ch):04X}" for ch in _PUA_GLYPH_RE.findall(f_txt)})
                    if f_pua:
                        errors.append(f"Figure {fpdf.name} contains PUA/tofu glyph(s): {f_pua[:10]}")
                    m_fdev = INTERNAL_DEV_CODE_RE.search(f_txt)
                    if m_fdev:
                        errors.append(f"Figure {fpdf.name} leaks internal dev code {m_fdev.group(0)!r}")

            for log_cand in (paper_dir / "tectonic.log", target_pdf.with_suffix(".log")):
                if log_cand.is_file():
                    l_errs, l_warns = check_tectonic_log(log_cand, strict=strict)
                    errors.extend(l_errs)
                    warnings.extend(l_warns)
                    break

    ok = len(errors) == 0
    payload = {
        "schema": "jufo.v6_causal_guard.check/1",
        "ok": ok,
        "mode": "tex_only" if tex_only else ("strict" if strict else "default"),
        "paper_dir": _rel(paper_dir),
        "n_errors": len(errors),
        "n_warnings": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "bib_entries": len(res.get("bib_keys", [])),
        "defined_macros": res.get("defined_macros", 0),
        "pdf": pdf_info,
        "torch_loaded": "torch" in sys.modules,
        "numpy_loaded": "numpy" in sys.modules,
    }

    if json_out:
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] check_jufo_v6_paper ({payload['mode']}): "
            f"errors={len(errors)}, warnings={len(warnings)}, "
            f"bib={payload['bib_entries']}, macros={payload['defined_macros']}"
        )
        if pdf_info is not None:
            print(
                f"  PDF: total_pages={pdf_info['total_pages']}, "
                f"first_main_page={pdf_info['first_main_page']}, bib_page={pdf_info['bib_page']}, "
                f"main_text_pages={pdf_info['main_text_pages']}/{MAIN_TEXT_LIMIT_PAGES}, "
                f"size={pdf_info['size_bytes']} B, fonts={pdf_info['fonts_total']} (unembedded={len(pdf_info['fonts_unembedded'])})"
            )
            for pm in pdf_info["page_map"]:
                print(f"    p.{pm['page']:2d} [{pm['role']:12s}] ({pm['chars']:4d} ch): {pm['head']}")
        for w in warnings:
            print(f"  WARN : {w}")
        for e in errors:
            print(f"  ERROR: {e}", file=sys.stderr)

    return 0 if ok else 1


def _make_clean_outline(evidence_rel: str) -> Dict[str, Any]:
    return {
        "schema": "jufo.paper_orchestra.outline/1",
        "stage_slug": "selftest",
        "title": EXACT_MAIN_TITLE,
        "venue_profile": "jufo_de_v4",
        "cutoff_date": "2026-12",
        "macro_prefix": "vSix",
        "epistemic_scope": {
            "eval_overlap_zero": True,
            "measured_models": ["Qwen3.5-4B"],
            "falsified_claims_disclosed": ["None"],
            "grade_d_isolated": True,
        },
        "plotting_plan": [
            {
                "figure_id": "v6_overview_diag",
                "plot_type": "diagram",
                "conceptual_only": True,
                "no_fabricated_metrics": True,
                "aspect_ratio": "16:9",
            }
        ],
        "research_graph": {
            "intro_macro_directions": ["Silent parameter fabrication"],
            "related_work_micro_directions": [
                {"topic": "Attention eviction", "evaluated_in_experiments": True}
            ],
        },
        "forbidden_out_of_scope_patterns": [k for k, _ in DEFAULT_OUT_OF_SCOPE_SPECS],
        "scope_boundary_policy": {"allowed_section_id": "sec6_formal_grenzen"},
        "sections": [
            {
                "id": "sec1_einleitung",
                "name": "1 Einleitung",
                "page_budget": 14.5,
                "word_budget": 500,
                "evidence_sources": [evidence_rel],
                "required_macros": ["vSixGuardRecallPct"],
                "citation_candidates": ["kalai2025hallucinate"],
            }
        ],
    }


def run_selftest() -> int:
    assert "torch" not in sys.modules
    assert "numpy" not in sys.modules

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pdir = root / "paper"
        figdir = pdir / "figures"
        figdir.mkdir(parents=True)
        (figdir / "Fig1_overview.pdf").write_bytes(b"%PDF-1.4\n")

        (pdir / DEFAULT_NUMBERS_TEX).write_text(
            "\\newcommand{\\vSixGuardRecallPct}{100,0\\,\\%}\n",
            encoding="utf-8",
            newline="\n",
        )
        (pdir / DEFAULT_TABLES_TEX).write_text(
            "% Generated by scripts/make_jufo_v6_causal_guard.py\n"
            "\\newcommand{\\vSixMainTable}{\\begin{tabular}{lr}Arm & Recall\\\\\\midrule Guard & \\vSixGuardRecallPct{}\\\\\\end{tabular}}\n",
            encoding="utf-8",
            newline="\n",
        )
        (pdir / DEFAULT_BIB_FILE).write_text(
            "@article{kalai2025hallucinate,\n"
            "  author = {Kalai, Adam Tauman and Nachum, Ofir},\n"
            "  title = {Why Language Models Hallucinate},\n"
            "  journal = {arXiv preprint arXiv:2509.04664},\n"
            "  year = {2025}\n"
            "}\n",
            encoding="utf-8",
            newline="\n",
        )
        clean_sec6 = (
            "\\section{Formale Garantien}\n"
            "Der Online-Schutz (inkl.\\ llguidance \\#450, $\\mathrm{SL}_2(\\mathbb{F}_{2^{61}-1})\\times\\mathrm{Spin}(4)$) "
            "erreicht \\vSixGuardRecallPct{} Erkennung~\\cite{kalai2025hallucinate}.\n"
            "% SCOPE_BOUNDARY_START\n"
            "Mehrstufige Speicherkompression liegt ausserhalb dieser Arbeit.\n"
            "% SCOPE_BOUNDARY_END\n"
        )
        (pdir / "sec6_formal_grenzen.tex").write_text(clean_sec6, encoding="utf-8", newline="\n")
        main_clean_tex = (
            "\\documentclass[10pt,a4paper]{article}\n"
            "\\usepackage{fontspec,geometry,setspace,graphicx}\n"
            "\\setmainfont{texgyretermes}\n"
            "\\geometry{left=2.5cm,right=2.5cm,top=2.5cm,bottom=2.0cm}\n"
            "\\onehalfspacing\n"
            f"\\title{{{EXACT_MAIN_TITLE}}}\n"
            "\\begin{document}\n"
            "\\input{v6_numbers}\n\\input{v6_tables}\n"
            "\\begin{titlepage}\n"
            "Jugend forscht 2026/2027 Fachgebiet Mathematik / Informatik\n"
            "Projekt-ID: 126724\n"
            f"{EXACT_MAIN_TITLE}\n"
            "Erklärung der eigenständigen Anfertigung Unterschrift\n"
            "\\end{titlepage}\n"
            "\\section*{Projektüberblick}\n"
            "\\section{Einleitung}\n"
            "Die Verfuegbarkeit liegt bei 95\\,\\%-Konfidenz (1,5-facher Zeilenabstand).\n"
            "\\includegraphics[width=0.9\\textwidth]{Fig1_overview.pdf}\n"
            "\\input{sec6_formal_grenzen}\n"
            "\\end{document}\n"
        )
        (pdir / DEFAULT_MAIN_TEX).write_text(main_clean_tex, encoding="utf-8", newline="\n")

        outline_obj = _make_clean_outline("data/results/q1_b3_corpus_audit.json")
        (pdir / DEFAULT_OUTLINE_FILE).write_text(json.dumps(outline_obj, indent=2, allow_nan=False), encoding="utf-8", newline="\n")

        clean_res = check_tex_tree(pdir, skip_macro_check=True, strict=True)
        assert clean_res["ok"], clean_res["errors"]

        # Negative probes: OOS terms (all 23 required terms)
        oos_specs = _compile_oos_specs(None)
        for oos_tok in (
            "StateTier", "REACH", "Two-Thin-QR", "TwoThinQR", "Cauchy", "SM120",
            "sinkstate", "live_factored", "Omega-1", "Omega-2", "OmegaV29",
            "statetrack_s4", "475/530", "89,6", "Omega-Unity", "InfiLoop",
            "TALA", "FLM", "MuonQ", "NVFP4",
        ):
            assert any(r.search(oos_tok) for _, r in oos_specs), f"OOS failed on {oos_tok}"
        assert not any(r.search("llguidance #450 SL_2 Spin(4) 2^{61}-1") for _, r in oos_specs), "False positive on valid V6 terms"
        assert not any(r.search("erreichbar unreachable") for _, r in oos_specs), "REACH false positive"

        # Negative probe: bare numbers, body weblink, stale \vFive
        for bad_num in ("70,5\\,\\%", "0.012\\%", "70{,}5\\,\\%", "65,6\\,pp", "12 pp", "\\num{70,5}"):
            assert check_bare_numbers_in_tex(f"Der Wert lag bei {bad_num}.", label="sec1.tex")
        link_pdir = root / "link_paper"
        link_pdir.mkdir()
        (link_pdir / DEFAULT_OUTLINE_FILE).write_text(json.dumps(outline_obj, allow_nan=False), encoding="utf-8", newline="\n")
        (link_pdir / DEFAULT_BIB_FILE).write_text((pdir / DEFAULT_BIB_FILE).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        (link_pdir / DEFAULT_NUMBERS_TEX).write_text((pdir / DEFAULT_NUMBERS_TEX).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        (link_pdir / DEFAULT_MAIN_TEX).write_text(
            main_clean_tex.replace(
                "\\input{sec6_formal_grenzen}",
                "Siehe \\url{https://example.org} und \\vFiveBad{}. \\cite{kalai2025hallucinate} \\vSixGuardRecallPct{}",
            ),
            encoding="utf-8",
            newline="\n",
        )
        link_res = check_tex_tree(link_pdir, skip_macro_check=True, strict=True)
        joined_l = "\n".join(link_res["errors"])
        assert "forbidden body weblink" in joined_l and "stale \\vFive" in joined_l, joined_l

        # Negative probe: PDF page bounds & Projektüberblick
        tp_txt = (
            "Jugend forscht 2026/2027 Fachgebiet Mathematik / Informatik Projekt-ID: 126724 "
            "Syntax ohne Gedächtnis: Kausale Abwehr stiller Parameter-Fabrikation unter KV-Eviktion "
            "Erklärung der eigenständigen Anfertigung Unterschrift"
        )
        pages_ok_15 = (
            [tp_txt, "Projektüberblick\nKurze Zusammenfassung mit Blockgröße C=16.", "Inhaltsverzeichnis\n1 Einleitung ... 1\nLiteratur ... 16"]
            + ["Abbildung 1 oben\n1 Einleitung und Forschungsfrage\nText"]
            + ["Haupttext"] * 14
            + ["Literatur\n[1] Kalai"]
        )
        errs_ok, info_ok = check_pdf_artifact(pages_ok_15, ["TeXGyreTermes"], [], 500_000)
        assert not errs_ok and info_ok["main_text_pages"] == 15, (errs_ok, info_ok)

        # Negative probes: V6.1/V6.2 regression gates (double neg, babel quote, Richtrate, 0/224, dev codes, PUA, broken C=1/6)
        for bad_sample, expect_code in (
            ("Weil XOR abelsch ist, übersieht es 0/576 Permutationen.", "v61_double_neg_uebersieht"),
            ("Weil XOR kommutativ ist, verfehlte PS-Code v2 allein 0/576 S8-Fälle.", "v61_double_neg_verfehlte"),
            ("Es verpasst 0/576 Angriffe.", "v61_double_neg_verpasst"),
            ("Es ignoriert 0/576 Fälle.", "v61_double_neg_ignoriert"),
            ("account_id=ÄCC-4821", "v61_babel_quote_corruption"),
            ("Ticker ÄAPL", "v61_babel_quote_corruption"),
            ("i.i.d.-Richtrate 0,9%", "v61_wrong_term_richtrate"),
            ("0/224 L_2", "v61_wrong_fp_denom_224"),
        ):
            st_errs = check_style_and_errata(bad_sample, label="probe.tex")
            assert any(expect_code in e for e in st_errs), (bad_sample, st_errs)
            pdf_bad = list(pages_ok_15)
            pdf_bad[4] = bad_sample
            p_errs, _ = check_pdf_artifact(pdf_bad, ["TeXGyreTermes"], [], 500_000)
            assert any(expect_code in e for e in p_errs), (bad_sample, p_errs)

        # PUA glyph negative probe
        pages_pua = list(pages_ok_15)
        pages_pua[4] = "32 B SL2(\ue157261 - 1)"
        pua_errs, _ = check_pdf_artifact(pages_pua, ["TeXGyreTermes"], [], 500_000)
        assert any("PUA/tofu glyph" in e and "U+E157" in e for e in pua_errs), pua_errs

        # Expanded INTERNAL_DEV_CODE_RE negative probes
        for bad_dev in ("In V82", "Prinzip P-06", "G3+G6", "V6-Linie", "S8-Permut.", "S8_L4", "V71", "V6.1", "V6.2", "ApexOmega", "bare S8"):
            dc_errs = check_v61_dev_code_hygiene(bad_dev, label="sec1.tex")
            assert dc_errs, f"dev code gate missed {bad_dev!r}"
            pdf_dev = list(pages_ok_15)
            pdf_dev[4] = bad_dev
            pd_errs, _ = check_pdf_artifact(pdf_dev, ["TeXGyreTermes"], [], 500_000)
            assert any("internal dev code" in e for e in pd_errs), (bad_dev, pd_errs)
        # Bounded _mask_formal_artifacts_table: allows IDs ONLY inside its \end{table} block, NOT after it!
        bounded_tab = (
            "\\newcommand{\\vSixTableOther}{Studie 1}\n"
            "\\newcommand{\\vSixTableFormalAndArtifacts}{\\begin{table}V81 V82 V71 S8_L4 ApexOmega\\end{table}}\n"
            "\\newcommand{\\vSixTableAfter}{Leaked S8_L4 after table}"
        )
        b_errs = check_v61_dev_code_hygiene(bounded_tab, label="v6_tables.tex", is_tables_file=True)
        assert any("S8_L4" in e for e in b_errs), f"bounded mask failed to catch leak after \\end{{table}}: {b_errs}"
        allowed_tab = (
            "\\newcommand{\\vSixTableOther}{Studie 1}\n"
            "\\newcommand{\\vSixTableFormalAndArtifacts}{\\begin{table}V81 V82 V83 V87 V90 V71 V6.1\\end{table}}\n"
            "\\newcommand{\\vSixTableAfter}{Clean Studie 5}"
        )
        assert not check_v61_dev_code_hygiene(allowed_tab, label="v6_tables.tex", is_tables_file=True)

        pages_broken_c16 = list(pages_ok_15)
        pages_broken_c16[1] = "Projektüberblick\nBlockgröße C=1\n6 Tokens"
        bc_errs, _ = check_pdf_artifact(pages_broken_c16, ["TeXGyreTermes"], [], 500_000)
        assert any("splits 'C=16'" in e for e in bc_errs), bc_errs

        pages_16 = (
            [tp_txt, "Projektüberblick\nBlockgröße C=16", "Inhaltsverzeichnis"]
            + ["1 Einleitung\nText"]
            + ["Haupttext"] * 15
            + ["Literatur\n[1] Kalai"]
        )
        errs_16, info_16 = check_pdf_artifact(pages_16, ["TeXGyreTermes"], [], 500_000)
        assert info_16["main_text_pages"] == 16 and any("exceeding Jugend forscht limit of 15" in e for e in errs_16)

    print("check_jufo_v6_paper --selftest: PASS (torch_loaded=False, numpy_loaded=False, all gates verified)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--tex-only", action="store_true", help="Check .tex/.bib/outline/macros/numbers/slop/OOS without requiring PDF.")
    mode.add_argument("--strict", action="store_true", help="Check everything plus compiled PDF, freshness, unused bib, outline macros, and tectonic.log.")
    mode.add_argument("--selftest", action="store_true", help="Run synthetic offline unit self-tests.")
    ap.add_argument("--skip-macro-check", action="store_true", help="Skip calling scripts/make_jufo_v6_causal_guard.py --check.")
    ap.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR, help="Target paper directory.")
    ap.add_argument("--pdf", type=Path, default=None, help="Override path to compiled PDF.")
    ap.add_argument("--json", action="store_true", help="Emit JSON report.")
    ns = ap.parse_args(argv)

    if ns.selftest:
        return run_selftest()

    paper_dir = ns.paper_dir if ns.paper_dir.is_absolute() else (REPO / ns.paper_dir)
    return run_check(
        paper_dir,
        pdf_path=ns.pdf,
        tex_only=ns.tex_only,
        strict=ns.strict,
        skip_macro_check=ns.skip_macro_check,
        json_out=ns.json,
    )


if __name__ == "__main__":
    raise SystemExit(main())
