"""Manual PII scan for a possible public release (2026-11-13).

**Not** part of ``scripts/verify_all.py`` and deliberately so: the repository
stays private (decision recorded in ``audit/PUBLIC_RELEASE_AUDIT_20261113.md``),
so a gate would have to pass on every machine for no benefit and would raise the
gate count.  This is a read-only report tool.

Scope: every *tracked* text file (``git ls-files``).  Binary artefacts
(including ``.bundle`` and ``.gz`` archives via ``SKIP_SUFFIXES``) are skipped.

The rules are deliberately **high precision**: a finding is something a human
must look at, so a rule that fires on every timestamp is worse than no rule.
Cheap-but-noisy signals (local absolute paths) are summarised instead of listed.

Usage::

    python -X utf8 scripts/scan_public_pii.py
    python -X utf8 scripts/scan_public_pii.py --category contact
    python -X utf8 scripts/scan_public_pii.py --paths-only
    python -X utf8 scripts/scan_public_pii.py --export-list     # what to delete
    python -X utf8 scripts/scan_public_pii.py --export-check   # in the EXPORT tree

Exit 1 means at least one high-precision hit in the scanned scope (in the
main repo that is expected: the private files live there).  `--paths-only`
is informational and always returns 0.  `--export-check` ignores the corpus
paths that audit 2026-11-13 adjudicated as false positives (BFCL/quarantine,
backup snapshots, measurement ledgers) **but fails while a file from
``EXPORT_REMOVE_REQUIRED`` is still present** - the audit-inventory file is
one of them (A9-3, handover audit 2026-11-20); it used to be skipped, so the
pre-export check was blind to the file that names the access code.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Set

REPO = Path(__file__).resolve().parents[1]

SKIP_SUFFIXES = {
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp",
    ".gz", ".zip", ".bundle", ".safetensors", ".gguf", ".bin",
    ".pt", ".pth", ".ckpt", ".woff", ".woff2", ".ttf", ".otf",
    ".dll", ".pdb",
}
# Only *archive* paths are historical.  `audit/` is an ACTIVE directory:
# AI_DISCLOSURE_LOG.md carries a handle and an access code (audit 2026-11-19),
# so labelling the whole directory "historical" hid a real PII source from
# the public-export check.
HISTORICAL_PREFIXES = ("_archive/", ".workbuddy-ai/")

# Files whose whole purpose (or whose audited content) is personal data.
# Every one of them must be removed before a public export; see
# audit/PUBLIC_RELEASE_AUDIT_20261113.md §5.
KNOWN_PRIVATE_FILES = (
    "docs/ANMELDUNG_AUSFUELLBLATT_20261112.md",
    "docs/JUFOWV_NACH_ANMELDUNG_20261112.md",
    "docs/SIGNATUR_UND_ANMELDUNG_20261112.md",
    "audit/AI_DISCLOSURE_LOG.md",
    # A9-3 (handover audit 2026-11-20): this file is the PII *inventory* and
    # names the supervisor code; it used to sit in the export false-positive
    # skip list, which made the mandatory pre-export check blind to it.
    "audit/PUBLIC_RELEASE_AUDIT_20261113.md",
    # P-2 (handover audit 2026-11-30): the checklist named a third party's
    # private address.  The address was removed, but the file keeps contact
    # context and must not ship in an export.
    "docs/SUBMISSION_TODO_2027.md",
    # Local project status carries the registration portal handle; EN preprint
    # carries the manuscript's author contact e-mail on p. 1 (both already in
    # EXPORT_REMOVE_REQUIRED).
    "PROJECT_STATE.md",
    "paper/hasp_neurips_paper.tex",
)

#: Files that must be deleted from a redacted export tree (PUBLIC_RELEASE_AUDIT
#: §5) even when the scanner finds no current hit: they carry the registration
#: handle or the access code by design.  Reported by ``--export-list``.
EXPORT_REMOVE_REQUIRED = (
    "docs/ANMELDUNG_AUSFUELLBLATT_20261112.md",
    "docs/JUFOWV_NACH_ANMELDUNG_20261112.md",
    "docs/SIGNATUR_UND_ANMELDUNG_20261112.md",
    "_archive/20261112_session_notes/ANMELDUNG_ERLEDIGT_20261112.md",
    "audit/AI_DISCLOSURE_LOG.md",
    "audit/PUBLIC_RELEASE_AUDIT_20261113.md",
    # P-2 (handover audit 2026-11-30): checklist carried a third party's private
    # address; the address was removed, the file keeps contact context.
    "docs/SUBMISSION_TODO_2027.md",
    "_archive/20261112_history_rewrite/*",
    "_archive/20261112_history_rewrite/**/*",
    "audit/HANDOVER_READONLY_AUDIT_*.md",
    "audit/handover/*.md",
    "audit/handover/**/*.md",
    "audit/archive/*.md",
    "audit/archive/**/*.md",
    "audit/AUDIT_*.md",
    "audit/PROJECT_*.md",
    "audit/WAIT_WINDOW_*.md",
    "audit/T2_M1_F3_6_HYGIENE_CLOSURE_20261201.md",
    "docs/HANDOVER_ENTRY.md",
    "docs/HANDOVER_SESSION_202*.md",
    "docs/TRUTH_HANDOVER_202*.md",
    "docs/HANDOVER_EMERGENCY_*.md",
    "docs/handover/*.md",
    "docs/handover/**/*.md",
    "docs/archive/*.md",
    "docs/archive/**/*.md",
    "AGENTS.md",
    "INDEX.md",
    "PROJECT_STATE.md",
    "docs/AI_HANDOVER.md",
    "paper/hasp_neurips_paper.tex",
    "paper/hasp_neurips_paper.pdf",
    "paper/jufo2026_v4/schriftliche_arbeit_v4.tex",
    "paper/jufo2026_v4/schriftliche_arbeit_v4.pdf",
)

#: Sources adjudicated as false positives in PUBLIC_RELEASE_AUDIT §3: opaque
#: reference corpora (BFCL/quarantine), frozen snapshot copies, synthetic gold
#: items and append-only measurement ledgers.  They are ignored ONLY by
#: --export-check; the normal scan still reports them for human review.
EXPORT_FALSE_POSITIVE_PREFIXES = (
    "backup/snapshots/",
    "data/gold/",
    "data/results/",
    "quarantine/",
)

INTENDED_EMAIL_DOMAINS = (
    "noreply", "no-reply", "example.com", "example.org", "example.net",
    "example.invalid", ".invalid", "wv.jugend-forscht.de", "jugend-forscht.de",
    "users.noreply.github.com",
)
INTENDED_EMAIL_LOCALPARTS = ("git@", "you@", "name@", "author@", "first.last@")


class Rule(NamedTuple):
    key: str
    label: str
    pattern: re.Pattern


# High-precision rules.  Each one is anchored on a marker that personal data
# actually carries; nothing fires on bare digit runs.
RULES: List[Rule] = [
    Rule("contact", "private e-mail address",
         re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b")),
    Rule("phone", "telephone number (international or (0…)-form)",
         re.compile(r"(?:\+\d{1,3}[\s-]?(?:\d[\s-]?){6,}|"
                    r"\(\s*0\d{2,5}\s*\)[\s-]?\d[\s\d-]{4,})")),
    Rule("code", "registration / access code",
         re.compile(r"\b(?=[A-Z0-9]{5}-)(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]{5}-"
                    r"(?=[A-Z0-9]*\d)[A-Z0-9]{5}\b")),
    Rule("handle", "account handle",
         re.compile(r"\bRongJ\b")),
    Rule("address", "street address",
         re.compile(r"[A-ZÄÖÜ][a-zäöüß]+(?:straße|strasse|weg|platz|gasse|allee)"
                    r"\s+\d+")),
    Rule("postal", "postal code + place (Stammdaten form)",
         re.compile(r"(?:PLZ|Ort)\s*[^|\n]*\|\s*\*{0,2}\d{5}\s+"
                    r"[A-ZÄÖÜ][a-zäöüß]{2,}")),
    Rule("birthdate", "date of birth",
         re.compile(r"Geburtsdatum\s*\|\s*\*{0,2}\d")),
    Rule("opencode_key", "OpenCode Go API key",
         re.compile(r"\boc" + r"_sk_[A-Za-z0-9_-]{16,}")),
    Rule("gh_token", "GitHub classic/OAuth token",
         re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}\b")),
    Rule("gh_pat_token", "GitHub fine-grained PAT",
         re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    Rule("hf_token", "Hugging Face access token",
         re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    Rule("api_sk_token", "generic sk- API secret key",
         re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
]

LOCALPATH = re.compile(r"[A-Za-z]:(?:\\\\|[\\/])Users(?:\\\\|[\\/])([^\\/\s\"')]+)")


def tracked_files() -> List[str]:
    """Every tracked file plus untracked, non-ignored files (AUD-07).

    The audit found that ``git ls-files`` alone is blind to the still-untracked
    Session 103/104 handover notes, and that it exits 128 without a ``.git``
    directory (i.e. in the exported tree itself).  The fallback keeps the
    pre-export check honest in both situations.
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "-c", "core.quotepath=false",
             "ls-files", "--cached", "--others", "--exclude-standard"],
            capture_output=True, check=True)
        return [line for line in out.stdout.decode("utf-8").splitlines() if line]
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Exported tree without git: walk the files instead of failing open.
        # Only VCS internals are skipped; ``_archive/`` private protocol notes
        # must stay in scope (AUD-07).
        out_paths: List[str] = []
        for path in REPO.rglob("*"):
            if path.is_file():
                rel = path.relative_to(REPO).as_posix()
                if rel.startswith((".git/", ".venv", "__pycache__/", "models/")) or "/__pycache__/" in rel:
                    continue
                if path.name.startswith(".env"):
                    continue
                out_paths.append(rel)
        return sorted(out_paths)


def read_text(rel: str) -> Optional[str]:
    path = REPO / rel
    if not path.is_file() or path.suffix.lower() in SKIP_SUFFIXES:
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def email_is_intended(match: str) -> bool:
    low = match.lower()
    local, _, domain = low.partition("@")
    tld_suffixes = tuple(d for d in INTENDED_EMAIL_DOMAINS if d.startswith("."))
    domain_suffixes = tuple(
        d for d in INTENDED_EMAIL_DOMAINS if "." in d and not d.startswith(".")
    )
    if domain in domain_suffixes or any(domain.endswith("." + d) for d in domain_suffixes):
        return True
    if any(domain.endswith(tld) and len(domain) > len(tld) for tld in tld_suffixes):
        return True
    if local in ("noreply", "no-reply") or local.startswith(("noreply+", "no-reply+")):
        return True
    if domain.startswith(("noreply.", "no-reply.")):
        return True
    return any(low.startswith(p) for p in INTENDED_EMAIL_LOCALPARTS)


def label_for(rel: str) -> str:
    if rel in KNOWN_PRIVATE_FILES:
        return "known-private"
    if rel.startswith(HISTORICAL_PREFIXES):
        return "historical"
    return "live"


_ADDRESS_HINTS = ("straße", "strasse", "weg", "platz", "gasse", "allee")
_HANDLE_HINT = "Rong" + "J"


def _line_might_match(rule_key: str, line: str) -> bool:
    """Cheap substring pre-check avoiding expensive regex scans on numeric blobs."""
    if rule_key == "contact":
        return "@" in line
    if rule_key == "phone":
        return "+" in line or "(" in line
    if rule_key == "code":
        return "-" in line
    if rule_key == "handle":
        return _HANDLE_HINT in line
    if rule_key == "address":
        return any(s in line for s in _ADDRESS_HINTS)
    if rule_key == "postal":
        return "PLZ" in line or "Ort" in line
    if rule_key == "birthdate":
        return "Geburtsdatum" in line
    if rule_key == "opencode_key":
        return "oc_sk_" in line
    if rule_key == "gh_token":
        return "gh" in line and "_" in line
    if rule_key == "gh_pat_token":
        return "github_pat_" in line
    if rule_key == "hf_token":
        return "hf_" in line
    if rule_key == "api_sk_token":
        return "sk-" in line
    return True


def _iter_lines_for_scan(rel: str) -> Optional[Iterable[str]]:
    path = REPO / rel
    if not path.is_file() or path.suffix.lower() in SKIP_SUFFIXES:
        return None
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size > 50 * 1024 * 1024:
        def _stream() -> Iterable[str]:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for raw_line in fh:
                    yield raw_line.rstrip("\r\n")
        return _stream()
    text = read_text(rel)
    if text is None:
        return None
    return text.splitlines()


def scan(only: Optional[str], export_check: bool = False):
    """Return ``(hits, localpaths)``.

    ``hits``: ``{rel: {rule_key: [line numbers]}}``.
    ``localpaths``: ``{os_user: {rel: count}}`` for the noisy cheap signal.
    """
    hits: Dict[str, Dict[str, List[str]]] = {}
    localpaths: Dict[str, Dict[str, int]] = {}
    for rel in tracked_files():
        if export_check and rel.startswith(EXPORT_FALSE_POSITIVE_PREFIXES):
            continue
        lines_iter = _iter_lines_for_scan(rel)
        if lines_iter is None:
            continue
        for lineno, line in enumerate(lines_iter, start=1):
            if "Users" in line:
                for user in LOCALPATH.findall(line):
                    localpaths.setdefault(user, {})
                    localpaths[user][rel] = localpaths[user].get(rel, 0) + 1
            for rule in RULES:
                if only and rule.key != only:
                    continue
                if not _line_might_match(rule.key, line):
                    continue
                for m in rule.pattern.finditer(line):
                    if rule.key == "contact" and email_is_intended(m.group(0)):
                        continue
                    bucket = hits.setdefault(rel, {}).setdefault(rule.key, [])
                    if not bucket or bucket[-1] != str(lineno):
                        bucket.append(str(lineno))
                    break
    return hits, localpaths


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--category", default=None,
                    help="restrict to one rule key (" +
                         ", ".join(r.key for r in RULES) + ")")
    ap.add_argument("--paths-only", action="store_true",
                    help="print only the offending paths")
    ap.add_argument("--export-check", action="store_true",
                    help="export-tree mode: ignore only adjudicated "
                         "false-positive corpora, but FAIL if a file from "
                         "EXPORT_REMOVE_REQUIRED is still present "
                         "(PUBLIC_RELEASE_AUDIT §5)")
    ap.add_argument("--export-list", action="store_true",
                    help="print the files a redacted export must delete and exit")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.export_list:
        print("Files to delete before a public export (PUBLIC_RELEASE_AUDIT §5):")
        for rel in EXPORT_REMOVE_REQUIRED:
            print(f"  {rel}")
        print("Then run: scan_public_pii.py --export-check")
        return 0

    hits, localpaths = scan(args.category, args.export_check)
    if args.export_check:
        tracked = tracked_files()
        leftover_set: Set[str] = set()
        for rel in EXPORT_REMOVE_REQUIRED:
            if any(ch in rel for ch in "*?["):
                leftover_set.update(p for p in tracked if fnmatch.fnmatch(p, rel))
                leftover_set.update(
                    p.relative_to(REPO).as_posix()
                    for p in REPO.glob(rel)
                    if p.is_file()
                )
            elif (REPO / rel).is_file():
                leftover_set.add(rel)
        if leftover_set:
            print("scan_public_pii: EXPORT TREE STILL CONTAINS PRIVATE FILES")
            for rel in sorted(leftover_set):
                print(f"  must be removed: {rel}")
            return 1
    if args.paths_only:
        for rel in sorted(hits):
            print(rel)
        if not (args.category or args.export_check):
            for rels in localpaths.values():
                for rel in sorted(rels):
                    print(rel)
        return 1 if (args.export_check and hits) else 0

    print(f"scan_public_pii: {len(hits)} tracked file(s) with high-precision hits")
    counts: Dict[str, int] = {}
    for rel in sorted(hits):
        label = label_for(rel)
        counts[label] = counts.get(label, 0) + 1
        parts = []
        for key in (r.key for r in RULES):
            lines = hits[rel].get(key)
            if lines:
                shown = ", ".join(lines[:6])
                more = "" if len(lines) <= 6 else f" (+{len(lines) - 6})"
                parts.append(f"{key}@{shown}{more}")
        print(f"  [{label}] {rel}  --  " + "; ".join(parts))

    print("-" * 72)
    print("files per class: " +
          (", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none"))
    if not (args.category or args.export_check):
        for user, rels in sorted(localpaths.items()):
            total = sum(rels.values())
            print(f"low-precision: local path with OS user '{user}' in "
                  f"{len(rels)} file(s), {total} occurrence(s)")
            for rel in sorted(rels)[:8]:
                print(f"    {rel}")
    print("Reminder: a hit in a *historical* file is still in the git history -")
    print("redacting HEAD alone does not remove it.")
    print("Exit 1 means at least one high-precision hit: do NOT push a public "
          "export from this tree until every hit is removed.")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
