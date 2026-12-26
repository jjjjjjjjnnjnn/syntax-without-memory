#!/usr/bin/env python3
"""Length gate for the Jugend-forscht registration text (`paper/anmeldung_portal.txt`).

The portal fields have hard character limits.  Two of them are easy to miss:
the **project title** (max. 90 characters, session 65: the old 129-character
title did not fit) and the **project description** (200-1000 characters).
This gate checks all four bounded fields and fails on either an over-long or
an under-long block.

Usage:
    python scripts/check_anmeldung.py            # report
    python scripts/check_anmeldung.py --check    # exit 1 on a violation
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from scripts import _quarantine
except ImportError:  # pragma: no cover
    import _quarantine

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FILE = ROOT / "paper" / "anmeldung_portal.txt"

# block number -> (hard limit in characters, documented target)
HARD_LIMITS: Dict[int, Tuple[int, int]] = {
    1: (90, 90),      # Projekttitel   (Portal: max. 90 Zeichen)
    2: (950, 900),    # Kurzfassung  (max. 950 Zeichen)
    3: (1800, 1750),  # Standardfassung (max. 1 800 Zeichen)
    4: (2500, 2400),  # Volltext-Abstract (Portal-Limit 2 500)
    7: (1000, 1000),  # Projektbeschreibung (Portal: 200-1000 Zeichen)
}

# block number -> minimum number of characters (0 = no minimum)
MIN_LIMITS: Dict[int, int] = {
    7: 200,           # Projektbeschreibung: the portal rejects shorter text
}

TIGHT_HEADROOM = 30  # characters; below this the block is flagged as tight

_BLOCK_RE = re.compile(r"^\[BLOCK\s+(\d+):\s*(.*?)\]\s*$")


def parse_blocks(text: str) -> List[Tuple[int, str, str]]:
    """Return [(number, title, body)] for every ``[BLOCK n: ...]`` section."""
    blocks: List[Tuple[int, str, str]] = []
    current: Tuple[int, str] | None = None
    body: List[str] = []

    def flush() -> None:
        nonlocal current, body
        if current is not None:
            blocks.append((current[0], current[1], "\n".join(body).strip()))
        body = []

    for line in text.splitlines():
        match = _BLOCK_RE.match(line.strip())
        if match:
            flush()
            current = (int(match.group(1)), match.group(2).strip())
            continue
        if line.startswith("=" * 20):
            continue
        if current is not None:
            body.append(line)
    flush()
    return blocks


def analyse(path: Path = DEFAULT_FILE) -> List[dict]:
    """Return one row per block with its measured length and verdict."""
    if not path.exists():
        raise SystemExit(f"check_anmeldung: file not found: {path}")
    rows: List[dict] = []
    for number, title, body in parse_blocks(path.read_text(encoding="utf-8")):
        chars = len(body)
        words = len(body.split())
        hard, target = HARD_LIMITS.get(number, (None, None))
        minimum = MIN_LIMITS.get(number, 0)
        row = {
            "block": number,
            "title": title,
            "chars": chars,
            "words": words,
            "hard_limit": hard,
            "target": target,
            "minimum": minimum,
            "over_limit": bool(hard is not None and chars > hard),
            "under_min": bool(minimum and chars < minimum),
            "tight": bool(hard is not None and 0 <= hard - chars <= TIGHT_HEADROOM),
        }
        rows.append(row)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", type=Path, default=DEFAULT_FILE)
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if a block exceeds its hard limit")
    ns = ap.parse_args(argv)

    rows = analyse(ns.file)
    if not rows:
        print("check_anmeldung: no [BLOCK ...] section found", file=sys.stderr)
        return 1

    violations = 0
    print(f"{'Block':>5}  {'chars':>6}  {'words':>5}  {'limit':>6}  status  title")
    for row in rows:
        limit = row["hard_limit"] if row["hard_limit"] is not None else "-"
        if row["over_limit"]:
            status = "OVER"
            violations += 1
        elif row["under_min"]:
            status = "UNDER"
            violations += 1
        elif row["tight"]:
            status = "TIGHT"
        elif row["hard_limit"] is not None:
            status = "OK"
        else:
            status = "-"
        print(f"{row['block']:>5}  {row['chars']:>6}  {row['words']:>5}  "
              f"{str(limit):>6}  {status:<5}  {row['title'][:52]}")

    quarantine_blocked = False
    try:
        rel_path = ns.file.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        rel_path = None
    seen_quarantine_path: Optional[str] = None
    if rel_path is not None:
        if rel_path == "paper/anmeldung_portal.txt":
            try:
                import check_doc_consistency as cdc  # noqa: PLC0415
                expected_gates, _ = cdc.suite_gates()
                expected_pins = cdc.live_pins()
            except Exception:  # pragma: no cover
                expected_gates, expected_pins = 85, 78
            raw_text = ns.file.read_text(encoding="utf-8")
            if f"{expected_pins} Pins" not in raw_text or f"{expected_gates} Gates" not in raw_text:
                print(
                    f"ANMELDUNG: stale counter in {rel_path} "
                    f"(expected {expected_pins} Pins and {expected_gates} Gates)",
                    file=sys.stderr,
                )
                violations += 1
        digest = hashlib.sha256(ns.file.read_bytes()).hexdigest().upper()
        entry: Optional[Dict[str, object]] = _quarantine.lookup(rel_path, digest)
        if entry is not None:
            seen_quarantine_path = str(entry.get("path"))
            print(_quarantine.describe(entry))
            if entry.get("state") in ("changed", "quarantined"):
                quarantine_blocked = True
    for active in _quarantine.active_entries():
        if active.get("path") != seen_quarantine_path:
            print(f"QUARANTINE: active quarantine entry in registry: {active.get('path')}")
            quarantine_blocked = True

    if quarantine_blocked:
        return 1
    if violations:
        print(f"\ncheck_anmeldung: {violations} block(s) violate a portal limit",
              file=sys.stderr)
        return 1
    if ns.check:
        print("\ncheck_anmeldung: OK (every block is within its hard limit)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
