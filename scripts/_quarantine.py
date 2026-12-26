"""Machine-readable quarantine registry (Audit G-1, 2026-11-30; updated R3.3).

What it does
------------
The registry (``data/results/quarantine.json``) pins path + SHA-256 + status + reason.
The gates call :func:`lookup`:

* ``status == "resolved"`` and hash **matches** -> ``state == "resolved"``;
  :func:`describe` prints a clean ``QUARANTINE RESOLVED`` summary without
  ``DO NOT SIGN / DO NOT PRINT / DO NOT UPLOAD``, and the gate stays green;
* hash **differs** -> ``state == "changed"``; the gate fails closed (``rc=1``),
  because a reviewed artefact changed without updating the registry;
* ``status == "quarantined"`` (or omitted) -> ``state == "quarantined"``;
  :func:`describe` prints ``DO NOT SIGN / DO NOT PRINT / DO NOT UPLOAD`` and the
  gate fails closed (``rc=1``);
* path not registered -> ``None``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
REGISTRY = REPO / "data" / "results" / "quarantine.json"

ACTION = "DO NOT SIGN / DO NOT PRINT / DO NOT UPLOAD"
VALID_STATUSES = ("quarantined", "resolved")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def load(path: Optional[Path] = None) -> Dict[str, Any]:
    registry_path = REGISTRY if path is None else Path(path)
    if not registry_path.exists():
        raise FileNotFoundError(f"missing quarantine registry: {registry_path}")
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    if payload.get("schema") != "jufo.quarantine/1":
        raise ValueError(f"unexpected quarantine schema in {registry_path}")
    return payload


def active_entries(registry: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Return all registry entries whose status is not ``resolved``."""
    payload = registry if registry is not None else load()
    return [
        dict(entry)
        for entry in payload.get("entries", [])
        if str(entry.get("status", "quarantined")).lower() != "resolved"
    ]


def lookup(
    rel_path: str,
    sha256: Optional[str] = None,
    *,
    registry: Optional[Dict[str, Any]] = None,
    repo_root: Path = REPO,
) -> Optional[Dict[str, Any]]:
    """Return the entry for ``rel_path`` with ``state`` filled in, or ``None``.

    ``state`` is:
    * ``"changed"`` when the file hash differs from the pinned SHA-256;
    * ``"resolved"`` when the hash matches and ``status == "resolved"``;
    * ``"quarantined"`` when the hash matches and status is ``"quarantined"``
      (or omitted).
    """
    payload = registry if registry is not None else load()
    normalised = str(rel_path).replace("\\", "/")
    for entry in payload.get("entries", []):
        if str(entry.get("path", "")).replace("\\", "/") != normalised:
            continue
        found = sha256
        if found is None:
            candidate = Path(repo_root) / normalised
            found = sha256_file(candidate) if candidate.is_file() else ""
        expected = str(entry.get("sha256", "")).upper()
        status = str(entry.get("status", "quarantined")).lower()
        result = dict(entry)
        result["found_sha256"] = str(found).upper()
        if str(found).upper() != expected:
            result["state"] = "changed"
        elif status == "resolved":
            result["state"] = "resolved"
        else:
            result["state"] = "quarantined"
        return result
    return None


def describe(entry: Dict[str, Any]) -> str:
    """One human-readable line for a gate's output."""
    reason = entry.get("reason", "quarantined")
    state = entry.get("state")
    if state == "changed":
        return (
            f"QUARANTINE: {entry.get('path')} changed since review "
            f"(expected {str(entry.get('sha256'))[:16]}..., found "
            f"{str(entry.get('found_sha256'))[:16]}...) — re-review required; {ACTION}"
        )
    if state == "resolved":
        when = entry.get("resolved_at", "resolved")
        note = entry.get("resolution") or reason
        return f"QUARANTINE RESOLVED: {entry.get('path')} ({when}: {note})"
    return f"QUARANTINE: {entry.get('path')} ({reason}) — {ACTION}"
