#!/usr/bin/env python
"""Structural gate for the single PDF that goes into the JufoWV upload.

Jugend forscht accepts **one** PDF (max. 30 MB), and it must be the file the
author signs.  Two things went wrong in the past: a status page told the
author to sign the *archived* build, and the paper was rebuilt several times
without anyone checking what actually landed on the title page.  A hash in a
handwritten document cannot prevent either; this gate can.

What it checks (all structural, no network, no GPU):

* exactly one submission PDF exists and is within the upload limit;
* the page count is the registered one, and the main text fills the pages
  the page budget allows (Jugend forscht: max. 15 pages main text, no
  appendix);
* the title page carries the competition, the subject, the author, the
  school, the place/date line, the declaration of independent work and the
  signature line;
* the paper's title is **word for word** the title of the registration
  (``paper/anmeldung_portal.txt`` block 1) - a hand-maintained hash never
  notices a renamed work;
* no unresolved reference (``??``) anywhere;
* every font is embedded (an un-embedded font is what a print shop rejects);
* the recorded manifest matches the bytes on disk, so "which PDF did we
  upload?" has an answer that is not a memory.

The manifest (``data/results/submission_pdf.json``) is **generated** by
``--write``.  ``--check`` compares it byte for byte and refuses a half state:
a manifest without the PDF, a PDF that differs from its manifest, or a
manifest that records a different title than the registration.

Usage
-----
    .venv-p5\\Scripts\\python.exe -X utf8 scripts\\check_submission_pdf.py
    .venv-p5\\Scripts\\python.exe -X utf8 scripts\\check_submission_pdf.py --check
    .venv-p5\\Scripts\\python.exe -X utf8 scripts\\check_submission_pdf.py --write
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.check_anmeldung import parse_blocks  # noqa: E402
from scripts import _quarantine  # noqa: E402

PDF = REPO / "paper" / "schriftliche_arbeit.pdf"
REGISTRATION = REPO / "paper" / "anmeldung_portal.txt"
MANIFEST = REPO / "data" / "results" / "submission_pdf.json"

#: JufoWV accepts one PDF of at most 30 MB.
MAX_BYTES = 30 * 1024 * 1024
#: registered shape of the frozen submission build (2026-11-16, SHA 83E6D828...)
EXPECTED_PAGES = 20
#: page 4 begins "1 Einleitung", page 19 begins the bibliography
MAIN_TEXT_FIRST_PAGE = 4
MAIN_TEXT_LAST_PAGE = 18
MAIN_TEXT_LIMIT = 15
BIBLIOGRAPHY_MARKER = "Literatur"
FIRST_SECTION_MARKER = "1 Einleitung"

#: strings the title page must show (§Vorgaben Jugend forscht)
TITLE_PAGE_REQUIRED = (
    "Jugend forscht 2026/2027",
    "Fachgebiet Mathematik / Informatik",
    "Verfasser: Jiajun Rong",
    "Schule: Landschulheim Schloss Heessen",
    "Ort/Datum:",
    "Unterschrift",
    "Erklärung der eigenständigen Anfertigung",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def squash(text: str) -> str:
    """Collapse all whitespace so a LaTeX line break cannot fake a mismatch."""
    return re.sub(r"\s+", " ", text).strip()


def _rel(path: Path) -> str:
    """Repository-relative POSIX path, or the absolute path for foreign files."""
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return path.as_posix()


def registration_title() -> str:
    """The title as the portal received it (block 1, squashed)."""
    blocks = parse_blocks(REGISTRATION.read_text(encoding="utf-8"))
    for number, _title, body in blocks:
        if number == 1:
            return squash(body)
    raise ValueError("paper/anmeldung_portal.txt has no [BLOCK 1: PROJEKTTITEL]")


def _walk_resources_fonts(resources, seen_res: set, seen: Dict[str, bool]) -> None:
    """Recursively collect /Font embedding flags across page Resources and Form XObjects."""
    if not resources:
        return
    obj_id = getattr(resources, "indirect_reference", None)
    key_id = (obj_id.idnum, obj_id.generation) if obj_id is not None else id(resources)
    if key_id in seen_res:
        return
    seen_res.add(key_id)
    fonts = resources.get("/Font") if hasattr(resources, "get") else None
    if fonts:
        for key in fonts:
            font = fonts[key].get_object()
            base_font = str(font.get("/BaseFont"))
            if base_font not in seen:
                embedded = False
                if str(font.get("/Subtype")) == "/Type3" and font.get("/CharProcs"):
                    embedded = True
                descriptors = [font.get("/FontDescriptor")]
                for descendant in font.get("/DescendantFonts") or []:
                    descriptors.append(descendant.get_object().get("/FontDescriptor"))
                for descriptor in descriptors:
                    if not descriptor:
                        continue
                    if any(k in descriptor for k in ("/FontFile", "/FontFile2",
                                                     "/FontFile3")):
                        embedded = True
                seen[base_font] = embedded
    xobjects = resources.get("/XObject") if hasattr(resources, "get") else None
    if xobjects:
        for xkey in xobjects:
            xobj = xobjects[xkey].get_object()
            if str(xobj.get("/Subtype")) == "/Form" and "/Resources" in xobj:
                _walk_resources_fonts(xobj["/Resources"].get_object(), seen_res, seen)


def embedded_fonts(reader) -> Tuple[List[str], List[str]]:
    """Return ``(all_fonts, unembedded_fonts)`` for the whole document."""
    seen: Dict[str, bool] = {}
    seen_res: set = set()
    for page in reader.pages:
        resources = page.get("/Resources")
        if resources:
            _walk_resources_fonts(resources.get_object() if hasattr(resources, "get_object") else resources, seen_res, seen)
    names = sorted(seen)
    unembedded = [name for name in names if not seen[name]]
    return names, unembedded


def page_bounds(texts: List[str]) -> Tuple[Optional[int], Optional[int]]:
    """Derive (first, last) main-text page from the document's own markers.

    A9-5: with hard-coded constants ``MAIN_TEXT_LAST_PAGE - FIRST + 1`` is
    always 15, so the Jugend-forscht limit could never fail.  The PDF says
    where the main text starts and where the bibliography starts; this is the
    measurable range (1-based page numbers), or ``(None, None)`` if a marker is
    missing.
    """
    first = next((i + 1 for i, t in enumerate(texts)
                  if squash(t).startswith(FIRST_SECTION_MARKER)), None)
    bib = next((i + 1 for i, t in enumerate(texts)
                if squash(t).startswith(BIBLIOGRAPHY_MARKER)), None)
    if first is None or bib is None or bib <= first:
        return None, None
    return first, bib - 1


def analyse(pdf: Path = PDF) -> Dict[str, object]:
    """Return one dictionary with every measured property of the PDF."""
    import pypdf  # imported here so the module stays importable without it

    if not pdf.exists():
        raise FileNotFoundError(f"check_submission_pdf: no submission PDF at {pdf}")

    data = pdf.read_bytes()
    reader = pypdf.PdfReader(str(pdf))
    pages = len(reader.pages)
    texts = [(page.extract_text() or "") for page in reader.pages]
    fonts, unembedded = embedded_fonts(reader)

    first_page = squash(texts[0]) if texts else ""
    # The page budget is derived from the document's own markers, not from the
    # registered constants (A9-5: with fixed constants the limit could never
    # fail).  The constants remain as the *expected* range.
    derived_first, derived_last = page_bounds(texts)
    if derived_first is None or derived_last is None:
        effective_first, effective_last = MAIN_TEXT_FIRST_PAGE, MAIN_TEXT_LAST_PAGE
    else:
        effective_first, effective_last = derived_first, derived_last
    last_main = squash(texts[effective_last - 1]) if pages >= effective_last else ""
    bibliography = squash(texts[effective_last]) if pages > effective_last else ""
    first_main = squash(texts[effective_first - 1]) if pages >= effective_first else ""

    return {
        "path": _rel(pdf),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "pages": pages,
        "main_text_first_page": effective_first,
        "main_text_last_page": effective_last,
        "main_text_pages": effective_last - effective_first + 1,
        "registered_first_page": MAIN_TEXT_FIRST_PAGE,
        "registered_last_page": MAIN_TEXT_LAST_PAGE,
        "page_range_matches_registration": (
            effective_first == MAIN_TEXT_FIRST_PAGE
            and effective_last == MAIN_TEXT_LAST_PAGE),
        "title": registration_title(),
        "title_page_text": first_page,
        "unresolved_refs": sum(text.count("??") for text in texts),
        "fonts_total": len(fonts),
        "fonts_unembedded": unembedded,
        "first_section_page_ok": first_main.startswith(FIRST_SECTION_MARKER),
        "bibliography_page_ok": bibliography.startswith(BIBLIOGRAPHY_MARKER),
        "last_main_page_chars": len(last_main),
    }


def manifest_payload(row: Dict[str, object]) -> Dict[str, object]:
    """The deterministic part of the manifest (no timestamp, so ``--check`` works)."""
    return {
        "schema": "jufo.submission_pdf/1",
        "path": row["path"],
        "bytes": row["bytes"],
        "sha256": row["sha256"],
        "pages": row["pages"],
        "main_text_pages": row["main_text_pages"],
        "title": row["title"],
    }


def structural_problems(row: Dict[str, object]) -> List[str]:
    problems: List[str] = []
    if int(row["bytes"]) > MAX_BYTES:
        problems.append(
            f"the PDF is {int(row['bytes']) / 1e6:.1f} MB, the upload limit is 30 MB")
    if int(row["pages"]) != EXPECTED_PAGES:
        problems.append(
            f"the PDF has {row['pages']} pages, the frozen build has {EXPECTED_PAGES}")
    if not row["first_section_page_ok"]:
        problems.append(
            f"page {MAIN_TEXT_FIRST_PAGE} does not begin with "
            f"'{FIRST_SECTION_MARKER}' - the page budget cannot be located")
    if not row.get("page_range_matches_registration", True):
        problems.append(
            "the main text spans pages "
            f"{row.get('main_text_first_page')}-{row.get('main_text_last_page')} "
            f"but the registered range is {MAIN_TEXT_FIRST_PAGE}-"
            f"{MAIN_TEXT_LAST_PAGE} - update the constants and the manifest")
    if not row["bibliography_page_ok"]:
        problems.append(
            f"page {MAIN_TEXT_LAST_PAGE + 1} does not begin with "
            f"'{BIBLIOGRAPHY_MARKER}' - the main text does not end where it should")
    # This limit is now computed from the document's own markers, so it can fail.
    if int(row["main_text_pages"]) > MAIN_TEXT_LIMIT:
        problems.append(
            f"the main text spans {row['main_text_pages']} pages, "
            f"Jugend forscht allows {MAIN_TEXT_LIMIT}")
    if int(row["unresolved_refs"]) > 0:
        problems.append(
            f"{row['unresolved_refs']} unresolved reference(s) ('??') in the PDF")
    if row["fonts_unembedded"]:
        problems.append(
            "fonts not embedded: " + ", ".join(str(n) for n in row["fonts_unembedded"]))
    title_page = str(row["title_page_text"])
    for required in TITLE_PAGE_REQUIRED:
        if squash(required) not in title_page:
            problems.append(f"the title page does not carry '{required}'")
    if str(row["title"]) not in title_page:
        problems.append(
            "the title page does not carry the registered title word for word "
            f"({row['title']!r})")
    return problems


def manifest_problems(row: Dict[str, object], manifest: Path = MANIFEST) -> List[str]:
    problems: List[str] = []
    if not manifest.exists():
        return [f"missing manifest {_rel(manifest)} "
                "(`--write` records the PDF that is on disk)"]
    stored = json.loads(manifest.read_text(encoding="utf-8"))
    expected = manifest_payload(row)
    for key, value in expected.items():
        if stored.get(key) != value:
            problems.append(
                f"manifest {key} is {stored.get(key)!r}, the PDF on disk says {value!r}")
    return problems


def write_manifest(row: Dict[str, object], manifest: Path = MANIFEST) -> None:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest_payload(row), indent=2, ensure_ascii=False) + "\n"
    manifest.write_text(text, encoding="utf-8")


def report(row: Dict[str, object]) -> None:
    print(f"  file          {row['path']}")
    print(f"  bytes         {int(row['bytes'])} "
          f"({int(row['bytes']) / 1e6:.2f} MB of 30 MB)")
    print(f"  sha256        {str(row['sha256'])[:16]}")
    print(f"  pages         {row['pages']}")
    print(f"  main text     pages {row['main_text_first_page']}-"
          f"{row['main_text_last_page']} = {row['main_text_pages']} "
          f"(limit {MAIN_TEXT_LIMIT})")
    print(f"  '??'          {row['unresolved_refs']}")
    print(f"  fonts         {row['fonts_total']} embedded, "
          f"{len(row['fonts_unembedded']) or 0} not")
    print(f"  title         {row['title']}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Structural gate for the upload PDF")
    parser.add_argument("--check", action="store_true",
                        help="exit 1 on any structural or manifest drift")
    parser.add_argument("--write", action="store_true",
                        help="(re)write the manifest from the PDF on disk")
    parser.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args(argv)

    row = analyse(args.pdf)
    if args.write:
        write_manifest(row, args.manifest)
        print(f"check_submission_pdf: wrote {args.manifest.name} "
              f"({str(row['sha256'])[:16]})")
        return 0

    report(row)
    problems = structural_problems(row) + manifest_problems(row, args.manifest)
    quarantine = _quarantine.lookup(
        _rel(args.pdf),
        str(row.get("sha256", "")),
    )
    seen_quarantine_path = quarantine.get("path") if quarantine is not None else None
    if quarantine is not None:
        print()
        print(_quarantine.describe(quarantine))
        if quarantine.get("state") == "changed":
            problems.append(
                "quarantined submission PDF changed since review: re-review "
                "and update data/results/quarantine.json before it may be used"
            )
        elif quarantine.get("state") == "quarantined":
            problems.append(
                f"submission PDF is under active quarantine ({quarantine.get('reason', 'unresolved')})"
            )
    for active in _quarantine.active_entries():
        if active.get("path") != seen_quarantine_path:
            problems.append(
                f"active quarantine entry in registry: {active.get('path')}"
            )
    if problems:
        print()
        for problem in problems:
            print(f"SUBMISSION PDF: {problem}")
        if args.check:
            print("\ncheck_submission_pdf: FAILED (see above)")
            return 1
        print("\ncheck_submission_pdf: report only, exit 0 "
              "(use --check for a hard failure)")
        return 0
    print("\ncheck_submission_pdf: OK (one PDF, within limits, "
          "registered title, manifest matches)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
