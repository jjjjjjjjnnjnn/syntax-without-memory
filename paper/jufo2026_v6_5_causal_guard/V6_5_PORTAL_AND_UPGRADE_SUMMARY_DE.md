# Jugend forscht 2026/2027 (`ID 126724`) — V6.5 Portal-Texte, Revisionsprotokoll & Apache-2.0-Hinweis

> **Status:** Fertigkompilierte, zweistufig gegengeprüfte Wettbewerbsfassung **V6.5 (R2)** (`paper/jufo2026_v6_5_causal_guard/jufo2026_v6_5_causal_guard.pdf`). Die gesperrte Vorfassung **V6.4** (`paper/jufo2026_v6_causal_guard/jufo2026_v6_causal_guard.pdf`, `393 611 B`, SHA-256 `4AB59354…`) bleibt unverändert erhalten.

## 1. Artefakt-Steckbrief & Prüfsiegel

- **PDF-Datei:** `paper/jufo2026_v6_5_causal_guard/jufo2026_v6_5_causal_guard.pdf`
- **Dateigröße:** `345 904 B`
- **SHA-256:** `866A81D6AB953C028B8C87F5AE73CEF9840ECFBB9FB44BA60A6F250FA50CA8B8`
- **Seitenzahl:** `20` gesamt (`4..18` Haupttext = **`15/15`** arabische Hauptseiten, `19..20` Literatur, kein Anhang)
- **Typografie-Check:** `10 pt` TeX Gyre Termes, `\onehalfspacing` im Fließtext, Ränder `2,5 cm` links/rechts/oben und `2,0 cm` unten, `39` eingebettete Schriften (`0` nicht eingebettet), `0` Overfull `\hbox`
- **Automatisierte Prüfung:** `check_jufo_v6_paper.py --paper-dir paper/jufo2026_v6_5_causal_guard --skip-macro-check --strict` → **`PASS` (`errors=0, warnings=0, bib=37, macros=667`)**
- **Revisions- und Literaturprüfung:** [`REVIEW_LOOP_V65R2.md`](REVIEW_LOOP_V65R2.md) (`12/12` arXiv-Einträge 2025/2026 live verifiziert)
- **Determinismus-Generator:** `scripts/make_jufo_v6_5_causal_guard.py --write` / `--check` (`v65_manifest.json`)

## 2. Exakte Portal-Felder (JufoWV)

### Titel (T2, `86 / 90` Zeichen)

```text
Syntax ohne Gedächtnis: Kausale Abwehr stiller Parameter-Fabrikation unter KV-Eviktion
```

### Kurzfassung / Projektüberblick (`916 / 1 000` Zeichen)

```text
Lokale KI-Agenten verdrängen bei knappem Speicher Einträge aus dem KV-Cache (B=512, C=16). Hohe Syntaxtreue verwandelt fehlende Quellseiten dadurch in stille Parameter-Fabrikation (L2 ohne L3). Eine bytegleiche Vier-Arm-Intervention (max |ΔByte|=0, 1 512 T4-Läufe) und A100-Kontrollen (reine Attention inkl. Qwen3-4B und Hermes mask_on 60/60, 1 872 reale Logits-NLL, 780 think_off) beweisen den Mechanismus. PS-Code v2 (16 B/Seite) erreicht in Studien 2-3b 100,0 % Recall bei 0,0 % FP und senkt im L4-Replay (9 576 Z.) stille Fabrikation um 65,62-84,25 pp (0,00 % FRR), verglichen mit einer exakten CPU-Symboltabelle. Gegen Vertauschungen schließt ein 32-B-SL2-Seitenkopf (48 B ges.) die Lücke (693/693, 1 044,6x GPU-FIFO ggü. BLAKE3, Merkle-Baum als Gegenbaseline). 30 Lean-4-Kernsätze (0 sorry), 1M Rust-Seeds, 29 Falsifikationen und Apache-2.0-Code sichern Nachprüfbarkeit.
```

## 3. Übersicht der Verbesserungen: `V6.4` → `V6.5 (R2)` (für den Betreuer)

Alle Kernergebnisse aus `V6.4` bleiben erhalten. **V6.5 (R2)** ergänzt die fehlenden Gegenproben und setzt das externe Review vollständig um:

1. **Saubere Gegenprobe bei reiner Attention (Studie 3b, `A100`, `720` Z.):** `Hermes-3-3B` (`mask_on`: `60/60` still, `0/180` FP) und `Qwen3-4B` (`NF4`: `80,0 %`, `BF16`: `86,7 %`) in Hauptabbildungen (`Abb. 1–3`) nach vorn gehoben.
2. **Reale Logits-NLL-Kreuzung (Studie 3c, `A100`, `1 872` Z.):** `Abb. 1(a)` zeigt echte Messkurven (`Qwen3.5-4B` `+24,20 bit`, `Qwen3-4B` `+62,87 bit`; `über`-Korrektur in der Bildunterschrift); `Hermes` `552/624` Decoy offen abgegrenzt.
3. **Replay ohne `<think>`-Abbruch (Studie 4b, `A100`, `780` Z.):** `92,09 %` Recall (`128/139`, `11` offen), `0/622` FP, `+25` Netto-$L_3$.
4. **Neue faire CPU-Baselines (`8B7276BAAE97`, Tab. 11):** Exakte Python-Symboltabelle (`0,00 %` FP, `0,17 µs` Lookup, `5 435 725 B` = `82,94×` vs. festes `16-B`-Layout) sowie balancierter `BLAKE2b`-Merkle-Baum (`O(log N)`, `262 144 B`, `14,20 µs` bei `m=1`, `415,8×` ggü. linearer Kette, `12,91×` langsamer als gespeichertes `SL_2`).
5. **Reiner `32-B`-$\mathrm{SL}_2$-GPU-Kern & `CUDAGraph`-TPOT (Studien 5b/5c):** `1 044,6×` GPU-FIFO ggü. `BLAKE3` (`A100`), MoE `-3,60 % bis +3,59 %` und `1,5B-W4A16` `-2,54 %` (`RTX 5060`).
6. **Gestraffte Architektur & ehrliche Kryptographie:** `Spin(4)` auf eine 2-Satz-Archivnotiz zurückgebaut (Zielkopf **`48 B/Seite`**); expliziter `P+1 = 2^61`-Glattheits-Hinweis (kein formaler Reduktionsbeweis), Gibbs-Ungleichung in §2.1, alle 4 Abbildungen in gut lesbarer A4-Schriftgröße neu erzeugt, `12/12` 2025/2026-arXiv-Quellen live geprüft.

## 4. Open-Source-Linie: Apache License 2.0

- **Quellcode, Skripte, Tests und `Lean-4`-Beweise:** **`Apache License 2.0`**
- **Texte, Dokumentation und Audit-Berichte:** **`CC-BY-4.0`**
- **Kuratierte Daten / Aggregate:** permissive Einzellizenzen (`MIT` / `Apache-2.0` / `CC-BY-4.0` / `BSD-3-Clause`)
- **Veröffentlichungsstatus:** Dieses eigenständige Begleit-Repository (`syntax-without-memory`) ist öffentlich unter **Apache License 2.0** (Code, Tests & `Lean-4`-Beweise) bzw. **`CC-BY-4.0`** (Texte) zugänglich.
