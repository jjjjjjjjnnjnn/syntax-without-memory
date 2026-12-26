# Jugend forscht 2026/2027 (`ID 126724`) — V6.5 Portal-Texte, Änderungsprotokoll & Apache-2.0-Hinweis

> **Status:** Fertigkompilierte, geprüfte Wettbewerbsfassung **V6.5** (`paper/jufo2026_v6_5_causal_guard/jufo2026_v6_5_causal_guard.pdf`). Die ältere, gesperrte Fassung **V6.4** (`paper/jufo2026_v6_causal_guard/jufo2026_v6_causal_guard.pdf`, `393 611 B`, SHA-256 `4AB59354…`) bleibt vollständig unverändert erhalten.

## 1. Artefakt-Steckbrief & Prüfsiegel

- **PDF-Datei:** `paper/jufo2026_v6_5_causal_guard/jufo2026_v6_5_causal_guard.pdf`
- **Dateigröße:** `386 939 B`
- **SHA-256:** `D62E5765DE4FB796CCA4C7F7BB5E69422CBD5225F8854E59B1AA8BCED1BFE74C`
- **Seitenzahl:** `20` gesamt (`4..18` Haupttext = **`15/15`** arabische Hauptseiten, `19..20` Literatur, kein Anhang)
- **Typografie-Check:** `10 pt` TeX Gyre Termes, `\onehalfspacing` im Fließtext, Ränder `2,5 cm` links/rechts/oben und `2,0 cm` unten, `42` eingebettete Schriften (`0` nicht eingebettet), `0` Overfull `\hbox`
- **Automatisierte Prüfung:** `check_jufo_v6_paper.py --paper-dir paper/jufo2026_v6_5_causal_guard --skip-macro-check --strict` → **`PASS` (`errors=0, warnings=0, bib=37, macros=637`)**
- **Determinismus-Generator:** `scripts/make_jufo_v6_5_causal_guard.py --write` / `--check` (`v65_manifest.json`)

## 2. Exakte Portal-Felder (JufoWV)

### Titel (T2, `86 / 90` Zeichen)

```text
Syntax ohne Gedächtnis: Kausale Abwehr stiller Parameter-Fabrikation unter KV-Eviktion
```

### Kurzfassung / Projektüberblick (`933 / 1 000` Zeichen)

```text
Lokale KI-Agenten verdrängen bei knappem Speicher Einträge aus dem KV-Cache (B=512, C=16). Hohe Syntaxtreue verwandelt fehlende Quellseiten dadurch in stille Parameter-Fabrikation (L2 ohne L3). Eine bytegleiche Vier-Arm-Intervention (max |ΔByte|=0, 1 512 Tesla-T4-Läufe) sowie A100-Kontrollen (reine Attention inkl. Hermes mask_on 60/60, 1 872 reale Logits-MDL, 780 think_off) beweisen diesen Mechanismus ohne Masken- oder Denkbudget-Konfundierung. PS-Code v2 (16 B/Seite) erreicht in Studien 2-3 100,0 % Recall bei 0,0 % FP (0/168, 0/313, 0/22) und senkt im blinden L4-Replay (9 576 Zeilen) stille Fabrikation um 65,62-84,25 pp (0,00 % FRR). Gegen Vertauschungen schließt ein 32-B-SL2-Seitenkopf (opt. +32 B Spin(4)) die Lücke (693/693, 1 044,6x GPU-FIFO ggü. BLAKE3, CUDAGraph -3,60 % bis +3,59 % bzw. -2,54 % TPOT). 30 Lean-4-Kernsätze (0 sorry), 1M-Rust-Seeds, 29 Falsifikationen und Apache-2.0-Quellcode sichern Nachprüfbarkeit.
```

## 3. Kurze Übersicht der Verbesserungen: `V6.4` → `V6.5` (für den Betreuer)

Alle bisherigen Kernergebnisse aus `V6.4` (Studien 1–5, `30` Lean-4-Kernsätze, `29` Falsifikationen) bleiben erhalten. Zusätzlich schließt **V6.5** die fünf wichtigsten methodischen Lücken, die nach einer strengen wissenschaftlichen Gegenprüfung noch offen waren:

1. **Saubere Gegenprobe bei reiner Attention (Studie 3b, `A100`, `720` Zeilen, `V93`):** `Hermes-3-3B` mit eingeschalteter Grammatikmaske (`mask_on`) erreicht in sicheren Armen `100 %` und fabriziert ohne Quellseite zu `100,0 % (60/60)` still (Guard `60/60`, `0/180` FP). Zusätzlich bestätigt `Qwen3-4B` (reine Attention, ohne Maske) denselben Effekt in `NF4` (`80,0 %`, `0/147` FP) und `BF16` (`86,7 %`, `0/157` FP).
2. **Echte gemessene Logits-MDL-Schere in Abbildung 1(a) (Studie 3c, `A100`, `1 872` Zeilen, `V92`):** Die frühere Skizze wurde durch reale Wahrscheinlichkeitskurven ersetzt: `Qwen3.5-4B` (`+24,20 bit`, `103/104`) und `Qwen3-4B` (`+62,87 bit`, `98/104`) kreuzen zwischen `25 %` und `50 %` entfernter Quell-KV; bei `Hermes-3-3B` (`+20,24 bit`, Enddifferenz `-5,23 bit`) sind die `552/624` Decoy-Werte transparent offengelegt.
3. **Replay ohne `<think>`-Abbruch (Studie 4b, `A100`, `780` Zeilen, `think_off`):** `92,09 %` Recall (`128/139`, `11` unentdeckt offengelegt), `0/622` FP und `+25` Netto-$L_3$ (`+30/-5`) auf ReAct-4k/8k.
4. **Reiner `32-B`-$\mathrm{SL}_2$-GPU-Kern gegen GPU-`BLAKE3` (Studie 5b, `A100`, `V91`):** Gleiche Append-Geschwindigkeit (`3,85` vs. `3,92 µs` bei $B_{\mathrm{batch}}=32$), aber **`1 044,6×`** schnellerer FIFO-Front-Pop ($N=4\,096, m=1$: `3,90` vs. `4 070,20 µs`), `10 000` Dauerlaufschritte mit `0` Fehlern und `0` Kopien.
5. **End-to-End-`CUDAGraph`-TPOT-Messung (Studie 5c, `RTX 5060`, `V134/V140`):** `28/28` erfasste MoE-Läufe ($\mathrm{SL}_2$ `-3,60 % bis +3,59 %` vs. `BLAKE3` `+50,82 % bis +149,35 %`) sowie ein quantisierter `1,5B-W4A16`-Lauf (`21,61 Tok./s`: `46,27 → 45,10 ms`, `-2,54 %` Rauschen).
6. **Kleine redaktionelle Korrekturen aus `V6.4`:** Alle Prozent- und Einheitenzeichen (`%`, `bit`) in den neuen Kennzahlen sowie die eindeutigen Zähler (`306` sichere + `7` erhaltene $L_3$, `0,00 %` bei `mask_off std res1`) wurden vollständig abgeglichen.

Alle neuen Quellen sind über ihre SHA-256-Präfixe in Tabelle 13 (`tab:v6-formal-artifacts`) und `v65_manifest.json` rückverfolgbar.

## 4. Open-Source-Linie: Apache License 2.0 (keine Patentanmeldung)

Die Arbeit folgt bewusst der **offenen Wissenschafts- und Open-Source-Linie** ohne Patentanmeldung:

- **Quellcode, Skripte, Tests und `Lean-4`-Beweise:** **`Apache License 2.0`** (siehe [`../../LICENSE`](../../LICENSE) und [`../../NOTICE`](../../NOTICE))
- **Texte, Dokumentation und Audit-Berichte:** **`CC-BY-4.0`**
- **Kuratierte Trainings-/Evaluationsdaten:** permissive Einzellizenzen (`MIT` / `Apache-2.0` / `CC-BY-4.0` / `BSD-3-Clause`), dokumentiert in `DATASET_CARD.md`
- **Veröffentlichungsstatus:** Dieses eigenständige Begleit-Repository (`syntax-without-memory`) ist öffentlich unter **Apache License 2.0** (Code, Tests & `Lean-4`-Beweise) bzw. **`CC-BY-4.0`** (Texte) zugänglich; nicht abgeschlossene Arbeitsentwürfe und private Daten verbleiben getrennt außerhalb dieses Repositories.
