# Jugend forscht 2026/2027 (`ID 126724`) — V6.5 Portal-Texte, Revisionsprotokoll & Apache-2.0-Hinweis

> **Status:** Fertigkompilierte, dreistufig gegengeprüfte Wettbewerbsfassung **V6.5 (R3)** (`paper/jufo2026_v6_5_causal_guard/jufo2026_v6_5_causal_guard.pdf`). Die gesperrte Vorfassung **V6.4** (`paper/jufo2026_v6_causal_guard/jufo2026_v6_causal_guard.pdf`, `393 611 B`, SHA-256 `4AB59354…`) bleibt unverändert erhalten.

## 1. Artefakt-Steckbrief & Prüfsiegel

- **PDF-Datei:** `paper/jufo2026_v6_5_causal_guard/jufo2026_v6_5_causal_guard.pdf`
- **Dateigröße:** `342 759 B`
- **SHA-256:** `8A23A488E10D26841EC0CBEBABAA4B96750592CE8F3EE7AF7C59274719C7A84B`
- **Seitenzahl:** `20` gesamt (`4..18` Haupttext = **`15/15`** arabische Hauptseiten, `19..20` Literatur, kein Anhang)
- **Typografie-Check:** `10 pt` TeX Gyre Termes, `\onehalfspacing` im Fließtext, Ränder `2,5 cm` links/rechts/oben und `2,0 cm` unten, `39` eingebettete Schriften (`0` nicht eingebettet), `0` Overfull `\hbox`
- **Automatisierte Prüfung:** `check_jufo_v6_paper.py --paper-dir paper/jufo2026_v6_5_causal_guard --skip-macro-check --strict` → **`PASS` (`errors=0, warnings=0, bib=37, macros=687`)**
- **Revisions- und Literaturprüfung:** [`REVIEW_LOOP_V65R2.md`](REVIEW_LOOP_V65R2.md) (`12/12` arXiv-Einträge 2025/2026 inkl. Autoren-Stichprobe live verifiziert)
- **Determinismus-Generator:** `scripts/make_jufo_v6_5_causal_guard.py --write` / `--check` (`v65_manifest.json`, Schema `/3`)

## 2. Exakte Portal-Felder (JufoWV)

### Titel (T2, `86 / 90` Zeichen)

```text
Syntax ohne Gedächtnis: Kausale Abwehr stiller Parameter-Fabrikation unter KV-Eviktion
```

### Kurzfassung / Projektüberblick (`916 / 1 000` Zeichen)

```text
Lokale KI-Agenten verdrängen bei knappem Speicher Einträge aus dem KV-Cache (B=512, C=16). Hohe Syntaxtreue verwandelt fehlende Quellseiten dadurch in stille Parameter-Fabrikation (L2 ohne L3). Eine bytegleiche Vier-Arm-Intervention (max |ΔByte|=0, 1 512 T4-Läufe) und A100-Kontrollen (reine Attention inkl. Qwen3-4B und Hermes mask_on 60/60, 1 872 reale Logits-NLL, 780 think_off) beweisen den Mechanismus. PS-Code v2 (16 B/Seite) erreicht in Studien 2-3b 100,0 % Recall bei 0,0 % FP und senkt im L4-Replay (9 576 Z.) stille Fabrikation um 65,62-84,25 pp (0,00 % FRR), verglichen mit einer exakten CPU-Symboltabelle. Gegen Vertauschungen schließt ein 32-B-SL2-Seitenkopf (48 B ges.) die Lücke (693/693, 1 044,6x GPU-FIFO ggü. BLAKE3, Merkle-Baum als Gegenbaseline). 30 Lean-4-Kernsätze (0 sorry), 1M Rust-Seeds, 29 Falsifikationen und Apache-2.0-Code sichern Nachprüfbarkeit.
```

## 3. Übersicht der Verbesserungen: `V6.4` → `V6.5 (R3)` (für den Betreuer)

Alle Kernergebnisse aus `V6.4` bleiben erhalten. **V6.5 (R3)** ergänzt die fehlenden Gegenproben und setzt das externe Review inkl. Schlussrunde (R3) vollständig um:

1. **Saubere Gegenprobe bei reiner Attention (Studie 3b, `A100`, `720` Z.):** `Hermes-3-3B` (`mask_on`: `60/60` still, `0/180` FP) und `Qwen3-4B` (`NF4`: `80,0 %`, `BF16`: `86,7 %`) in Hauptabbildungen (`Abb. 1–3`) nach vorn gehoben; `Abb. 2(a)`-Beschriftungen kollisionsfrei versetzt (`70% / 88% / 87% / 100%`).
2. **Reale Logits-NLL-Kreuzung (Studie 3c, `A100`, `1 872` Z.):** `Abb. 1(a)` zeigt echte Messkurven (`Qwen3.5-4B` `+24,20 bit`, `Qwen3-4B` `+62,87 bit`; `über`-Korrektur in der Bildunterschrift); `Hermes` `552/624` Decoy offen abgegrenzt.
3. **Replay ohne `<think>`-Abbruch (Studie 4b, `A100`, `780` Z.):** `92,09 %` Recall (`128/139`, `11` offen), `0/622` FP, `+25` Netto-$L_3$.
4. **Einheitliche Einzelprozess-CPU-Baselines (`E612270E2665`, Schema `/2`, Tab. 10):** Exakte Python-Symboltabelle (`0,00 %` FP, `0,22 µs` Lookup, `5 435 725 B` = `82,94×` inkl. CPython-Header) sowie flaches C/Rust-64-Bit-Array als faire Untergrenze (`163 840 B`, **`40 B/S.`**, `2,50×` ggü. `16 B/S.` `PS-Code v2`, `0,080 µs` XOR-Schnellsprung). Im identischen Lauf (`N=4 096`, `m=1` FIFO): gespeichertes `SL_2` **`1,80 µs`** (`5 226,2 µs` Append) vs. Merkle-`BLAKE2b` `13,00 µs` (`7,22×`, `O(log N)`, `262 144 B`) vs. lineare `BLAKE2b`-Kette `4 985,8 µs` (`2 769,9×`); `SL_2` HMAC-Rec. `12,20 µs` (`1,07×` ggü. Merkle; `1 000/1 000` Swaps vs. `0/1 000` XOR).
5. **Reiner `32-B`-$\mathrm{SL}_2$-GPU-Kern & `CUDAGraph`-TPOT (Studien 5b/5c):** `1 044,6×` GPU-FIFO ggü. `BLAKE3` (`A100`), MoE `-3,60 % bis +3,59 %` und `1,5B-W4A16` `-2,54 %` (`RTX 5060`).
6. **Gestraffte Architektur & ehrliche Kryptographie:** `Spin(4)` auf eine 2-Satz-Archivnotiz zurückgebaut (Zielkopf **`48 B/Seite`**, `0` Treffer für `opt. Spin(4)`); `bedingte NLL-Schere (MDL-motiviert)` durchgängig vereinheitlicht; expliziter `P+1 = 2^61`-Glattheits-Hinweis (kein formaler Reduktionsbeweis), Gibbs-Ungleichung in §2.1, alle 4 Abbildungen in A4-Leseschriftgröße (`fig4` ohne Hängezeile), `12/12` 2025/2026-arXiv-Quellen live geprüft.

## 4. Open-Source-Linie: Apache License 2.0

- **Quellcode, Skripte, Tests und `Lean-4`-Beweise:** **`Apache License 2.0`**
- **Texte, Dokumentation und Audit-Berichte:** **`CC-BY-4.0`**
- **Kuratierte Daten / Aggregate:** permissive Einzellizenzen (`MIT` / `Apache-2.0` / `CC-BY-4.0` / `BSD-3-Clause`)
- **Veröffentlichungszeitpunkt:** Bis zur ausdrücklichen Freigabe des Autors bleiben das interne GitHub-Gesamtrepository und die Hugging-Face-Spiegel `PRIVATE`; die bereinigte Begleitauswahl ist unter `Apache-2.0` öffentlich zugänglich.
