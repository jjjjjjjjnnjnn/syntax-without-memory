# Adversarial Review & Revision Loop — `V6.5` Round 2 (`2026-12-26`)

> **Final Sign-Off:** Unanimous **`PASS`** across 4 simulated reviewer personas on `jufo2026_v6_5_causal_guard.pdf` (`345 904 B`, SHA-256 `866A81D6AB953C028B8C87F5AE73CEF9840ECFBB9FB44BA60A6F250FA50CA8B8`, `15/15` main pages, `39` embedded fonts, `0` unembedded, `errors=0, warnings=0, bib=37, macros=667`).

## 1. External Review Remediation Matrix

| External Critique | Severity | Action Taken (`V6.5 R2`) | Status |
| :--- | :---: | :--- | :---: |
| Fig 1(a) caption wrote `unter` instead of `über` | **P0** | Fixed to **`über`** in `sec1_einleitung.tex`; visually verified on p. 4 | Closed |
| Verify all 2025/2026 arXiv references | **P0** | Live-checked all `12/12` entries on `arxiv.org` (table below); expanded `lee2026formattax` to full official title | Closed |
| Missing CPU Exact Symbol-Table baseline | **P1** | Implemented & ran `scripts/eval_v6_6_baselines_cpu.py` (`8B7276BAAE97`): `dict+set` `0,00%` FP / `0,17 µs` lookup / `5 435 725 B` (`82,94×` vs `65 536 B` fixed `PS-Code v2`, `0,057 µs` resident XOR skip); added Tab. 11(a) & §4.1 trade-off | Closed |
| Missing Balanced Merkle Tree FIFO baseline | **P1** | Measured keyed `BLAKE2b-256` Merkle tree (`O(log N)`, `262 144 B`): `14,20 µs` (`m=1`, `415,8×` faster than linear `5 904,8 µs`, `12,91×` slower than stored `SL_2` `1,10 µs`, `2,90×` vs HMAC `SL_2` `4,90 µs`, `1000/1000` swaps); added Tab. 11(b) | Closed |
| `SL_2` `P+1=2^61` smoothness / reduction honesty | **P1** | Explicit caveat in §4.3, Tab. 10, Tab. 11(b), §6.3: `91,5` bits is generic idealized bound only; no formal reduction against adaptive algebraic adversaries | Closed |
| `Spin(4)` redundancy / mathiness | **P1** | Removed from cover subtitle, `Projektüberblick`, F3, Contributions, `fig4`, and Tab. 4 (3 active layers = **`48 B/Seite`**); demoted to 2-sentence archival note | Closed |
| Study 3b buried vs T4 `Hermes mask_off` | **P1** | Promoted Study 3b (`Qwen3-4B` NF4/BF16, `Hermes mask_on`) into `fig1(b)`, `fig2`, `fig3(a)`, `Projektüberblick`, and §5.2 headline | Closed |
| Eq. (1) MDL wording & Gibbs inequality | **P2** | Clarified Eq. (1) as conditional NLL/surprisal decomposition; added explicit cross-entropy + Gibbs/KL inequality in §2.1 | Closed |
| Tiny figure fonts & dense `Projektüberblick` | **P2** | Re-rendered all 4 figures at native-A4 `figsize=(6.9, 2.18..2.32)` with larger legible fonts; simplified `Projektüberblick` to 4 crisp paragraphs | Closed |
| Stale `SL_2-only CUDA pending` line & jargon | **P2** | Deleted stale sentence in §4.3; removed `Quarantäne-Register`/`REVIEW_AND_REBUTTAL_V61.md` jargon from prose; disclosed `B=512`, Hermes `552/624` decoy, and unified `vLLM`/`SGLang` live-Lockstep limits in §6.3 | Closed |

## 2. Live arXiv Reference Audit (`12/12` Verified Real)

| Bib Key | arXiv ID | Title Match | Status |
| :--- | :--- | :--- | :---: |
| `bastounis2026ns` | `2610.08144` | *Navier-Stokes lost in translation...* | Verified |
| `vosti2026` | `2609.38981` | *Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference* | Verified |
| `song2026provenance` | `2609.38706` | *Preserving Provenance in Shared KV Caches for LLM Serving* | Verified |
| `periodicweak2026` | `2609.36322` | *Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression* | Verified |
| `dey2026mempalace` | `2604.21284` | *Spatial Metaphors for LLM Memory: A Critical Analysis of the MemPalace Architecture* | Verified |
| `zhou2026lbac` | `2605.12863` | *Language-Based Agent Control* | Verified |
| `xgrammar2_2026` | `2601.04426` | *XGrammar-2: Dynamic and Efficient Structured Generation Engine for Agentic LLMs* | Verified |
| `lee2026formattax` | `2604.03616` | *The Format Tax: Separating the Cost of Requesting Structure from the Cost of Enforcing It* (expanded) | Verified |
| `li2026constrainttax` | `2606.25605` | *Constraint Tax in Open-Weight LLMs...* | Verified |
| `orderbench2026` | `2607.18261` | *When JSON Is Not Enough: Semantic Reliability of Schema-Constrained LLM Ordering Agents* | Verified |
| `repairnotimprove2026` | `2608.13959` | *Repair, Not Improvement: Decomposing Constrained Decoding in Tool-Call Abstention* | Verified |
| `photon2025` | `2512.20687` | *PHOTON: Hierarchical Autoregressive Modeling...* | Verified |

## 3. Two-Round Adversarial Persona Audit

### Round 1 Findings (on intermediate `16/15` → first `15/15` build)
1. **Jufo Math/CS Jury Professor:** Residual `(ebenso opt. Spin(4))` phrase remained in §5.4 item 1.
2. **ML/Systems Reviewer:** `fig3(b)` green `4,88%` label slightly hugged the bar top; `fig4` `[tbp]` floated right before `Sidecar (O(1), 0,078 µs).`.
3. **Typography & Bib Fact-Checker:** `PhysicalBlockFragm.` caused `Overfull \hbox 1.55pt` in `tab:v6-formal-artifacts` (p. 17).
4. **Reproducibility & Integrity Auditor:** All numbers macro-locked (`macros=667`), `8B7276BAAE97` registered in `v65_manifest.json` and Tab. 14.

### Round 2 Fixes & Unanimous Sign-Off
- Removed residual `opt. Spin(4)` phrasing in §5.4 item 1; moved `fig4` to `[t]`; adjusted `fig3(b)` label vertical offset (`+3.0`) and dark green contrast `#15803D`; widened `tab:v6-formal-artifacts` col 1 `2.75 → 2.86 cm` (`4.15 → 4.04 cm` last col).
- Recompiled cleanly (`tectonic` exit 0, `0` Overfull `\hbox`), `check_jufo_v6_paper.py --strict` → **`PASS` (`errors=0, warnings=0, main_text_pages=15/15, fonts=39, unembedded=0`)**, visual inspection confirmed on pp. 1, 2, 4, 13, 14, 16, 17, 18.
