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

## 4. Round 3 Lock-In Polish (`V6.5 R3`, `2026-12-26`)

> **Final Locked PDF:** `jufo2026_v6_5_causal_guard.pdf` (**`342 759 B`**, SHA-256 **`8A23A488E10D26841EC0CBEBABAA4B96750592CE8F3EE7AF7C59274719C7A84B`**, `20` total / **`15/15`** main pages, `bib_page=19`, `39` embedded fonts / `0` unembedded, `errors=0, warnings=0, bib=37, macros=687`).

| Round 3 Critique | Root Fix Applied (`V6.5 R3`) | Verified Result |
| :--- | :--- | :--- |
| `fig2(a)` `88%`/`87%` label collision in `evict` cluster | Diagonally staggered labels (`70%`, `88%`, `87%` with orange leader line at `y=112.5`, `100%`, `ylim(0, 128)`) in `make_jufo_v6_5_causal_guard.py` | Visually confirmed zero overlap on PDF p. 12 |
| Cross-table drift between legacy Tab. 10 & Tab. 11(b) | Unified single-process benchmark `eval_v6_6_baselines_cpu.py` (`schema /2`, **`E612270E2665`**, `N=4 096`, `r=25`) merged into one Tab. 10 (`tab:v6-cpu-baselines`); filled stored `SL_2` append (`5 226,2 µs`) & HMAC `k=64` (`404,8 µs`) | `m=1` FIFO: `SL_2` stored `1,80 µs` vs. Merkle `13,00 µs` (`7,22×`) vs. linear `BLAKE2b` `4 985,8 µs` (`2 769,9×`); `SL_2` HMAC `12,20 µs` vs. Merkle (`1,07×`); swaps `1000/1000` vs. `0/1000` XOR |
| CPython `82,94×` heap-overhead trap | Reported flat C/Rust 64-bit hash array lower bound (`5×8 = 40 B/S.`, `163 840 B`, **`2,50×`** vs. `16 B/S.`); updated §4.1, §5.4, Tab. 10(a), and `fig4` (`40 B C / 16 B`) | Fixed 16-B GPU stride / zero heap alloc / `CUDAGraph` / `0,080 µs` resident XOR skip anchored cleanly |
| Orphan line `Sidecar (O(1), 0,078 µs).` under `fig4` | Eliminated naturally by merging legacy Tab. 10 + Tab. 11 into unified Tab. 10 | Visually confirmed clean flow on PDF pp. 15–16 |
| Residual `opt. Spin(4)` & `Zwei-Teile-MDL` wording | Replaced `opt. Spin(4)` → `arch. Spin(4)` (Tab. 9 & Tab. 11; `0` hits across `*.tex`); unified F2, §2.1, §3 to `bedingte NLL-Schere (MDL-motiviert)`; fixed dangling `tab:v65-exact-merkle` in §4.3; tightened Tab. 13 label to `Schema /2` | `check_jufo_v6_paper.py --strict` **`0/0`** |
| Extra arXiv author spot-check (`12/12` entries) | Live-verified authors on `2609.36322` (Zhu et al.), `2609.38981` (Qin, Du, Zhang, Lentz, Zhuo), `2606.25605` (Li, Zhang, Lv), `2607.18261` (Yin Li), `2608.13959` (Janghoon Lee); all `12/12` 2025/2026 IDs & titles verified real | `12/12` verified |

| `fig1(a)` lower-right legend overlapped curves | Adjusted `ylim(-2, 82)` (`yticks([20,40,60,80])`), `Kreuzung` at `y=79.5`, compact 2-col bottom legend (`loc="lower center"`) | Visually confirmed zero occlusion on `fig1` PNG & PDF p. 4 |
| Legacy `CPU-Baseline v2 (D5BEA5DA27D8)` row still in Tab. 13 | Removed superseded row from `tab:v6-formal-artifacts` (`v6_tables.tex`) so Tab. 13 matches unified Tab. 10 1-to-1 | Visually confirmed clean on PDF p. 17 |

**Visual QA Sign-Off (`V6.5 R3`):** PDF pp. 4 (`fig1` with `über` & unobstructed bottom 2-col legend), 12 (`fig2` clean `70%/88%/87%/100%`), 14 (`fig3`), 15 (unified Tab. 10, `E612270E2665`), 16 (Tab. 11 + `fig4`, zero orphan line, `40 B C / 16 B`), 17 (Tab. 13, `Schema /2`, legacy row removed), 18 (final main page 15/15).
