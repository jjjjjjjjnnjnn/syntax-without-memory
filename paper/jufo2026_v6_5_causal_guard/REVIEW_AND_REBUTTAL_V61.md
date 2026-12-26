# Review & Rebuttal Log: V6.1 → V6.2 Adversarial Duel

This document records the 3-agent adversarial review duel on the Jugend forscht 2026/2027 manuscript
(*„Syntax ohne Gedächtnis: Kausale Abwehr stiller Parameter-Fabrikation unter KV-Eviktion“*,
Project ID `126724`) and maps every `[P0-blocker]`, `[P1-major]`, and key `[P2-minor]` finding
to its verified V6.2 resolution.

## 1. Reviewer Panels & Score Progression

| Reviewer Lens | Focus | V6.1 Critique Highlights | V6.2 Status |
| :--- | :--- | :--- | :--- |
| **R1 — Bundeswettbewerb (Mathe/Info)** | Formal rigor, print readability, standalone German clarity | `\resizebox` shrunk tables below print size; `fig4` `U+E157` tofu glyph; bare `S8` leaks; `0/168` typo in Table 6; Lean headline diluted by unrelated repo manifests. | All resolved: native `tabularx` at `\scriptsize` (`7.0 pt`), `0` PUA glyphs, `0` bare `S8` leaks, `168/168` fixed, `30` core thesis Lean 4 theorems headlined. |
| **R2 — NeurIPS / SOSP Area Chair** | Causal validity, baseline fairness, threat model, statistical honesty | `Studie 4 mask_off` `<think>` truncation confound (`max_gen_tok=64`); unfair unkeyed CPU hash baseline without cumulative sidecar or FIFO; `Spin(4)` speedup against foreign `v86 SO(4)` baseline; missing item-/chain-level CIs; code-honesty gaps. | All P0/P1 resolved or honestly bounded: amplification claim retracted; v2 keyed CPU benchmark + FIFO front-pop added; GPU own eager baselines reported; item-/chain-level Wilson CIs added; code behavior disclosed verbatim. |
| **R3 — Forensic Reproducibility Auditor** | Byte-exact hashes, denominator parity, checker hardening | Wrong SHA-256 prefixes in Table 11 (`summary` vs `.lean` mismatch, missing file roles); `mask_off res1` denominator ambiguity; `L4` row used `RTX 5060` CPU speedup (`4,87×` vs `5,23×`); `_mask_formal_artifacts_table()` masked to EOF; no PUA scan. | All resolved: every SHA-256 prefix computed directly from disk with explicit file role; `L2`-valid `res1` denominators emitted; `L4` `5,23×` fixed; checker bounded to `\end{table}` and hardened with PUA + figure-PDF + dev-code scans. |

## 2. All 7 `[P0-blocker]` Resolutions

| ID | Finding | Resolution in V6.2 | Status |
| :--- | :--- | :--- | :--- |
| **P0-1** | `tab:v6-online-guard` row `Studie 2: Qwen3.5-4B` printed `0/168` under `L_3^Gold erhalten` (reused FP macro). | Added `\vSixVEightTwoGuardPreservedK` (`168/168` from `v82["online_guard"]["n_l3_gold"]`) and wired it into `tab:v6-online-guard`, verified by `--selftest`. | **Resolved** |
| **P0-2** | `Studie 4 mask_off` raw deltas (`+59,38 pp` / `+77,07 pp`) attributed to pure exogenous grammar amplification despite `100 % <think>` opening and `max_gen_tok=64` truncation. | Direct raw-ledger audit in `make_jufo_v6_causal_guard.py` asserts `4 788/4 788` `has_think` (`mask_off`) vs `0/4 788` (`mask_on`), reports `unclosed_think` (`55,3 %` / `76,8 %`), `hit_max_tokens` (`64,3 %` / `84,3 %`), `P(L3\|L2)` (`25,97 %` vs `25,72 %` std; `25,71 %` vs `14,33 %` filler), and `bare_json`/`tagged_envelope` split. Claim explicitly retracted; `Studie 3 Qwen3.5-4B` (`no_mask_thinking_off`, `88,46 %` silent) named as clean reference. | **Resolved (Retracted)** |
| **P0-3** | `Studie 4 mask_off res1` FRR and naive-FRR denominators ambiguous across invalid vs `L2`-valid rows. | Reported conditional on `L2`-valid rows reaching the guard (`std`: Naive `245/669 = 36,62 %`, `PS-Code v2` `0/669 [0,00; 0,57]`, `denied_invalid = 1 717`; `filler`: Naive `161/507 = 31,76 %`, `PS-Code v2` `0/507 [0,00; 0,75]`, `denied_invalid = 1 021`). | **Resolved** |
| **P0-4** | `tab:v6-cpu-baselines` compared unkeyed hashes, omitted cumulative `BLAKE2b` sidecar, mixed `mul_only`, had noisy `k=512` claim and ungrouped decimals. | Migrated to schema `jufo.v6.cpu_baselines.sl2_vs_hash_chain/2` (SHA `D5BEA5DA27D8`, `warmup=5, repeats=25, N=4 096`). Added keyed `HMAC-SHA256`, keyed `BLAKE2b-256`, cumulative `32 B/page` `BLAKE2b-256` sidecar (`131 072 B`, `0 B` extra stack, `O(1)` suffix rollback — explicitly noted to dominate `SL_2` on pure suffix rollback with `128`-bit vs `91,5`-bit birthday bound), and **FIFO front-pop** (`m=1, 8, 64`: `~3 652×` / `~793×` faster at `m=1`). `sl2_mul_only` relegated to footnote; German thin-space grouping enforced; noisy `k=512` crossover removed. | **Resolved** |
| **P0-5** | Stacked `\resizebox{\linewidth}{!}{\scriptsize ...}` rendered tables unreadably small. | Removed **every** `\resizebox` from all tables (`v6_tables.tex` and `sec3_kausal_methodik.tex`). Rebuilt with native `tabularx{\linewidth}`, wrapped `p{...}` columns, stacked sub-rows, and `\scriptsize` (`7.0 pt` body font), while trimming repetitive prose to hold `main_text_pages <= 15`. | **Resolved** |
| **P0-6** | `fig4` emitted broken PUA glyph `U+E157` (`\mathbb{F}`), tiny exponent, bare `S8-Permut.`, and old Lean total headline. | Replaced `\mathbb{F}` in matplotlib with `\mathrm{GF}(2^{61}{-}1)` (matplotlib's ToUnicode maps `\mathbb{F}` to `U+E157` across fontsets), enlarged Box 2 text, changed `S8-Permut.` to `Studie-5-Permut.`, updated Lean box to `30 Kern-Thm.` (`Repo: 205`). Verified `0` PUA glyphs across all 4 figure PDFs and the full compiled PDF. | **Resolved** |
| **P0-7** | `tab:v6-formal-artifacts` SHA-256 mismatches and missing file-role labels. | Computed every prefix directly from disk inside `collect_bundle()` with explicit file role (`*.lean`, `summary.json`, `ledger.jsonl`, `*.md`, `schriftl. .pdf`): `FailLoudBudgetAndSmallCoreQR.lean` (`060EAF296E92`) / summary (`D49101F17454`), `PhysicalBlockFragmentation.lean` (`51550187DC0A`) / summary (`0E0DAF879D6B`), `JufoV6SL2Prop41.lean` (`760C3CCD4BDB`) / summary (`364AE0652068`), `quarantine.json` (`24341EEB8310`), `FALSIFICATION_REGISTER.md` (`30909B54F572`), `schriftliche_arbeit.pdf` (`D9C6664B9C01`). | **Resolved** |

## 3. `[P1-major]` & Key `[P2-minor]` Resolutions

| Category | Item | Status |
| :--- | :--- | :--- |
| **Table 1** | Bit/byte collision fixed: `64-Bit GF(2) (8 B)`, `64-Bit Bloom (8 B) + 32-B SL_2 (opt. +32 B Spin(4))`, footnote states `48 B` / `80 B` totals. | **Resolved** |
| **Table 6** | Item-/chain-level Wilson CIs added from raw ledgers (`Studie 2`: `0/10 [0,0; 27,8]`, recall `10/10 [72,2; 100,0]`; `Studie 3 Qwen`: `0/52 [0,0; 6,9]`, `0/15 [0,0; 20,4]`; `Studie 3 Hermes`: `0/6 [0,0; 39,0]`, recall `7/7 [64,6; 100,0]`). `306` safe `L2` + `7` surviving `evict L3` disclosed. | **Resolved** |
| **Table 7** | `L3-Erhalt` separated from `p_still`; MC resolution floor (`4,00·10^{-4}`, `n_perm=20 000`) and underpowered `p8_chains_react_4k8k` (`4` clusters, `holm_p=0,25`) disclosed; `mask_off` p-values marked as unclustered sensitivity checks; residual overlap (`13+4+4+6=27` vs `19+6=25`) and partial residency (`261/512` other arg resident, `90/512` all zero) disclosed. | **Resolved** |
| **Table 8** | L4 CPU speedup fixed (`4,87×` → `5,23×`); own `Spin(4)` eager B32 baselines used (`9,99×` RTX 5060, `12,63×` L4); `0/360 (0,0 %)` shown on L4 row; clarified L4 replays same `480` RTX 5060 rows, `50 000 Traces (je 5 Checks = 250 000)`, `0,035–0,070 %` uses batch latency `10,5397 µs`. | **Resolved** |
| **Math** | `G(u,v)` corrected to *„Produkt zweier unipotenter Matrizen“*; `GF(2)` XOR exact random-oracle bound (`1/(2^64-1)`, pigeonhole `n >= 65`, no rejection sampling); exact i.i.d. Bloom FPR formula; `O(1)` single-page vs `O(k)` `k`-page rollback; `Spin(4)` quaternion Frobenius formula `sqrt(2 - 2(p_L·q_L)(p_R·q_R))` with `±(1,1)` kernel; `B` vs `B_batch`, `P` vs `p`, `N_sink` vs `S(y)`, batch sum notation in Prop. 4.1; `48 B` / `80 B` combined header totals. | **Resolved** |
| **Code Honesty** | Corrected `obs_obj` / `telemetry_log_chunk` parsing claim (regex only on `query_instruction`; non-`Mapping` `obs_obj` skipped; `telemetry_log_chunk` hardcoded-skipped); disclosed `arg_provenance_records` & `fallback_page >= 100 000` and historical Bloom bits; Model-II TCB & unkeyed Model-I rationale; no `SL_2`-only CUDA kernel benchmark yet. | **Resolved / Honestly Bounded** |
| **Lean 4 Framing** | Headlined `30` thesis-relevant core theorems (`12`+`3` helpers + `7` + `11`; repo total `205` in `9` manifests secondary). Explicitly stated Prop. 4.1 models the 4-bool branching skeleton (`hNoFalseAbstain ∧ hNoFalseDeny` for gold preservation) and `SL_2` proves ring identities over `Z/PZ` without primality assumption. | **Resolved** |
| **Hygiene & PDF** | Zero bare `S8` leaks; `Soak` → `Dauerlauf`, `odd-vec.` → `ungerade Batch-Formen`, `p16` → `Seite-16-Mittel`, `rechte` → `unterste Klasse`, `0:10 000` → `0/10 000`, `70,00 %–88,46 %` uniform, `Hermes 0,96 % (3/312)` (`L1=1, L2=0`), `MB (SI)` labeled; `\hypersetup{pdftitle=...,pdfauthor=...}`; `\texorpdfstring` on math headings; `\textup{\texttt{...}}` inside Proposition 4.1; `references.bib` `month = {Mar.}` & `{A} Study`; concrete AI roles & exact companion filenames. | **Resolved** |
| **Checker Hardening** | PUA scan (`U+E000–U+F8FF`) on PDF + figure PDFs; bounded `_mask_formal_artifacts_table()` to `\end{table}`; expanded `INTERNAL_DEV_CODE_RE` (incl. `S8`, `S8_L4`, `V71`, `V6.1`, `V6.2`, `ApexOmega`); expanded `V61_REGRESSION_PATTERNS` (`verfehlt`, `verpasst 0/`, `ignoriert 0/`, `Ä[A-Z]`); selftests updated. | **Resolved** |

## 4. Open P2 Follow-Up Roadmap (GPU / Systems Work)

The following items are **honestly bounded** in Section 6.3 and deferred to future GPU/systems runs (out of scope for this CPU-only final polish):

1. **`Hermes-3-3B` with `mask_on`:** isolate exogenous grammar amplification directly on a pure-Attention checkpoint.
2. **`no_mask_thinking_off` `NVIDIA L4` replay:** clean unmasked baseline on `std_merged` / `filler_merged` without `<think>` truncation (`max_gen_tok=64`).
3. **Real-logits NLL scissor curve:** empirically plot `L(H | KV_t)` vs `L(D | H, KV_t)` from token log-probabilities (Eq. 1) across eviction ratios.
4. **Isolated `SL_2`-only CUDA kernel benchmark & `L4` `nvrtc_cuda_fused` replication:** measure pure `SL_2` latency without optional `Spin(4)` and confirm cross-GPU fused latency.
5. **Live external-engine lockstep:** integrate atomic `SL_2` checkpoint rollback into live `XGrammar` / `llguidance` decoding loops (beyond the 50k CPU simulator).
6. **Hardware-scale & numeric-field hardening:** evaluate 7B–70B models, KV quantization, explicit schema tagging for `locally_derived_numeric` fields, and physical SSD power-loss testing.

## 5. Round-2 External Review Closure (V6.2 → V6.3)

An external post-V6.2 audit rated the manuscript ready for the *Bundeswettbewerb* medal tier (and *Weak Accept* edge for ML/Systems after closing the 3 remaining GPU experiments above) and flagged 6 minor cross-section polish items. All 6 were resolved in **V6.3**:

| ID | Round-2 Micro-Polish Finding | V6.3 Fix | Status |
| :--- | :--- | :--- | :--- |
| **R2-1** | `F3` still cited `64-B/Seite SL_2×Spin(4)`; Contrib 3 wrote `0,012 %` alone for Model II without contrasting `0,006 %` (`SL_2`). | `sec1_einleitung.tex`: updated `F3` to primary `32 B SL_2` (opt. `+32 B Spin(4)`); Contrib 3 now emits `\vSixSLTwoOverheadQwenPct` (`0,006 %`) vs `\vSixNonAbelianOverheadQwenPct` (`0,012 %`). | **Resolved** |
| **R2-2** | `tab:v6-replay-ablation` (`mask_on res1`) paired `L2`-conditional trigger rates (`35,26 %`, `32,98 %`) with unconditional drops (`-35,21 pp`, `-32,92 pp`). | Added `\vSixReplayStdOnResOneLTwoNaiveDropPP` (`-35,26 pp`), `\vSixReplayFilOnResOneLTwoNaiveDropPP` (`-32,98 pp`), and matching `L2`-conditional Wilson CIs (`0/2 382`, `0/1 525`); caption updated, footnote `a` retains unconditional totals. | **Resolved** |
| **R2-3** | `tab:v6-nonabelian-verification` (2 rows + footnotes `a`/`b`) and `fig4` retained `B=32` instead of `B_{\mathrm{batch}}=32`. | Standardized all occurrences in `v6_tables.tex` and `fig4` (`make_jufo_v6_causal_guard.py`); `--selftest` asserts zero `(\texttt{B=32})`. | **Resolved** |
| **R2-4** | `tab:v6-online-guard` caption said safe arms only, while `Studie 3 Qwen3.5-4B` denominator `313` includes `7` surviving `evict_source` `L3` calls. | Caption & col 4 header updated to `auf den gültigen L_3^Gold-Aufrufen (sichere Arme; in Studie 3 inkl. 7 erhaltener L_3 unter evict_source)`. | **Resolved** |
| **R2-5** | `tab:v6-cpu-baselines` Append row left `SL_2 (gesp. Gen.)` blank (`---`) and lacked an explicit Python-bytecode vs C/OpenSSL `hashlib` note. | Merged cols 2–3 via `\multicolumn{2}{c}` showing shared initial HMAC+Mul append (`23 322,6 µs`, IQR `11 092,4 µs`) and added footnote `a` explaining Python bytecode vs C/OpenSSL `hashlib`. | **Resolved** |
| **R2-6** | `Projektüberblick` and Contrib 3 cited only Studie 2 (`0/168`) for online guard FP instead of Studien 2–3 (`0/168, 0/313, 0/22`). | Updated both `jufo2026_v6_causal_guard.tex` and `sec1_einleitung.tex` (and synced `01_JUFOWV_PORTAL_126724_TEXTS.md`). Main text remains `<= 15` Arabic pages. | **Resolved** |

## 6. Round-3 Final Publication Polish (V6.3 → V6.4, 2026-12-21)

Final external review confirmed **zero substantive or blocker issues** (`Bundeswettbewerb` submission-ready) and noted 3 minor typesetting checks. All 3 were closed cleanly in **V6.4**:

| ID | Round-3 Final Polish Item | V6.4 Action | Status |
| :--- | :--- | :--- | :--- |
| **R3-1** | `tab:v6-causal-four-arm` (`Studie 3: Qwen3.5-4B` safe-arm row) wrote `Ref. (313 L_3 erh.)`, mixing the 7 surviving `evict_source` `L_3` calls into the safe-arm row label. | Updated generator line to `\vSixVThreeQwenGuardSafeLTwo{}` (`306` = `3 × 102` safe-arm `L_3` calls); `tab:v6-online-guard` retains `313/313` (`306 sich. + 7 erh. L_3`). | **Resolved** |
| **R3-2** | `tab:v6-replay-ablation` (`mask_off res1`) audit asked to double-check `%` on `0,00 % (0/669)` and semantic macro naming (`mask_off` vs `mask_on`). | Switched `std (res1)` and `filler (res1)` in `mask_off` to `\vSixReplayStdOffResOnePSFRR{}` and `\vSixReplayFilOffResOnePSFRR{}` (both render `0,00 %`, matching `0,00 % (0/507)`) and verified visually at high resolution on PDF p. 14. | **Resolved** |
| **R3-3** | Title page date (`20. Dezember 2026`) and visual check of `(0/168, 0/313, 0/22);` closing parenthesis in `Projektüberblick`. | Updated cover date to `Hamm, den 21. Dezember 2026` in `jufo2026_v6_causal_guard.tex` and confirmed `(0/168, 0/313, 0/22);` renders cleanly on PDF p. 2. | **Resolved** |
