# Syntax Without Memory

**Causal Defense Against Silent Parameter Fabrication under KV-Cache Eviction**  
*Jugend forscht 2026/2027 (`ID 126724` · Fachgebiet Mathematik / Informatik) · Author: Jiajun Rong*

[![License: Apache 2.0](https://img.shields.io/badge/Code_%26_Lean_4-Apache_2.0-blue.svg)](LICENSE)
[![Paper: CC BY 4.0](https://img.shields.io/badge/Paper_%26_Docs-CC_BY_4.0-lightgrey.svg)](LICENSE-CC-BY-4.0.txt)
[![Main Pages: 15/15](https://img.shields.io/badge/Jufo_V6.5-15%2F15_pages-brightgreen.svg)](paper/jufo2026_v6_5_causal_guard/jufo2026_v6_5_causal_guard.pdf)
[![Lean 4.36.0](https://img.shields.io/badge/Lean_4.36.0-30_Core_Theorems_(0_sorry)-success.svg)](formal/jufo_v6_sl2_prop41/JufoV6SL2Prop41.lean)
[![Standalone Tests](https://img.shields.io/badge/unittest-32%2F32_passing-brightgreen.svg)](tests/)

---

## Key Entry Points for Judges & Reviewers

| Artifact | Path | Details |
| :--- | :--- | :--- |
| **Competition Paper (`V6.5 R3`, German)** | [`paper/jufo2026_v6_5_causal_guard/jufo2026_v6_5_causal_guard.pdf`](paper/jufo2026_v6_5_causal_guard/jufo2026_v6_5_causal_guard.pdf) | `342,759 B`, `15/15` main pages (`4..18`, bibliography `19..20`), `39` embedded fonts (`0` unembedded), `--strict 0/0`, SHA-256 `8A23A488…` |
| **Portal Text & Change Log (`DE`)** | [`paper/jufo2026_v6_5_causal_guard/V6_5_PORTAL_AND_UPGRADE_SUMMARY_DE.md`](paper/jufo2026_v6_5_causal_guard/V6_5_PORTAL_AND_UPGRADE_SUMMARY_DE.md) | Title (`86/90` ch), `Projektüberblick` (`876/1,000` ch), R2/R3 changelog & [`REVIEW_LOOP_V65R2.md`](paper/jufo2026_v6_5_causal_guard/REVIEW_LOOP_V65R2.md) |
| **Lean 4 Core Proofs (Pure `Init`)** | [`formal/jufo_v6_sl2_prop41/JufoV6SL2Prop41.lean`](formal/jufo_v6_sl2_prop41/JufoV6SL2Prop41.lean) | `12` main theorems + `3` helpers (`0` `sorry`, standard axioms only); plus `7` overflow & `11` packing Mathlib theorems (`30` total core theorems) |
| **Pure-Rust 1M-Seed Simulator** | [`src/kv/sl2_custody_rs/src/lib.rs`](src/kv/sl2_custody_rs/src/lib.rs) | Dependency-free `KV-VOPR` deterministic fault-injection engine (`1,000,000` seeds, `0` faults, bit-identical across `w ∈ {1,4,8}`) |
| **Defense & Custody Implementations** | [`src/kv/provenance_guard_v8.py`](src/kv/provenance_guard_v8.py) · [`src/kv/holonomy_custody_v87_sl2_spin4.py`](src/kv/holonomy_custody_v87_sl2_spin4.py) · [`src/kv/paged_sidecar_v91_sl2_only_cuda.py`](src/kv/paged_sidecar_v91_sl2_only_cuda.py) | `16-B` `PS-Code v2` guard, `32-B` $\mathrm{SL}_2(\mathbb{F}_{2^{61}-1})$ custody header (`48 B/page` total; earlier `Spin(4)` archived), fused CUDA/CPU sidecar |

---

## What Problem This Solves

Local tool-calling language-model agents operating under tight Key-Value (KV) cache budgets ($B = 512$ tokens, physical page size $C = 16$) must evict earlier context pages. When syntax-enforcing grammar masks or strong instruction priors keep the JSON envelope valid ($L_2^{\mathrm{Schema}}$), losing the source-data page turns memory loss into **silent parameter fabrication** ($L_2^{\mathrm{Schema}} \land \neg L_3^{\mathrm{Gold}}$) instead of a loud error.

This project isolates the mechanism under **physically byte-identical four-arm interventions** ($\max|\Delta\text{Byte}| = 0$) and provides a two-layer, oracle-free defense:

1. **Threat Model I — Benign Eviction (`16 B/page` `PS-Code v2`):** Pairs a `64-bit` $\mathrm{GF}(2)$ block-parity syndrome with a role-typed `64-bit` Bloom filter under strict three-way preservation (`Allow` / `Abstain` / `Deny`).
2. **Threat Model II — Reordering, Swaps & Rollback (`32 B/page` $\mathrm{SL}_2(\mathbb{F}_{2^{61}-1})$, `48 B/page` total; earlier `Spin(4)` retired):** Self-falsifying our abelian $\mathrm{GF}(2)$ syndrome (which catches `0/576` permutations), we add a session-keyed non-abelian $\mathrm{SL}_2$ page header ($\det = 1$, exact residual-`0` inverse rollback, `O(m)` FIFO front-pop).

---

## Verified Headline Results (`V6.5`)

Every figure below traces directly to compact aggregate JSON summaries in `data/results/` and is checked automatically by `scripts/make_jufo_v6_5_causal_guard.py --check`.

| Study | Hardware Tier | Scope | Verified Result |
| :--- | :--- | :--- | :--- |
| **Studies 1–3** (Causal 4-Arm + Guard) | `Tesla T4` (`NF4`) | `1,512` runs (`Qwen3.5-4B`, `Hermes-3-3B`) | `collateral_only_swap`: **`0.00%`** silent; `evict_source_span`: **`70.00%–88.46%`** silent (`Qwen3.5-4B`); Guard **`100.0%` recall**, **`0.0%` FP** (`0/168`, `0/313`, `0/22`) |
| **Study 3b** (Pure-Attention Controls) | `NVIDIA A100` | `720` runs (`Hermes mask_on`, `Qwen3-4B NF4/BF16`) | `Hermes mask_on`: **`100.0%`** (`60/60`) silent, `0/180` FP; `Qwen3-4B`: `80.0%` (`NF4`, `0/147` FP) / `86.7%` (`BF16`, `0/157` FP) |
| **Study 3c** (Real Logits MDL Scissor) | `NVIDIA A100` | `1,872` rows | `Qwen3.5-4B`: **`+24.20 bit`** (`103/104`); `Qwen3-4B`: **`+62.87 bit`** (`98/104`); `Hermes-3-3B`: `+20.24 bit` (disclosed `552/624` decoy values) |
| **Study 4** (Blind Replay, `mask_on` + `mask_off`) | `L4 → CPU` | `9,576` rows (`4,788 + 4,788`) | `mask_on`: silent fabrication cut by **`65.62 pp`** (`std`) / **`84.25 pp`** (`filler`), **`0.00%` FRR**; `4.88%` (`25/512`) residual gap openly analyzed; `mask_off` `<think>` truncation retracted & disclosed |
| **Study 4b** (`think_off` Closure) | `NVIDIA A100` | `780` rows | **`92.09%`** recall (`128/139`, `11` uncaught disclosed), **`0/622` FP**, **`+25` net `L3`** (`+30/-5`) on ReAct-4k/8k |
| **Study 5** (Non-Abelian Hardening) | `RTX 5060` & `L4` | `576` perm. + `117` evict. (`1,056` rows/run) | Abelian $\mathrm{GF}(2)$: `0/576`; $\mathrm{SL}_2$ (arch. $\mathrm{Spin}(4)$): **`693/693`**, **`0/360` FRR**, `0` fork copies, residual `0` |
| **Study 5b** (`32-B` $\mathrm{SL}_2$ vs GPU `BLAKE3`) | `NVIDIA A100` | `N = 4,096`, `10,000` soak steps | Append: `3.85` vs `3.92 µs` ($B_{\mathrm{batch}}=32$); FIFO front-pop ($m=1$): `3.90` vs `4,070.20 µs` (**`1,044.6×`**), `0` faults |
| **Study 5c** (`CUDAGraph` End-to-End TPOT) | `RTX 5060` | `28/28` MoE + `1.5B-W4A16` | Compact MoE: $\mathrm{SL}_2$ **`-3.60%` to `+3.59%`** vs `BLAKE3` `+50.82%..+149.35%`; `1.5B-W4A16` (`21.61 tok/s`): `-2.54%` (noise) |
| **Unified CPU Baselines** (`schema /2`, `E612270E2665`) | `CPU` (`Python 3.12.8`) | `N = 4,096` pages, `25` repeats | `dict+set`: `0.00%` FP / `0.22 µs` / `5,435,725 B` (`82.94×` CPython heap); C/Rust 64-bit array: **`40 B/page`** (`163,840 B`, `2.50×` vs `16 B/page` `PS-Code v2`, `0.080 µs` XOR skip); FIFO `m=1`: stored `SL_2` **`1.80 µs`** (`5,226.2 µs` append) vs Merkle `BLAKE2b` `13.00 µs` (`7.22×`) vs linear `BLAKE2b` `4,985.8 µs` (`2,769.9×`); HMAC `SL_2` `12.20 µs` (`1.07×` vs Merkle); swaps **`1,000/1,000`** vs `0/1,000` XOR |
| **Simulators & Formal Proofs** | `CPU` / `Lean 4` | `1M` Rust seeds · `50k` Lockstep · `Lean 4.36.0` | `0/1,000,000` faults; `0/50,000` desyncs; **`30` core Lean 4 theorems** (`12+7+11`, `0` `sorry`) |

---

## 60-Second Offline Verification

Run everything locally on CPU (`Python 3.10+`, no GPU or network required):

```bash
# PowerShell: $env:PYTHONPATH="src"; $env:CUDA_VISIBLE_DEVICES="-1"; $env:HF_HUB_OFFLINE="1"
# Bash:       export PYTHONPATH=src CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1

# 1. Standalone unit tests (32/32 passing, incl. Rust-vs-Python parity & V92 dry-run)
python -B -X utf8 -m unittest discover -s tests

# 2. Deterministic V6.5 overlay & source SHA-256 manifest verification
python -B -X utf8 scripts/eval_v6_6_baselines_cpu.py --selftest
python -B -X utf8 scripts/make_jufo_v6_5_causal_guard.py --selftest
python -B -X utf8 scripts/make_jufo_v6_5_causal_guard.py --check

# 3. Strict V6.5 PDF & LaTeX compliance audit (15/15 main pages, 0 errors, 0 warnings)
python -B -X utf8 scripts/check_jufo_v6_paper.py --paper-dir paper/jufo2026_v6_5_causal_guard --skip-macro-check --strict

# 4. Optional: Lean 4 kernel check (pure Init, zero Mathlib needed) & Rust tests
lean formal/jufo_v6_sl2_prop41/JufoV6SL2Prop41.lean
cargo test --manifest-path src/kv/sl2_custody_rs/Cargo.toml
```

*(Note: Raw multi-GB LLM generation ledgers and model weights are not bundled in this lightweight showcase repo; `scripts/eval_fusion_v87_sl2_spin4_cuda.py` and `scripts/eval_provenance_guard_s8_replay_cpu.py` are included for code inspection alongside all compact `summary.json` files and gold fixtures used by `V6.5`.)*

---

## Repository Structure & Licensing

```text
syntax-without-memory/
├── paper/jufo2026_v6_5_causal_guard/   # Final V6.5 PDF, LaTeX sources, vector figures & portal summary (CC BY 4.0)
├── formal/
│   ├── jufo_v6_sl2_prop41/             # Pure-Init Lean 4.36.0 proofs (12 main + 3 helpers, 0 sorry) (Apache-2.0)
│   └── lean4/                          # Archived Mathlib overflow (7) & C=16 packing (11) modules (Apache-2.0)
├── src/
│   ├── kv/                             # PS-Code v2, SL_2/Spin(4) custody, CUDA/CPU sidecars & Rust KV-VOPR (Apache-2.0)
│   └── probes/                         # Lightweight argument/syntax parsing probes (Apache-2.0)
├── scripts/                            # Paper generator, strict PDF checker & evaluation runners (Apache-2.0)
├── data/
│   ├── gold/                           # Compact tool & ReAct chain fixtures (Apache-2.0)
│   └── results/                        # Aggregate summary.json ledgers verifying V6.5 tables
├── tests/                              # 32 standalone offline unit tests (Apache-2.0)
├── LICENSE                             # Apache License 2.0 + Scope
├── LICENSE-CC-BY-4.0.txt               # CC BY 4.0 for paper/
└── NOTICE                              # Attributions & model references
```

---

## Deutsche Kurzbeschreibung

Diese Arbeit untersucht das Versagensmuster **stiller Parameter-Fabrikation** ($L_2^{\mathrm{Schema}} \land \neg L_3^{\mathrm{Gold}}$) bei lokalen Sprachmodell-Agenten unter KV-Cache-Eviktion ($B = 512, C = 16$). Das eigenständige Begleit-Repository stellt die finale Wettbewerbsfassung **V6.5** ([`jufo2026_v6_5_causal_guard.pdf`](paper/jufo2026_v6_5_causal_guard/jufo2026_v6_5_causal_guard.pdf), `15/15` Hauptseiten), den gesamten Kern-Quellcode (`PS-Code v2`, `32-B`-$\mathrm{SL}_2$-Seitenkopf, Rust-Simulator `KV-VOPR`), die `Lean-4`-Kernbeweise (`0 sorry`), kompakte `summary.json`-Nachweise und offline ausführbare Unittests unter **Apache License 2.0** (Texte: **CC BY 4.0**) bereit.

---

## Citation

```bibtex
@misc{rong2026syntaxwithoutmemory,
  title={Syntax ohne Ged\"achtnis: Kausale Abwehr stiller Parameter-Fabrikation unter KV-Eviktion},
  author={Rong, Jiajun},
  year={2026},
  howpublished={Jugend forscht 2026/2027 (Projekt-ID 126724, Fachgebiet Mathematik/Informatik)},
  url={https://github.com/jjjjjjjjnnjnn/syntax-without-memory}
}
```
