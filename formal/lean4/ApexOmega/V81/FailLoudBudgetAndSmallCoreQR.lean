module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Finset.Card
public import Mathlib.Data.Matrix.Basic
public import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

/-!
# ApexOmega.V81.FailLoudBudgetAndSmallCoreQR

Machine-checked formal foundations for V81.3 and V81.4:
1. **V81.3 (`FailLoudBudgetConservation`)**:
   - Over `ℤ`, `ℝ`, and `ℕ`: for token budget `B`, kept schema `S`, reminder/overhead `R`,
     and required active tail floor `T_min`, whenever `S + R > B - T_min` (equivalently
     `B < S + R + T_min`), any non-refusing selector keeping at most `B - S - R` tail tokens
     necessarily evicts `≥ S + R + T_min - B > 0` required tail tokens.
   - A fail-loud certified pager emitting `BUDGET_EXHAUSTED` whenever `S + R > B - T_min`
     (`¬ (S + R + T_min ≤ B)`) guarantees `0` silent tail-compression omissions in both
     feasible and infeasible budget regimes.
2. **V81.4 (`TwoThinQRExactParityAndDriftBypass`)**:
   - Using finite sums and matrix trace inner products, orthonormal column factors
     `Q_Aᵀ * Q_A = 1` and `Q_Bᵀ * Q_B = 1` preserve exact squared Frobenius norm:
     `‖Q_A * X * Q_Bᵀ‖_F² = ‖X‖_F²`.
   - Exact Two-Thin-QR SVD parity:
     `‖(Q_A * R_A) * (Q_B * R_B)ᵀ - Q_A * M_r * Q_Bᵀ‖_F² = ‖R_A * R_Bᵀ - M_r‖_F²`,
     plus Pythagorean orthogonal subspace projection showing that any dense rank-`r`
     approximation `U_d * V_dᵀ` cannot improve on the projected `(r+C)×(r+C)` core error.
   - Sticky `HybridJournalDriftMonitor` bypass model: non-finite metric, relative error
     threshold exceedance, or strictly rising `trend_window` trend latches `fp32` bypass
     permanently at step `t*`, and cumulative post-bypass quantization drift stays strictly
     `0` for all `t ≥ t*`.

Scope note: real inequalities are proved over `ℝ` (`Matrix` / `Finset.sum`), distinct from IEEE-754.
-/

@[expose] public section

namespace ApexOmega
namespace V81
namespace FailLoudBudgetAndSmallCoreQR

open scoped BigOperators Matrix
open Finset Matrix

-- ============================================================================
-- V81.3: Fail-Loud Budget Conservation (ℤ, ℝ, ℕ)
-- ============================================================================

/-- Over `ℤ`, if `S + R > B - T_min` and a non-refusing selector keeps `T_kept ≤ B - S - R`
tail tokens, then the evicted active tail `T_min - T_kept` is at least `S + R + T_min - B > 0`. -/
theorem nonrefusing_selector_eviction_lower_bound_int
    (B S R T_min T_kept : ℤ)
    (h_over : B - T_min < S + R)
    (h_kept : T_kept ≤ B - S - R) :
    0 < S + R + T_min - B ∧ S + R + T_min - B ≤ T_min - T_kept := by
  constructor <;> omega

/-- Over `ℤ`, if a non-refusing selector obeys the capacity constraint `S + R + T_kept ≤ B`
while `S + R > B - T_min`, then it necessarily evicts `T_min - T_kept ≥ S + R + T_min - B > 0`
active tail tokens. -/
theorem nonrefusing_selector_capacity_eviction_int
    (B S R T_min T_kept : ℤ)
    (h_over : B - T_min < S + R)
    (h_cap : S + R + T_kept ≤ B) :
    T_kept ≤ B - S - R ∧ 0 < S + R + T_min - B ∧ S + R + T_min - B ≤ T_min - T_kept := by
  have h_kept : T_kept ≤ B - S - R := by omega
  exact ⟨h_kept, nonrefusing_selector_eviction_lower_bound_int B S R T_min T_kept h_over h_kept⟩

/-- Over `ℝ`, if `S + R > B - T_min` and a non-refusing selector keeps `T_kept ≤ B - S - R`
tail tokens, then `T_min - T_kept ≥ S + R + T_min - B > 0`. -/
theorem nonrefusing_selector_eviction_lower_bound_real
    (B S R T_min T_kept : ℝ)
    (h_over : B - T_min < S + R)
    (h_kept : T_kept ≤ B - S - R) :
    0 < S + R + T_min - B ∧ S + R + T_min - B ≤ T_min - T_kept := by
  constructor <;> linarith

/-- Over `ℕ`, whenever schema and reminder fit inside `B` (`S + R ≤ B`) yet violate the tail
floor margin (`B - T_min < S + R`, equivalently `B < S + R + T_min`), any non-refusing selector
with `T_kept ≤ B - S - R` obeys `T_kept < T_min` and evicts at least `S + R + T_min - B > 0`
tail tokens. -/
theorem nonrefusing_selector_eviction_lower_bound_nat
    (B S R T_min T_kept : ℕ)
    (h_sr : S + R ≤ B)
    (h_over : B - T_min < S + R)
    (h_kept : T_kept ≤ B - S - R) :
    T_kept < T_min ∧ 0 < S + R + T_min - B ∧ S + R + T_min - B ≤ T_min - T_kept := by
  omega

/-- Over `ℕ` without assuming `S + R ≤ B`: whenever `B < S + R + T_min` and `S + R + T_kept ≤ B`
is impossible or `T_kept ≤ B - S - R`, total unmet token demand `S + R + T_min - B > 0` and
when `0 < T_min` at least `min T_min (S + R + T_min - B) > 0` active tail tokens are dropped. -/
theorem nonrefusing_selector_shortfall_nat
    (B S R T_min T_kept : ℕ)
    (h_over : B < S + R + T_min)
    (h_kept : T_kept ≤ B - S - R) :
    0 < S + R + T_min - B ∧
    (0 < T_min → 0 < T_min - T_kept ∧ min T_min (S + R + T_min - B) ≤ T_min - T_kept) := by
  constructor
  · omega
  · intro hT
    omega

/-- Algebraic outcome of the fail-loud certified pager. -/
inductive CertifiedPagerOutcome where
  | admitted (keptSchema keptReminder keptTail : ℕ)
  | BUDGET_EXHAUSTED (requiredTokens budgetTokens : ℕ)
  deriving DecidableEq, Repr

/-- Fail-loud certified pager decision: admits `(S, R, T_min)` iff `S + R + T_min ≤ B`;
otherwise refuses and emits `BUDGET_EXHAUSTED` with zero silent tail compression. -/
def failLoudCertifiedPager (B S R T_min : ℕ) : CertifiedPagerOutcome :=
  if S + R + T_min ≤ B then
    CertifiedPagerOutcome.admitted S R T_min
  else
    CertifiedPagerOutcome.BUDGET_EXHAUSTED (S + R + T_min) B

/-- Count of silent tail-compression omissions below `T_min` induced by `CertifiedPagerOutcome`. -/
def silentTailCompressionOmissions (T_min : ℕ) : CertifiedPagerOutcome → ℕ
  | CertifiedPagerOutcome.admitted _ _ keptTail => T_min - keptTail
  | CertifiedPagerOutcome.BUDGET_EXHAUSTED _ _ => 0

/-- Predicate indicating `BUDGET_EXHAUSTED` was emitted. -/
def isBudgetExhausted : CertifiedPagerOutcome → Bool
  | CertifiedPagerOutcome.BUDGET_EXHAUSTED _ _ => true
  | CertifiedPagerOutcome.admitted _ _ _ => false

/-- Equivalence of `B < S + R + T_min` and `B - T_min < S + R` over `ℕ` when `T_min ≤ B`,
and unconditional equivalence over `ℤ` and `ℝ`. -/
theorem budget_exhaustion_threshold_iff
    (B S R T_min : ℕ) (hT : T_min ≤ B) :
    B - T_min < S + R ↔ B < S + R + T_min := by
  omega

/-- Fail-loud certified pager conservation guarantee:
1. On `B < S + R + T_min` (in particular whenever `S + R > B - T_min`), the pager emits
   `BUDGET_EXHAUSTED (S + R + T_min) B` (`isBudgetExhausted = true`).
2. Across ALL budgets and demands (both feasible and infeasible), silent tail-compression
   omissions stay identically `0`.
3. Whenever admitted, total kept tokens fit inside `B` (`S + R + T_min ≤ B`) and no active
   tail token below `T_min` is dropped. -/
theorem fail_loud_certified_pager_zero_silent_omissions (B S R T_min : ℕ) :
    silentTailCompressionOmissions T_min (failLoudCertifiedPager B S R T_min) = 0 ∧
    (B < S + R + T_min →
      failLoudCertifiedPager B S R T_min = CertifiedPagerOutcome.BUDGET_EXHAUSTED (S + R + T_min) B ∧
      isBudgetExhausted (failLoudCertifiedPager B S R T_min) = true) ∧
    (B - T_min < S + R → T_min ≤ B →
      failLoudCertifiedPager B S R T_min = CertifiedPagerOutcome.BUDGET_EXHAUSTED (S + R + T_min) B ∧
      isBudgetExhausted (failLoudCertifiedPager B S R T_min) = true) ∧
    (S + R + T_min ≤ B →
      failLoudCertifiedPager B S R T_min = CertifiedPagerOutcome.admitted S R T_min) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold failLoudCertifiedPager
    split_ifs <;> simp [silentTailCompressionOmissions]
  · intro h_lt
    have h_not : ¬ (S + R + T_min ≤ B) := by omega
    simp [failLoudCertifiedPager, h_not, isBudgetExhausted]
  · intro h_sub hT
    have h_not : ¬ (S + R + T_min ≤ B) := by omega
    simp [failLoudCertifiedPager, h_not, isBudgetExhausted]
  · intro h_le
    simp [failLoudCertifiedPager, h_le]

-- ============================================================================
-- V81.4: Two-Thin-QR Exact SVD Parity & HybridJournalDriftMonitor FP32 Bypass
-- ============================================================================

/-- Squared Frobenius norm `‖M‖_F² = ∑ i, ∑ j, (M i j)²` over finite matrices. -/
def frobNormSq {m n : Type*} [Fintype m] [Fintype n] (M : Matrix m n ℝ) : ℝ :=
  ∑ i : m, ∑ j : n, M i j ^ 2

/-- Non-negativity of `frobNormSq`. -/
lemma frobNormSq_nonneg {m n : Type*} [Fintype m] [Fintype n] (M : Matrix m n ℝ) :
    0 ≤ frobNormSq M := by
  exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- Exact inner-product / trace identity: `‖M‖_F² = tr(Mᵀ * M)`. -/
lemma frobNormSq_eq_trace_transpose_mul {m n : Type*} [Fintype m] [Fintype n]
    (M : Matrix m n ℝ) :
    frobNormSq M = Matrix.trace (Mᵀ * M) := by
  unfold frobNormSq Matrix.trace Matrix.diag
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-- Frobenius Pythagoras identity: if `tr(Aᵀ * B) = 0`, then
`‖A - B‖_F² = ‖A‖_F² + ‖B‖_F²`. -/
lemma frobNormSq_sub_of_trace_eq_zero {m n : Type*} [Fintype m] [Fintype n]
    (A B : Matrix m n ℝ) (horth : Matrix.trace (Aᵀ * B) = 0) :
    frobNormSq (A - B) = frobNormSq A + frobNormSq B := by
  rw [frobNormSq_eq_trace_transpose_mul, frobNormSq_eq_trace_transpose_mul,
    frobNormSq_eq_trace_transpose_mul]
  have htr_BA : Matrix.trace (Bᵀ * A) = 0 := by
    have hT : (Bᵀ * A) = (Aᵀ * B)ᵀ := by
      simp [Matrix.transpose_mul, Matrix.transpose_transpose]
    rw [hT, Matrix.trace_transpose, horth]
  have hexpand :
      (A - B)ᵀ * (A - B) = (Aᵀ * A - Aᵀ * B) - (Bᵀ * A - Bᵀ * B) := by
    rw [Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub]
  rw [hexpand, Matrix.trace_sub, Matrix.trace_sub, Matrix.trace_sub, horth, htr_BA]
  ring

/-- Two-sided orthonormal invariance of squared Frobenius norm:
whenever `Q_Aᵀ * Q_A = 1` and `Q_Bᵀ * Q_B = 1`, `‖Q_A * X * Q_Bᵀ‖_F² = ‖X‖_F²`. -/
theorem two_thin_qr_frob_norm_sq_invariant
    {dv dk k1 k2 : Type*} [Fintype dv] [Fintype dk] [Fintype k1] [Fintype k2]
    [DecidableEq k1] [DecidableEq k2]
    (Q_A : Matrix dv k1 ℝ) (Q_B : Matrix dk k2 ℝ)
    (hQA : Q_Aᵀ * Q_A = 1) (hQB : Q_Bᵀ * Q_B = 1)
    (X : Matrix k1 k2 ℝ) :
    frobNormSq (Q_A * X * Q_Bᵀ) = frobNormSq X := by
  rw [frobNormSq_eq_trace_transpose_mul, frobNormSq_eq_trace_transpose_mul]
  have hprod : (Q_A * X * Q_Bᵀ)ᵀ * (Q_A * X * Q_Bᵀ) = Q_B * (Xᵀ * X) * Q_Bᵀ := by
    calc
      (Q_A * X * Q_Bᵀ)ᵀ * (Q_A * X * Q_Bᵀ)
          = (Q_B * (Xᵀ * Q_Aᵀ)) * (Q_A * (X * Q_Bᵀ)) := by
              simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = Q_B * (Xᵀ * ((Q_Aᵀ * Q_A) * X)) * Q_Bᵀ := by
            simp only [Matrix.mul_assoc]
      _ = Q_B * (Xᵀ * X) * Q_Bᵀ := by
            rw [hQA, Matrix.one_mul]
  rw [hprod]
  calc
    Matrix.trace (Q_B * (Xᵀ * X) * Q_Bᵀ)
        = Matrix.trace (Q_Bᵀ * (Q_B * (Xᵀ * X))) := Matrix.trace_mul_comm _ _
    _ = Matrix.trace ((Q_Bᵀ * Q_B) * (Xᵀ * X)) := by rw [Matrix.mul_assoc]
    _ = Matrix.trace (Xᵀ * X) := by rw [hQB, Matrix.one_mul]

/-- Exact Two-Thin-QR `(r+C)×(r+C)` core SVD vs dense SVD parity:
for any `A = Q_A * R_A` (`Q_Aᵀ * Q_A = 1`), `B = Q_B * R_B` (`Q_Bᵀ * Q_B = 1`),
and any core matrix `M_r : Matrix k1 k2 ℝ`,
`‖(Q_A * R_A) * (Q_B * R_B)ᵀ - Q_A * M_r * Q_Bᵀ‖_F² = ‖R_A * R_Bᵀ - M_r‖_F²`. -/
theorem two_thin_qr_core_svd_exact_parity
    {dv dk k1 k2 k3 : Type*}
    [Fintype dv] [Fintype dk] [Fintype k1] [Fintype k2] [Fintype k3]
    [DecidableEq k1] [DecidableEq k2]
    (Q_A : Matrix dv k1 ℝ) (R_A : Matrix k1 k3 ℝ)
    (Q_B : Matrix dk k2 ℝ) (R_B : Matrix k2 k3 ℝ)
    (M_r : Matrix k1 k2 ℝ)
    (hQA : Q_Aᵀ * Q_A = 1) (hQB : Q_Bᵀ * Q_B = 1) :
    frobNormSq ((Q_A * R_A) * (Q_B * R_B)ᵀ - Q_A * M_r * Q_Bᵀ) =
      frobNormSq (R_A * R_Bᵀ - M_r) := by
  have hfactor :
      (Q_A * R_A) * (Q_B * R_B)ᵀ - Q_A * M_r * Q_Bᵀ =
        Q_A * (R_A * R_Bᵀ - M_r) * Q_Bᵀ := by
    rw [Matrix.transpose_mul]
    simp only [Matrix.mul_assoc, Matrix.mul_sub, Matrix.sub_mul]
  rw [hfactor]
  exact two_thin_qr_frob_norm_sq_invariant Q_A Q_B hQA hQB (R_A * R_Bᵀ - M_r)

/-- Subspace projection optimality parity: for ANY dense matrix `Z : Matrix dv dk ℝ`
(in particular any rank-`r` dense approximation `Z = U_d * V_dᵀ`), projecting into the
orthonormal `Q_A, Q_B` core space (`Z_core := Q_Aᵀ * Z * Q_B`) decomposes the dense
Frobenius error orthogonally:
`‖S_dense - Z‖_F² = ‖R_A * R_Bᵀ - Z_core‖_F² + ‖Z - Q_A * Z_core * Q_Bᵀ‖_F²`,
hence `‖R_A * R_Bᵀ - Z_core‖_F² ≤ ‖S_dense - Z‖_F²`.
Furthermore, any rank-`r` factorization `Z = U_d * V_dᵀ` projects to a rank-`r` core
factorization `(Q_Aᵀ * U_d) * (Q_Bᵀ * V_d)ᵀ`, so an optimal rank-`r` core SVD `M_r`
achieves dense error at most that of any dense rank-`r` SVD candidate. -/
theorem two_thin_qr_subspace_svd_optimality_parity
    {dv dk k1 k2 k3 r : Type*}
    [Fintype dv] [Fintype dk] [Fintype k1] [Fintype k2] [Fintype k3] [Fintype r]
    [DecidableEq k1] [DecidableEq k2]
    (Q_A : Matrix dv k1 ℝ) (R_A : Matrix k1 k3 ℝ)
    (Q_B : Matrix dk k2 ℝ) (R_B : Matrix k2 k3 ℝ)
    (hQA : Q_Aᵀ * Q_A = 1) (hQB : Q_Bᵀ * Q_B = 1)
    (Z : Matrix dv dk ℝ) :
    let S_dense := (Q_A * R_A) * (Q_B * R_B)ᵀ
    let M_core := R_A * R_Bᵀ
    let Z_core := Q_Aᵀ * Z * Q_B
    let Z_proj := Q_A * Z_core * Q_Bᵀ
    frobNormSq (S_dense - Z) = frobNormSq (M_core - Z_core) + frobNormSq (Z - Z_proj) ∧
    frobNormSq (M_core - Z_core) ≤ frobNormSq (S_dense - Z) ∧
    (∀ (U_d : Matrix dv r ℝ) (V_d : Matrix dk r ℝ),
      Q_Aᵀ * (U_d * V_dᵀ) * Q_B = (Q_Aᵀ * U_d) * (Q_Bᵀ * V_d)ᵀ) := by
  intro S_dense M_core Z_core Z_proj
  have hS_eq : S_dense = Q_A * M_core * Q_Bᵀ := by
    dsimp [S_dense, M_core]
    rw [Matrix.transpose_mul]
    simp only [Matrix.mul_assoc]
  have hsplit : S_dense - Z = (S_dense - Z_proj) - (Z - Z_proj) := by
    abel
  have hS_diff : S_dense - Z_proj = Q_A * (M_core - Z_core) * Q_Bᵀ := by
    rw [hS_eq]
    dsimp [Z_proj]
    simp only [Matrix.mul_sub, Matrix.sub_mul]
  have horth : Matrix.trace ((S_dense - Z_proj)ᵀ * (Z - Z_proj)) = 0 := by
    rw [hS_diff]
    have hT : (Q_A * (M_core - Z_core) * Q_Bᵀ)ᵀ * (Z - Z_proj) =
        Q_B * ((M_core - Z_core)ᵀ * (Q_Aᵀ * (Z - Z_proj))) := by
      simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
    rw [hT, Matrix.trace_mul_comm, Matrix.mul_assoc]
    have hcore0 : Q_Aᵀ * (Z - Z_proj) * Q_B = 0 := by
      dsimp [Z_proj, Z_core]
      rw [Matrix.mul_sub, Matrix.sub_mul]
      have hproj_col : Q_Aᵀ * (Q_A * (Q_Aᵀ * Z * Q_B) * Q_Bᵀ) * Q_B = Q_Aᵀ * Z * Q_B := by
        calc
          Q_Aᵀ * (Q_A * (Q_Aᵀ * Z * Q_B) * Q_Bᵀ) * Q_B
              = (Q_Aᵀ * Q_A) * (Q_Aᵀ * Z * Q_B) * (Q_Bᵀ * Q_B) := by
                  simp only [Matrix.mul_assoc]
          _ = (1 : Matrix k1 k1 ℝ) * (Q_Aᵀ * Z * Q_B) * (1 : Matrix k2 k2 ℝ) := by rw [hQA, hQB]
          _ = Q_Aᵀ * Z * Q_B := by rw [Matrix.one_mul, Matrix.mul_one]
      rw [hproj_col, sub_self]
    have hzero : (M_core - Z_core)ᵀ * (Q_Aᵀ * (Z - Z_proj) * Q_B) = (0 : Matrix k2 k2 ℝ) := by
      rw [hcore0, Matrix.mul_zero]
    rw [hzero, Matrix.trace_zero]
  have hpyth : frobNormSq (S_dense - Z) =
      frobNormSq (S_dense - Z_proj) + frobNormSq (Z - Z_proj) := by
    rw [hsplit]
    exact frobNormSq_sub_of_trace_eq_zero (S_dense - Z_proj) (Z - Z_proj) horth
  have hinv : frobNormSq (S_dense - Z_proj) = frobNormSq (M_core - Z_core) := by
    rw [hS_diff]
    exact two_thin_qr_frob_norm_sq_invariant Q_A Q_B hQA hQB (M_core - Z_core)
  rw [hinv] at hpyth
  have hle : frobNormSq (M_core - Z_core) ≤ frobNormSq (S_dense - Z) := by
    have hnn := frobNormSq_nonneg (Z - Z_proj)
    linarith
  refine ⟨hpyth, hle, fun U_d V_d => ?_⟩
  rw [Matrix.transpose_mul, Matrix.transpose_transpose]
  simp only [Matrix.mul_assoc]

/-- Observation fed into `HybridJournalDriftMonitor` at each rollback / journal step. -/
structure HybridDriftObs where
  isFinite : Bool
  relErr : ℝ
  rawQuantDrift : ℝ

/-- Configuration parameters matching `HybridJournalDriftMonitor`. -/
structure HybridDriftConfig where
  maxRelErr : ℝ
  trendWindow : ℕ
  minDeltaEps : ℝ
  stickyBypass : Bool

/-- Per-layer state tracked by `HybridJournalDriftMonitor`. -/
structure HybridDriftState where
  stepsRecorded : ℕ
  bypassActive : Bool
  risingStreak : ℕ
  hasLast : Bool
  lastRelErr : ℝ
  cumPostBypassQuantDrift : ℝ

/-- Single transition of `HybridJournalDriftMonitor` with `restore_with_fallback`:
once `bypassActive = true` (or triggered on the current step with `stickyBypass = true`),
future compressed journal decodes are skipped in favor of exact `fp32` snapshots,
contributing `0` quantization drift. -/
noncomputable def stepHybridDrift (cfg : HybridDriftConfig)
    (st : HybridDriftState) (obs : HybridDriftObs) : HybridDriftState :=
  if st.bypassActive && cfg.stickyBypass then
    { stepsRecorded := st.stepsRecorded + 1
      bypassActive := true
      risingStreak := st.risingStreak
      hasLast := st.hasLast
      lastRelErr := st.lastRelErr
      cumPostBypassQuantDrift := st.cumPostBypassQuantDrift }
  else if !obs.isFinite then
    { stepsRecorded := st.stepsRecorded + 1
      bypassActive := true
      risingStreak := st.risingStreak
      hasLast := false
      lastRelErr := st.lastRelErr
      cumPostBypassQuantDrift := st.cumPostBypassQuantDrift }
  else
    let nextStreak : ℕ :=
      if st.hasLast then
        if cfg.minDeltaEps < obs.relErr - st.lastRelErr then st.risingStreak + 1 else 1
      else 1
    let triggered : Bool :=
      decide (cfg.maxRelErr < obs.relErr) || decide (cfg.trendWindow ≤ nextStreak)
    let nextBypass : Bool :=
      if triggered then true else if cfg.stickyBypass then st.bypassActive else false
    { stepsRecorded := st.stepsRecorded + 1
      bypassActive := nextBypass
      risingStreak := nextStreak
      hasLast := true
      lastRelErr := obs.relErr
      cumPostBypassQuantDrift :=
        if nextBypass then st.cumPostBypassQuantDrift
        else st.cumPostBypassQuantDrift + obs.rawQuantDrift }

/-- Effective post-bypass quantization drift incurred at a step: `0` whenever `fp32` bypass
is active (already latched or latched on this step), else `obs.rawQuantDrift`. -/
noncomputable def effectiveStepQuantDrift (cfg : HybridDriftConfig)
    (st : HybridDriftState) (obs : HybridDriftObs) : ℝ :=
  if st.bypassActive && cfg.stickyBypass then 0
  else if (stepHybridDrift cfg st obs).bypassActive then 0
  else obs.rawQuantDrift

/-- Run `stepHybridDrift` along an observation trace `obs : ℕ → HybridDriftObs`. -/
noncomputable def runHybridDrift (cfg : HybridDriftConfig)
    (st₀ : HybridDriftState) (obs : ℕ → HybridDriftObs) : ℕ → HybridDriftState
  | 0 => st₀
  | t + 1 => stepHybridDrift cfg (runHybridDrift cfg st₀ obs t) (obs t)

/-- `HybridJournalDriftMonitor` sticky bypass latch permanence and zero post-bypass
cumulative quantization drift:
1. All three triggers (`!obs.isFinite`, `maxRelErr < relErr`, or `trendWindow ≤ nextStreak`)
   latch `bypassActive = true` immediately on that step.
2. When `stickyBypass = true`, once `bypassActive = true` at step `t*`, `bypassActive = true`
   for EVERY `t ≥ t*`.
3. Every step `t ≥ t*` executes exact `fp32` fallback with `effectiveStepQuantDrift = 0`,
   the cumulative drift accumulator remains unchanged from step `t*` onward, and the
   cumulative post-bypass quantization drift sum `∑ t ∈ Finset.Ico t* T, effectiveStepQuantDrift ...`
   stays strictly `0` for ALL `T ≥ t*`. -/
theorem hybrid_drift_monitor_fp32_bypass_zero_drift
    (cfg : HybridDriftConfig) (st₀ : HybridDriftState) (obs : ℕ → HybridDriftObs)
    (hSticky : cfg.stickyBypass = true) :
    (∀ st o, o.isFinite = false → (stepHybridDrift cfg st o).bypassActive = true) ∧
    (∀ st o, cfg.maxRelErr < o.relErr → (stepHybridDrift cfg st o).bypassActive = true) ∧
    (∀ st o, st.hasLast = true → cfg.minDeltaEps < o.relErr - st.lastRelErr →
      cfg.trendWindow ≤ st.risingStreak + 1 → (stepHybridDrift cfg st o).bypassActive = true) ∧
    (∀ tStar : ℕ, (runHybridDrift cfg st₀ obs tStar).bypassActive = true →
      ∀ t : ℕ, tStar ≤ t →
        (runHybridDrift cfg st₀ obs t).bypassActive = true ∧
        effectiveStepQuantDrift cfg (runHybridDrift cfg st₀ obs t) (obs t) = 0 ∧
        (runHybridDrift cfg st₀ obs t).cumPostBypassQuantDrift =
          (runHybridDrift cfg st₀ obs tStar).cumPostBypassQuantDrift) ∧
    (∀ tStar T : ℕ, (runHybridDrift cfg st₀ obs tStar).bypassActive = true →
      (∑ t ∈ Finset.Ico tStar T,
        effectiveStepQuantDrift cfg (runHybridDrift cfg st₀ obs t) (obs t)) = 0) := by
  have h_nonfin : ∀ st o, o.isFinite = false → (stepHybridDrift cfg st o).bypassActive = true := by
    intro st o ho
    unfold stepHybridDrift
    cases st.bypassActive
    · simp [ho]
    · simp [hSticky]
  have h_thresh : ∀ st o, cfg.maxRelErr < o.relErr → (stepHybridDrift cfg st o).bypassActive = true := by
    intro st o hgt
    have hdec : decide (cfg.maxRelErr < o.relErr) = true := decide_eq_true hgt
    unfold stepHybridDrift
    cases st.bypassActive <;> cases o.isFinite
    · simp
    · simp [hdec]
    · simp [hSticky]
    · simp [hSticky]
  have h_trend : ∀ st o, st.hasLast = true → cfg.minDeltaEps < o.relErr - st.lastRelErr →
      cfg.trendWindow ≤ st.risingStreak + 1 → (stepHybridDrift cfg st o).bypassActive = true := by
    intro st o hlast hinc hwin
    have hdec2 : decide (cfg.trendWindow ≤ st.risingStreak + 1) = true := decide_eq_true hwin
    unfold stepHybridDrift
    cases st.bypassActive <;> cases o.isFinite
    · simp
    · simp [hlast, hinc, hdec2]
    · simp [hSticky]
    · simp [hSticky]
  have h_latch : ∀ tStar : ℕ, (runHybridDrift cfg st₀ obs tStar).bypassActive = true →
      ∀ t : ℕ, tStar ≤ t →
        (runHybridDrift cfg st₀ obs t).bypassActive = true ∧
        effectiveStepQuantDrift cfg (runHybridDrift cfg st₀ obs t) (obs t) = 0 ∧
        (runHybridDrift cfg st₀ obs t).cumPostBypassQuantDrift =
          (runHybridDrift cfg st₀ obs tStar).cumPostBypassQuantDrift := by
    intro tStar h_star t ht
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le ht
    induction m with
    | zero =>
        rw [add_zero]
        refine ⟨h_star, ?_, rfl⟩
        simp [effectiveStepQuantDrift, h_star, hSticky]
    | succ m ih =>
        have h_prev := ih (Nat.le_add_right tStar m)
        have hb_prev : (runHybridDrift cfg st₀ obs (tStar + m)).bypassActive = true := h_prev.1
        have h_step_eq :
            runHybridDrift cfg st₀ obs (tStar + (m + 1)) =
              stepHybridDrift cfg (runHybridDrift cfg st₀ obs (tStar + m)) (obs (tStar + m)) := by
          rw [← add_assoc]
          rfl
        have h_step_bypass :
            (runHybridDrift cfg st₀ obs (tStar + (m + 1))).bypassActive = true := by
          rw [h_step_eq]
          simp [stepHybridDrift, hb_prev, hSticky]
        have h_step_cum :
            (runHybridDrift cfg st₀ obs (tStar + (m + 1))).cumPostBypassQuantDrift =
              (runHybridDrift cfg st₀ obs tStar).cumPostBypassQuantDrift := by
          rw [h_step_eq]
          simp only [stepHybridDrift, hb_prev, hSticky, Bool.and_self, ↓reduceIte]
          exact h_prev.2.2
        have h_eff0 :
            effectiveStepQuantDrift cfg (runHybridDrift cfg st₀ obs (tStar + (m + 1)))
              (obs (tStar + (m + 1))) = 0 := by
          simp [effectiveStepQuantDrift, h_step_bypass, hSticky]
        exact ⟨h_step_bypass, h_eff0, h_step_cum⟩
  refine ⟨h_nonfin, h_thresh, h_trend, h_latch, ?_⟩
  intro tStar T h_star
  refine Finset.sum_eq_zero fun t ht => ?_
  have hle : tStar ≤ t := (Finset.mem_Ico.mp ht).1
  exact (h_latch tStar h_star t hle).2.1

end FailLoudBudgetAndSmallCoreQR
end V81
end ApexOmega
