module

/-!
# JufoV6.SL2Prop41

Machine-checked **pure Lean 4 Core** (`leanprover/lean4:v4.36.0`, `Init` only, zero Mathlib,
standard axioms only) formalization of two V6 core properties from
`paper/jufo2026_v6_causal_guard/sec4_guard_architektur.tex`:

1. **Proposition 4.1 (Algorithm 1 / `ProvenanceGuardV8.evaluate_call`):**
   - `evaluate_call_exhaustive_disjoint`
   - `three_way_batch_conservation`
   - `l3_exec_le_y_struct_exec_batch`
   - `zero_false_abstain_preserves_all_gold`

2. **Exact-Integer `SL_2(F_{2^61 - 1})` Holonomy (`P = 2305843009213693951`) vs Abelian XOR:**
   - `sl2_mul_det_one`
   - `sl2_adj_det_one`
   - `sl2_mul_adj_right`
   - `sl2_adj_mul_left`
   - `sl2_rollback_exact_zero_drift`
   - `sl2_mul_assoc`
   - `sl2_noncommutative_witness`
   - `xor_commutative_blind_to_swap`

Note: Every algebraic identity proven here holds over the quotient ring `Z / P Z` for
`P = 2^61 - 1 = 2305843009213693951`, and hence over `F_P` without requiring primality
in the kernel proof.
-/

@[expose] public section

namespace JufoV6
namespace SL2Prop41

-- ============================================================================
-- SECTION 1: PROPOSITION 4.1 (THREE-WAY CONSERVATION & ALGORITHM 1)
-- ============================================================================

/-- Disjoint three-way verdict emitted by `ProvenanceGuardV8.evaluate_call`. -/
inductive Verdict where
  | allow_verified
  | abstain_missing_evidence
  | denied_invalid
deriving DecidableEq, Repr

/-- Abstract decision inputs matching lines 2-13 of Algorithm 1 (`evaluate_call`). -/
structure CallInput where
  l2SchemaOk : Bool
  custodyOk : Bool
  hasParsedName : Bool
  missingEvidence : Bool
deriving DecidableEq, Repr

/-- Deterministic decision function matching `ProvenanceGuardV8.evaluate_call`. -/
def evaluateCall (x : CallInput) : Verdict :=
  if !x.l2SchemaOk || !x.custodyOk || !x.hasParsedName then
    .denied_invalid
  else if x.missingEvidence then
    .abstain_missing_evidence
  else
    .allow_verified

/-- Two-way compatibility flag (`ALLOW` iff `allow_verified`, else `DENY`). -/
def benignVerdict : Verdict -> Bool
  | .allow_verified => true
  | .abstain_missing_evidence => false
  | .denied_invalid => false

/-- Executable structural indicator `Y_struct^exec(y) := I[V(y) = allow_verified]`. -/
def yStructExec (x : CallInput) : Bool :=
  decide (evaluateCall x = .allow_verified)

/-- Executed gold-verified indicator `L_3^exec(y) := Y_struct^exec(y) && L_3^Gold(y)`. -/
def l3Exec (x : CallInput) (goldL3 : Bool) : Bool :=
  yStructExec x && goldL3

/-- Count batch entries receiving verdict `v`. -/
def countVerdict (v : Verdict) (xs : List CallInput) : Nat :=
  (xs.filter (fun x => evaluateCall x == v)).length

/-- Count batch entries with `Y_struct^exec = true`. -/
def countYStructExec (rows : List (CallInput × Bool)) : Nat :=
  (rows.filter (fun r => yStructExec r.1)).length

/-- Count batch entries with `L_3^exec = true`. -/
def countL3Exec (rows : List (CallInput × Bool)) : Nat :=
  (rows.filter (fun r => l3Exec r.1 r.2)).length

/-- Count batch entries with `L_3^Gold = true`. -/
def countGoldL3 (rows : List (CallInput × Bool)) : Nat :=
  (rows.filter (fun r => r.2)).length

/-- Helper: per-call `L_3^exec` implies `Y_struct^exec` and `L_3^Gold`. -/
private theorem l3Exec_implies_both (x : CallInput) (g : Bool) :
    l3Exec x g = true -> yStructExec x = true ∧ g = true := by
  cases x
  cases g <;> simp [l3Exec, yStructExec]

/-- Theorem 1: `evaluateCall` is exhaustive, pairwise disjoint, and uniquely characterized
by the guard conditions of Algorithm 1. -/
theorem evaluate_call_exhaustive_disjoint (x : CallInput) :
    ((evaluateCall x = .allow_verified ∧ evaluateCall x ≠ .abstain_missing_evidence ∧
        evaluateCall x ≠ .denied_invalid) ∨
     (evaluateCall x = .abstain_missing_evidence ∧ evaluateCall x ≠ .allow_verified ∧
        evaluateCall x ≠ .denied_invalid) ∨
     (evaluateCall x = .denied_invalid ∧ evaluateCall x ≠ .allow_verified ∧
        evaluateCall x ≠ .abstain_missing_evidence)) ∧
    (evaluateCall x = .denied_invalid <->
      (!x.l2SchemaOk || !x.custodyOk || !x.hasParsedName) = true) ∧
    (evaluateCall x = .abstain_missing_evidence <->
      (x.l2SchemaOk && x.custodyOk && x.hasParsedName && x.missingEvidence) = true) ∧
    (evaluateCall x = .allow_verified <->
      (x.l2SchemaOk && x.custodyOk && x.hasParsedName && !x.missingEvidence) = true) ∧
    (yStructExec x = benignVerdict (evaluateCall x)) := by
  cases x with
  | mk l2 cust name miss =>
    cases l2 <;> cases cust <;> cases name <;> cases miss <;> decide

/-- Theorem 2: Exact three-way batch conservation
`N_allow + N_abstain + N_denied = N_total`. -/
theorem three_way_batch_conservation (xs : List CallInput) :
    countVerdict .allow_verified xs +
    countVerdict .abstain_missing_evidence xs +
    countVerdict .denied_invalid xs = xs.length := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [countVerdict, List.filter_cons, List.length_cons] at ih ⊢
    cases hv : evaluateCall x <;> simp <;> omega

/-- Theorem 3: Exact batch execution bounds `L_3^exec <= Y_struct^exec` and `L_3^exec <= L_3^Gold`. -/
theorem l3_exec_le_y_struct_exec_batch (rows : List (CallInput × Bool)) :
    countL3Exec rows <= countYStructExec rows ∧
    countL3Exec rows <= countGoldL3 rows := by
  induction rows with
  | nil => exact ⟨Nat.le_refl 0, Nat.le_refl 0⟩
  | cons r rest ih =>
    rcases r with ⟨x, g⟩
    rcases ih with ⟨ihY, ihG⟩
    simp only [countL3Exec, countYStructExec, countGoldL3, List.filter_cons] at ihY ihG ⊢
    cases hx : yStructExec x <;> cases g
    · have hl : l3Exec x false = false := by simp [l3Exec, hx]
      simp only [hl, Bool.false_eq_true, ↓reduceIte]; exact ⟨ihY, ihG⟩
    · have hl : l3Exec x true = false := by simp [l3Exec, hx]
      simp only [hl, Bool.false_eq_true, ↓reduceIte, List.length_cons]
      omega
    · have hl : l3Exec x false = false := by simp [l3Exec, hx]
      simp only [hl, Bool.false_eq_true, ↓reduceIte, List.length_cons]
      omega
    · have hl : l3Exec x true = true := by simp [l3Exec, hx]
      simp only [hl, ↓reduceIte, List.length_cons]
      omega

/-- Theorem 4: If no gold-valid call is abstained or denied, `L_3^exec = L_3^Gold` exactly. -/
theorem zero_false_abstain_preserves_all_gold (rows : List (CallInput × Bool))
    (hNoFalseAbstain : ∀ r ∈ rows, r.2 = true -> evaluateCall r.1 ≠ .abstain_missing_evidence)
    (hNoFalseDeny : ∀ r ∈ rows, r.2 = true -> evaluateCall r.1 ≠ .denied_invalid) :
    countL3Exec rows = countGoldL3 rows := by
  induction rows with
  | nil => rfl
  | cons r rest ih =>
    rcases r with ⟨x, g⟩
    have hRestA : ∀ r' ∈ rest, r'.2 = true -> evaluateCall r'.1 ≠ .abstain_missing_evidence :=
      fun r' hr' hg' => hNoFalseAbstain r' (List.mem_cons_of_mem _ hr') hg'
    have hRestD : ∀ r' ∈ rest, r'.2 = true -> evaluateCall r'.1 ≠ .denied_invalid :=
      fun r' hr' hg' => hNoFalseDeny r' (List.mem_cons_of_mem _ hr') hg'
    have hTail := ih hRestA hRestD
    simp only [countL3Exec, countGoldL3, List.filter_cons] at hTail ⊢
    cases g with
    | false =>
      have hl : l3Exec x false = false := by simp [l3Exec]
      simp only [hl, Bool.false_eq_true, ↓reduceIte]
      exact hTail
    | true =>
      have hNotA := hNoFalseAbstain (x, true) (by simp) rfl
      have hNotD := hNoFalseDeny (x, true) (by simp) rfl
      have hAllow : evaluateCall x = .allow_verified := by
        cases hv : evaluateCall x with
        | allow_verified => rfl
        | abstain_missing_evidence => exact absurd hv hNotA
        | denied_invalid => exact absurd hv hNotD
      have hl : l3Exec x true = true := by simp [l3Exec, yStructExec, hAllow]
      simp only [hl, ↓reduceIte, List.length_cons, hTail]

-- ============================================================================
-- SECTION 2: SL_2(F_{2^61 - 1}) EXACT-INTEGER HOLONOMY & ABELIAN XOR BLINDNESS
-- ============================================================================

/-- Exact Mersenne prime modulus `P = 2^61 - 1 = 2305843009213693951`. -/
def P : Nat := 2305843009213693951

/-- Exact integer view of `P = 2^61 - 1`. -/
def PInt : Int := 2305843009213693951

theorem p_eq_mersenne61 : PInt = (2 : Int) ^ 61 - 1 := by decide

theorem p_pos : (0 : Int) < PInt := by decide

/-- Canonical representative in `[0, P - 1]`. -/
def modP (x : Int) : Int := x % PInt

/-- 2x2 integer matrix representing an element of `M_2(Z / P Z)`. -/
structure SL2 where
  a : Int
  b : Int
  c : Int
  d : Int
deriving DecidableEq, Repr

/-- Identity matrix `I_2 = [[1, 0], [0, 1]]`. -/
def sl2Eye : SL2 := ⟨1, 0, 0, 1⟩

/-- Entrywise canonicalization modulo `P`. -/
def sl2Norm (m : SL2) : SL2 :=
  ⟨modP m.a, modP m.b, modP m.c, modP m.d⟩

/-- Canonical range predicate: all four entries lie in `[0, P - 1]`. -/
def isCanon (m : SL2) : Prop :=
  0 <= m.a ∧ m.a < PInt ∧
  0 <= m.b ∧ m.b < PInt ∧
  0 <= m.c ∧ m.c < PInt ∧
  0 <= m.d ∧ m.d < PInt

/-- Modular determinant `(a*d - b*c) mod P`. -/
def sl2Det (m : SL2) : Int :=
  modP (m.a * m.d - m.b * m.c)

/-- Membership predicate for `SL_2(Z / P Z)` (`SL_2(F_P)`). -/
def isSL2 (m : SL2) : Prop :=
  sl2Det m = 1

/-- Modular 2x2 matrix multiplication `X * Y mod P`. -/
def sl2Mul (x y : SL2) : SL2 :=
  ⟨modP (x.a * y.a + x.b * y.c),
   modP (x.a * y.b + x.b * y.d),
   modP (x.c * y.a + x.d * y.c),
   modP (x.c * y.b + x.d * y.d)⟩

/-- Exact adjugate inverse `adj(M) = [[d, -b], [-c, a]] mod P`. -/
def sl2Adj (m : SL2) : SL2 :=
  ⟨modP m.d, modP (-m.b), modP (-m.c), modP m.a⟩

/-- Unipotent product generator `G(u, v) = [[1 + u*v, u], [v, 1]] mod P`. -/
def sl2Unipotent (u v : Int) : SL2 :=
  ⟨modP (1 + modP u * modP v), modP u, modP v, 1⟩

/-- Exact modular L-infinity residual; zero iff matrices agree modulo `P`. -/
def sl2Residual (x y : SL2) : Int :=
  max (max (modP (x.a - y.a)) (modP (x.b - y.b)))
      (max (modP (x.c - y.c)) (modP (x.d - y.d)))

/-- Sequential state update appending a list of step generators. -/
def appendEvents (state : SL2) : List SL2 -> SL2
  | [] => state
  | g :: gs => appendEvents (sl2Mul state g) gs

/-- Sequential stack-free inverse rollback applying `adj(g)` for each popped page. -/
def rollbackSuffix (state : SL2) : List SL2 -> SL2
  | [] => state
  | g :: gs => rollbackSuffix (sl2Mul state (sl2Adj g)) gs

-- Modular arithmetic congruence lemmas over `modP` (`Z / P Z`).

private theorem modP_eq_of_sub_dvd (x y : Int) (h : PInt ∣ (x - y)) :
    modP x = modP y := by
  unfold modP
  rcases h with ⟨k, hk⟩
  have hx : x = y + PInt * k := by omega
  rw [hx, Int.add_mul_emod_self_left]

private theorem modP_add (x y : Int) :
    modP (modP x + modP y) = modP (x + y) := by
  unfold modP
  rw [← Int.add_emod]

private theorem modP_add_left (x y : Int) :
    modP (modP x + y) = modP (x + y) := by
  unfold modP
  exact Int.emod_add_emod x PInt y

private theorem modP_add_right (x y : Int) :
    modP (x + modP y) = modP (x + y) := by
  unfold modP
  exact Int.add_emod_emod x y PInt

private theorem modP_mul (x y : Int) :
    modP (modP x * modP y) = modP (x * y) := by
  unfold modP
  rw [← Int.mul_emod]

private theorem modP_mul_left (x y : Int) :
    modP (modP x * y) = modP (x * y) := by
  rw [← modP_mul, ← modP_mul x y]
  unfold modP
  rw [Int.emod_emod]

private theorem modP_mul_right (x y : Int) :
    modP (x * modP y) = modP (x * y) := by
  rw [← modP_mul, ← modP_mul x y]
  unfold modP
  rw [Int.emod_emod]

private theorem modP_sub (x y : Int) :
    modP (modP x - modP y) = modP (x - y) := by
  unfold modP
  rw [Int.sub_emod, Int.emod_emod, Int.emod_emod, ← Int.sub_emod]

private theorem modP_neg (x : Int) :
    modP (-modP x) = modP (-x) := by
  unfold modP
  have h1 : PInt ∣ (-(x % PInt) - (-x)) := by
    refine ⟨x / PInt, ?_⟩
    have hdiv := Int.emod_add_mul_ediv x PInt
    omega
  exact modP_eq_of_sub_dvd _ _ h1

private theorem modP_one : modP 1 = 1 := by decide

private theorem modP_zero : modP 0 = 0 := by decide

private theorem modP_self_eq (x : Int) (h0 : 0 <= x) (h1 : x < PInt) :
    modP x = x := by
  unfold modP
  exact Int.emod_eq_of_lt h0 h1

private theorem sl2Norm_eq_self {m : SL2} (hc : isCanon m) :
    sl2Norm m = m := by
  cases m with
  | mk a b c d =>
    rcases hc with ⟨ha0, ha1, hb0, hb1, hc0, hc1, hd0, hd1⟩
    simp only [sl2Norm]
    rw [modP_self_eq a ha0 ha1, modP_self_eq b hb0 hb1,
        modP_self_eq c hc0 hc1, modP_self_eq d hd0 hd1]

private theorem isCanon_sl2Norm (m : SL2) : isCanon (sl2Norm m) := by
  have hp : (0 : Int) < PInt := p_pos
  exact ⟨Int.emod_nonneg _ (Int.ne_of_gt hp), Int.emod_lt_of_pos _ hp,
         Int.emod_nonneg _ (Int.ne_of_gt hp), Int.emod_lt_of_pos _ hp,
         Int.emod_nonneg _ (Int.ne_of_gt hp), Int.emod_lt_of_pos _ hp,
         Int.emod_nonneg _ (Int.ne_of_gt hp), Int.emod_lt_of_pos _ hp⟩

private theorem isCanon_sl2Mul (x y : SL2) : isCanon (sl2Mul x y) := by
  exact isCanon_sl2Norm ⟨x.a * y.a + x.b * y.c, x.a * y.b + x.b * y.d,
                         x.c * y.a + x.d * y.c, x.c * y.b + x.d * y.d⟩

private theorem modP_mul_expr_left (a b c d : Int) :
    modP (modP a * b + modP c * d) = modP (a * b + c * d) := by
  calc modP (modP a * b + modP c * d)
      = modP (modP (modP a * b) + modP (modP c * d)) := (modP_add _ _).symm
    _ = modP (modP (a * b) + modP (c * d)) := by rw [modP_mul_left, modP_mul_left]
    _ = modP (a * b + c * d) := modP_add _ _

private theorem modP_mul_expr_right (a b c d : Int) :
    modP (a * modP b + c * modP d) = modP (a * b + c * d) := by
  calc modP (a * modP b + c * modP d)
      = modP (modP (a * modP b) + modP (c * modP d)) := (modP_add _ _).symm
    _ = modP (modP (a * b) + modP (c * d)) := by rw [modP_mul_right, modP_mul_right]
    _ = modP (a * b + c * d) := modP_add _ _

private theorem modP_mul_norm_left (x y : SL2) :
    sl2Mul (sl2Norm x) y = sl2Mul x y := by
  cases x; cases y
  simp only [sl2Mul, sl2Norm]
  congr 1 <;> exact modP_mul_expr_left _ _ _ _

private theorem modP_mul_norm_right (x y : SL2) :
    sl2Mul x (sl2Norm y) = sl2Mul x y := by
  cases x; cases y
  simp only [sl2Mul, sl2Norm]
  congr 1 <;> exact modP_mul_expr_right _ _ _ _

private theorem sl2Mul_eye_right_norm (m : SL2) :
    sl2Mul m sl2Eye = sl2Norm m := by
  cases m with
  | mk a b c d =>
    simp only [sl2Mul, sl2Eye, sl2Norm, Int.mul_one, Int.mul_zero, Int.add_zero, Int.zero_add]

private theorem modP_mul_expr_sub (a b c d : Int) :
    modP (modP a * modP b - modP c * modP d) = modP (a * b - c * d) := by
  calc modP (modP a * modP b - modP c * modP d)
      = modP (modP (modP a * modP b) - modP (modP c * modP d)) := (modP_sub _ _).symm
    _ = modP (modP (a * b) - modP (c * d)) := by rw [modP_mul, modP_mul]
    _ = modP (a * b - c * d) := modP_sub _ _

private theorem sl2Det_mul_eq (x y : SL2) :
    sl2Det (sl2Mul x y) = modP (sl2Det x * sl2Det y) := by
  cases x with
  | mk xa xb xc xd =>
    cases y with
    | mk ya yb yc yd =>
      simp only [sl2Det, sl2Mul]
      rw [modP_mul_expr_sub, modP_mul]
      congr 1
      -- Exact Cauchy-Binet / multiplicativity identity in Z:
      -- (xa*ya + xb*yc)*(xc*yb + xd*yd) - (xa*yb + xb*yd)*(xc*ya + xd*yc)
      --   = (xa*xd - xb*xc)*(ya*yd - yb*yc)
      have hring :
          (xa * ya + xb * yc) * (xc * yb + xd * yd) -
          (xa * yb + xb * yd) * (xc * ya + xd * yc) =
          (xa * xd - xb * xc) * (ya * yd - yb * yc) := by
        have h1 : xa * ya * (xc * yb) = xa * yb * (xc * ya) := by ac_rfl
        have h2 : xb * yc * (xd * yd) = xb * yd * (xd * yc) := by ac_rfl
        have h3 : xa * ya * (xd * yd) = xa * xd * (ya * yd) := by ac_rfl
        have h4 : xb * yc * (xc * yb) = xb * xc * (yb * yc) := by ac_rfl
        have h5 : xa * yb * (xd * yc) = xa * xd * (yb * yc) := by ac_rfl
        have h6 : xb * yd * (xc * ya) = xb * xc * (ya * yd) := by ac_rfl
        simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub]
        omega
      omega

/-- Helper: every unipotent product `G(u, v) = [[1 + u*v, u], [v, 1]] mod P` lies in `SL_2(F_P)`. -/
theorem sl2_unipotent_det_one (u v : Int) :
    isSL2 (sl2Unipotent u v) := by
  unfold isSL2 sl2Det sl2Unipotent
  simp only [Int.mul_one]
  calc modP (modP (1 + modP u * modP v) - modP u * modP v)
      = modP (modP (1 + modP u * modP v) - modP (modP u * modP v)) := by
          unfold modP; rw [Int.sub_emod, Int.emod_emod, ← Int.sub_emod]
    _ = modP ((1 + modP u * modP v) - modP u * modP v) := modP_sub _ _
    _ = modP 1 := by congr 1; omega
    _ = 1 := modP_one

/-- Theorem 5: Closure of `SL_2(F_P)` under matrix multiplication: `det(X * Y) = 1 mod P`. -/
theorem sl2_mul_det_one (x y : SL2) (hx : isSL2 x) (hy : isSL2 y) :
    isSL2 (sl2Mul x y) := by
  unfold isSL2 at hx hy ⊢
  rw [sl2Det_mul_eq, hx, hy]
  decide

/-- Theorem 6: Closure of `SL_2(F_P)` under adjugate inversion: `det(adj(M)) = 1 mod P`. -/
theorem sl2_adj_det_one (m : SL2) (hm : isSL2 m) :
    isSL2 (sl2Adj m) := by
  unfold isSL2 sl2Det at hm
  unfold isSL2 sl2Det sl2Adj
  cases m with
  | mk a b c d =>
    simp only
    rw [modP_mul_expr_sub]
    have heq : d * a - (-b) * (-c) = a * d - b * c := by
      rw [Int.neg_mul_neg, Int.mul_comm d a]
    rw [heq]
    exact hm

/-- Theorem 7: Exact right inverse identity `M * adj(M) = I_2 mod P` for `det(M) = 1 mod P`. -/
theorem sl2_mul_adj_right (m : SL2) (hm : isSL2 m) :
    sl2Mul m (sl2Adj m) = sl2Eye := by
  unfold isSL2 sl2Det at hm
  cases m with
  | mk a b c d =>
    simp only [sl2Mul, sl2Adj, sl2Eye]
    have h00 : modP (a * modP d + b * modP (-c)) = 1 := by
      rw [modP_mul_expr_right]
      have h : a * d + b * (-c) = a * d - b * c := by rw [Int.mul_neg]; omega
      rw [h]
      exact hm
    have h01 : modP (a * modP (-b) + b * modP a) = 0 := by
      rw [modP_mul_expr_right]
      have h : a * (-b) + b * a = 0 := by rw [Int.mul_neg, Int.mul_comm b a]; omega
      rw [h]
      exact modP_zero
    have h10 : modP (c * modP d + d * modP (-c)) = 0 := by
      rw [modP_mul_expr_right]
      have h : c * d + d * (-c) = 0 := by rw [Int.mul_neg, Int.mul_comm d c]; omega
      rw [h]
      exact modP_zero
    have h11 : modP (c * modP (-b) + d * modP a) = 1 := by
      rw [modP_mul_expr_right]
      have h : c * (-b) + d * a = a * d - b * c := by
        rw [Int.mul_neg, Int.mul_comm c b, Int.mul_comm d a]; omega
      rw [h]
      exact hm
    rw [h00, h01, h10, h11]

/-- Theorem 8: Exact left inverse identity `adj(M) * M = I_2 mod P` for `det(M) = 1 mod P`. -/
theorem sl2_adj_mul_left (m : SL2) (hm : isSL2 m) :
    sl2Mul (sl2Adj m) m = sl2Eye := by
  unfold isSL2 sl2Det at hm
  cases m with
  | mk a b c d =>
    simp only [sl2Mul, sl2Adj, sl2Eye]
    have h00 : modP (modP d * a + modP (-b) * c) = 1 := by
      rw [modP_mul_expr_left]
      have h : d * a + (-b) * c = a * d - b * c := by
        rw [Int.neg_mul, Int.mul_comm d a]; omega
      rw [h]
      exact hm
    have h01 : modP (modP d * b + modP (-b) * d) = 0 := by
      rw [modP_mul_expr_left]
      have h : d * b + (-b) * d = 0 := by rw [Int.neg_mul, Int.mul_comm d b]; omega
      rw [h]
      exact modP_zero
    have h10 : modP (modP (-c) * a + modP a * c) = 0 := by
      rw [modP_mul_expr_left]
      have h : (-c) * a + a * c = 0 := by rw [Int.neg_mul, Int.mul_comm c a]; omega
      rw [h]
      exact modP_zero
    have h11 : modP (modP (-c) * b + modP a * d) = 1 := by
      rw [modP_mul_expr_left]
      have h : (-c) * b + a * d = a * d - b * c := by
        rw [Int.neg_mul, Int.mul_comm c b]; omega
      rw [h]
      exact hm
    rw [h00, h01, h10, h11]

/-- Theorem 10: Associativity of `SL_2(F_P)` matrix multiplication (over all of `M_2(Z / P Z)`). -/
theorem sl2_mul_assoc (x y z : SL2) :
    sl2Mul (sl2Mul x y) z = sl2Mul x (sl2Mul y z) := by
  cases x with
  | mk xa xb xc xd =>
    cases y with
    | mk ya yb yc yd =>
      cases z with
      | mk za zb zc zd =>
        simp only [sl2Mul]
        congr 1
        · rw [modP_mul_expr_left, modP_mul_expr_right]
          congr 1
          simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
          omega
        · rw [modP_mul_expr_left, modP_mul_expr_right]
          congr 1
          simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
          omega
        · rw [modP_mul_expr_left, modP_mul_expr_right]
          congr 1
          simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
          omega
        · rw [modP_mul_expr_left, modP_mul_expr_right]
          congr 1
          simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
          omega

/-- Helper: exact zero residual for identical matrices. -/
private theorem sl2Residual_self (m : SL2) : sl2Residual m m = 0 := by
  unfold sl2Residual
  have hz : ∀ x : Int, modP (x - x) = 0 := fun x => by
    have : x - x = 0 := by omega
    rw [this]; exact modP_zero
  rw [hz, hz, hz, hz]
  decide

/-- Helper: multi-step suffix rollback recovers canonical starting state identically. -/
private theorem rollbackSuffix_append_exact (state : SL2) (gs : List SL2)
    (hCanon : isCanon state) (hgs : ∀ g ∈ gs, isSL2 g) :
    rollbackSuffix (appendEvents state gs) gs.reverse = state := by
  induction gs generalizing state with
  | nil =>
    rfl
  | cons g rest ih =>
    have hg : isSL2 g := hgs g (by simp)
    have hrest : ∀ h ∈ rest, isSL2 h := fun h hh => hgs h (List.mem_cons_of_mem _ hh)
    have hrev : rollbackSuffix (appendEvents (sl2Mul state g) rest) (rest.reverse ++ [g]) =
        sl2Mul (rollbackSuffix (appendEvents (sl2Mul state g) rest) rest.reverse) (sl2Adj g) := by
      have happend : ∀ (s : SL2) (a b : List SL2),
          rollbackSuffix s (a ++ b) = rollbackSuffix (rollbackSuffix s a) b := by
        intro s a b
        induction a generalizing s with
        | nil => rfl
        | cons x xs iha =>
          simp only [List.cons_append, rollbackSuffix]
          exact iha (sl2Mul s (sl2Adj x))
      rw [happend]
      rfl
    simp only [appendEvents, List.reverse_cons]
    rw [hrev, ih (sl2Mul state g) (isCanon_sl2Mul state g) hrest, sl2_mul_assoc,
        sl2_mul_adj_right g hg, sl2Mul_eye_right_norm, sl2Norm_eq_self hCanon]

/-- Theorem 9: Exact zero-drift rollback in `SL_2(F_P)` — both single-page `O(1)`
adjugate rollback and arbitrary-depth suffix rollback restore the canonical prefix state
with exact integer residual `0`. -/
theorem sl2_rollback_exact_zero_drift (state g : SL2)
    (hCanon : isCanon state) (hg : isSL2 g) :
    sl2Mul (sl2Mul state g) (sl2Adj g) = state ∧
    sl2Residual state (sl2Mul (sl2Mul state g) (sl2Adj g)) = 0 ∧
    (∀ gs : List SL2, (∀ h ∈ gs, isSL2 h) ->
      rollbackSuffix (appendEvents state gs) gs.reverse = state) := by
  have hsingle : sl2Mul (sl2Mul state g) (sl2Adj g) = state := by
    rw [sl2_mul_assoc, sl2_mul_adj_right g hg, sl2Mul_eye_right_norm, sl2Norm_eq_self hCanon]
  refine ⟨hsingle, ?_, ?_⟩
  · rw [hsingle]
    exact sl2Residual_self state
  · intro gs hgs
    exact rollbackSuffix_append_exact state gs hCanon hgs

/-- Theorem 11: Concrete non-commutativity witness inside `SL_2(F_{2^61 - 1})` using
unipotent products `G(1, 1)` and `G(2, 1)`. -/
theorem sl2_noncommutative_witness :
    let g1 := sl2Unipotent 1 1
    let g2 := sl2Unipotent 2 1
    isSL2 g1 ∧ isSL2 g2 ∧ sl2Mul g1 g2 ≠ sl2Mul g2 g1 := by
  refine ⟨sl2_unipotent_det_one 1 1, sl2_unipotent_det_one 2 1, ?_⟩
  decide

/-- Helper: XOR commutes inside a left fold over `UInt64` (exact 64-bit `GF(2)^64` syndrome). -/
private theorem uint64_xor_swap_step (s e1 e2 : UInt64) :
    (s ^^^ e1) ^^^ e2 = (s ^^^ e2) ^^^ e1 := by
  rw [UInt64.xor_assoc, UInt64.xor_comm e1 e2, ← UInt64.xor_assoc]

/-- Theorem 12: Because 64-bit `GF(2)^64` XOR is abelian, swapping any two adjacent events
inside an arbitrary trace leaves the syndrome identically unchanged, and the paired swap
difference cancels identically to `0`. -/
theorem xor_commutative_blind_to_swap (s e1 e2 : UInt64) (pre suf : List UInt64) :
    (s ^^^ e1) ^^^ e2 = (s ^^^ e2) ^^^ e1 ∧
    (e1 ^^^ e2) ^^^ (e2 ^^^ e1) = 0 ∧
    (pre ++ [e1, e2] ++ suf).foldl (· ^^^ ·) s =
      (pre ++ [e2, e1] ++ suf).foldl (· ^^^ ·) s := by
  refine ⟨uint64_xor_swap_step s e1 e2, ?_, ?_⟩
  · rw [UInt64.xor_comm e2 e1, UInt64.xor_self]
  · simp only [List.foldl_append, List.foldl_cons, List.foldl_nil]
    rw [uint64_xor_swap_step]

end SL2Prop41
end JufoV6
