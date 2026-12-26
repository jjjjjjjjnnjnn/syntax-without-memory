module

public import ApexOmega.V81.DecoupledContractionAndCayley
public import ApexOmega.V81.FailLoudBudgetAndSmallCoreQR

/-!
# ApexOmega.V81.VerifyV81Axioms

Deterministic foundational axiom audit emitting `#print axioms` traces for every
exported theorem in:
  - `ApexOmega.V81.DecoupledContractionAndCayley` (V81.1, V81.2)
  - `ApexOmega.V81.FailLoudBudgetAndSmallCoreQR` (V81.3, V81.4)

Every theorem must depend solely on subsets of Lean's standard axioms
`{propext, Classical.choice, Quot.sound}` (zero `sorryAx`, zero custom `axiom`,
zero `Lean.ofReduceBool`).
-/

-- V81.1 & V81.2: DecoupledContractionAndCayley
#print axioms ApexOmega.V81.DecoupledContractionAndCayley.decoupled_refinement_step_contraction
#print axioms ApexOmega.V81.DecoupledContractionAndCayley.decoupled_refinement_step_nine_tenths
#print axioms ApexOmega.V81.DecoupledContractionAndCayley.decoupled_refinement_depth_contraction
#print axioms ApexOmega.V81.DecoupledContractionAndCayley.decoupled_persistent_memory_separation_invariant
#print axioms ApexOmega.V81.DecoupledContractionAndCayley.state_dependent_gate_contraction_counterexample
#print axioms ApexOmega.V81.DecoupledContractionAndCayley.cayley_one_add_injective
#print axioms ApexOmega.V81.DecoupledContractionAndCayley.cayley_minus_one_obstruction_inner
#print axioms ApexOmega.V81.DecoupledContractionAndCayley.cayley_matrix_minus_one_obstruction
#print axioms ApexOmega.V81.DecoupledContractionAndCayley.householder_reflection_properties
#print axioms ApexOmega.V81.DecoupledContractionAndCayley.householder_matrix_reflection_properties

-- V81.3 & V81.4: FailLoudBudgetAndSmallCoreQR
#print axioms ApexOmega.V81.FailLoudBudgetAndSmallCoreQR.nonrefusing_selector_eviction_lower_bound_int
#print axioms ApexOmega.V81.FailLoudBudgetAndSmallCoreQR.nonrefusing_selector_capacity_eviction_int
#print axioms ApexOmega.V81.FailLoudBudgetAndSmallCoreQR.nonrefusing_selector_eviction_lower_bound_real
#print axioms ApexOmega.V81.FailLoudBudgetAndSmallCoreQR.nonrefusing_selector_eviction_lower_bound_nat
#print axioms ApexOmega.V81.FailLoudBudgetAndSmallCoreQR.nonrefusing_selector_shortfall_nat
#print axioms ApexOmega.V81.FailLoudBudgetAndSmallCoreQR.budget_exhaustion_threshold_iff
#print axioms ApexOmega.V81.FailLoudBudgetAndSmallCoreQR.fail_loud_certified_pager_zero_silent_omissions
#print axioms ApexOmega.V81.FailLoudBudgetAndSmallCoreQR.two_thin_qr_frob_norm_sq_invariant
#print axioms ApexOmega.V81.FailLoudBudgetAndSmallCoreQR.two_thin_qr_core_svd_exact_parity
#print axioms ApexOmega.V81.FailLoudBudgetAndSmallCoreQR.two_thin_qr_subspace_svd_optimality_parity
#print axioms ApexOmega.V81.FailLoudBudgetAndSmallCoreQR.hybrid_drift_monitor_fp32_bypass_zero_drift
