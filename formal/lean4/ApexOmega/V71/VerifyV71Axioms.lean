module

public import ApexOmega.V71.PhysicalBlockFragmentation
public import ApexOmega.V71.CodeAsVerifierSoundness
public import ApexOmega.V71.AnytimeEValueMartingale
public import ApexOmega.V71.WitnessRaceSoundness
public import ApexOmega.V71.Omega2RecurrentContraction

/-!
# ApexOmega.V71.VerifyV71Axioms

Deterministic foundational axiom audit emitting `#print axioms` traces for all 29
exported theorems in the five `ApexOmega.V71.*` modules. Every theorem must depend
solely on subsets of Lean's standard axioms `{propext, Classical.choice, Quot.sound}`.
-/

#print axioms ApexOmega.V71.PhysicalBlockFragmentation.packed_blocks_covers_retained
#print axioms ApexOmega.V71.PhysicalBlockFragmentation.packed_blocks_minimal
#print axioms ApexOmega.V71.PhysicalBlockFragmentation.resident_ge_packed_ge_retained
#print axioms ApexOmega.V71.PhysicalBlockFragmentation.fragmentation_cost_nonneg_and_eq
#print axioms ApexOmega.V71.PhysicalBlockFragmentation.compaction_eliminates_fragmentation
#print axioms ApexOmega.V71.PhysicalBlockFragmentation.packed_physical_bytes_monotone
#print axioms ApexOmega.V71.PhysicalBlockFragmentation.identical_sink_pinned_billing_monotone
#print axioms ApexOmega.V71.PhysicalBlockFragmentation.packed_physical_bytes_sum_monotone
#print axioms ApexOmega.V71.PhysicalBlockFragmentation.resident_bytes_sum_additive
#print axioms ApexOmega.V71.PhysicalBlockFragmentation.within_precision_2x2_cancels_logit_shift
#print axioms ApexOmega.V71.PhysicalBlockFragmentation.cross_precision_single_budget_confounded

#print axioms ApexOmega.V71.CodeAsVerifierSoundness.verdict_rank_strict_hierarchy
#print axioms ApexOmega.V71.CodeAsVerifierSoundness.equiv_class_merge_monotone
#print axioms ApexOmega.V71.CodeAsVerifierSoundness.equivalence_clustering_lifts_minority
#print axioms ApexOmega.V71.CodeAsVerifierSoundness.nogood_confidence_gate_sound

#print axioms ApexOmega.V71.AnytimeEValueMartingale.finite_markov_threshold_bound
#print axioms ApexOmega.V71.AnytimeEValueMartingale.finite_markov_threshold_conclusion
#print axioms ApexOmega.V71.AnytimeEValueMartingale.betting_factor_nonneg
#print axioms ApexOmega.V71.AnytimeEValueMartingale.eprocess_product_nonneg

#print axioms ApexOmega.V71.WitnessRaceSoundness.safe_miss_preserves_baseline
#print axioms ApexOmega.V71.WitnessRaceSoundness.failed_replay_never_overrides
#print axioms ApexOmega.V71.WitnessRaceSoundness.verified_replay_wins_when_passing
#print axioms ApexOmega.V71.WitnessRaceSoundness.zero_overlap_cartridge_library
#print axioms ApexOmega.V71.WitnessRaceSoundness.abstracted_schema_reuse_monotone

#print axioms ApexOmega.V71.Omega2RecurrentContraction.damped_loop_spectral_bound
#print axioms ApexOmega.V71.Omega2RecurrentContraction.over_contraction_attenuation
#print axioms ApexOmega.V71.Omega2RecurrentContraction.task_injection_lower_bound
#print axioms ApexOmega.V71.Omega2RecurrentContraction.scanStep_prefix_eq
#print axioms ApexOmega.V71.Omega2RecurrentContraction.causal_slot_carry_sound
