module

public import Mathlib.Analysis.Normed.Module.Basic
public import Mathlib.Data.Finset.Card
import Mathlib.Tactic

/-!
# ApexOmega.V71.PhysicalBlockFragmentation

Machine-checked physical block (`C = 16`) fragmentation, ceiling-packing, sink/pinned
billing invariance, and `2×2` within-precision vs cross-precision logit-shift
cancellation theorems for Paper S8 v3.2.
-/

@[expose] public section

namespace ApexOmega
namespace V71
namespace PhysicalBlockFragmentation

open scoped BigOperators

/-- Number of blocks required to store `retained` tokens for a positive `blockSize > 0`. -/
def packedBlocks (retained blockSize : ℕ) (_h_bs : 0 < blockSize) : ℕ :=
  (retained + blockSize - 1) / blockSize

/-- Physical tokens represented by 16-token blocks. -/
def physicalTokens (blocks : ℕ) : ℕ :=
  blocks * 16

/-- Unused tokens in the resident blocks beyond the packed allocation, guarded by
`packedBlocks retained 16 _ ≤ resident` to forbid truncating `ℕ` under-allocation. -/
def fragmentationTokens (resident retained : ℕ)
    (_h_res : packedBlocks retained 16 (by decide) ≤ resident) : ℕ :=
  resident * 16 - packedBlocks retained 16 (by decide) * 16

/-- Non-truncating integer fragmentation excess `(resident - packedBlocks) * 16` over `ℤ`:
strictly negative whenever `resident` under-allocates below `packedBlocks retained 16`. -/
def fragmentationTokensInt (resident retained : ℕ) : ℤ :=
  (resident : ℤ) * 16 - (packedBlocks retained 16 (by decide) : ℤ) * 16

/-- Total footprint: packed kept tokens plus sink and pinned tokens for `blockSize > 0`. -/
def totalFootprintTokens
    (keptEvictable sinkTokens pinnedTokens blockSize : ℕ)
    (h_bs : 0 < blockSize) : ℕ :=
  packedBlocks keptEvictable blockSize h_bs * blockSize + sinkTokens + pinnedTokens

/-- Physical bytes' token count for a packed allocation. -/
def packedPhysicalBytes (kept : ℕ) : ℕ :=
  physicalTokens (packedBlocks kept 16 (by decide))

/-- Resident-byte accounting over a finite collection of heads or layers. -/
def residentByteSum {ι : Type*} (cells : Finset ι) (resident : ι → ℕ)
    (bytesPerTok : ℕ) : ℕ :=
  ∑ i ∈ cells, resident i * 16 * bytesPerTok

theorem packed_blocks_covers_retained (retained : ℕ) :
    retained ≤ ((retained + 15) / 16) * 16 := by
  omega

theorem packed_blocks_minimal (retained b : ℕ)
    (hb : retained ≤ b * 16) :
    (retained + 15) / 16 ≤ b := by
  omega

theorem resident_ge_packed_ge_retained (resident retained : ℕ)
    (hres : retained ≤ resident * 16) :
    retained ≤ ((retained + 15) / 16) * 16 ∧
      ((retained + 15) / 16) * 16 ≤ resident * 16 := by
  constructor
  · exact packed_blocks_covers_retained retained
  · have hpacked : (retained + 15) / 16 ≤ resident :=
      packed_blocks_minimal retained resident hres
    omega

theorem fragmentation_cost_nonneg_and_eq (resident retained : ℕ)
    (hres : packedBlocks retained 16 (by decide) ≤ resident) :
    (fragmentationTokens resident retained hres : ℤ) = fragmentationTokensInt resident retained ∧
    (resident - (retained + 15) / 16) * 16 +
        ((retained + 15) / 16) * 16 = resident * 16 := by
  unfold packedBlocks at hres
  unfold fragmentationTokens fragmentationTokensInt packedBlocks
  constructor <;> omega

/-- Exact compaction eliminates both guarded `ℕ` fragmentation and non-truncating `ℤ`
fragmentation excess (`= 0`). -/
theorem compaction_eliminates_fragmentation (retained : ℕ) :
    fragmentationTokens (packedBlocks retained 16 (by decide)) retained (le_refl _) = 0 ∧
    fragmentationTokensInt (packedBlocks retained 16 (by decide)) retained = 0 := by
  simp [fragmentationTokens, fragmentationTokensInt]

theorem packed_physical_bytes_monotone (kept₁ kept₂ : ℕ)
    (hkept : kept₁ ≤ kept₂) :
    packedPhysicalBytes kept₁ ≤ packedPhysicalBytes kept₂ := by
  unfold packedPhysicalBytes physicalTokens packedBlocks
  omega

/-- With sink and pinned billing unchanged, increasing kept tokens cannot decrease
the footprint or the packed physical allocation. -/
theorem identical_sink_pinned_billing_monotone
    (kept₁ kept₂ sinkTokens pinnedTokens : ℕ)
    (hkept : kept₁ ≤ kept₂) :
    totalFootprintTokens kept₁ sinkTokens pinnedTokens 16 (by decide) ≤
        totalFootprintTokens kept₂ sinkTokens pinnedTokens 16 (by decide) ∧
      packedPhysicalBytes kept₁ ≤ packedPhysicalBytes kept₂ := by
  have hpacked : (kept₁ + 15) / 16 ≤ (kept₂ + 15) / 16 := by
    omega
  constructor
  · unfold totalFootprintTokens packedBlocks
    omega
  · exact packed_physical_bytes_monotone kept₁ kept₂ hkept

/-- Packed physical-byte totals are monotone pointwise and hence under finite sums. -/
theorem packed_physical_bytes_sum_monotone
    {ι : Type*} (cells : Finset ι) (kept₁ kept₂ : ι → ℕ)
    (bytesPerTok : ℕ) (hkept : ∀ i ∈ cells, kept₁ i ≤ kept₂ i) :
    (∑ i ∈ cells, packedPhysicalBytes (kept₁ i) * bytesPerTok) ≤
      ∑ i ∈ cells, packedPhysicalBytes (kept₂ i) * bytesPerTok := by
  apply Finset.sum_le_sum
  intro i hi
  have hp := packed_physical_bytes_monotone (kept₁ i) (kept₂ i) (hkept i hi)
  exact Nat.mul_le_mul_right bytesPerTok hp

/-- Summing resident allocations across heads/layers and then scaling by
16 tokens per block and bytes per token gives the same total byte count. -/
theorem resident_bytes_sum_additive
    {ι : Type*} (cells : Finset ι) (resident : ι → ℕ)
    (bytesPerTok : ℕ) :
    residentByteSum cells resident bytesPerTok =
      (∑ i ∈ cells, resident i) * 16 * bytesPerTok := by
  classical
  induction cells using Finset.induction_on with
  | empty =>
      simp [residentByteSum]
  | @insert a s ha ih =>
      have ih' :
          (∑ i ∈ s, resident i * 16 * bytesPerTok) =
            (∑ i ∈ s, resident i) * 16 * bytesPerTok := by
        simpa [residentByteSum] using ih
      simp only [residentByteSum, Finset.sum_insert ha]
      rw [ih']
      ring

theorem within_precision_2x2_cancels_logit_shift
    (base_acc delta_quant delta_evict : ℝ) :
    (base_acc + delta_quant - delta_evict) -
        (base_acc + delta_quant) = -delta_evict := by
  ring

theorem cross_precision_single_budget_confounded
    (acc_bf16 acc_nf4 : ℝ) (_h_shift : acc_nf4 < acc_bf16)
    (delta_evict_bf16 delta_evict_nf4 : ℝ) :
    (acc_bf16 - delta_evict_bf16) -
        (acc_nf4 - delta_evict_nf4) =
      (acc_bf16 - acc_nf4) +
        (delta_evict_nf4 - delta_evict_bf16) := by
  ring

end PhysicalBlockFragmentation
end V71
end ApexOmega
