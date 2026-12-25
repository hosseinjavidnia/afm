import Mathlib

open scoped BigOperators

namespace AFM

/-- Fixed capacities and dimensions in `eq:word-resource`. -/
structure ResourceLimits where
  (d activeSketchRows candidates candidateSketchRows records : ℕ)
  (validationCount signatureDim fitCount referenceDim evidenceCount outputDim : ℕ)
  (timescales atoms policies shieldNodes featureDim guards renewalSlots batchSize : ℕ)

/-- Explicit storage components counted in the manuscript. Metadata for a
record/candidate is a fixed number of words per slot. -/
inductive Component where
  | parameters | activeSketch | candidateSketch | anchorAndSnapshot
  | signatures | fittingEvidence | protectedEvidence | traces | policyWeights
  | registry | shieldCopies | guardAddresses | renewal
  deriving DecidableEq, Fintype

namespace ResourceLimits

def words (r : ResourceLimits) : Component → ℕ
  | .parameters => r.d
  | .activeSketch => r.activeSketchRows * r.d
  | .candidateSketch => r.candidates * r.candidateSketchRows * r.d
  | .anchorAndSnapshot => (r.records + r.candidates) * r.d
  | .signatures => r.candidates * r.validationCount * r.signatureDim
  | .fittingEvidence => r.candidates * r.fitCount * r.referenceDim
  | .protectedEvidence => (r.records + r.candidates) * r.evidenceCount * (r.referenceDim + r.outputDim)
  | .traces => r.timescales * r.atoms
  | .policyWeights => r.policies * r.timescales
  | .registry => r.records + r.candidates
  | .shieldCopies => (1 + r.records + r.candidates) * r.shieldNodes * (r.featureDim + r.outputDim + 2)
  | .guardAddresses => r.guards * r.featureDim
  | .renewal => r.renewalSlots

def totalWords (r : ResourceLimits) : ℕ := ∑ slot, r.words slot

end ResourceLimits

/-- An accounting of the declared arrays at each point of a run. Fixed
implementation multipliers may account for multiple words per entry. -/
structure StorageLedger (r : ResourceLimits) where
  occupied : ℕ → Component → ℕ
  multiplier : ℕ
  componentBounds : ∀ t component, occupied t component ≤ multiplier * r.words component
  counters : ℕ → ℕ → ℕ
  counterGrowth : ∀ t i, counters t i ≤ t + i + 1

/-- The word bound is fixed in elapsed time; the bits of a counter are
`Nat.size` of its largest permitted value. -/
theorem resource_bound (r : ResourceLimits) (s : StorageLedger r) :
    ∀ t, ((∑ c, s.occupied t c) ≤ s.multiplier * r.totalWords) ∧
      (∀ i, (s.counters t i).size ≤ (t + i + 1).size) := by
  intro t
  constructor
  · rw [ResourceLimits.totalWords, Finset.mul_sum]
    exact Finset.sum_le_sum (fun c _ ↦ s.componentBounds t c)
  · exact fun i ↦ Nat.size_le_size (s.counterGrowth t i)

/-- Merging duplicates can only reduce the total number of constraint nodes. -/
theorem shield_node_capacity (r : ResourceLimits) (nodes batch : ℕ)
    (activeSizes candidateSizes : Finset ℕ) (activeRows candidateRows : ℕ → ℕ)
    (hb : batch ≤ r.batchSize) (ha : activeSizes.card ≤ r.records)
    (hc : candidateSizes.card ≤ r.candidates)
    (hra : ∀ j ∈ activeSizes, activeRows j ≤ r.evidenceCount)
    (hrc : ∀ j ∈ candidateSizes, candidateRows j ≤ r.evidenceCount)
    (hmerge : nodes ≤ batch + (∑ j ∈ activeSizes, activeRows j) + ∑ j ∈ candidateSizes, candidateRows j) :
    nodes ≤ r.batchSize + r.records * r.evidenceCount + r.candidates * r.evidenceCount := by
  have hs₁ := Finset.sum_le_sum hra
  have hs₂ := Finset.sum_le_sum hrc
  simp only [Finset.sum_const, nsmul_eq_mul] at hs₁ hs₂
  have h₁ : (∑ j ∈ activeSizes, activeRows j) ≤ r.records * r.evidenceCount :=
    hs₁.trans (Nat.mul_le_mul_right _ ha)
  have h₂ : (∑ j ∈ candidateSizes, candidateRows j) ≤ r.candidates * r.evidenceCount :=
    hs₂.trans (Nat.mul_le_mul_right _ hc)
  exact hmerge.trans (Nat.add_le_add (Nat.add_le_add hb h₁) h₂)

end AFM
