import AFM.Frontier

open scoped BigOperators

noncomputable section

namespace AFM

variable {I W : Type*} [Fintype I] [NormedAddCommGroup W]

/-- Weighted empirical memory at one compatible direction. The conceptual
stack is used only in the certificates; it is not part of retained state. -/
structure MemoryDirection (I W : Type*) where
  (weight conceptual sketch shrinkage : I → ℝ)
  (storedAtAnchor currentWeighted : W)
  (traceCap anchorDrift shieldTransport populationAllowance populationNorm empiricalNorm : ℝ)

namespace MemoryDirection

variable (m : MemoryDirection I W)

def leakedEnergy : ℝ := m.traceCap + ∑ i, m.weight i * m.shrinkage i

def empiricalCertificate : ℝ := Real.sqrt m.leakedEnergy + m.anchorDrift + m.shieldTransport

structure Admissible : Prop where
  weights : ∀ i, 0 ≤ m.weight i
  sketchCertificate : ∀ i, m.conceptual i ≤ m.sketch i + m.shrinkage i
  traceCertificate : (∑ i, m.weight i * m.sketch i) ≤ m.traceCap
  anchorEnergy : ‖m.storedAtAnchor‖ ^ 2 = ∑ i, m.weight i * m.conceptual i
  weightedTransport : ‖m.currentWeighted - m.storedAtAnchor‖ ≤ m.anchorDrift + m.shieldTransport
  domination : m.empiricalNorm ≤ ‖m.currentWeighted‖
  populationDiscrepancy : m.populationNorm ≤ m.empiricalNorm + m.populationAllowance

/-- Whole-behavior norm transport in `thm:memory`, including the explicitly
optional population discrepancy. -/
theorem leakage (h : m.Admissible) :
    m.empiricalNorm ≤ m.empiricalCertificate ∧
      m.populationNorm ≤ m.empiricalCertificate + m.populationAllowance := by
  have hsq := weighted_sketch_energy m.weight m.conceptual m.sketch m.shrinkage m.traceCap
    h.weights h.sketchCertificate h.traceCertificate
  rw [← h.anchorEnergy] at hsq
  change ‖m.storedAtAnchor‖ ^ 2 ≤ m.leakedEnergy at hsq
  have hn : 0 ≤ m.leakedEnergy := (sq_nonneg _).trans hsq
  have hanchor : ‖m.storedAtAnchor‖ ≤ Real.sqrt m.leakedEnergy := by
    apply (sq_le_sq₀ (norm_nonneg _) (Real.sqrt_nonneg _)).mp
    rwa [Real.sq_sqrt hn]
  have htriangle : ‖m.currentWeighted‖ ≤ ‖m.currentWeighted - m.storedAtAnchor‖ + ‖m.storedAtAnchor‖ := by
    simpa only [sub_add_cancel] using norm_add_le (m.currentWeighted - m.storedAtAnchor) m.storedAtAnchor
  have hfinal : m.empiricalNorm ≤ m.empiricalCertificate := by
    unfold empiricalCertificate
    linarith [h.domination, h.weightedTransport]
  exact ⟨hfinal, h.populationDiscrepancy.trans (add_le_add_right hfinal _)⟩

end MemoryDirection

/-- The covariance discrepancy in `cor:population` is an energy error. The
square-root transport remains valid when empirical energy is zero. -/
theorem covariance_to_norm (emp pop err : ℝ) (hemp : 0 ≤ emp) (hpop : 0 ≤ pop)
    (he : 0 ≤ err) (h : pop ^ 2 ≤ emp ^ 2 + err) : pop ≤ emp + Real.sqrt err := by
  have hs := Real.sq_sqrt he
  have ht := mul_nonneg hemp (Real.sqrt_nonneg err)
  apply (sq_le_sq₀ hpop (add_nonneg hemp (Real.sqrt_nonneg err))).mp
  nlinarith only [h, hs, ht]

end AFM
