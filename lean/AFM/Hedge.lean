import AFM.Statistical

open MeasureTheory
open scoped ENNReal NNReal BigOperators

noncomputable section

namespace AFM

variable {Expert : Type*} [Fintype Expert] [Nonempty Expert]

/-- The uniform-start exponential-weights partition function. -/
def hedgePartition (loss : ℕ → Expert → ℝ) (η : ℝ) (t : ℕ) : ℝ :=
  ∑ p, Real.exp (-η * ∑ i ∈ Finset.range t, loss i p)

/-- Predictable loss for one nonanticipating expert round. -/
def hedgeMean (loss : ℕ → Expert → ℝ) (η : ℝ) (t : ℕ) : ℝ :=
  ∑ p, Real.exp (-η * ∑ i ∈ Finset.range t, loss i p) / hedgePartition loss η t * loss t p

theorem hedge_partition_pos (loss : ℕ → Expert → ℝ) (η : ℝ) (t : ℕ) :
    0 < hedgePartition loss η t := by
  unfold hedgePartition
  exact Finset.sum_pos (fun p _ ↦ Real.exp_pos _) Finset.univ_nonempty

/-- Deterministic potential half of `thm:hedge` for the composite bounded expert
loss. `hone` is the one-round range-one Hoeffding MGF inequality for the
current exponential-weights distribution. -/
theorem hedge_potential (loss : ℕ → Expert → ℝ) (η : ℝ) (T : ℕ) (hη : 0 < η)
    (hone : ∀ t < T, hedgePartition loss η (t + 1) / hedgePartition loss η t ≤
      Real.exp (-η * hedgeMean loss η t + η ^ 2 / 8)) (p : Expert) :
    (∑ t ∈ Finset.range T, hedgeMean loss η t) ≤
      (∑ t ∈ Finset.range T, loss t p) + Real.log (Fintype.card Expert) / η + η * T / 8 := by
  let P := hedgePartition loss η
  let L (n : ℕ) := Real.log (P n)
  have hp := hedge_partition_pos loss η
  have hupper : (∑ t ∈ Finset.range T, (L (t + 1) - L t)) ≤
      ∑ t ∈ Finset.range T, (-η * hedgeMean loss η t + η ^ 2 / 8) := by
    apply Finset.sum_le_sum
    intro t ht
    have hl := Real.log_le_log (div_pos (hp _) (hp _)) (hone t (Finset.mem_range.mp ht))
    rwa [Real.log_div (hp _).ne' (hp _).ne', Real.log_exp] at hl
  rw [Finset.sum_range_sub L, Finset.sum_add_distrib, ← Finset.mul_sum] at hupper
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at hupper
  have hterm : Real.exp (-η * ∑ t ∈ Finset.range T, loss t p) ≤ P T :=
    Finset.single_le_sum (fun q _ ↦ (Real.exp_pos (-η * ∑ t ∈ Finset.range T, loss t q)).le)
      (Finset.mem_univ p)
  have hlower : -η * (∑ t ∈ Finset.range T, loss t p) ≤ L T := by
    have h := Real.log_le_log (Real.exp_pos _) hterm
    rwa [Real.log_exp] at h
  have hzero : L 0 = Real.log (Fintype.card Expert) := by simp [L, P, hedgePartition]
  rw [hzero] at hupper
  apply le_of_mul_le_mul_left _ hη
  have heq : η * (Real.log (Fintype.card Expert) / η) = Real.log (Fintype.card Expert) := by
    field_simp
  nlinarith only [hupper, hlower, heq]

/-- Sampled expert regret above the predictable potential is charged to a
range-one centered-score tail. The same event covers every fixed expert. -/
theorem hedge_on_good_event {Ω : Type*} [MeasurableSpace Ω]
    (loss : ℕ → Expert → ℝ) (selected : ℕ → Ω → Expert) (η x : ℝ) (T : ℕ)
    (hη : 0 < η) (hone : ∀ t < T, hedgePartition loss η (t + 1) / hedgePartition loss η t ≤
      Real.exp (-η * hedgeMean loss η t + η ^ 2 / 8))
    (ω : Ω) (hnoise : (∑ t ∈ Finset.range T, (loss t (selected t ω) - hedgeMean loss η t)) ≤ x) :
    ∀ p : Expert, (∑ t ∈ Finset.range T, loss t (selected t ω)) ≤
      (∑ t ∈ Finset.range T, loss t p) + Real.log (Fintype.card Expert) / η + η * T / 8 + x := by
  intro p
  rw [Finset.sum_sub_distrib] at hnoise
  linarith [hedge_potential loss η T hη hone p]

/-- A fixed-horizon range-one tail contributes the stated square-root overhead
when the declared variance proxy is `1/4`. -/
def hedgeSamplingEvent {Ω : Type*} [MeasurableSpace Ω] [StandardBorelSpace Ω]
    {μ : Measure Ω} [IsProbabilityMeasure μ] (noise : ScoreLaw μ (1/4))
    (T : ℕ) (hT : 0 < T) (α : ℝ) (hα : 0 < α) (hα1 : α ≤ 1) : ChargedEvent μ where
  bad := {ω | (T : ℝ) * ScoreLaw.riskRadius T α < noise.cumulative T ω}
  budget := ENNReal.ofReal α
  certified := ScoreLaw.risk_failure_at noise T hT α hα hα1

/-- The finite-precision-independent arithmetic of the stated Hedge constants. -/
theorem hedge_constants (logP T : ℝ) (hp : 0 < logP) (hT : 0 < T) :
    let η := Real.sqrt (8 * logP / T)
    logP / η + η * T / 8 = Real.sqrt (T * logP / 2) := by
  let η := Real.sqrt (8 * logP / T)
  have hη : 0 < η := Real.sqrt_pos.mpr (by positivity)
  have hs : η ^ 2 = 8 * logP / T := Real.sq_sqrt (by positivity)
  have hmul := (eq_div_iff hT.ne').mp hs
  have heq : logP / η = η * T / 8 := by
    apply (div_eq_iff hη.ne').mpr
    nlinarith only [hmul]
  change logP / η + η * T / 8 = _
  rw [heq]
  apply (sq_eq_sq₀ (by positivity) (Real.sqrt_nonneg _)).mp
  rw [Real.sq_sqrt (by positivity)]
  have hmul' := congrArg (fun z : ℝ ↦ z * T) hmul
  nlinarith only [hmul']

end AFM
