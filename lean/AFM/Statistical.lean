import AFM.Evidence

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal BigOperators

noncomputable section

namespace AFM

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The nonnegative unit-mean wealth certificate under a declared null. -/
structure Wealth (μ : Measure Ω) where
  filtration : Filtration ℕ ‹MeasurableSpace Ω›
  value : ℕ → Ω → ℝ
  supermartingale : Supermartingale value filtration μ
  nonnegative : 0 ≤ value
  initial : (∫ ω, value 0 ω ∂μ) ≤ 1

/-- Failure events for the global union bound, with charged error budgets. -/
structure ChargedEvent (μ : Measure Ω) where
  bad : Set Ω
  budget : ℝ≥0∞
  certified : μ bad ≤ budget

@[simp] theorem crossing_probability (μ : Measure Ω) [IsFiniteMeasure μ]
    (E : Wealth μ) (α : ℝ) (hα : 0 < α) :
    μ {ω | ∃ n, 1 / α ≤ E.value n ω} ≤ ENNReal.ofReal α := by
  have h := ville_crossing μ E.filtration E.value E.supermartingale E.nonnegative E.initial
    (1 / α) (by positivity)
  simpa only [one_div, inv_inv] using h

/-- Includes outcome, signature and post-certification staleness nulls. A split
uses the signature bound even when the outcome null fails. -/
def crossingEvent (μ : Measure Ω) [IsFiniteMeasure μ] (E : Wealth μ) (α : ℝ) (hα : 0 < α)
    (decision : Set Ω) (hdecision : decision ⊆ {ω | ∃ n, 1 / α ≤ E.value n ω}) : ChargedEvent μ where
  bad := decision
  budget := ENNReal.ofReal α
  certified := (measure_mono hdecision).trans (crossing_probability μ E α hα)

/-- A union of two possible failure events charges both allocations, with no
independence requirement. This also covers separate reference calibration. -/
def ChargedEvent.union {μ : Measure Ω} (a b : ChargedEvent μ) : ChargedEvent μ where
  bad := a.bad ∪ b.bad
  budget := a.budget + b.budget
  certified := (measure_union_le _ _).trans (add_le_add a.certified b.certified)

/-- A centered sequence of increments with an adapted conditional MGF
certificate. `variance` is the variance proxy, not its square root. -/
structure ScoreLaw (μ : Measure Ω) [IsProbabilityMeasure μ] [StandardBorelSpace Ω]
    (variance : ℝ≥0) where
  filtration : Filtration ℕ ‹MeasurableSpace Ω›
  score : ℕ → Ω → ℝ
  adapted : Adapted filtration score
  initial : HasSubgaussianMGF (score 0) variance μ
  conditional : ∀ i, HasCondSubgaussianMGF (filtration i) (filtration.le i) (score (i + 1)) variance μ

namespace ScoreLaw

variable {μ : Measure Ω} [IsProbabilityMeasure μ] [StandardBorelSpace Ω] {v : ℝ≥0}
  (s : ScoreLaw μ v)

def cumulative (n : ℕ) (ω : Ω) : ℝ := ∑ t ∈ Finset.range n, s.score t ω

theorem upper_tail (n : ℕ) (x : ℝ) (hx : 0 ≤ x) :
    μ {ω | x ≤ s.cumulative n ω} ≤ ENNReal.ofReal (Real.exp (- x ^ 2 / (2 * n * (v : ℝ)))) := by
  have h := measure_sum_ge_le_of_HasCondSubgaussianMGF (cY := fun _ ↦ v)
    s.adapted s.initial n (fun i _ ↦ s.conditional i) hx
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul, NNReal.coe_mul, NNReal.coe_natCast] at h
  have h' := ENNReal.ofReal_le_ofReal h
  rw [Measure.real, ENNReal.ofReal_toReal (measure_ne_top _ _), ← mul_assoc] at h'
  exact h'

/-- The uniform risk radius with an arbitrary allocated per-look probability.
At `α_n = 6α/(π²n²)` it is exactly `eq:commit-ucb`. -/
def riskRadius (n : ℕ) (α : ℝ) : ℝ := Real.sqrt (Real.log (1 / α) / (2 * n))

theorem risk_failure_at (s : ScoreLaw μ (1/4)) (n : ℕ) (hn : 0 < n)
    (α : ℝ) (hα : 0 < α) (hα1 : α ≤ 1) :
    μ {ω | (n : ℝ) * riskRadius n α < s.cumulative n ω} ≤ ENNReal.ofReal α := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hlog := Real.log_nonneg ((le_div_iff₀ hα).2 (by simpa using hα1))
  have hr := Real.sq_sqrt (div_nonneg hlog (by positivity : 0 ≤ 2 * (n : ℝ)))
  have hR : 0 ≤ (n : ℝ) * riskRadius n α := by unfold riskRadius; positivity
  have h := s.upper_tail n ((n : ℝ) * riskRadius n α) hR
  have he : Real.exp (- ((n : ℝ) * riskRadius n α) ^ 2 / (2 * n * ((1/4 : ℝ≥0) : ℝ))) = α := by
    unfold riskRadius
    rw [mul_pow, hr]
    change Real.exp (- ((n : ℝ) ^ 2 * (Real.log (1 / α) / (2 * n))) / (2 * n * ((1/4 : ℝ≥0) : ℝ))) = α
    norm_num only [NNReal.coe_div, NNReal.coe_ofNat, NNReal.coe_one]
    have heq : -((n : ℝ) ^ 2 * (Real.log (1 / α) / (2 * n))) / (2 * n * (1 / 4)) =
        -(Real.log (1 / α)) := by field_simp [hn0.ne']; ring
    rw [heq, Real.exp_neg, Real.exp_log (by positivity), one_div, inv_inv]
  rw [he] at h
  have hsubset : {ω | (n : ℝ) * riskRadius n α < s.cumulative n ω} ⊆
      {ω | (n : ℝ) * riskRadius n α ≤ s.cumulative n ω} := by
    intro ω hw
    exact le_of_lt (show (n : ℝ) * riskRadius n α < s.cumulative n ω from hw)
  exact (measure_mono hsubset).trans h

/-- An anytime-average-risk event over all positive counts. The validation
increments are `μ_i - Y_i` in the manuscript. A first crossing at any eligible
count inherits the simultaneous certificate. -/
def riskEvent (s : ScoreLaw μ (1/4)) (α : ℕ → ℝ) (δ : ℝ≥0∞)
    (hα : ∀ n, 0 < α n) (hα1 : ∀ n, α n ≤ 1)
    (hsum : (∑' n, ENNReal.ofReal (α n)) ≤ δ) : ChargedEvent μ where
  bad := ⋃ n : ℕ, {ω | (↑(n + 1) : ℝ) * riskRadius (n + 1) (α n) < s.cumulative (n + 1) ω}
  budget := δ
  certified := lifetime_error_budget μ _ (fun n ↦ ENNReal.ofReal (α n)) δ
    (fun n ↦ risk_failure_at s (n + 1) (Nat.succ_pos _) _ (hα n) (hα1 n)) hsum

theorem first_crossing_correct (s : ScoreLaw μ (1/4)) (α : ℕ → ℝ) (δ : ℝ≥0∞)
    (hα : ∀ n, 0 < α n) (hα1 : ∀ n, α n ≤ 1)
    (hsum : (∑' n, ENNReal.ofReal (α n)) ≤ δ) (ω : Ω)
    (hgood : ω ∉ (riskEvent s α δ hα hα1 hsum).bad) (n : ℕ)
    (empirical conditionalRisk threshold : ℝ)
    (hscore : s.cumulative (n + 1) ω = ↑(n + 1) * (conditionalRisk - empirical))
    (haccept : empirical + riskRadius (n + 1) (α n) ≤ threshold) :
    conditionalRisk ≤ threshold := by
  have h : s.cumulative (n + 1) ω ≤ ↑(n + 1) * riskRadius (n + 1) (α n) := by
    by_contra! h
    exact hgood (Set.mem_iUnion.mpr ⟨n, h⟩)
  rw [hscore] at h
  have h' : (0 : ℝ) < ↑(n + 1 : ℕ) := by positivity
  linarith [(le_of_mul_le_mul_left h h')]

end ScoreLaw

/-- The realized-richness renewal bound uses a crossing of its survival wealth
and therefore also covers a random richness hitting time. -/
def renewalEvent (μ : Measure Ω) [IsFiniteMeasure μ] (E : Wealth μ)
    (noSuccess : ℕ → Set Ω) (richness : ℕ → Ω → ℝ) (x : ℝ)
    (hvalue : ∀ n ω, ω ∈ noSuccess n → E.value n ω = Real.exp (richness n ω)) : ChargedEvent μ where
  bad := {ω | ∃ n, ω ∈ noSuccess n ∧ x ≤ richness n ω}
  budget := ENNReal.ofReal (Real.exp (-x))
  certified := by
    have hb := ville_crossing μ E.filtration E.value E.supermartingale E.nonnegative E.initial
      (Real.exp x) (Real.exp_pos _)
    rw [one_div, ← Real.exp_neg] at hb
    apply (measure_mono ?_).trans hb
    rintro ω ⟨n, hn, hx⟩
    exact ⟨n, (Real.exp_le_exp.mpr hx).trans_eq (hvalue n ω hn).symm⟩

/-- The two-sided failure cost of two information requirements. Each count is
process-specific, and deterministic eligibility is required at evaluation. -/
theorem joint_delay_admission {μ : Measure Ω} (outcome signature : ChargedEvent μ)
    (ω : Ω) (h : ω ∉ (outcome.union signature).bad) : ω ∉ outcome.bad ∧ ω ∉ signature.bad := by
  simpa [ChargedEvent.union] using h

end AFM

namespace AFM

open MeasureTheory
open scoped ENNReal BigOperators

/-- The manuscript's exact Basel spending schedule for validation counts `n+1`. -/
def baselSpend (α : ℝ) (n : ℕ) : ℝ :=
  6 * α / (Real.pi ^ 2 * ((n + 1 : ℕ) : ℝ) ^ 2)

theorem basel_spend_pos (α : ℝ) (hα : 0 < α) (n : ℕ) : 0 < baselSpend α n := by
  unfold baselSpend
  have hpi := Real.pi_pos
  positivity

theorem basel_spend_total (α : ℝ) (hα : 0 < α) :
    (∑' n, ENNReal.ofReal (baselSpend α n)) = ENNReal.ofReal α := by
  let f (n : ℕ) := (1 : ℝ) / (n : ℝ) ^ 2
  have hf : HasSum f (Real.pi ^ 2 / 6) := hasSum_zeta_two
  have hs : Summable (fun n ↦ f (n + 1)) := (summable_nat_add_iff 1).2 hf.summable
  have hsum : (∑' n, f (n + 1)) = Real.pi ^ 2 / 6 := by
    have h := hf.summable.sum_add_tsum_nat_add 1
    rw [hf.tsum_eq] at h
    simpa [f] using h
  have hh : HasSum (baselSpend α) α := by
    have h := (hsum ▸ hs.hasSum).mul_left (6 * α / Real.pi ^ 2)
    have he : (6 * α / Real.pi ^ 2) * (Real.pi ^ 2 / 6) = α := by
      field_simp [Real.pi_ne_zero]
    rw [he] at h
    convert h using 1
    funext n
    unfold baselSpend f
    ring
  rw [← ENNReal.ofReal_tsum_of_nonneg (fun n ↦ (basel_spend_pos α hα n).le) hh.summable,
    hh.tsum_eq]

/-- This is `eq:commit-ucb`'s radius after substituting its Basel allocation. -/
theorem basel_risk_radius (α : ℝ) (n : ℕ) :
    ScoreLaw.riskRadius (n + 1) (baselSpend α n) =
      Real.sqrt (Real.log (Real.pi ^ 2 * ((n + 1 : ℕ) : ℝ) ^ 2 / (6 * α)) / (2 * ↑(n + 1 : ℕ))) := by
  unfold ScoreLaw.riskRadius baselSpend
  rw [one_div_div]

/-- A fixed finite weighted signature family preserves its stability-null
supermartingale property. The process is adapted to the common filtration. -/
def finiteWealthMixture {Ω I : Type*} [MeasurableSpace Ω] [Fintype I] (μ : Measure Ω)
    [IsFiniteMeasure μ] (F : Filtration ℕ ‹MeasurableSpace Ω›) (E : I → ℕ → Ω → ℝ)
    (w : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hunit : (∑ i, w i) = 1)
    (hE : ∀ i, Supermartingale (E i) F μ) (h0 : ∀ i, 0 ≤ E i)
    (hinit : ∀ i, (∫ ω, E i 0 ω ∂μ) ≤ 1) : Wealth μ where
  filtration := F
  value := ∑ i, w i • E i
  supermartingale := by
    classical
    have hs (s : Finset I) : Supermartingale (∑ i ∈ s, w i • E i) F μ := by
      induction s using Finset.induction_on with
      | empty => simpa using (martingale_const F μ (0 : ℝ)).supermartingale
      | insert i s hi ih => rw [Finset.sum_insert hi]; exact ((hE i).smul_nonneg (hw i)).add ih
    exact hs Finset.univ
  nonnegative := by
    intro n ω
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply]
    exact Finset.sum_nonneg (fun i _ ↦ mul_nonneg (hw i) (h0 i n ω))
  initial := by
    simp only [Finset.sum_apply, Pi.smul_apply]
    rw [integral_finset_sum]
    · have hscale : ∀ i, (∫ ω, w i • E i 0 ω ∂μ) = w i * ∫ ω, E i 0 ω ∂μ :=
        fun i ↦ integral_smul (w i) (E i 0)
      simp_rw [hscale]
      calc
        _ ≤ ∑ i, w i * 1 := Finset.sum_le_sum (fun i _ ↦ mul_le_mul_of_nonneg_left (hinit i) (hw i))
        _ = 1 := by simpa using hunit
    · exact fun i _ ↦ ((hE i).integrable 0).smul (w i)

end AFM
