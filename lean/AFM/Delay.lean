import AFM.Statistical

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace AFM

/-- The scaled drift tilt interval is `[1/2, 3/4]`. The exponent gain is at
least `1/4`, with equality at the lower endpoint. -/
theorem tilt_interval_gain (a : ℝ) (ha : a ∈ Set.Icc (1 / 2 : ℝ) (3 / 4)) :
    1 / 4 ≤ 3 * a / 4 - a ^ 2 / 2 := by
  nlinarith only [mul_nonneg (sub_nonneg.mpr ha.1) (show 0 ≤ 1 - a by linarith [ha.2])]

/-- The continuing process pays the full adverse score and history-length
cost `Ω_m(Δ)` from `thm:delay`. `v = σ²`. -/
def delayHistoryCost (m score Δ v : ℝ) : ℝ :=
  (3 * Δ / (4 * v)) * max (-score) 0 + 9 * m * Δ ^ 2 / (32 * v)

def tiltInterval (Δ v : ℝ) : Set ℝ := Set.Icc (Δ / (2 * v)) (3 * Δ / (4 * v))

theorem continuing_tilt_lower_bound (m score Δ v n a : ℝ)
    (hm : 0 ≤ m) (hΔ : 0 < Δ) (hv : 0 < v) (hn : 0 ≤ n) (ha : a ∈ tiltInterval Δ v) :
    -delayHistoryCost m score Δ v + n * Δ ^ 2 / (4 * v) ≤
      a * (score + 3 * n * Δ / 4) - a ^ 2 * v * (m + n) / 2 := by
  have hlo : Δ / (2 * v) ≤ a := ha.1
  have hhi : a ≤ 3 * Δ / (4 * v) := ha.2
  have h0 : 0 ≤ a := (by positivity : 0 ≤ Δ / (2 * v)).trans hlo
  have h1 : (1 / 2 : ℝ) ≤ a * v / Δ := by
    apply (le_div_iff₀ hΔ).2
    have h := mul_le_mul_of_nonneg_right hlo hv.le
    field_simp [hv.ne'] at h
    linarith
  have h2 : a * v / Δ ≤ (3 / 4 : ℝ) := by
    apply (div_le_iff₀ hΔ).2
    have h := mul_le_mul_of_nonneg_right hhi hv.le
    field_simp [hv.ne'] at h
    linarith
  have hgain := tilt_interval_gain (a * v / Δ) ⟨h1, h2⟩
  have hscale := mul_le_mul_of_nonneg_right hgain (by positivity : 0 ≤ Δ ^ 2 / v)
  have hnew : Δ ^ 2 / (4 * v) ≤ 3 * a * Δ / 4 - a ^ 2 * v / 2 := by
    field_simp [hΔ.ne', hv.ne'] at hscale ⊢
    nlinarith only [hscale]
  have hhist : -(3 * Δ / (4 * v) * max (-score) 0) ≤ a * score := by
    have hleft := mul_le_mul_of_nonneg_left (le_max_left (-score) 0) h0
    have hright := mul_le_mul_of_nonneg_right hhi (le_max_right (-score) 0)
    linarith
  have hsq := pow_le_pow_left₀ h0 hhi 2
  have hpen := mul_le_mul_of_nonneg_right hsq (show 0 ≤ v * m / 2 by positivity)
  have hpen' : a ^ 2 * v * m / 2 ≤ 9 * m * Δ ^ 2 / (32 * v) := by
    have heq : (3 * Δ / (4 * v)) ^ 2 * (v * m / 2) = 9 * m * Δ ^ 2 / (32 * v) := by
      field_simp [hv.ne']
      ring
    rw [heq] at hpen
    linarith
  have hnew' := mul_le_mul_of_nonneg_left hnew hn
  unfold delayHistoryCost
  have heq : n * (Δ ^ 2 / (4 * v)) = n * Δ ^ 2 / (4 * v) := by ring
  rw [heq] at hnew'
  nlinarith only [hhist, hpen', hnew']

/-- A continuing evidence process from a given observed history. The supplied
noise wealth is the exponential of the centered post-change score under the
conditional law for that history. -/
structure DelayCase {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) where
  (m score drift variance : ℝ)
  previousCount : 0 ≤ m
  positiveDrift : 0 < drift
  positiveVariance : 0 < variance
  centered : ℕ → Ω → ℝ
  scoreFuture : ℕ → Ω → ℝ
  noiseWealth : Wealth μ
  noiseExpression : ∀ (n : ℕ) ω, noiseWealth.value n ω = Real.exp
    (- (drift / (4 * variance)) * centered n ω - n * drift ^ 2 / (32 * variance))
  scoreBound : ∀ (n : ℕ) ω, score + (n : ℝ) * drift + centered n ω ≤ scoreFuture n ω
  mixtureMass : ℝ
  massPositive : 0 < mixtureMass
  wealth : ℕ → Ω → ℝ
  integralLower : ∀ (n : ℕ) ω exponent,
    (∀ a ∈ tiltInterval drift variance,
      exponent ≤ a * scoreFuture n ω - a ^ 2 * variance * (m + n) / 2) →
    mixtureMass * Real.exp exponent ≤ wealth n ω

namespace DelayCase

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsFiniteMeasure μ]
  (c : DelayCase μ)

/-- One-sided uniform deviation event for the continuing statistic at all
counts at least `N`. This is the probability term in `eq:delay`. -/
def lateNoiseEvent (N : ℕ) : ChargedEvent μ where
  bad := {ω | ∃ n ≥ N, c.centered n ω < -(n : ℝ) * c.drift / 4}
  budget := ENNReal.ofReal (Real.exp (-(N : ℝ) * c.drift ^ 2 / (32 * c.variance)))
  certified := by
    let b := Real.exp ((N : ℝ) * c.drift ^ 2 / (32 * c.variance))
    have hb := ville_crossing μ c.noiseWealth.filtration _ c.noiseWealth.supermartingale
      c.noiseWealth.nonnegative c.noiseWealth.initial b (Real.exp_pos _)
    have hv := c.positiveVariance
    have hd := c.positiveDrift
    have hs : {ω | ∃ n ≥ N, c.centered n ω < -(n : ℝ) * c.drift / 4}
        ⊆ {ω | ∃ n, b ≤ c.noiseWealth.value n ω} := by
      rintro ω ⟨n, hn, hbad⟩
      refine ⟨n, ?_⟩
      rw [c.noiseExpression, Real.exp_le_exp]
      have hcoef : -(c.drift / (4 * c.variance)) < 0 :=
        neg_lt_zero.mpr (div_pos hd (by positivity))
      have h := mul_lt_mul_of_neg_left hbad hcoef
      have he : -(c.drift / (4 * c.variance)) * (-(n : ℝ) * c.drift / 4) =
          (n : ℝ) * c.drift ^ 2 / (16 * c.variance) := by field_simp [hv.ne']; ring
      rw [he] at h
      have hn' : (N : ℝ) ≤ n := by exact_mod_cast hn
      have hz := mul_le_mul_of_nonneg_right hn' (show 0 ≤ c.drift ^ 2 / (32 * c.variance) by positivity)
      change (N : ℝ) * c.drift ^ 2 / (32 * c.variance) ≤ _
      calc
        _ = (N : ℝ) * (c.drift ^ 2 / (32 * c.variance)) := by ring
        _ ≤ (n : ℝ) * (c.drift ^ 2 / (32 * c.variance)) := hz
        _ = (n : ℝ) * c.drift ^ 2 / (16 * c.variance) - n * c.drift ^ 2 / (32 * c.variance) := by ring
        _ ≤ _ := sub_le_sub_right h.le _
    have h := (measure_mono hs).trans hb
    simpa [b, one_div, Real.exp_neg, neg_mul, neg_div] using h

/-- On the good event, the lower bound holds at every later count, so both a
first crossing and persistence of the evidence threshold are available. -/
theorem late_wealth (N : ℕ) (ω : Ω) (hgood : ω ∉ (c.lateNoiseEvent N).bad) (n : ℕ) (hn : N ≤ n) :
    c.mixtureMass * Real.exp (-delayHistoryCost c.m c.score c.drift c.variance +
      n * c.drift ^ 2 / (4 * c.variance)) ≤ c.wealth n ω := by
  have hnoise : -(n : ℝ) * c.drift / 4 ≤ c.centered n ω := by
    by_contra! h
    exact hgood ⟨n, hn, h⟩
  have hscore : c.score + 3 * (n : ℝ) * c.drift / 4 ≤ c.scoreFuture n ω := by
    nlinarith only [c.scoreBound n ω, hnoise]
  apply c.integralLower
  intro a ha
  have htilt := continuing_tilt_lower_bound c.m c.score c.drift c.variance n a
    c.previousCount c.positiveDrift c.positiveVariance (by positivity) ha
  have hpos : 0 ≤ a := (show 0 ≤ c.drift / (2 * c.variance) from
    div_nonneg c.positiveDrift.le (mul_nonneg (by norm_num) c.positiveVariance.le)).trans ha.1
  linarith [mul_le_mul_of_nonneg_left hscore hpos]

end DelayCase
end AFM

namespace AFM

open MeasureTheory
open scoped ENNReal

/-- The explicit observation budget from `eq:delay`, with `C = 32` and
`v = σ²`. Natural ceiling only increases the sufficient count. -/
def delayCount (α β mass history Δ v : ℝ) : ℕ :=
  ⌈32 * v / Δ ^ 2 * (Real.log (1 / α) + Real.log (1 / β) + Real.log (1 / mass) + history + 1)⌉₊

theorem delay_count_suffices (α β mass history Δ v : ℝ)
    (hα : α ∈ Set.Ioc (0 : ℝ) 1) (hβ : β ∈ Set.Ioc (0 : ℝ) 1)
    (hmass : mass ∈ Set.Ioc (0 : ℝ) 1) (hhistory : 0 ≤ history)
    (hΔ : 0 < Δ) (hv : 0 < v) :
    let N := delayCount α β mass history Δ v
    Real.exp (-(N : ℝ) * Δ ^ 2 / (32 * v)) ≤ β ∧
      1 / α ≤ mass * Real.exp (-history + N * Δ ^ 2 / (4 * v)) := by
  let n := delayCount α β mass history Δ v
  let A := Real.log (1 / α)
  let B := Real.log (1 / β)
  let M := Real.log (1 / mass)
  have halpha : 0 < α := hα.1
  have hbeta : 0 < β := hβ.1
  have hmass0 : 0 < mass := hmass.1
  have ha : 0 ≤ A := Real.log_nonneg ((le_div_iff₀ halpha).2 (by simpa using hα.2))
  have hb : 0 ≤ B := Real.log_nonneg ((le_div_iff₀ hbeta).2 (by simpa using hβ.2))
  have hm : 0 ≤ M := Real.log_nonneg ((le_div_iff₀ hmass0).2 (by simpa using hmass.2))
  have hceil : 32 * v / Δ ^ 2 * (A + B + M + history + 1) ≤ (n : ℝ) := Nat.le_ceil _
  have hmul := mul_le_mul_of_nonneg_right hceil (show 0 ≤ Δ ^ 2 / (32 * v) by positivity)
  have he : 32 * v / Δ ^ 2 * (A + B + M + history + 1) * (Δ ^ 2 / (32 * v)) =
      A + B + M + history + 1 := by field_simp
  rw [he] at hmul
  have hn₁ : B ≤ (n : ℝ) * Δ ^ 2 / (32 * v) := by
    rw [mul_div_assoc]
    linarith
  have hn₂ : A + M ≤ -history + (n : ℝ) * Δ ^ 2 / (4 * v) := by
    have hEq : (n : ℝ) * Δ ^ 2 / (4 * v) = 8 * ((n : ℝ) * (Δ ^ 2 / (32 * v))) := by ring
    linarith
  constructor
  · change Real.exp (-(n : ℝ) * Δ ^ 2 / (32 * v)) ≤ β
    have hexp : Real.exp (-B) = β := by
      dsimp [B]
      rw [Real.exp_neg, Real.exp_log (by positivity), one_div, inv_inv]
    rw [← hexp]
    apply Real.exp_le_exp.mpr
    calc
      _ = -((n : ℝ) * Δ ^ 2 / (32 * v)) := by ring
      _ ≤ _ := neg_le_neg hn₁
  · change 1 / α ≤ mass * Real.exp (-history + (n : ℝ) * Δ ^ 2 / (4 * v))
    have hexp : mass * Real.exp (A + M) = 1 / α := by
      dsimp [A, M]
      rw [Real.exp_add, Real.exp_log (by positivity), Real.exp_log (by positivity)]
      field_simp
    rw [← hexp]
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hn₂) hmass0.le

end AFM
