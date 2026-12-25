import AFM.Delay
import AFM.Hedge
import AFM.Renewal

open MeasureTheory
open scoped ENNReal NNReal BigOperators

noncomputable section

namespace AFM

variable {Ω : Type*} [MeasurableSpace Ω]

/-- Eight disjoint accounting channels. Every channel uses its own lifetime
index for consecutive allocations or restarts. -/
inductive ErrorChannel where
  | commit | stale | outcome | signature | delay | allocation | renewal | calibrationOrPopulation
  deriving DecidableEq, Fintype

structure CommitCheck (μ : Measure Ω) [IsProbabilityMeasure μ] [StandardBorelSpace Ω] where
  noise : ScoreLaw μ (1/4)
  spend : ℕ → ℝ
  budget : ℝ≥0∞
  spendPos : ∀ n, 0 < spend n
  spendUnit : ∀ n, spend n ≤ 1
  spendBound : (∑' n, ENNReal.ofReal (spend n)) ≤ budget
  (empirical trueAverage : ℕ → Ω → ℝ)
  scoreIdentity : ∀ n ω, noise.cumulative (n + 1) ω =
    ↑(n + 1) * (trueAverage n ω - empirical n ω)
  threshold : ℝ
  (activationGap : ℕ → Ω → ℝ)
  activationCap : ℝ
  commit : ℕ → Ω → Prop
  checkedRisk : ∀ n ω, commit n ω → empirical n ω + ScoreLaw.riskRadius (n + 1) (spend n) ≤ threshold
  checkedActivation : ∀ n ω, commit n ω → activationGap n ω ≤ activationCap

structure DecisionCheck (μ : Measure Ω) where
  process : Wealth μ
  α : ℝ
  positive : 0 < α
  decision : Set Ω
  requiresCrossing : decision ⊆ {ω | ∃ n, 1 / α ≤ process.value n ω}

structure DelayCheck (μ : Measure Ω) where
  caseData : DelayCase μ
  count : ℕ
  threshold : ℝ
  thresholdAtCount : threshold ≤ caseData.mixtureMass * Real.exp
    (-delayHistoryCost caseData.m caseData.score caseData.drift caseData.variance +
      count * caseData.drift ^ 2 / (4 * caseData.variance))

structure HedgeCheck (μ : Measure Ω) [IsProbabilityMeasure μ] [StandardBorelSpace Ω] where
  expertCount : ℕ
  (T : ℕ)
  positiveHorizon : 0 < T
  (η α : ℝ)
  learningRatePositive : 0 < η
  errorPositive : 0 < α
  errorUnit : α ≤ 1
  sampleNoise : ScoreLaw μ (1/4)
  loss : Ω → ℕ → Fin (expertCount + 1) → ℝ
  sampled : ℕ → Ω → Fin (expertCount + 1)
  lossInUnit : ∀ ω t p, loss ω t p ∈ Set.Icc (0 : ℝ) 1
  conditionalMeanIdentity : ∀ ω, sampleNoise.cumulative T ω =
    ∑ t ∈ Finset.range T, (loss ω t (sampled t ω) - hedgeMean (loss ω) η t)
  mixBound : ∀ ω t, t < T → hedgePartition (loss ω) η (t + 1) / hedgePartition (loss ω) η t ≤
    Real.exp (-η * hedgeMean (loss ω) η t + η ^ 2 / 8)

structure RenewalCheck (μ : Measure Ω) where
  survival : Wealth μ
  noSuccess : ℕ → Set Ω
  richness : ℕ → Ω → ℝ
  threshold : ℝ
  identity : ∀ n ω, ω ∈ noSuccess n → survival.value n ω = Real.exp (richness n ω)

/-- The active statistical checks, indexed by lifetime allocation. Optional
channels can be represented by an empty decision event. The final field
covers externally certified calibration/population/refresh events. -/
structure StatisticalProtocol (μ : Measure Ω) [IsProbabilityMeasure μ] [StandardBorelSpace Ω] where
  commit : ℕ → CommitCheck μ
  stale : ℕ → DecisionCheck μ
  outcome : ℕ → DecisionCheck μ
  signature : ℕ → DecisionCheck μ
  delay : ℕ → DelayCheck μ
  allocation : ℕ → HedgeCheck μ
  renewal : ℕ → RenewalCheck μ
  calibrationOrPopulation : ℕ → ChargedEvent μ

namespace StatisticalProtocol

variable {μ : Measure Ω} [IsProbabilityMeasure μ] [StandardBorelSpace Ω] (q : StatisticalProtocol μ)

def event : ErrorChannel × ℕ → ChargedEvent μ
  | (.commit, i) =>
    let c := q.commit i
    c.noise.riskEvent c.spend c.budget c.spendPos c.spendUnit c.spendBound
  | (.stale, i) =>
    let c := q.stale i
    crossingEvent μ c.process c.α c.positive c.decision c.requiresCrossing
  | (.outcome, i) =>
    let c := q.outcome i
    crossingEvent μ c.process c.α c.positive c.decision c.requiresCrossing
  | (.signature, i) =>
    let c := q.signature i
    crossingEvent μ c.process c.α c.positive c.decision c.requiresCrossing
  | (.delay, i) => (q.delay i).caseData.lateNoiseEvent (q.delay i).count
  | (.allocation, i) =>
    let c := q.allocation i
    hedgeSamplingEvent c.sampleNoise c.T c.positiveHorizon c.α c.errorPositive c.errorUnit
  | (.renewal, i) =>
    let c := q.renewal i
    renewalEvent μ c.survival c.noSuccess c.richness c.threshold c.identity
  | (.calibrationOrPopulation, i) => q.calibrationOrPopulation i

def Good (ω : Ω) : Prop := ∀ j, ω ∉ (q.event j).bad

structure Conclusions (ω : Ω) : Prop where
  (commit : ∀ i n, (q.commit i).commit n ω →
    (q.commit i).trueAverage n ω ≤ (q.commit i).threshold ∧
      (q.commit i).activationGap n ω ≤ (q.commit i).activationCap)
  (stale : ∀ i, ω ∉ (q.stale i).decision)
  (outcome : ∀ i, ω ∉ (q.outcome i).decision)
  (signature : ∀ i, ω ∉ (q.signature i).decision)
  (delay : ∀ i n, (q.delay i).count ≤ n → (q.delay i).threshold ≤ (q.delay i).caseData.wealth n ω)
  (allocation : ∀ i p,
    let a := q.allocation i
    (∑ t ∈ Finset.range a.T, a.loss ω t (a.sampled t ω)) ≤
      (∑ t ∈ Finset.range a.T, a.loss ω t p) + Real.log (a.expertCount + 1) / a.η +
      a.η * a.T / 8 + a.T * ScoreLaw.riskRadius a.T a.α)
  (renewal : ∀ i n, (q.renewal i).threshold ≤ (q.renewal i).richness n ω →
    ω ∉ (q.renewal i).noSuccess n)
  (calibrationOrPopulation : ∀ i, ω ∉ (q.calibrationOrPopulation i).bad)

theorem onGood (ω : Ω) (h : q.Good ω) : q.Conclusions ω := by
  refine ⟨?_, fun i ↦ h (.stale, i), fun i ↦ h (.outcome, i), fun i ↦ h (.signature, i),
    ?_, ?_, ?_, fun i ↦ h (.calibrationOrPopulation, i)⟩
  · intro i n haccept
    let c := q.commit i
    exact ⟨c.noise.first_crossing_correct c.spend c.budget c.spendPos c.spendUnit
      c.spendBound ω (h (.commit, i)) n _ _ _ (c.scoreIdentity n ω) (c.checkedRisk n ω haccept),
      c.checkedActivation n ω haccept⟩
  · intro i n hn
    let c := q.delay i
    have hl := c.caseData.late_wealth c.count ω (h (.delay, i)) n hn
    have hm : (c.count : ℝ) ≤ n := by exact_mod_cast hn
    apply c.thresholdAtCount.trans ((mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_)
      c.caseData.massPositive.le).trans hl)
    have hp : 0 ≤ c.caseData.drift ^ 2 / (4 * c.caseData.variance) :=
      div_nonneg (sq_nonneg _) (mul_nonneg (by norm_num) c.caseData.positiveVariance.le)
    apply add_le_add_left
    simpa only [mul_div_assoc] using mul_le_mul_of_nonneg_right hm hp
  · intro i p
    let c := q.allocation i
    have hn : c.sampleNoise.cumulative c.T ω ≤ c.T * ScoreLaw.riskRadius c.T c.α := by
      by_contra! hlt
      exact h (.allocation, i) hlt
    rw [c.conditionalMeanIdentity] at hn
    simpa [c] using hedge_on_good_event (c.loss ω) c.sampled c.η _ c.T
      c.learningRatePositive (c.mixBound ω) ω hn p
  · intro i n hn hs
    exact h (.renewal, i) ⟨n, hs, hn⟩

theorem joint_bound (δ : ℝ≥0∞) (hδ : (∑' j, (q.event j).budget) ≤ δ) :
    μ {ω | ¬q.Conclusions ω} ≤ δ := by
  have h : {ω | ¬q.Conclusions ω} ⊆ ⋃ j, (q.event j).bad := by
    intro ω hω
    by_contra! hb
    apply hω
    exact q.onGood ω (fun j hj ↦ hb (Set.mem_iUnion.mpr ⟨j, hj⟩))
  exact (measure_mono h).trans (lifetime_error_budget μ _ _ δ (fun j ↦ (q.event j).certified) hδ)

end StatisticalProtocol
end AFM
