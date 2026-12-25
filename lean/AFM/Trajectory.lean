import AFM.Assimilation
import AFM.Retention
import AFM.Regret

open scoped BigOperators

noncomputable section

namespace AFM

/-- The two legs of the protected behavior update, internal and external. -/
structure BehaviorRound (W : Type*) where
  (before base after tangent : W)
  (mismatchBefore mismatchBase mismatchAfter : W)
  (leakage curvature size budget shieldCharge routeShieldCharge routeSlope routeCurvature : ℝ)

namespace BehaviorRound

variable {W : Type*} [NormedAddCommGroup W] (d : BehaviorRound W)

structure Certified : Prop where
  linear : ‖d.tangent‖ ≤ d.leakage * d.size
  remainder : ‖d.base - d.before - d.tangent‖ ≤ d.curvature * d.size ^ 2 / 2
  chargeBudget : charge d.leakage d.curvature d.size ≤ d.budget
  shield : ‖d.after - d.base‖ ≤ d.shieldCharge
  route : ‖d.mismatchBase - d.mismatchBefore‖ ≤ charge d.routeSlope d.routeCurvature d.size
  routeShield : ‖d.mismatchAfter - d.mismatchBase‖ ≤ d.routeShieldCharge

structure Guarantee : Prop where
  fixedShield : ‖d.base - d.before‖ ≤ d.budget
  deployed : ‖d.after - d.before‖ ≤ d.budget + d.shieldCharge
  external : ‖(d.after + d.mismatchAfter) - (d.before + d.mismatchBefore)‖ ≤
    d.budget + d.shieldCharge + d.routeShieldCharge + charge d.routeSlope d.routeCurvature d.size

theorem bounded (h : d.Certified) : d.Guarantee := by
  have hbase := one_step_retention _ _ _ _ _ _ _ h.linear h.remainder h.chargeBudget
  refine ⟨hbase, joint_retention _ _ _ _ _ hbase h.shield, ?_⟩
  have he := external_retention _ _ _ _ _ _ _ _ _ _ _ _ hbase h.shield h.route h.routeShield
  unfold charge
  linarith

end BehaviorRound

/-- Actual ordinary and projected endpoints in the normalized mode. -/
structure NormalizedRound (V : Type*) [NormedAddCommGroup V] [InnerProductSpace ℝ V] where
  loss : V → ℝ
  (point gradient : V)
  (availability compatible : OrthogonalProjector V)
  (α L η acceptedFraction leakage curvature : ℝ)

namespace NormalizedRound

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (d : NormalizedRound V)

def ordinaryDelta : V := (-d.α) • d.availability.toLinearMap d.gradient

def reference : V := (-d.α) • d.compatible.toLinearMap d.gradient

def baseDelta : V := (-(d.acceptedFraction * d.α)) • d.compatible.toLinearMap d.gradient

def Δ₀ : ℝ := d.loss d.point - d.loss (d.point + d.ordinaryDelta)

def Δbase : ℝ := d.loss d.point - d.loss (d.point + d.baseDelta)

def κ : ℝ := ‖d.compatible.toLinearMap d.gradient‖ ^ 2 / ‖d.availability.toLinearMap d.gradient‖ ^ 2

def budget : ℝ := d.η * charge d.leakage d.curvature ‖d.reference‖

structure Certified : Prop where
  α_pos : 0 < d.α
  L_nonneg : 0 ≤ d.L
  αL : d.α * d.L ≤ 1
  η_unit : d.η ∈ Set.Icc (0 : ℝ) 1
  backtrack : d.η ≤ d.acceptedFraction
  fraction_cap : d.acceptedFraction ≤ 1
  nest : ∀ x, d.compatible.toLinearMap (d.availability.toLinearMap x) = d.compatible.toLinearMap x
  ordinaryModel : TaylorAt d.loss d.point d.gradient d.L d.ordinaryDelta
  projectedModel : TaylorAt d.loss d.point d.gradient d.L d.baseDelta
  ordinaryProgress : 0 < d.Δ₀
  curvature_nonneg : 0 ≤ d.curvature
  acceptedCharge : charge d.leakage d.curvature ‖d.baseDelta‖ ≤ d.budget

structure Guarantee : Prop where
  referenceIsProjection : d.compatible.toLinearMap d.ordinaryDelta = d.reference
  admissible : charge d.leakage d.curvature ‖d.baseDelta‖ ≤ d.budget
  fullAtOne : d.η = 1 → d.baseDelta = d.reference
  maxFraction : ∃ f ∈ Set.Icc (0 : ℝ) 1,
    charge d.leakage d.curvature (f * ‖d.reference‖) ≤ d.budget ∧
      (∀ a ∈ Set.Icc (0 : ℝ) 1, charge d.leakage d.curvature (a * ‖d.reference‖) ≤ d.budget → a ≤ f) ∧
      d.η ≤ f ∧ (d.η = 1 → f = 1)
  halfSlope : ‖d.baseDelta‖ * ‖d.compatible.toLinearMap d.gradient‖ / 2 ≤ d.Δbase
  κ_unit : d.κ ∈ Set.Icc (0 : ℝ) 1
  persistent : d.acceptedFraction * d.κ * ((1 - d.α * d.L * d.acceptedFraction / 2) / (1 + d.α * d.L / 2))
    ≤ d.Δbase / d.Δ₀
  coarse : d.η * d.κ / 3 ≤ d.Δbase / d.Δ₀

theorem estimates (h : d.Certified) : d.Guarantee := by
  have hf0 : 0 ≤ d.acceptedFraction := h.η_unit.1.trans h.backtrack
  have ha0 : 0 ≤ d.acceptedFraction * d.α := mul_nonneg hf0 h.α_pos.le
  have haL : (d.acceptedFraction * d.α) * d.L ≤ 1 := by
    rw [mul_assoc]
    exact (mul_le_of_le_one_left (mul_nonneg h.α_pos.le h.L_nonneg) h.fraction_cap).trans h.αL
  obtain ⟨hk, hratio, hm, hl⟩ := normalized_assimilation d.loss d.point d.gradient
    d.availability d.compatible d.α d.L d.η d.acceptedFraction h.α_pos h.L_nonneg h.αL h.η_unit.1
    h.backtrack h.fraction_cap h.nest h.ordinaryModel h.projectedModel h.ordinaryProgress
  have hfull (he : d.η = 1) : d.baseDelta = d.reference := by
    have hf : d.acceptedFraction = 1 := le_antisymm h.fraction_cap (he ▸ h.backtrack)
    simp [baseDelta, reference, hf]
  exact ⟨projected_reference _ _ _ _ h.nest, h.acceptedCharge, hfull,
    normalizedPath_exists _ _ _ _ h.curvature_nonneg h.η_unit,
    half_slope_descent _ _ _ _ _ _ ha0 haL h.projectedModel, hk, hratio, hl.trans (hm.trans hratio)⟩

end NormalizedRound

/-- Along a reindexed active record interval, exact restoration preserves the
initial behavior, and error allowances accumulate additively. -/
theorem active_interval_guarantee {W : Type*} [NormedAddCommGroup W]
    (behavior : ℕ → W) (snapshot : W) (cost : ℕ → ℝ) (N : ℕ) (activation : ℝ)
    (hact : ‖behavior 0 - snapshot‖ ≤ activation)
    (hcost : ∀ t < N, ‖behavior (t + 1) - behavior t‖ ≤ cost t) :
    ‖behavior N - snapshot‖ ≤ activation + ∑ t ∈ Finset.range N, cost t :=
  joint_retention _ _ _ _ _ hact (interval_retention behavior cost N hcost)

/-- Infinite-tail form of projected stationarity, expressed by arbitrarily
small projected norms arbitrarily late. Partial sums of movement are unbounded
after each finite prefix, while variation has a uniform partial-sum bound. -/
theorem movement_liminf_zero (pre post size projectedNorm : ℕ → ℝ) (lower variationBound : ℝ)
    (hlower : ∀ N, lower ≤ pre N)
    (hstep : ∀ t, size t * projectedNorm t / 2 ≤ pre t - post t)
    (hsize : ∀ t, 0 ≤ size t) (hnorm : ∀ t, 0 ≤ projectedNorm t)
    (hvar : ∀ N, (∑ t ∈ Finset.range N, max (pre (t + 1) - post t) 0) ≤ variationBound)
    (hmovement : ∀ start : ℕ, ∀ B : ℝ, ∃ N,
      B < ∑ t ∈ Finset.range N, size (start + t)) :
    ∀ δ > 0, ∀ start : ℕ, ∃ t ≥ start, projectedNorm t < δ := by
  intro δ hδ start
  by_contra! hfloor
  let C := 2 * (pre 0 - lower + variationBound)
  obtain ⟨N, hN⟩ := hmovement start (C / δ)
  have hf := movement_cost_lower (fun t ↦ size (start + t)) (fun t ↦ projectedNorm (start + t)) δ N
    (fun t _ ↦ hsize (start + t)) (fun t _ ↦ hfloor (start + t) (by omega))
  have hstation := projected_stationarity pre post size projectedNorm lower (start + N)
    (hlower _) (fun t _ ↦ hstep t)
  have htail : (∑ t ∈ Finset.range N, size (start + t) * projectedNorm (start + t)) ≤ C := by
    have hsum : (∑ t ∈ Finset.range (start + N), size t * projectedNorm t) ≤ C := by
      dsimp [C]
      linarith [hvar (start + N)]
    rw [Finset.sum_range_add] at hsum
    exact (le_add_of_nonneg_left (Finset.sum_nonneg (fun t _ ↦ mul_nonneg (hsize t) (hnorm t)))).trans hsum
  have hm := (div_lt_iff₀ hδ).mp hN
  linarith [hf.trans htail]

/-- The unavoidable compatibility cost for retention-feasible decisions. -/
theorem compatibility_cost {V : Type*} (loss : ℕ → V → ℝ) (x best feasibleBest : ℕ → V)
    (N : ℕ) (hmin : ∀ t < N, loss t (feasibleBest t) ≤ loss t (x t)) :
    (∑ t ∈ Finset.range N, (loss t (feasibleBest t) - loss t (best t))) ≤
      ∑ t ∈ Finset.range N, (loss t (x t) - loss t (best t)) :=
  Finset.sum_le_sum (fun t ht ↦ sub_le_sub_right (hmin t (Finset.mem_range.mp ht)) _)

end AFM
