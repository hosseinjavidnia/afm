import AFM.Charge

open scoped BigOperators

namespace AFM

variable {V : Type*} [NormedAddCommGroup V]

/-- The fixed-shield retention leg from a certified linear term and remainder. -/
theorem one_step_retention (before after linear : V) (E H s budget : ℝ)
    (hleak : ‖linear‖ ≤ E * s) (hrem : ‖after - before - linear‖ ≤ H * s ^ 2 / 2)
    (hbudget : charge E H s ≤ budget) : ‖after - before‖ ≤ budget := by
  calc
    ‖after - before‖ = ‖(after - before - linear) + linear‖ := by rw [sub_add_cancel]
    _ ≤ ‖after - before - linear‖ + ‖linear‖ := norm_add_le _ _
    _ ≤ budget := by unfold charge at hbudget; linarith

/-- Combining the safe-base and structural-shield changes. -/
theorem joint_retention (before base deployed : V) (budget ω : ℝ)
    (hbase : ‖base - before‖ ≤ budget) (hshield : ‖deployed - base‖ ≤ ω) :
    ‖deployed - before‖ ≤ budget + ω := by
  calc
    ‖deployed - before‖ = ‖(deployed - base) + (base - before)‖ := by rw [sub_add_sub_cancel]
    _ ≤ ‖deployed - base‖ + ‖base - before‖ := norm_add_le _ _
    _ ≤ budget + ω := by linarith

/-- External behavior adds the fixed-shield and structural mismatch charges. -/
theorem external_retention (internalBefore internalBase internalAfter mismatchBefore mismatchBase
    mismatchAfter : V) (budget ω ψ r k s : ℝ)
    (hbase : ‖internalBase - internalBefore‖ ≤ budget)
    (hshield : ‖internalAfter - internalBase‖ ≤ ω)
    (hroute : ‖mismatchBase - mismatchBefore‖ ≤ charge r k s)
    (hrouteShield : ‖mismatchAfter - mismatchBase‖ ≤ ψ) :
    ‖(internalAfter + mismatchAfter) - (internalBefore + mismatchBefore)‖ ≤
      budget + ω + ψ + r * s + k * s ^ 2 / 2 := by
  calc
    _ = ‖(internalAfter - internalBefore) + (mismatchAfter - mismatchBefore)‖ := by abel_nf
    _ ≤ ‖internalAfter - internalBefore‖ + ‖mismatchAfter - mismatchBefore‖ := norm_add_le _ _
    _ ≤ _ := by
      have hi := joint_retention _ _ _ _ _ hbase hshield
      have hm := joint_retention _ _ _ _ _ hroute hrouteShield
      unfold charge at hm
      linarith

/-- `cor:interval`, reindexed from the first active round. -/
theorem interval_retention (behavior : ℕ → V) (cost : ℕ → ℝ) (N : ℕ)
    (h : ∀ t < N, ‖behavior (t + 1) - behavior t‖ ≤ cost t) :
    ‖behavior N - behavior 0‖ ≤ ∑ t ∈ Finset.range N, cost t := by
  induction N with
  | zero => simp
  | succ n ih =>
      rw [Finset.sum_range_succ]
      exact joint_retention _ _ _ _ _ (ih (fun t ht ↦ h t (by omega))) (h n (by omega))

theorem interval_exact {Out : Type*} (behavior : ℕ → Out) (N : ℕ)
    (h : ∀ t < N, behavior (t + 1) = behavior t) : behavior N = behavior 0 := by
  induction N with
  | zero => rfl
  | succ n ih => exact (h n (by omega)).trans (ih (fun t ht ↦ h t (by omega)))

/-- `thm:stationarity`. `post t` uses the pre-step loss at the accepted base;
`pre (t+1)` uses the next loss with the next shield. -/
theorem projected_stationarity (pre post size projectedNorm : ℕ → ℝ) (lower : ℝ) (N : ℕ)
    (hend : lower ≤ pre N)
    (hstep : ∀ t < N, size t * projectedNorm t / 2 ≤ pre t - post t) :
    (∑ t ∈ Finset.range N, size t * projectedNorm t) ≤
      2 * (pre 0 - lower + ∑ t ∈ Finset.range N, max (pre (t + 1) - post t) 0) := by
  have h : (∑ t ∈ Finset.range N, size t * projectedNorm t) ≤
      ∑ t ∈ Finset.range N, (-(2 * (pre (t + 1) - pre t)) +
        2 * max (pre (t + 1) - post t) 0) := by
    apply Finset.sum_le_sum
    intro t ht
    linarith [hstep t (Finset.mem_range.mp ht), le_max_left (pre (t + 1) - post t) 0]
  rw [Finset.sum_add_distrib, Finset.sum_neg_distrib, ← Finset.mul_sum,
    ← Finset.mul_sum, Finset.sum_range_sub pre] at h
  linarith

/-- Finite-horizon form of the argument underlying `cor:plasticity`. -/
theorem movement_cost_lower (size projectedNorm : ℕ → ℝ) (δ : ℝ) (N : ℕ)
    (hs : ∀ t < N, 0 ≤ size t) (hg : ∀ t < N, δ ≤ projectedNorm t) :
    δ * (∑ t ∈ Finset.range N, size t) ≤ ∑ t ∈ Finset.range N, size t * projectedNorm t := by
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro t ht
  rw [mul_comm δ]
  exact mul_le_mul_of_nonneg_left (hg t (Finset.mem_range.mp ht)) (hs t (Finset.mem_range.mp ht))

end AFM

namespace AFM

/-- `prop:release`, after the active-interval bound has been obtained. -/
theorem release_decomposition {V : Type*} [NormedAddCommGroup V]
    (snapshot activated released final : V) (activation interval : ℝ)
    (hact : ‖activated - snapshot‖ ≤ activation)
    (hint : ‖released - activated‖ ≤ interval) :
    ‖final - snapshot‖ ≤ activation + interval + ‖final - released‖ :=
  joint_retention snapshot released final _ _ (joint_retention _ _ _ _ _ hact hint) le_rfl

end AFM
