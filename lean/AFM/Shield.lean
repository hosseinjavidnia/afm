import Mathlib

open scoped BigOperators

noncomputable section

namespace AFM

/-- The plateau-cardinal bump from the finite endpoint construction. -/
def bump {X : Type*} [MetricSpace X] (ε r : ℝ) (c u : X) : ℝ :=
  if dist u c ≤ ε then 1
  else if dist u c < r then (1 - ((dist u c - ε) / (r - ε)) ^ 2) ^ 2 else 0

theorem bump_eq_one {X : Type*} [MetricSpace X] {ε r : ℝ} {c u : X}
    (h : dist u c ≤ ε) : bump ε r c u = 1 := by simp [bump, h]

theorem bump_eq_zero {X : Type*} [MetricSpace X] {ε r : ℝ} {c u : X}
    (he : ε < r) (h : r ≤ dist u c) : bump ε r c u = 0 := by
  simp [bump, not_le.mpr (he.trans_le h), not_lt.mpr h]

theorem bump_unit {X : Type*} [MetricSpace X] {ε r : ℝ} (he : ε < r) (c u : X) :
    bump ε r c u ∈ Set.Icc (0 : ℝ) 1 := by
  unfold bump
  split_ifs with hp hs
  · norm_num
  · have hd : 0 < r - ε := sub_pos.mpr he
    have hl := div_nonneg (sub_nonneg.mpr (le_of_not_ge hp)) hd.le
    have hu := (div_le_one hd).2 (by linarith : dist u c - ε ≤ r - ε)
    have hsq : ((dist u c - ε) / (r - ε)) ^ 2 ≤ 1 := by nlinarith [mul_nonneg hl (sub_nonneg.mpr hu)]
    refine ⟨sq_nonneg _, ?_⟩
    nlinarith [sq_nonneg ((dist u c - ε) / (r - ε)),
      mul_nonneg (sub_nonneg.mpr hsq) (sq_nonneg ((dist u c - ε) / (r - ε)))]
  · norm_num

variable {X I W : Type*} [MetricSpace X] [Fintype I]
  [NormedAddCommGroup W] [NormedSpace ℝ W]

/-- Residual over compact addresses. The base is evaluated separately at raw features. -/
def residual (ε r : ℝ) (c : I → X) (R : I → W) (u : X) : W :=
  ∑ i, bump ε r (c i) u • R i

theorem residual_zero (ε r : ℝ) (c : I → X) (R : I → W) (u : X) (he : ε < r)
    (h : ∀ i, r ≤ dist u (c i)) : residual ε r c R u = 0 := by
  simp [residual, fun i ↦ bump_eq_zero he (h i)]

theorem residual_single (ε r : ℝ) (c : I → X) (R : I → W) (u : X) (i : I)
    (he : ε < r) (h : ∀ j, j ≠ i → r ≤ dist u (c j)) :
    residual ε r c R u = bump ε r (c i) u • R i := by
  classical
  unfold residual
  apply Finset.sum_eq_single i
  · intro j _ hj
    rw [bump_eq_zero he (h j hj), zero_smul]
  · simp

/-- Separation ensures unique support and bounds the residual by any coefficient bound. -/
theorem residual_norm_bound (ε r M : ℝ) (c : I → X) (R : I → W) (u : X)
    (he : ε < r) (hM : 0 ≤ M) (hR : ∀ i, ‖R i‖ ≤ M)
    (hsep : ∀ i j, i ≠ j → 2 * r < dist (c i) (c j)) :
    ‖residual ε r c R u‖ ≤ M := by
  by_cases h : ∃ i, dist u (c i) < r
  · obtain ⟨i, hi⟩ := h
    have hj : ∀ j, j ≠ i → r ≤ dist u (c j) := by
      intro j hji
      by_contra! hnear
      have ht := dist_triangle (c i) u (c j)
      rw [dist_comm (c i) u] at ht
      linarith [hsep i j hji.symm]
    rw [residual_single ε r c R u i he hj, norm_smul, Real.norm_eq_abs,
      abs_of_nonneg (bump_unit he (c i) u).1]
    exact (mul_le_of_le_one_left (norm_nonneg _) (bump_unit he (c i) u).2).trans (hR i)
  · push Not at h
    simpa [residual_zero ε r c R u he h] using hM

/-- Cardinal interpolation delivers every finite request, including merged duplicates. -/
theorem endpoint_matches {Raw Row : Type*} (address : Raw → X) (nodes : I → Raw)
    (base : Raw → W) (targets : I → W) (raw : Row → Raw) (owner : Row → I)
    (requested : Row → W) (ε r : ℝ) (hε : 0 ≤ ε) (he : ε < r)
    (haddr : ∀ k, address (raw k) = address (nodes (owner k)))
    (hbase : ∀ k, base (raw k) = base (nodes (owner k)))
    (hreq : ∀ k, requested k = targets (owner k))
    (hsep : ∀ i j, i ≠ j → 2 * r < dist (address (nodes i)) (address (nodes j))) :
    ∀ k, base (raw k) +
      residual ε r (address ∘ nodes) (fun i ↦ targets i - base (nodes i)) (address (raw k)) =
      requested k := by
  intro k
  rw [haddr k, hbase k, hreq k]
  have hfar : ∀ j, j ≠ owner k → r ≤ dist (address (nodes (owner k))) ((address ∘ nodes) j) := by
    intro j hji
    have hs := hsep (owner k) j hji.symm
    dsimp [Function.comp_def]
    linarith
  rw [residual_single _ _ _ _ _ (owner k) he hfar]
  have hself : dist (address (nodes (owner k))) ((address ∘ nodes) (owner k)) ≤ ε := by simpa using hε
  rw [bump_eq_one hself, one_smul, add_sub_cancel]

/-- Any prediction-space minibatch loss preserves the genuine endpoint decrease. -/
theorem deployed_ratio_one {Logits : Type*} (loss : Logits → ℝ) (pre deployed ordinary : Logits)
    (heq : deployed = ordinary) (h : 0 < loss pre - loss ordinary) :
    (loss pre - loss deployed) / (loss pre - loss ordinary) = 1 := by
  rw [heq, div_self h.ne']

/-- Contradictory requests at one address cannot be realized by a deterministic predictor. -/
theorem duplicate_obstruction {Addr Out : Type*} (a b : Addr) (ha : a = b) (p q : Out)
    (hne : p ≠ q) : ¬∃ F : Addr → Out, F a = p ∧ F b = q := by
  rintro ⟨F, hp, hq⟩
  exact hne (hp.symm.trans ((congrArg F ha).trans hq))

/-- The manuscript's compact address map in dimension one. -/
def address1 (x : ℝ) : ℝ := x / Real.sqrt (1 + x ^ 2)

/-- A legal one-node shield (no guards) can stay on for arbitrarily large raw
features. The bump centered at `address1 7` has `r = 4ε`. -/
theorem raw_shield_unbounded_support :
    ∀ B : ℝ, ∃ x > B, bump (1/50) (4/50) (address1 7) (address1 x) = 1 := by
  have interval : ∀ x : ℝ, 7 ≤ x → 49/50 ≤ address1 x ∧ address1 x ≤ 1 := by
    intro x hx
    have hx0 : 0 ≤ x := by linarith
    have hpos : 0 < 1 + x ^ 2 := by positivity
    have hs := Real.sqrt_pos.2 hpos
    have hs2 := Real.sq_sqrt hpos.le
    have hup : x ≤ Real.sqrt (1 + x ^ 2) := by
      by_contra! hlt
      nlinarith [mul_pos (sub_pos.mpr hlt) (show 0 < x + Real.sqrt (1 + x ^ 2) by positivity)]
    have hlo : (49/50) * Real.sqrt (1 + x ^ 2) ≤ x := by
      by_contra! hlt
      nlinarith [mul_pos (sub_pos.mpr hlt)
        (show 0 < (49/50) * Real.sqrt (1 + x ^ 2) + x by positivity), sq_nonneg (x - 7)]
    exact ⟨(le_div_iff₀ hs).2 hlo, (div_le_one hs).2 hup⟩
  intro B
  let x := max 7 (B + 1)
  have hx : 7 ≤ x := le_max_left ..
  have hxB : B < x := by linarith [le_max_right (7 : ℝ) (B + 1)]
  refine ⟨x, hxB, bump_eq_one ?_⟩
  rw [Real.dist_eq, abs_le]
  obtain ⟨ha, hb⟩ := interval x hx
  obtain ⟨hc, hd⟩ := interval 7 le_rfl
  constructor <;> linarith

end AFM
