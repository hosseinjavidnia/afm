import AFM.Shield

noncomputable section

namespace AFM

open Metric Set

variable {X I W : Type*} [Fintype I] [NormedAddCommGroup X] [NormedSpace ℝ X]
  [NormedAddCommGroup W] [NormedSpace ℝ W]

/-- `eq:shield-address`, on a real normed feature space. -/
def address (z : X) : X := (Real.sqrt (1 + ‖z‖ ^ 2))⁻¹ • z

theorem address_norm (z : X) : ‖address z‖ = ‖z‖ / Real.sqrt (1 + ‖z‖ ^ 2) := by
  rw [address, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity), div_eq_mul_inv, mul_comm]

theorem address_inside_unit_ball (z : X) : ‖address z‖ < 1 := by
  rw [address_norm, div_lt_one (by positivity)]
  have hs := Real.sq_sqrt (by positivity : 0 ≤ 1 + ‖z‖ ^ 2)
  by_contra! h
  have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) h 2
  linarith

/-- A transformed radius bounded away from 1 gives an explicit raw norm bound. -/
theorem raw_norm_le_of_address_norm_le (z : X) (k : ℝ) (hk0 : 0 ≤ k) (hk : k < 1)
    (hz : ‖address z‖ ≤ k) : ‖z‖ ≤ k / (1 - k) := by
  have hs : Real.sqrt (1 + ‖z‖ ^ 2) ≤ 1 + ‖z‖ := by
    apply (sq_le_sq₀ (Real.sqrt_nonneg _) (by positivity)).mp
    rw [Real.sq_sqrt (by positivity)]
    nlinarith [norm_nonneg z]
  rw [address_norm, div_le_iff₀ (by positivity)] at hz
  apply (le_div_iff₀ (sub_pos.mpr hk)).mpr
  linarith [hz.trans (mul_le_mul_of_nonneg_left hs hk0)]

omit [NormedSpace ℝ X] in
/-- The residual is compactly supported **in the ambient transformed space**.
The ambient ball may intersect the boundary of the image of `address`. -/
theorem address_residual_compact [ProperSpace X] (ε r : ℝ) (c : I → X) (R : I → W)
    (he : ε < r) : HasCompactSupport (residual ε r c R) := by
  apply HasCompactSupport.of_support_subset_isCompact
    (isCompact_iUnion (fun i : I ↦ isCompact_closedBall (c i) r))
  intro x hx
  by_contra h
  have hfar (i : I) : r ≤ dist x (c i) := by
    apply le_of_not_ge
    intro hi
    exact h (Set.mem_iUnion.mpr ⟨i, hi⟩)
  exact hx (residual_zero ε r c R x he hfar)

/-- A sufficient raw-space repair. The margin is needed only for nonzero
coefficients. The finite compact cover consists of explicit raw balls. -/
theorem raw_residual_compact_of_margin [ProperSpace X] (ε r : ℝ) (c : I → X) (R : I → W)
    (hε : 0 ≤ ε) (he : ε < r) (hmargin : ∀ i, R i ≠ 0 → ‖c i‖ + r < 1) :
    HasCompactSupport (residual ε r c R ∘ address) := by
  classical
  let k (i : I) := ‖c i‖ + r
  let cover (i : I) := if R i = 0 then ∅ else closedBall (0 : X) (k i / (1 - k i))
  have hc : IsCompact (⋃ i, cover i) := by
    apply isCompact_iUnion
    intro i
    by_cases h : R i = 0
    · simp [cover, h]
    · simpa only [cover, if_neg h] using isCompact_closedBall (0 : X) (k i / (1 - k i))
  apply HasCompactSupport.of_support_subset_isCompact hc
  intro x hx
  by_contra h
  apply hx
  change residual ε r c R (address x) = 0
  unfold residual
  apply Finset.sum_eq_zero
  intro i _
  by_cases hi : R i = 0
  · simp [hi]
  · have hfar : r ≤ dist (address x) (c i) := by
      by_contra! hnear
      have had : ‖address x‖ ≤ k i := by
        have ht := dist_triangle (address x) (c i) (0 : X)
        rw [dist_zero_right, dist_zero_right] at ht
        dsimp [k]
        linarith
      have hn := raw_norm_le_of_address_norm_le x (k i)
        (add_nonneg (norm_nonneg _) (hε.trans he.le)) (hmargin i hi) had
      exact h (Set.mem_iUnion.mpr ⟨i, by simpa [cover, hi] using hn⟩)
    simp [bump_eq_zero he hfar]

omit [Fintype I] [NormedSpace ℝ X] in
theorem shield_closed_balls_disjoint (c : I → X) (r : ℝ)
    (hsep : ∀ i j, i ≠ j → 2 * r < dist (c i) (c j)) :
    Pairwise (fun i j ↦ Disjoint (closedBall (c i) r) (closedBall (c j) r)) := by
  intro i j hij
  rw [Set.disjoint_left]
  intro x hi hj
  have ht := dist_triangle (c i) x (c j)
  rw [dist_comm (c i) x] at ht
  have h₁ : dist x (c i) ≤ r := hi
  have h₂ : dist x (c j) ≤ r := hj
  linarith [hsep i j hij]

omit [NormedSpace ℝ X] in
private theorem bump_pos {ε r : ℝ} (he : ε < r) {u c : X} (hd : dist u c < r) :
    0 < bump ε r c u := by
  by_cases h : dist u c ≤ ε
  · simp [bump, h]
  · rw [bump, if_neg h, if_pos hd]
    have hp : 0 < r - ε := sub_pos.mpr he
    have hl : 0 ≤ (dist u c - ε) / (r - ε) := div_nonneg (sub_nonneg.mpr (le_of_not_ge h)) hp.le
    have hu : (dist u c - ε) / (r - ε) < 1 := (div_lt_one hp).2 (by linarith)
    have hs : ((dist u c - ε) / (r - ε)) ^ 2 < 1 := by
      nlinarith [mul_pos (sub_pos.mpr hu) (by linarith : 0 < 1 + (dist u c - ε) / (r - ε))]
    exact pow_pos (sub_pos.mpr hs) _

/-- If a nonzero bump reaches the boundary of the open unit ball, its
pullback support is unbounded, even when it only touches the boundary. -/
theorem raw_residual_unbounded_of_boundary [Nontrivial X] (ε r : ℝ) (c : I → X) (R : I → W)
    (he : ε < r) (hsep : ∀ i j, i ≠ j → 2 * r < dist (c i) (c j))
    (i : I) (hnz : R i ≠ 0) (hc : ‖c i‖ < 1) (hboundary : 1 ≤ ‖c i‖ + r) :
    ∀ B : ℝ, ∃ z : X, B < ‖z‖ ∧ residual ε r c R (address z) ≠ 0 := by
  have hunit (v : X) (hv : v ≠ 0) : ‖‖v‖⁻¹ • v‖ = 1 := by
    have hp : 0 < ‖v‖ := norm_pos_iff.mpr hv
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hp.le), inv_mul_cancel₀ hp.ne']
  have hdir : ∃ u : X, ‖u‖ = 1 ∧ c i = ‖c i‖ • u := by
    by_cases hz : c i = 0
    · obtain ⟨v, hv⟩ := exists_ne (0 : X)
      exact ⟨_, hunit v hv, by simp [hz]⟩
    · have hp : 0 < ‖c i‖ := norm_pos_iff.mpr hz
      exact ⟨_, hunit _ hz, by rw [smul_smul, mul_inv_cancel₀ hp.ne', one_smul]⟩
  obtain ⟨u, hu, hcu⟩ := hdir
  intro B
  let k := ‖c i‖
  have hk : 0 ≤ k := norm_nonneg _
  have hk1 : k < 1 := hc
  have hkden : 0 < 1 - k := sub_pos.mpr hk1
  let t := max (k / (1 - k) + 1) (B + 1)
  have htlarge : k / (1 - k) + 1 ≤ t := le_max_left ..
  have ht0 : 0 ≤ t := (show 0 ≤ k / (1 - k) + 1 by positivity).trans htlarge
  let z := t • u
  have hzn : ‖z‖ = t := by simp [z, norm_smul, Real.norm_eq_abs, abs_of_nonneg ht0, hu]
  have hts : Real.sqrt (1 + t ^ 2) ≤ 1 + t := by
    apply (sq_le_sq₀ (Real.sqrt_nonneg _) (by positivity)).mp
    rw [Real.sq_sqrt (by positivity)]
    linarith
  have hkg : k ≤ t / Real.sqrt (1 + t ^ 2) := by
    apply (le_div_iff₀ (by positivity)).mpr
    have ht' : k / (1 - k) ≤ t := by linarith
    have hs := (div_le_iff₀ (sub_pos.mpr hk1)).mp ht'
    linarith [mul_le_mul_of_nonneg_left hts hk]
  have ht1 : t / Real.sqrt (1 + t ^ 2) < 1 := by
    have ha := address_inside_unit_ball z
    rwa [address_norm, hzn] at ha
  have had : address z = (t / Real.sqrt (1 + t ^ 2)) • u := by
    rw [address, hzn]
    change (Real.sqrt (1 + t ^ 2))⁻¹ • (t • u) = _
    rw [smul_smul, ← div_eq_inv_mul]
  have hnear : dist (address z) (c i) < r := by
    rw [dist_eq_norm, had, hcu, ← sub_smul, norm_smul, hu, mul_one, Real.norm_eq_abs,
      abs_of_nonneg (sub_nonneg.mpr hkg)]
    linarith
  have hfar : ∀ j, j ≠ i → r ≤ dist (address z) (c j) := by
    intro j hji
    by_contra! hjnear
    have h := dist_triangle (c i) (address z) (c j)
    rw [dist_comm (c i) (address z)] at h
    linarith [hsep i j hji.symm]
  refine ⟨z, ?_, ?_⟩
  · rw [hzn]
    exact (by linarith : B < B + 1).trans_le (le_max_right ..)
  · rw [residual_single ε r c R (address z) i he hfar]
    exact smul_ne_zero (bump_pos he hnear).ne' hnz

/-- Exact raw-space criterion for the separated common-radius construction.
A tangency to the unit sphere already fails compactness. -/
theorem raw_residual_compact_iff [ProperSpace X] [Nontrivial X]
    (ε r : ℝ) (c : I → X) (R : I → W) (hε : 0 ≤ ε) (he : ε < r)
    (hcentres : ∀ i, ‖c i‖ < 1)
    (hsep : ∀ i j, i ≠ j → 2 * r < dist (c i) (c j)) :
    HasCompactSupport (residual ε r c R ∘ address) ↔ ∀ i, R i ≠ 0 → ‖c i‖ + r < 1 := by
  constructor
  · intro h i hi
    by_contra! hbound
    obtain ⟨B, hB⟩ := (h.isCompact.isBounded.subset (subset_closure :
      Function.support (residual ε r c R ∘ address) ⊆ _)).subset_closedBall (0 : X)
    obtain ⟨z, hz, hnonzero⟩ := raw_residual_unbounded_of_boundary ε r c R he hsep i hi
      (hcentres i) hbound B
    have hm : z ∈ Function.support (residual ε r c R ∘ address) := hnonzero
    have hb : dist z 0 ≤ B := hB hm
    rw [dist_zero_right] at hb
    exact hz.not_ge hb
  · exact raw_residual_compact_of_margin ε r c R hε he

end AFM
