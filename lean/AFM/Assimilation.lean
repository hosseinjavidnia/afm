import AFM.Charge

open scoped InnerProductSpace

namespace AFM

/-- A linear orthogonal projector, expressed by self-adjointness and idempotence. -/
structure OrthogonalProjector (V : Type*) [NormedAddCommGroup V] [InnerProductSpace ℝ V] where
  toLinearMap : V →ₗ[ℝ] V
  symmetric : ∀ x y, ⟪toLinearMap x, y⟫_ℝ = ⟪x, toLinearMap y⟫_ℝ
  idempotent : ∀ x, toLinearMap (toLinearMap x) = toLinearMap x

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

theorem OrthogonalProjector.inner_eq_energy (P : OrthogonalProjector V) (x : V) :
    ⟪x, P.toLinearMap x⟫_ℝ = ‖P.toLinearMap x‖ ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, P.symmetric, P.idempotent]

theorem OrthogonalProjector.energy_le (A P : OrthogonalProjector V) (g : V)
    (hnest : ∀ x, P.toLinearMap (A.toLinearMap x) = P.toLinearMap x) :
    ‖P.toLinearMap g‖ ^ 2 ≤ ‖A.toLinearMap g‖ ^ 2 := by
  have h := P.inner_eq_energy (A.toLinearMap g)
  rw [hnest] at h
  have hz : ⟪P.toLinearMap g, A.toLinearMap g - P.toLinearMap g⟫_ℝ = 0 := by
    rw [inner_sub_right, real_inner_comm (A.toLinearMap g) (P.toLinearMap g),
      h, real_inner_self_eq_norm_sq, sub_self]
  have he := norm_add_sq_real (P.toLinearMap g) (A.toLinearMap g - P.toLinearMap g)
  have hsum : P.toLinearMap g + (A.toLinearMap g - P.toLinearMap g) = A.toLinearMap g := by abel
  rw [hsum, hz] at he
  linarith [sq_nonneg ‖A.toLinearMap g - P.toLinearMap g‖]

/-- Endpoint form of `eq:directional-smooth`. A segment certificate implies it
at every admissible endpoint. -/
def TaylorAt (loss : V → ℝ) (θ g : V) (L : ℝ) (d : V) : Prop :=
  |loss (θ + d) - loss θ - ⟪g, d⟫_ℝ| ≤ L * ‖d‖ ^ 2 / 2

/-- Both sides of the directional Taylor estimate on a scalar projected step. -/
theorem projected_endpoint_bounds (loss : V → ℝ) (θ g : V) (P : OrthogonalProjector V)
    (L a : ℝ) (ha : 0 ≤ a) (h : TaylorAt loss θ g L ((-a) • P.toLinearMap g)) :
    let q := ‖P.toLinearMap g‖ ^ 2
    let decrease := loss θ - loss (θ + (-a) • P.toLinearMap g)
    a * q * (1 - a * L / 2) ≤ decrease ∧ decrease ≤ a * q * (1 + a * L / 2) := by
  unfold TaylorAt at h
  rw [real_inner_smul_right, P.inner_eq_energy, norm_smul, Real.norm_eq_abs,
    abs_neg, abs_of_nonneg ha] at h
  obtain ⟨hlo, hhi⟩ := abs_le.mp h
  dsimp only
  constructor <;> nlinarith only [hlo, hhi]

/-- `thm:normalized-assimilation-app`, persistent inequality at one accepted
fraction. The inputs are the Taylor bounds implied by the segment certificates. -/
theorem normalized_assimilation (loss : V → ℝ) (θ g : V) (A P : OrthogonalProjector V)
    (α L η f : ℝ) (hα : 0 < α) (hL : 0 ≤ L) (hαL : α * L ≤ 1)
    (hη : 0 ≤ η) (hηf : η ≤ f) (hf : f ≤ 1)
    (hnest : ∀ x, P.toLinearMap (A.toLinearMap x) = P.toLinearMap x)
    (hA : TaylorAt loss θ g L ((-α) • A.toLinearMap g))
    (hP : TaylorAt loss θ g L ((-(f * α)) • P.toLinearMap g))
    (hΔ : 0 < loss θ - loss (θ + (-α) • A.toLinearMap g)) :
    let κ := ‖P.toLinearMap g‖ ^ 2 / ‖A.toLinearMap g‖ ^ 2
    let baseDecrease : ℝ := loss θ - loss (θ + (-(f * α)) • P.toLinearMap g)
    let ordinaryDecrease : ℝ := loss θ - loss (θ + (-α) • A.toLinearMap g)
    κ ∈ Set.Icc (0 : ℝ) 1 ∧
      f * κ * ((1 - α * L * f / 2) / (1 + α * L / 2)) ≤ baseDecrease / ordinaryDecrease ∧
      f * κ / 3 ≤ f * κ * ((1 - α * L * f / 2) / (1 + α * L / 2)) ∧
      η * κ / 3 ≤ f * κ / 3 := by
  let x := ‖A.toLinearMap g‖ ^ 2
  let y := ‖P.toLinearMap g‖ ^ 2
  let B := 1 + α * L / 2
  let C := 1 - α * L * f / 2
  let D := loss θ - loss (θ + (-α) • A.toLinearMap g)
  let d := loss θ - loss (θ + (-(f * α)) • P.toLinearMap g)
  have hy : 0 ≤ y := sq_nonneg _
  have hf0 : 0 ≤ f := hη.trans hηf
  have hAL : 0 ≤ α * L := mul_nonneg hα.le hL
  have hB : 0 < B := by dsimp [B]; linarith
  have hC : (1 : ℝ) / 2 ≤ C := by dsimp [C]; linarith [mul_le_mul_of_nonneg_left hf hAL]
  have hD : D ≤ α * x * B := (projected_endpoint_bounds loss θ g A L α hα.le hA).2
  have hd : f * α * y * C ≤ d := by
    convert (projected_endpoint_bounds loss θ g P L (f * α) (mul_nonneg hf0 hα.le) hP).1 using 1
    dsimp [y, C]
    ring
  have hx : 0 < x := by
    by_contra! hx
    have hzero : x = 0 := le_antisymm hx (sq_nonneg _)
    rw [hzero, mul_zero, zero_mul] at hD
    exact hΔ.not_ge hD
  let R := f * (y / x) * (C / B)
  have hR : 0 ≤ R := by dsimp [R]; positivity
  have hcancel : R * (α * x * B) = f * α * y * C := by
    dsimp [R]
    field_simp [hx.ne', hB.ne']
  change y / x ∈ Set.Icc (0 : ℝ) 1 ∧ R ≤ d / D ∧ f * (y / x) / 3 ≤ R ∧
    η * (y / x) / 3 ≤ f * (y / x) / 3
  refine ⟨⟨div_nonneg hy hx.le, (div_le_one hx).2 (A.energy_le P g hnest)⟩, ?_, ?_, ?_⟩
  · apply (le_div_iff₀ hΔ).2
    calc
      R * D ≤ R * (α * x * B) := mul_le_mul_of_nonneg_left hD hR
      _ = f * α * y * C := hcancel
      _ ≤ d := hd
  · have hthird : (1 : ℝ) / 3 ≤ C / B := (le_div_iff₀ hB).2 (by dsimp [B] at *; linarith)
    dsimp [R]
    calc
      f * (y / x) / 3 = f * (y / x) * ((1 : ℝ) / 3) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hthird (by positivity)
  · exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hηf (div_nonneg hy hx.le)) (by norm_num)

/-- A zero available gradient cannot give a positive scalar comparator decrease. -/
theorem zero_available_no_decrease (loss : V → ℝ) (θ : V) (α : ℝ)
    (A : OrthogonalProjector V) (g : V) (h : A.toLinearMap g = 0) :
    loss θ - loss (θ + (-α) • A.toLinearMap g) = 0 := by simp [h]

/-- The projected reference is the projection of the declared comparator. -/
theorem projected_reference (A P : OrthogonalProjector V) (g : V) (α : ℝ)
    (hnest : ∀ x, P.toLinearMap (A.toLinearMap x) = P.toLinearMap x) :
    P.toLinearMap ((-α) • A.toLinearMap g) = (-α) • P.toLinearMap g := by
  rw [map_smul, hnest]

/-- The one-step half-slope descent for `a * L ≤ 1`. -/
theorem half_slope_descent (loss : V → ℝ) (θ g : V) (P : OrthogonalProjector V)
    (L a : ℝ) (ha : 0 ≤ a) (haL : a * L ≤ 1)
    (h : TaylorAt loss θ g L ((-a) • P.toLinearMap g)) :
    ‖(-a) • P.toLinearMap g‖ * ‖P.toLinearMap g‖ / 2 ≤
      loss θ - loss (θ + (-a) • P.toLinearMap g) := by
  have hd := (projected_endpoint_bounds loss θ g P L a ha h).1
  rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_of_nonneg ha]
  have he := mul_nonneg (mul_nonneg ha (sq_nonneg ‖P.toLinearMap g‖))
    (show 0 ≤ 1 - a * L by linarith)
  nlinarith only [hd, he]

/-- With zero directional Taylor remainder, the ratio is exactly `f κ`.
This exhibits the compatibility price on affine loss segments. -/
theorem affine_persistent_ratio (loss : V → ℝ) (θ g : V) (A P : OrthogonalProjector V)
    (α f : ℝ) (hα : 0 < α) (hf : 0 ≤ f) (hgrad : A.toLinearMap g ≠ 0)
    (hA : TaylorAt loss θ g 0 ((-α) • A.toLinearMap g))
    (hP : TaylorAt loss θ g 0 ((-(f * α)) • P.toLinearMap g)) :
    (loss θ - loss (θ + (-(f * α)) • P.toLinearMap g)) /
      (loss θ - loss (θ + (-α) • A.toLinearMap g)) =
      f * (‖P.toLinearMap g‖ ^ 2 / ‖A.toLinearMap g‖ ^ 2) := by
  have h₀ := projected_endpoint_bounds loss θ g A 0 α hα.le hA
  have h₁ := projected_endpoint_bounds loss θ g P 0 (f * α) (mul_nonneg hf hα.le) hP
  simp only [mul_zero, zero_div, sub_zero, add_zero, mul_one] at h₀ h₁
  rw [le_antisymm h₀.2 h₀.1, le_antisymm h₁.2 h₁.1]
  field_simp [hα.ne', norm_ne_zero_iff.mpr hgrad]

end AFM
