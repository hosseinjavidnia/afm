import Mathlib

namespace AFM

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Convex-ball invariant for a moving route centroid. -/
theorem centroid_update (center old observed : V) (r w : ℝ)
    (hold : ‖old - center‖ ≤ r) (hobs : ‖observed - center‖ ≤ r)
    (hw : w ∈ Set.Icc (0 : ℝ) 1) : ‖(1 - w) • old + w • observed - center‖ ≤ r := by
  have hv : (1 - w) • old + w • observed - center =
      (1 - w) • (old - center) + w • (observed - center) := by module
  rw [hv]
  calc
    _ ≤ ‖(1 - w) • (old - center)‖ + ‖w • (observed - center)‖ := norm_add_le _ _
    _ ≤ r := by
      have hw' : 0 ≤ 1 - w := sub_nonneg.mpr hw.2
      rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hw',
        abs_of_nonneg hw.1]
      linarith [mul_le_mul_of_nonneg_left hold hw', mul_le_mul_of_nonneg_left hobs hw.1]

/-- The two distance comparisons behind `thm:routing-positive`. -/
theorem separated_routing {X : Type*} [MetricSpace X] (source other ownCentroid otherCentroid Z : X)
    (r : ℝ) (hZ : dist Z source ≤ r) (hown : dist ownCentroid source ≤ r)
    (hother : dist otherCentroid other ≤ r) (hsep : 4 * r < dist source other) :
    dist Z ownCentroid ≤ 2 * r ∧ 2 * r < dist Z otherCentroid := by
  have h1 := dist_triangle Z source ownCentroid
  rw [dist_comm source ownCentroid] at h1
  have h2 := dist_triangle source Z otherCentroid
  rw [dist_comm source Z] at h2
  have h3 := dist_triangle source otherCentroid other
  constructor <;> linarith

end AFM
