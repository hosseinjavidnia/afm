import Mathlib

open scoped BigOperators

namespace AFM

/-- Weighted Frequent Directions energy estimate at a fixed direction, before
anchor and shield transport. `a` bounds the projected sketch energy. -/
theorem weighted_sketch_energy {I : Type*} [Fintype I] (w exactEnergy sketchEnergy shrinkage : I → ℝ)
    (a : ℝ) (hw : ∀ i, 0 ≤ w i)
    (hFD : ∀ i, exactEnergy i ≤ sketchEnergy i + shrinkage i)
    (htrace : (∑ i, w i * sketchEnergy i) ≤ a) :
    (∑ i, w i * exactEnergy i) ≤ a + ∑ i, w i * shrinkage i := by
  calc
    _ ≤ ∑ i, w i * (sketchEnergy i + shrinkage i) :=
      Finset.sum_le_sum (fun i _ ↦ mul_le_mul_of_nonneg_left (hFD i) (hw i))
    _ ≤ _ := by simp_rw [mul_add, Finset.sum_add_distrib]; gcongr

/-- `thm:allocation-transfer`, scalar trace optimization step. Each score is
`tr(QS)` or `tr(QŜ)`. Ky Fan and the rank-times-operator-norm estimate supply
optimality and the uniform trace-error bound respectively. -/
theorem allocation_transfer {Policy : Type*} (truth prediction : Policy → ℝ)
    (actual predicted : Policy) (radius : ℝ)
    (htruth : ∀ p, truth p ≤ truth actual) (hpred : ∀ p, prediction p ≤ prediction predicted)
    (herr : ∀ p, |truth p - prediction p| ≤ radius) :
    0 ≤ truth actual - truth predicted ∧ truth actual - truth predicted ≤ 2 * radius := by
  have ha := (abs_le.mp (herr actual)).2
  have hp := (abs_le.mp (herr predicted)).1
  constructor <;> linarith [htruth predicted, hpred actual]

/-- The ridge residual differs from an orthogonal projector already at `J = [1]`.
Here `x = γ/(1+γ)` is its sole eigenvalue, with energy ratio `x²`. -/
theorem ridge_not_projection (γ : ℝ) (hγ : 0 < γ) :
    let x := γ / (1 + γ)
    x ^ 2 < x := by
  let x := γ / (1 + γ)
  have hp : 0 < 1 + γ := by linarith
  have hx : 0 < x := div_pos hγ hp
  have h1 : x < 1 := (div_lt_one hp).2 (by linarith)
  nlinarith only [mul_pos hx (sub_pos.2 h1)]

/-- Quadratic envelope can be nonzero when the first-order term vanishes. -/
theorem linear_null_quadratic_drift (H d : ℝ) (hH : 0 < H) (hd : d ≠ 0) :
    0 < H * d ^ 2 / 2 := by positivity

/-- An isolated scale-free minimax calculation underlying `thm:single`.
The midpoint identity holds for any single exponential. -/
theorem exponential_midpoint_distortion (f1 fm fH g1 gm gH C : ℝ)
    (hC : 0 < C) (hf1 : 0 < f1) (hfH : 0 < fH) (hfm : 0 < fm)
    (h1 : f1 / C ≤ g1) (hH : fH / C ≤ gH) (hm : 0 ≤ gm) (hm' : gm ≤ C * fm)
    (hexp : gm ^ 2 = g1 * gH) : f1 * fH / fm ^ 2 ≤ C ^ 4 := by
  have hlow : f1 / C * (fH / C) ≤ g1 * gH :=
    mul_le_mul h1 hH (by positivity) ((div_pos hf1 hC).le.trans h1)
  have hhigh : gm ^ 2 ≤ (C * fm) ^ 2 := by nlinarith [mul_nonneg (sub_nonneg.mpr hm') (add_nonneg hm (by positivity : 0 ≤ C * fm))]
  have h : f1 / C * (fH / C) ≤ (C * fm) ^ 2 := hlow.trans (hexp ▸ hhigh)
  have hscaled := mul_le_mul_of_nonneg_left h (sq_nonneg C)
  have hcancel : C ^ 2 * (f1 / C * (fH / C)) = f1 * fH := by field_simp
  rw [hcancel] at hscaled
  apply (div_le_iff₀ (by positivity : 0 < fm ^ 2)).2
  nlinarith only [hscaled]

end AFM
