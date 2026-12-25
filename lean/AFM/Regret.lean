import Mathlib

open scoped BigOperators InnerProductSpace

namespace AFM

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- The nonexpansive projection inequality used at the next feasible comparator. -/
theorem projected_gradient_inequality (x next u g : V) (η G : ℝ)
    (hη : 0 < η) (hg : ‖g‖ ≤ G)
    (hproject : ‖next - u‖ ≤ ‖x - η • g - u‖) :
    2 * η * ⟪g, x - u⟫_ℝ ≤ ‖x - u‖ ^ 2 - ‖next - u‖ ^ 2 + η ^ 2 * G ^ 2 := by
  have hnorm : ‖next - u‖ ^ 2 ≤ ‖x - η • g - u‖ ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hproject 2
  have hx : x - η • g - u = (x - u) - η • g := by abel
  rw [hx, norm_sub_sq_real (x - u) (η • g), real_inner_smul_right, real_inner_comm g (x - u),
    norm_smul, Real.norm_eq_abs, abs_of_pos hη, mul_pow] at hnorm
  have hsq : ‖g‖ ^ 2 ≤ G ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hg 2
  have hs := mul_le_mul_of_nonneg_left hsq (sq_nonneg η)
  linarith

/-- `thm:dynreg`, indexed by `0 ≤ t < T` with the last feasible comparator
held fixed. The pointwise convex gradient bound and the exact projection
inequality are stated as the hypotheses they provide to the proof. -/
theorem dynamic_regret (loss : ℕ → V → ℝ) (x u optimum g : ℕ → V) (η D G : ℝ) (T : ℕ)
    (hη : 0 < η)
    (hstart : ‖x 0 - u 0‖ ≤ D)
    (hd₁ : ∀ t < T, ‖x t - u t‖ ≤ D) (hd₂ : ∀ t < T, ‖x t - u (t + 1)‖ ≤ D)
    (hg : ∀ t < T, ‖g t‖ ≤ G)
    (hconv : ∀ t < T, loss t (x t) - loss t (u t) ≤ ⟪g t, x t - u t⟫_ℝ)
    (hproject : ∀ t < T, ‖x (t + 1) - u (t + 1)‖ ≤ ‖x t - η • g t - u (t + 1)‖) :
    (∑ t ∈ Finset.range T, (loss t (x t) - loss t (optimum t))) ≤
    (∑ t ∈ Finset.range T, (loss t (u t) - loss t (optimum t))) + D ^ 2 / (2 * η) +
      (D / η + G) * (∑ t ∈ Finset.range T, ‖u (t + 1) - u t‖) + η * G ^ 2 * T / 2 := by
  let w (t : ℕ) := ‖x t - u t‖ ^ 2
  let p (t : ℕ) := ‖u (t + 1) - u t‖
  have hs (t : ℕ) (ht : t < T) :
      loss t (x t) - loss t (u t) ≤ (w t - w (t + 1)) / (2 * η) +
        (D / η + G) * p t + η * G ^ 2 / 2 := by
    have hb := projected_gradient_inequality _ _ _ _ η G hη (hg t ht) (hproject t ht)
    have hp : ‖x t - u (t + 1)‖ - ‖x t - u t‖ ≤ p t := by
      have he : x t - u (t + 1) = (x t - u t) + (u t - u (t + 1)) := by abel
      have h := norm_add_le (x t - u t) (u t - u (t + 1))
      rw [← he, norm_sub_rev (u t) (u (t + 1))] at h
      dsimp [p]; linarith
    have hp0 : 0 ≤ p t := norm_nonneg _
    have hsquare : ‖x t - u (t + 1)‖ ^ 2 ≤ w t + 2 * D * p t := by
      let a := ‖x t - u (t + 1)‖
      let b := ‖x t - u t‖
      have he : (a - b) * (a + b) ≤ p t * (2 * D) :=
        mul_le_mul hp (by dsimp [a, b]; linarith [hd₁ t ht, hd₂ t ht])
          (by dsimp [a, b]; positivity) hp0
      change a ^ 2 ≤ b ^ 2 + 2 * D * p t
      nlinarith only [he]
    have hcs := real_inner_le_norm (g t) (u (t + 1) - u t)
    have hpg : ⟪g t, u (t + 1) - u t⟫_ℝ ≤ G * p t :=
      hcs.trans (mul_le_mul_of_nonneg_right (hg t ht) hp0)
    have hsplit : ⟪g t, x t - u t⟫_ℝ =
        ⟪g t, x t - u (t + 1)⟫_ℝ + ⟪g t, u (t + 1) - u t⟫_ℝ := by
      rw [← inner_add_right]
      congr 1
      abel
    have hden : 0 < 2 * η := by positivity
    have hh : (loss t (x t) - loss t (u t)) * (2 * η) ≤
        ((w t - w (t + 1)) / (2 * η) + (D / η + G) * p t + η * G ^ 2 / 2) * (2 * η) := by
      calc
        _ ≤ ⟪g t, x t - u t⟫_ℝ * (2 * η) := mul_le_mul_of_nonneg_right (hconv t ht) hden.le
        _ ≤ w t - w (t + 1) + 2 * D * p t + η ^ 2 * G ^ 2 + (G * p t) * (2 * η) := by
          rw [hsplit]
          dsimp [w] at *
          linarith [mul_le_mul_of_nonneg_right hpg hden.le]
        _ = _ := by field_simp [hη.ne']; ring
    exact le_of_mul_le_mul_right hh hden
  have H := Finset.sum_le_sum (s := Finset.range T) (fun t ht ↦ hs t (Finset.mem_range.mp ht))
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_div,
    Finset.sum_range_sub', ← Finset.mul_sum] at H
  have hw : w 0 - w T ≤ D ^ 2 := by
    have h0 := pow_le_pow_left₀ (norm_nonneg _) hstart 2
    dsimp [w]
    linarith [sq_nonneg ‖x T - u T‖]
  have hv := div_le_div_of_nonneg_right hw (by positivity : 0 ≤ 2 * η)
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at H
  have hadd : (∑ t ∈ Finset.range T, (loss t (x t) - loss t (optimum t))) =
      (∑ t ∈ Finset.range T, (loss t (x t) - loss t (u t))) +
        ∑ t ∈ Finset.range T, (loss t (u t) - loss t (optimum t)) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro t _
    ring
  rw [hadd]
  dsimp [p] at H
  nlinarith only [H, hv]

end AFM
