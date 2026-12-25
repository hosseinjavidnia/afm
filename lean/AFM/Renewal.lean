import Mathlib

namespace AFM

variable {X V : Type*} [AddCommMonoid V] [Module ℝ V]

/-- Resetting a zero-gated module preserves every observation and hence every
behavior that factors through the gated predictor. -/
theorem zero_gated_reset {Out : Type*} (base oldModule newModule : X → V)
    (behavior : (X → V) → Out) :
    behavior (fun x ↦ base x + (0 : ℝ) • newModule x) =
      behavior (fun x ↦ base x + (0 : ℝ) • oldModule x) := by simp

omit [AddCommMonoid V] [Module ℝ V] in
/-- Pointwise factor in the renewal survival supermartingale proof. -/
theorem renewal_survival_factor (ρ : ℝ) : (1 - ρ) * Real.exp ρ ≤ 1 := by
  have h := Real.add_one_le_exp (-ρ)
  have h' : 1 - ρ ≤ Real.exp (-ρ) := by linarith
  calc
    _ ≤ Real.exp (-ρ) * Real.exp ρ := mul_le_mul_of_nonneg_right h' (Real.exp_pos _).le
    _ = 1 := by rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]

end AFM
