import Mathlib

namespace AFM

variable {V W : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
  [FiniteDimensional ℝ V] [NormedAddCommGroup W] [NormedSpace ℝ W]

/-- The subspace-intersection argument used by the local spectral frontier. -/
theorem unit_in_intersection (S U : Submodule ℝ V)
    (hdim : Module.finrank ℝ V < Module.finrank ℝ S + Module.finrank ℝ U) :
    ∃ v : V, v ∈ S ∧ v ∈ U ∧ ‖v‖ = 1 := by
  have hpos : 0 < Module.finrank ℝ (S ⊓ U : Submodule ℝ V) := by
    have he := S.finrank_sup_add_finrank_inf_eq U
    have hle := Submodule.finrank_le (S ⊔ U)
    omega
  have hn : S ⊓ U ≠ ⊥ := by
    intro h
    rw [h, finrank_bot] at hpos
    omega
  obtain ⟨v, hmem, hv⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hn
  have hnorm : 0 < ‖v‖ := norm_pos_iff.mpr hv
  exact ⟨‖v‖⁻¹ • v, S.smul_mem _ hmem.1, U.smul_mem _ hmem.2, by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hnorm.le), inv_mul_cancel₀ hnorm.ne']⟩

/-- `thm:spectral`, in its equivalent min-max form given the top and tail
spectral subspaces. The hypothesis on each subspace is the Rayleigh bound
supplied by the singular decomposition. -/
theorem spectral_frontier (J : V →ₗ[ℝ] W) (r : ℕ) (σ : ℝ) (high tail : Submodule ℝ V)
    (hr : r < Module.finrank ℝ V)
    (hhigh : Module.finrank ℝ high = r + 1)
    (htail : Module.finrank ℝ tail = Module.finrank ℝ V - r)
    (hge : ∀ v ∈ high, ‖v‖ = 1 → σ ≤ ‖J v‖)
    (hle : ∀ v ∈ tail, ‖v‖ = 1 → ‖J v‖ ≤ σ) :
    (∀ S : Submodule ℝ V, Module.finrank ℝ S = Module.finrank ℝ V - r →
      ∃ v : V, v ∈ S ∧ ‖v‖ = 1 ∧ σ ≤ ‖J v‖) ∧
    (∀ v ∈ tail, ‖v‖ = 1 → ‖J v‖ ≤ σ) ∧
    (∃ v : V, v ∈ tail ∧ ‖v‖ = 1 ∧ ‖J v‖ = σ) := by
  have lower (S : Submodule ℝ V) (hs : Module.finrank ℝ S = Module.finrank ℝ V - r) :
      ∃ v : V, v ∈ S ∧ ‖v‖ = 1 ∧ σ ≤ ‖J v‖ := by
    obtain ⟨v, hv, hh, hn⟩ := unit_in_intersection S high (by omega)
    exact ⟨v, hv, hn, hge v hh hn⟩
  refine ⟨lower, hle, ?_⟩
  obtain ⟨v, hv, hn, hh⟩ := lower tail htail
  exact ⟨v, hv, hn, le_antisymm (hle v hv hn) hh⟩

end AFM
