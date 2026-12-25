import Mathlib

noncomputable section

namespace AFM

/-- `eq:charge-main`, on nonnegative arguments. -/
def charge (E H s : ℝ) : ℝ := E * s + H * s ^ 2 / 2

theorem charge_mono {E H s t : ℝ} (hE : 0 ≤ E) (hH : 0 ≤ H)
    (hs : 0 ≤ s) (hst : s ≤ t) : charge E H s ≤ charge E H t := by
  have ht := hs.trans hst
  have hsq : s ^ 2 ≤ t ^ 2 := by nlinarith [mul_nonneg (sub_nonneg.mpr hst) (add_nonneg ht hs)]
  unfold charge
  linarith [mul_le_mul_of_nonneg_left hst hE, mul_le_mul_of_nonneg_left hsq hH]

theorem charge_scale_le (E H s η : ℝ) (hH : 0 ≤ H) (hη : η ∈ Set.Icc (0 : ℝ) 1) :
    charge E H (η * s) ≤ η * charge E H s := by
  have h : 0 ≤ H * s ^ 2 * (η * (1 - η)) :=
    mul_nonneg (mul_nonneg hH (sq_nonneg s)) (mul_nonneg hη.1 (sub_nonneg.mpr hη.2))
  unfold charge
  nlinarith only [h]

/-- The maximum on the normalized reference path exists even at zero charge. -/
theorem normalizedPath_exists (E H s η : ℝ) (hH : 0 ≤ H)
    (hη : η ∈ Set.Icc (0 : ℝ) 1) :
    ∃ fraction ∈ Set.Icc (0 : ℝ) 1,
      charge E H (fraction * s) ≤ η * charge E H s ∧
      (∀ r ∈ Set.Icc (0 : ℝ) 1, charge E H (r * s) ≤ η * charge E H s → r ≤ fraction) ∧
      η ≤ fraction ∧ (η = 1 → fraction = 1) := by
  let S := Set.Icc (0 : ℝ) 1 ∩ {r | charge E H (r * s) ≤ η * charge E H s}
  have hf : Continuous (fun r : ℝ ↦ charge E H (r * s)) := by unfold charge; fun_prop
  have hc : IsCompact S := isCompact_Icc.inter_right (isClosed_le hf continuous_const)
  have hηS : η ∈ S := ⟨hη, charge_scale_le E H s η hH hη⟩
  obtain ⟨fraction, hfraction, hm⟩ := hc.exists_isMaxOn ⟨η, hηS⟩ continuous_id.continuousOn
  change fraction ∈ Set.Icc (0 : ℝ) 1 ∧ charge E H (fraction * s) ≤ η * charge E H s at hfraction
  have hlower : η ≤ fraction := hm hηS
  exact ⟨fraction, hfraction.1, hfraction.2, fun r hr hcharge ↦ hm (show r ∈ S from ⟨hr, hcharge⟩),
    hlower, fun he ↦ le_antisymm hfraction.1.2 (he ▸ hlower)⟩

/-- Positive-curvature, positive-budget branch of `eq:safe-radius`. -/
theorem radius_quadratic (E H b : ℝ) (hE : 0 ≤ E) (hH : 0 < H) (hb : 0 < b) :
    let r := 2 * b / (E + Real.sqrt (E ^ 2 + 2 * H * b))
    0 < r ∧ charge E H r = b ∧ ∀ s ≥ 0, (charge E H s ≤ b ↔ s ≤ r) := by
  let z := Real.sqrt (E ^ 2 + 2 * H * b)
  have hrad : 0 < E ^ 2 + 2 * H * b := by positivity
  have hz : 0 < z := Real.sqrt_pos.2 hrad
  have hz2 : z ^ 2 = E ^ 2 + 2 * H * b := Real.sq_sqrt hrad.le
  have hden : 0 < E + z := by linarith
  let r := 2 * b / (E + z)
  have hr : 0 < r := div_pos (by positivity) hden
  have hmul : r * (E + z) = 2 * b := (div_mul_cancel₀ _ hden.ne')
  have hr' : H * r = z - E := by
    apply (mul_left_inj' hden.ne').mp
    calc
      H * r * (E + z) = H * (r * (E + z)) := by ring
      _ = H * (2 * b) := by rw [hmul]
      _ = (z - E) * (E + z) := by nlinarith only [hz2]
  have heq : charge E H r = b := by
    calc
      charge E H r = r * (E + (E + H * r)) / 2 := by unfold charge; ring
      _ = b := by rw [hr']; ring_nf at hmul ⊢; linarith only [hmul]
  refine ⟨hr, heq, fun s hs ↦ ⟨?_, ?_⟩⟩
  · intro hcharge
    by_contra! hlt
    have hdiff : 0 < (s - r) * (E + H * (s + r) / 2) := by
      apply mul_pos (sub_pos.mpr hlt)
      have : 0 < H * (s + r) / 2 := by positivity
      linarith
    unfold charge at hcharge heq
    nlinarith only [hdiff, hcharge, heq]
  · intro hsr
    exact (charge_mono hE hH.le hs hsr).trans heq.le

/-- The remaining branches of `eq:safe-radius`, including the zero-charge cap. -/
theorem capped_radius_zero_charge (cap b : ℝ) (hc : 0 ≤ cap) (hb : 0 ≤ b) :
    cap ∈ Set.Icc (0 : ℝ) cap ∧ charge 0 0 cap ≤ b := by simp [charge, hc, hb]

theorem radius_linear (E b s : ℝ) (hE : 0 < E) :
    charge E 0 s ≤ b ↔ s ≤ b / E := by
  rw [charge, zero_mul, zero_div, add_zero, le_div_iff₀ hE, mul_comm s E]

theorem radius_zero_budget (E H s : ℝ) (hE : 0 ≤ E) (hH : 0 ≤ H) (h : 0 < E + H)
    (hs : 0 ≤ s) : charge E H s ≤ 0 ↔ s = 0 := by
  constructor
  · intro hc
    by_contra he
    have hs' : 0 < s := lt_of_le_of_ne hs (Ne.symm he)
    have hepos : 0 < E ∨ 0 < H := by by_contra! hh; linarith
    unfold charge at hc
    rcases hepos with he' | hh'
    · linarith [mul_pos he' hs', mul_nonneg hH (sq_nonneg s)]
    · have hquad : 0 < H * s ^ 2 := by positivity
      linarith [mul_nonneg hE hs]
  · intro he
    simp [he, charge]

end AFM
