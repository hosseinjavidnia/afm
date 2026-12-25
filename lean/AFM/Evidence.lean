import Mathlib

open MeasureTheory
open scoped ENNReal

namespace AFM

variable {Ω I : Type*} [MeasurableSpace Ω]

/-- Countable lifetime allocation for fixed-time failure events, restarts, or
separate theorem clauses. No independence of the events is needed. -/
theorem lifetime_error_budget [Countable I] (μ : Measure Ω) (failure : I → Set Ω)
    (α : I → ℝ≥0∞) (δ : ℝ≥0∞) (h : ∀ i, μ (failure i) ≤ α i)
    (hbudget : (∑' i, α i) ≤ δ) : μ (⋃ i, failure i) ≤ δ :=
  (measure_iUnion_le failure).trans ((ENNReal.tsum_le_tsum h).trans hbudget)

/-- The split bound follows from the signature crossing alone, even when the
outcome null fails. -/
theorem split_error_budget (μ : Measure Ω) (split signatureCrossing : Set Ω) (α : ℝ≥0∞)
    (hsubset : split ⊆ signatureCrossing) (h : μ signatureCrossing ≤ α) : μ split ≤ α :=
  (measure_mono hsubset).trans h

/-- Future-risk obstruction after a finite history, for a frozen binary predictor
at one fixed address. Both continuations give the same entire prefix. -/
theorem future_risk_obstruction (history : List Bool) (prediction : Bool) :
    ∃ good bad : ℕ → Bool,
      (∀ t < history.length, good t = bad t) ∧
      (∀ t ≥ history.length, good t = prediction ∧ bad t ≠ prediction) := by
  refine ⟨fun t ↦ if t < history.length then history[t]! else prediction,
    fun t ↦ if t < history.length then history[t]! else !prediction, ?_, ?_⟩
  · intro t ht; simp [ht]
  · intro t ht; cases prediction <;> simp [not_lt.mpr ht]

/-- A nonzero numerical tolerance cannot prove exact nonincrease. -/
theorem tolerance_admits_increase (tol : ℝ) (h : 0 < tol) :
    ∃ before after : ℝ, 0 ≤ before ∧ before < after ∧ -tol ≤ before - after := by
  refine ⟨0, tol / 2, le_rfl, by linarith, by linarith⟩

/-- A valid lower bound on the signed progress follows by subtracting the
error envelope. This can be negative even though the observed increment passes
an endpoint tolerance. -/
theorem certified_signed_increment (observed exactDelta err : ℝ)
    (h : |observed - exactDelta| ≤ err) : observed - err ≤ exactDelta := by
  linarith [(abs_le.mp h).2]

end AFM

namespace AFM

open MeasureTheory
open scoped ENNReal

variable {Ω : Type*} [MeasurableSpace Ω]

/-- Ville's bound for the actual first-crossing event, using bounded optional
stopping and continuity from below. Applies to a process after proving the
supermartingale hypothesis under its declared null. -/
theorem ville_crossing (μ : Measure Ω) [IsFiniteMeasure μ]
    (𝒢 : Filtration ℕ ‹MeasurableSpace Ω›) [SigmaFiniteFiltration μ 𝒢]
    (E : ℕ → Ω → ℝ) (hE : Supermartingale E 𝒢 μ) (hnonneg : 0 ≤ E)
    (hinitial : (∫ ω, E 0 ω ∂μ) ≤ 1) (c : ℝ) (hc : 0 < c) :
    μ {ω | ∃ n, c ≤ E n ω} ≤ ENNReal.ofReal (1 / c) := by
  let hit (N : ℕ) := {ω | ∃ n ≤ N, c ≤ E n ω}
  have hevents : {ω | ∃ n, c ≤ E n ω} = ⋃ N, hit N := by
    ext ω
    simp only [Set.mem_setOf_eq, Set.mem_iUnion, hit]
    exact ⟨fun ⟨n, hn⟩ ↦ ⟨n, n, le_rfl, hn⟩, fun ⟨_, n, _, hn⟩ ↦ ⟨n, hn⟩⟩
  have hmono : Monotone hit := fun _ _ hle _ ⟨n, hn, hval⟩ ↦ ⟨n, hn.trans hle, hval⟩
  rw [hevents, hmono.measure_iUnion]
  apply iSup_le
  intro N
  let τ := hitting E (Set.Ici c) 0 N
  have hτ : IsStoppingTime 𝒢 τ := hitting_isStoppingTime hE.adapted measurableSet_Ici
  let v := stoppedValue E τ
  have hv : Integrable v μ := by
    have heq : -(stoppedValue (-E) τ) = v := by
      funext ω
      change -(-(E (τ ω) ω)) = E (τ ω) ω
      exact neg_neg _
    rw [← heq]
    exact (hE.neg.integrable_stoppedValue hτ (fun ω ↦ hitting_le ω)).neg
  have hmeas : MeasurableSet (hit N) := by
    have heq : hit N = ⋃ n : Fin (N + 1), {ω | c ≤ E n ω} := by
      ext ω
      simp only [hit, Set.mem_setOf_eq, Set.mem_iUnion]
      exact ⟨fun ⟨n, hn, h⟩ ↦ ⟨⟨n, Nat.lt_succ_of_le hn⟩, h⟩,
        fun ⟨n, h⟩ ↦ ⟨n, Nat.le_of_lt_succ n.isLt, h⟩⟩
    rw [heq]
    exact MeasurableSet.iUnion (fun n ↦ measurableSet_le measurable_const
      ((hE.stronglyMeasurable n).measurable.le (𝒢.le n)))
  have hhit : ∀ ω ∈ hit N, c ≤ v ω := by
    intro ω hω
    obtain ⟨n, hn, h⟩ := hω
    exact stoppedValue_hitting_mem ⟨n, ⟨Nat.zero_le n, hn⟩, h⟩
  have hstop := hE.neg.expected_stoppedValue_mono (isStoppingTime_const 𝒢 0) hτ
    (fun ω ↦ Nat.zero_le (τ ω)) (fun ω ↦ hitting_le ω)
  rw [stoppedValue_const] at hstop
  change (∫ ω, -(E 0 ω) ∂μ) ≤ ∫ ω, -(v ω) ∂μ at hstop
  rw [integral_neg, integral_neg] at hstop
  have hmass := setIntegral_ge_of_const_le hmeas (measure_ne_top _ _) hhit hv.integrableOn
  have hfull : (∫ ω in hit N, v ω ∂μ) ≤ ∫ ω, v ω ∂μ :=
    setIntegral_le_integral hv (Filter.Eventually.of_forall (fun ω ↦ hnonneg (τ ω) ω))
  have hreal : μ.real (hit N) ≤ 1 / c := (le_div_iff₀ hc).2 (by linarith)
  simpa only [Measure.real, ENNReal.ofReal_toReal (measure_ne_top _ _)] using
    ENNReal.ofReal_le_ofReal hreal

end AFM

namespace AFM

/-- `prop:finite-memory`, with arbitrary persistent states and queries for each
bit. Exact recall would make the encoding injective. -/
theorem finite_memory_obstruction {State : Type*} [Fintype State] (B T : ℕ)
    (hcard : Fintype.card State ≤ 2 ^ B) (hT : B < T)
    (encode : (Fin T → Bool) → State) (readBit : State → Fin T → Bool) :
    ¬∀ history index, readBit (encode history) index = history index := by
  intro h
  have hinj : Function.Injective encode := by
    intro a b hab
    funext i
    rw [← h a i, ← h b i, hab]
  have hle := Fintype.card_le_of_injective encode hinj
  simp only [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] at hle
  have hlt : (2 : ℕ) ^ B < 2 ^ T := Nat.pow_lt_pow_right (by decide) hT
  exact hlt.not_ge (hle.trans hcard)

end AFM
