import Mathlib

open scoped BigOperators

noncomputable section

namespace AFM

/-- Finite candidate objective at committed evidence, with values in a real normed space. -/
def transferLoss {I V : Type*} [Fintype I] [NormedAddCommGroup V] (f y : I → V) : ℝ :=
  (∑ i, ‖f i - y i‖ ^ 2) / (2 * Fintype.card I)

/-- Selected-candidate objective identity in `prop:safe-transfer`. -/
theorem transfer_contraction {I V : Type*} [Fintype I] [NormedAddCommGroup V] [NormedSpace ℝ V]
    (before after target : I → V) (ξ : ℝ)
    (h : ∀ i, after i = (1 - ξ) • before i + ξ • target i) :
    transferLoss after target = (1 - ξ) ^ 2 * transferLoss before target := by
  have hterm (i : I) : ‖after i - target i‖ ^ 2 = (1 - ξ) ^ 2 * ‖before i - target i‖ ^ 2 := by
    have hv : after i - target i = (1 - ξ) • (before i - target i) := by
      rw [h]
      module
    rw [hv, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  simp_rw [transferLoss, hterm, ← Finset.mul_sum, mul_div_assoc]

theorem transfer_full {I V : Type*} [Fintype I] [NormedAddCommGroup V] [NormedSpace ℝ V]
    (after target : I → V) (h : ∀ i, after i = target i) : transferLoss after target = 0 := by
  simp [transferLoss, h]

/-- Exact ledger with intervening nonincreasing steps, indexed by accepted services. -/
theorem transfer_geometric (D : ℕ → ℝ) (ξ : ℝ) (N : ℕ)
    (h : ∀ n < N, D (n + 1) ≤ (1 - ξ) ^ 2 * D n) :
    D N ≤ (1 - ξ) ^ (2 * N) * D 0 := by
  induction N with
  | zero => simp
  | succ n ih =>
      rw [show 2 * (n + 1) = 2 + 2 * n by omega, pow_add, mul_assoc]
      exact (h n (by omega)).trans
        (mul_le_mul_of_nonneg_left (ih (fun t ht ↦ h t (by omega))) (sq_nonneg _))

/-- Queue counting for a continuously eligible candidate. During a service window,
older competitors come from its initial pool, and selected competitors cannot
precede it again. A pool of size less than `C` cannot fill `C` services. -/
theorem queue_counting {I : Type*} [DecidableEq I] (older : Finset I) (C : ℕ)
    (hc : older.card < C) (selected : Fin C → I) (j : I)
    (hpool : ∀ t, selected t ≠ j → selected t ∈ older)
    (hdistinct : ∀ t u, selected t ≠ j → selected t = selected u → t = u) :
    ∃ t, selected t = j := by
  by_contra! h
  let f (t : Fin C) : older := ⟨selected t, hpool t (h t)⟩
  have hf : Function.Injective f := fun t u he ↦ hdistinct t u (h t) (congrArg Subtype.val he)
  have hcard := Fintype.card_le_of_injective f hf
  simpa using (show ¬C ≤ older.card from not_le_of_gt hc) (by simpa using hcard)

end AFM

namespace AFM

/-- `prop:fair-service` from timestamp invariants. A continuously eligible
candidate `j` remains at its old timestamp until selected. A new eligible
candidate receives a newer timestamp, and every served timestamp advances. -/
theorem least_recently_served {I : Type*} [DecidableEq I] (C : ℕ) (occupied : Finset I)
    (j : I) (hj : j ∈ occupied) (hcap : occupied.card ≤ C)
    (eligible : ℕ → I → Prop) (stamp : ℕ → I → ℕ) (selected : ℕ → I)
    (hjEligible : ∀ t < C, eligible t j)
    (hselected : ∀ t < C, eligible t (selected t))
    (hpriority : ∀ t < C, ∀ i, eligible t i → stamp t (selected t) ≤ stamp t i)
    (hunchanged : ∀ t < C, selected t ≠ j → stamp (t + 1) j = stamp t j)
    (hadvance : ∀ t < C, stamp 0 j < stamp (t + 1) (selected t))
    (hmono : ∀ i, Monotone (fun t ↦ stamp t i))
    (harrival : ∀ t < C, ∀ i, eligible t i → i ∉ occupied → stamp 0 j < stamp t i) :
    ∃ t < C, selected t = j := by
  by_contra! hmiss
  have hfixed : ∀ t ≤ C, stamp t j = stamp 0 j := by
    intro t
    induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro ht
      rw [hunchanged t (by omega) (hmiss t (by omega)), ih (by omega)]
  have hstamp (t : ℕ) (ht : t < C) : stamp t (selected t) ≤ stamp 0 j := by
    rw [← hfixed t ht.le]
    exact hpriority t ht j (hjEligible t ht)
  have hcard : (occupied.erase j).card < C := (Finset.card_erase_lt_of_mem hj).trans_le hcap
  have hpool (t : Fin C) : selected t ∈ occupied.erase j := by
    have hin : selected t ∈ occupied := by
      by_contra hnot
      exact (not_lt_of_ge (hstamp t t.isLt)) (harrival t t.isLt _ (hselected t t.isLt) hnot)
    exact Finset.mem_erase.mpr ⟨hmiss t t.isLt, hin⟩
  have hrepeat (t u : Fin C) (htu : t < u) (heq : selected t = selected u) : False := by
    have htu' : t.val + 1 ≤ u.val := htu
    have hlt : stamp 0 j < stamp u (selected t) :=
      (hadvance t t.isLt).trans_le (hmono (selected t) htu')
    rw [heq] at hlt
    exact (not_lt_of_ge (hstamp u u.isLt)) hlt
  have hdistinct (t u : Fin C) (heq : selected t = selected u) : t = u := by
    rcases lt_trichotomy t u with hlt | h | hgt
    · exact (hrepeat t u hlt heq).elim
    · exact h
    · exact (hrepeat u t hgt heq.symm).elim
  obtain ⟨t, ht⟩ := queue_counting (occupied.erase j) C hcard (fun t ↦ selected t) j
    (fun t _ ↦ hpool t) (fun t u _ heq ↦ hdistinct t u heq)
  exact hmiss t t.isLt ht

end AFM
