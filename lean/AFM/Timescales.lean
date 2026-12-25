import AFM.Frontier

open scoped BigOperators

noncomputable section

namespace AFM

/-- `eq:trace` uses a rate of `2⁻¹` at scale zero. -/
def emaRate (k : ℕ) : ℝ := (1 / 2 : ℝ) ^ (k + 1)

def emaKernel (α : ℝ) (K age : ℕ) : ℝ :=
  ∑ k ∈ Finset.range K, emaRate k ^ α * (1 - emaRate k) ^ (age - 1)

private theorem rate_pos (k : ℕ) : 0 < emaRate k := by unfold emaRate; positivity

private theorem rate_half (k : ℕ) : emaRate k ≤ 1 / 2 := by
  unfold emaRate
  rw [pow_succ]
  exact mul_le_of_le_one_left (by norm_num) (pow_le_one₀ (by norm_num) (by norm_num))

private theorem rate_add (k j : ℕ) : emaRate (k + j) = emaRate k * (1 / 2 : ℝ) ^ j := by
  rw [emaRate, show k + j + 1 = k + 1 + j by omega, pow_add, emaRate]

/-- Each admitted age has a dyadic scale in the decisive interval. -/
theorem dyadic_coverage (K : ℕ) (hK : 2 ≤ K) (t : ℝ) (ht : 1 ≤ t)
    (hu : t ≤ (2 : ℝ) ^ (K - 2)) :
    ∃ k < K, (emaRate k * t) ∈ Set.Icc (1 / 4 : ℝ) (1 / 2) := by
  induction K generalizing t with
  | zero => omega
  | succ K ih =>
    by_cases h : t ≤ 2
    · refine ⟨1, by omega, ?_⟩
      constructor <;> norm_num [emaRate] <;> linarith
    · have hK' : 2 ≤ K := by
        by_contra! hsmall
        have he : K + 1 - 2 = 0 := by omega
        rw [he, pow_zero] at hu
        linarith
      have ht' : 1 ≤ t / 2 := by linarith
      have hu' : t / 2 ≤ (2 : ℝ) ^ (K - 2) := by
        rw [show K + 1 - 2 = K - 2 + 1 by omega, pow_succ] at hu
        linarith
      obtain ⟨k, hk, hr⟩ := ih hK' (t / 2) ht' hu'
      refine ⟨k + 1, by omega, ?_⟩
      rw [rate_add, pow_one, mul_assoc, show (1 / 2 : ℝ) * t = t / 2 by ring]
      exact hr

private theorem log_one_sub_lower (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) (1 / 2)) :
    -2 * x ≤ Real.log (1 - x) := by
  have hp : 0 < 1 - x := by linarith [hx.2]
  have h := Real.log_le_sub_one_of_pos (inv_pos.mpr hp)
  rw [Real.log_inv] at h
  have h' : (1 - x)⁻¹ - 1 ≤ 2 * x := by
    rw [← one_div]
    have hb : (1 : ℝ) / (1 - x) ≤ 2 * x + 1 := (div_le_iff₀ hp).mpr (by
      nlinarith [mul_nonneg hx.1 (show 0 ≤ 1 - 2 * x by linarith [hx.2])])
    linarith
  linarith

/-- The selected dyadic term gives the paper's `e⁻¹4⁻ᵅ` lower constant. -/
theorem ema_kernel_lower (α : ℝ) (hα : 0 < α) (K age : ℕ) (hK : 2 ≤ K)
    (hAge : 1 ≤ age) (hRange : age ≤ 2 ^ (K - 2)) :
    Real.exp (-1) * ((1 / 4 : ℝ) ^ α) ≤ (age : ℝ) ^ α * emaKernel α K age := by
  have ht : (1 : ℝ) ≤ age := by exact_mod_cast hAge
  obtain ⟨k, hk, hscaled⟩ := dyadic_coverage K hK age ht (by exact_mod_cast hRange)
  have hr := rate_pos k
  have hp : 0 < 1 - emaRate k := by linarith [rate_half k]
  have hlog := log_one_sub_lower (emaRate k) ⟨hr.le, rate_half k⟩
  have hnat : ((age - 1 : ℕ) : ℝ) ≤ age := by exact_mod_cast Nat.sub_le age 1
  have hdecay : Real.exp (-1) ≤ (1 - emaRate k) ^ (age - 1) := by
    rw [← Real.exp_log hp, ← Real.exp_nat_mul]
    apply Real.exp_le_exp.mpr
    have hmul := mul_le_mul_of_nonneg_left hlog (show (0 : ℝ) ≤ (age - 1 : ℕ) by positivity)
    have hlen := mul_le_mul_of_nonneg_left hnat hr.le
    nlinarith only [hmul, hlen, hscaled.2]
  have hterm : ((1 / 4 : ℝ) ^ α) ≤ (age : ℝ) ^ α * emaRate k ^ α := by
    rw [← Real.mul_rpow (by positivity) hr.le, mul_comm (age : ℝ)]
    exact Real.rpow_le_rpow (by norm_num) hscaled.1 hα.le
  have hsum : emaRate k ^ α * (1 - emaRate k) ^ (age - 1) ≤ emaKernel α K age := by
    apply Finset.single_le_sum (f := fun i ↦ emaRate i ^ α * (1 - emaRate i) ^ (age - 1)) _ (Finset.mem_range.mpr hk)
    intro i _
    have hb : 0 ≤ 1 - emaRate i := by linarith [rate_half i]
    exact mul_nonneg (Real.rpow_nonneg (rate_pos i).le _) (pow_nonneg hb _)
  calc
    _ = (1 / 4 : ℝ) ^ α * Real.exp (-1) := mul_comm _ _
    _ ≤ ((age : ℝ) ^ α * emaRate k ^ α) * (1 - emaRate k) ^ (age - 1) :=
      mul_le_mul hterm hdecay (Real.exp_pos _).le (mul_nonneg (Real.rpow_nonneg (by positivity) _) (Real.rpow_nonneg hr.le _))
    _ ≤ _ := by
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left hsum (by positivity)


private def scaledTerm (α : ℝ) (age k : ℕ) : ℝ :=
  ((age : ℝ) * emaRate k) ^ α * (1 - emaRate k) ^ (age - 1)

private theorem scaled_sum (α : ℝ) (age K : ℕ) :
    (age : ℝ) ^ α * emaKernel α K age = ∑ k ∈ Finset.range K, scaledTerm α age k := by
  unfold emaKernel scaledTerm
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Real.mul_rpow (by positivity) (rate_pos i).le, mul_assoc]

private theorem decay_of_scale (k age : ℕ) (hn : 2 ≤ age) :
    (1 - emaRate k) ^ (age - 1) ≤ Real.exp (-((age : ℝ) * emaRate k) / 2) := by
  have hr := rate_pos k
  have hb : 0 ≤ 1 - emaRate k := by linarith [rate_half k]
  have hpow := pow_le_pow_left₀ hb (Real.one_sub_le_exp_neg (emaRate k)) (age - 1)
  rw [← Real.exp_nat_mul] at hpow
  apply hpow.trans (Real.exp_le_exp.mpr ?_)
  have hs : (age : ℝ) / 2 ≤ ((age - 1 : ℕ) : ℝ) := by
    rw [Nat.cast_sub (by omega : 1 ≤ age), Nat.cast_one]
    have hn' : (2 : ℝ) ≤ age := by exact_mod_cast hn
    linarith
  nlinarith only [mul_le_mul_of_nonneg_right hs hr.le]

private theorem scaled_head (α : ℝ) (hα : 0 < α) (hα1 : α ≤ 1) (age k : ℕ)
    (hn : 2 ≤ age) (hx : (1 / 4 : ℝ) ≤ (age : ℝ) * emaRate k) :
    scaledTerm α age k ≤ 64 / ((age : ℝ) * emaRate k) := by
  let x := (age : ℝ) * emaRate k
  have hx0 : 0 < x := by dsimp [x] at *; linarith
  have hxpow : x ^ α ≤ 4 * x := by
    by_cases h : x ≤ 1
    · have h' := Real.rpow_le_one hx0.le h hα.le
      change (1 / 4 : ℝ) ≤ x at hx
      linarith
    · have h' := Real.rpow_le_self_of_one_le (le_of_not_ge h) hα1
      linarith
  have hexp : (x / 4) ^ 2 ≤ Real.exp (x / 2) := by
    have hb : x / 4 ≤ Real.exp (x / 4) := by linarith [Real.add_one_le_exp (x / 4)]
    have hp := pow_le_pow_left₀ (by positivity : 0 ≤ x / 4) hb 2
    rw [pow_two (Real.exp _), ← Real.exp_add, show x / 4 + x / 4 = x / 2 by ring] at hp
    exact hp
  have hbound : Real.exp (-x / 2) ≤ 16 / x ^ 2 := by
    rw [show -x / 2 = -(x / 2) by ring, Real.exp_neg]
    have hp : 0 < x ^ 2 / 16 := by positivity
    have h' : x ^ 2 / 16 ≤ Real.exp (x / 2) := by nlinarith only [hexp]
    have hh := one_div_le_one_div_of_le hp h'
    rw [one_div] at hh
    convert hh using 1
    have hx2 : x ^ 2 ≠ 0 := pow_ne_zero _ hx0.ne'
    field_simp [hx2]
  unfold scaledTerm
  change x ^ α * (1 - emaRate k) ^ (age - 1) ≤ 64 / x
  have hd : (1 - emaRate k) ^ (age - 1) ≤ Real.exp (-x / 2) := decay_of_scale k age hn
  calc
    _ ≤ 4 * x * (16 / x ^ 2) := mul_le_mul hxpow (hd.trans hbound)
      (pow_nonneg (by linarith [rate_half k]) _) (by positivity)
    _ = _ := by field_simp [hx0.ne']; norm_num

private theorem scaled_tail (α : ℝ) (hα : 0 < α) (age k j : ℕ)
    (hk : (age : ℝ) * emaRate k ≤ 1) :
    scaledTerm α age (k + j) ≤ (((1 / 2 : ℝ) ^ α) ^ j) := by
  let x := (age : ℝ) * emaRate k
  have hx : 0 ≤ x := mul_nonneg (by positivity) (rate_pos k).le
  have hdecay : (1 - emaRate (k + j)) ^ (age - 1) ≤ 1 :=
    pow_le_one₀ (by linarith [rate_half (k+j)]) (by linarith [rate_pos (k+j)])
  unfold scaledTerm
  rw [rate_add, ← mul_assoc, Real.mul_rpow hx (by positivity),
    ← Real.rpow_natCast_mul (by norm_num : 0 ≤ (1/2 : ℝ)),
    mul_comm (j : ℝ) α, Real.rpow_mul_natCast (by norm_num : 0 ≤ (1/2 : ℝ))]
  have hu := Real.rpow_le_one hx hk hα.le
  have hq : 0 ≤ (((1 / 2 : ℝ) ^ α) ^ j) := by positivity
  rw [rate_add] at hdecay
  exact (mul_le_of_le_one_right (mul_nonneg (Real.rpow_nonneg hx _) hq) hdecay).trans
    (mul_le_of_le_one_left hq hu)

private theorem geom_cap (q : ℝ) (hq0 : 0 ≤ q) (hq1 : q < 1) (N : ℕ) :
    (∑ i ∈ Finset.range N, q ^ i) ≤ (1 - q)⁻¹ := by
  rw [← tsum_geometric_of_lt_one hq0 hq1]
  exact (summable_geometric_of_lt_one hq0 hq1).sum_le_tsum _ (fun j _ ↦ pow_nonneg hq0 j)

/-- The upper kernel estimate, with an explicit constant independent of age
and the number of traces. Both sides of the selected scale are geometric. -/
theorem ema_kernel_upper (α : ℝ) (hα : 0 < α) (hα1 : α ≤ 1) (K age : ℕ) (hK : 2 ≤ K)
    (hAge : 1 ≤ age) (hRange : age ≤ 2 ^ (K - 2)) :
    (age : ℝ) ^ α * emaKernel α K age ≤ 512 + (1 - (1 / 2 : ℝ) ^ α)⁻¹ := by
  let q := (1 / 2 : ℝ) ^ α
  have hq0 : 0 ≤ q := by dsimp [q]; positivity
  have hq1 : q < 1 := Real.rpow_lt_one (by norm_num) (by norm_num) hα
  rw [scaled_sum]
  by_cases hsmall : age = 1
  · have htail (j : ℕ) : scaledTerm α age j ≤ q ^ j := by
      have hb : (age : ℝ) * emaRate 0 ≤ 1 := by rw [hsmall]; norm_num [emaRate]
      dsimp [q]
      simpa only [zero_add] using scaled_tail α hα age 0 j hb
    have h := (Finset.sum_le_sum (fun j _ ↦ htail j) :
      (∑ j ∈ Finset.range K, scaledTerm α age j) ≤ ∑ j ∈ Finset.range K, q ^ j)
    linarith [h.trans (geom_cap q hq0 hq1 K)]
  have hn : 2 ≤ age := by omega
  obtain ⟨k, hk, hr⟩ := dyadic_coverage K hK age (by exact_mod_cast hAge) (by exact_mod_cast hRange)
  have ht : (age : ℝ) * emaRate k ≤ 1 := by
    rw [mul_comm]
    exact hr.2.trans (by norm_num)
  have htail : (∑ j ∈ Finset.range (K - k), scaledTerm α age (k + j)) ≤ (1 - q)⁻¹ :=
    (Finset.sum_le_sum (fun j _ ↦ scaled_tail α hα age k j ht)).trans (geom_cap q hq0 hq1 _)
  have hhead : (∑ j ∈ Finset.range k, scaledTerm α age j) ≤ 512 := by
    rw [← Finset.sum_range_reflect (scaledTerm α age) k]
    have hterm (j : ℕ) (hj : j < k) :
        scaledTerm α age (k - 1 - j) ≤ 256 * (1 / 2 : ℝ) ^ j := by
      let i := k - 1 - j
      let x := (age : ℝ) * emaRate i
      let y := (1 / 2 : ℝ) ^ (j + 1)
      have hx0 : 0 < x := by
        have ha : (0 : ℝ) < age := by exact_mod_cast (show 0 < age by omega)
        exact mul_pos ha (rate_pos i)
      have hky : i + (j + 1) = k := by dsimp [i]; omega
      have he : x * y = (age : ℝ) * emaRate k := by
        rw [← hky] at *
        simp [x, y, rate_add, mul_assoc]
      have hy : 0 ≤ y := by dsimp [y]; positivity
      have hy1 : y ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      have hlo : (1 / 4 : ℝ) ≤ x * y := he ▸ (mul_comm (emaRate k) (age : ℝ) ▸ hr.1)
      have hx : (1 / 4 : ℝ) ≤ x := hlo.trans (mul_le_of_le_one_right hx0.le hy1)
      calc
        _ ≤ 64 / x := scaled_head α hα hα1 age i hn hx
        _ ≤ 256 * y := (div_le_iff₀ hx0).2 (by nlinarith only [hlo])
        _ ≤ _ := by
          change 256 * (1 / 2 : ℝ) ^ (j + 1) ≤ 256 * (1 / 2 : ℝ) ^ j
          rw [pow_succ]
          nlinarith only [pow_nonneg (by norm_num : 0 ≤ (1 / 2 : ℝ)) j]
    have h : (∑ j ∈ Finset.range k, scaledTerm α age (k - 1 - j)) ≤
        ∑ j ∈ Finset.range k, 256 * (1 / 2 : ℝ) ^ j :=
      Finset.sum_le_sum (fun j hj ↦ hterm j (Finset.mem_range.mp hj))
    rw [← Finset.mul_sum] at h
    linarith [h, sum_geometric_two_le k]
  rw [← Nat.add_sub_of_le hk.le, Finset.sum_range_add]
  -- The prefix and its translated tail are the two disjoint ranges.
  exact add_le_add hhead htail

/-- The scale-free kernel comparison in `thm:multiscale`. -/
theorem ema_kernel_power_law (α : ℝ) (hα : 0 < α) (hα1 : α ≤ 1) :
    ∃ c C : ℝ, 0 < c ∧ c ≤ C ∧ ∀ K age : ℕ, 2 ≤ K → 1 ≤ age → age ≤ 2 ^ (K - 2) →
      c * (age : ℝ) ^ (-α) ≤ emaKernel α K age ∧
      emaKernel α K age ≤ C * (age : ℝ) ^ (-α) := by
  let c := Real.exp (-1) * ((1 / 4 : ℝ) ^ α)
  let C := 512 + (1 - (1 / 2 : ℝ) ^ α)⁻¹
  refine ⟨c, max c C, by dsimp [c]; positivity, le_max_left .., ?_⟩
  intro K age hK hA hRange
  have ha : 0 < (age : ℝ) := by exact_mod_cast (show 0 < age by omega)
  have hp := Real.rpow_pos_of_pos ha α
  rw [Real.rpow_neg ha.le, ← div_eq_mul_inv, ← div_eq_mul_inv]
  constructor
  · apply (div_le_iff₀ hp).mpr
    rw [mul_comm]
    exact ema_kernel_lower α hα K age hK hA hRange
  · apply (le_div_iff₀ hp).mpr
    rw [mul_comm]
    exact (ema_kernel_upper α hα hα1 K age hK hA hRange).trans (le_max_right ..)

end AFM

namespace AFM

/-- `thm:single` in an equivalent fourth-power form. The horizon is `2k+1`,
and the target profile at age `n` is `n^(-α)`. -/
theorem single_exponential_distortion (α a q C : ℝ) (k : ℕ) (hk : 0 < k)
    (hα : 0 < α) (ha : 0 < a) (hq : 0 < q) (hC : 0 < C)
    (fit : ∀ n : ℕ, 1 ≤ n → n ≤ 2 * k + 1 →
      (n : ℝ) ^ (-α) / C ≤ a * q ^ (n - 1) ∧ a * q ^ (n - 1) ≤ C * (n : ℝ) ^ (-α)) :
    (((2 * k + 1 : ℕ) : ℝ) / 4) ^ α ≤ C ^ 4 := by
  let H : ℝ := ↑(2 * k + 1 : ℕ)
  let m : ℝ := ↑(k + 1 : ℕ)
  have hH : 0 < H := by dsimp [H]; positivity
  have hm : 0 < m := by dsimp [m]; positivity
  have h1 := (fit 1 (by omega) (by omega)).1
  have hmid := (fit (k + 1) (by omega) (by omega)).2
  have hlast := (fit (2 * k + 1) (by omega) (by omega)).1
  simp only [Nat.cast_one, Real.one_rpow, Nat.sub_self, pow_zero, mul_one] at h1
  have hgmid : a * q ^ (k + 1 - 1) = a * q ^ k := by rw [Nat.add_sub_cancel]
  rw [hgmid] at hmid
  have hge : (a * q ^ k) ^ 2 = a * (a * q ^ (2 * k + 1 - 1)) := by
    rw [Nat.add_sub_cancel, two_mul, pow_add]
    ring
  have hbound := exponential_midpoint_distortion 1 (m ^ (-α)) (H ^ (-α))
    a (a * q ^ k) (a * q ^ (2 * k + 1 - 1)) C hC (by norm_num) (Real.rpow_pos_of_pos hH _)
    (Real.rpow_pos_of_pos hm _) h1 hlast (by positivity) hmid hge
  have he : 1 * H ^ (-α) / (m ^ (-α)) ^ 2 = (m ^ 2 / H) ^ α := by
    have hpow : (m ^ 2) ^ α = (m ^ α) ^ 2 := by
      calc
        (m ^ (2 : ℕ)) ^ α = (m ^ (2 : ℝ)) ^ α := by rw [Real.rpow_two]
        _ = m ^ ((2 : ℝ) * α) := (Real.rpow_mul hm.le _ _).symm
        _ = m ^ (α * (2 : ℝ)) := by rw [mul_comm]
        _ = (m ^ α) ^ 2 := by rw [Real.rpow_mul hm.le, Real.rpow_two]
    rw [one_mul, Real.rpow_neg hH.le, Real.rpow_neg hm.le, inv_pow,
      Real.div_rpow (sq_nonneg m) hH.le, hpow]
    field_simp [(Real.rpow_pos_of_pos hH α).ne', (Real.rpow_pos_of_pos hm α).ne']
  rw [he] at hbound
  have hbase : H / 4 ≤ m ^ 2 / H := by
    apply (le_div_iff₀ hH).mpr
    have hl : H ≤ 2 * m := by dsimp [H, m]; push_cast; linarith
    nlinarith [mul_nonneg (sub_nonneg.mpr hl) (show 0 ≤ 2 * m + H by positivity)]
  exact (Real.rpow_le_rpow (by positivity) hbase hα.le).trans hbound

end AFM
