import AFM.Operational
import AFM.Trajectory
import AFM.Resources
import AFM.Frontier
import AFM.Lifecycle
import AFM.Timescales
import AFM.Memory

open MeasureTheory
open scoped ENNReal BigOperators

noncomputable section

namespace AFM

/-- Observable assignment state at a point where positive routing is invoked. -/
structure SeparatedAssignment (X Route : Type*) [MetricSpace X] where
  signature : X
  (centres centroids : Route → X)
  correct : Route
  radius : ℝ
  covered : dist signature (centres correct) ≤ radius
  centroidCovered : ∀ i, dist (centroids i) (centres i) ≤ radius
  separated : ∀ i, correct ≠ i → 4 * radius < dist (centres correct) (centres i)

theorem SeparatedAssignment.unique {X Route : Type*} [MetricSpace X]
    (q : SeparatedAssignment X Route) (i : Route) :
    dist q.signature (q.centroids i) ≤ 2 * q.radius ↔ i = q.correct := by
  constructor
  · intro h
    by_contra hn
    have hb := (separated_routing (q.centres q.correct) (q.centres i) (q.centroids q.correct)
      (q.centroids i) q.signature q.radius q.covered (q.centroidCovered _) (q.centroidCovered _)
      (q.separated i (fun he ↦ hn he.symm))).2
    exact (not_le_of_gt hb) h
  · rintro rfl
    have h := dist_triangle q.signature (q.centres q.correct) (q.centroids q.correct)
    rw [dist_comm (q.centres q.correct) (q.centroids q.correct)] at h
    linarith [q.covered, q.centroidCovered q.correct]

/-- A service window in which the named candidate stays eligible. Availability
counts exclude rounds where a genuine ordinary endpoint or admissible base is
absent. The exact oracle is invoked only when that service's checks pass. -/
structure ServiceWindow (Candidate : Type*) [DecidableEq Candidate] where
  capacity : ℕ
  pool : Finset Candidate
  target : Candidate
  present : target ∈ pool
  bounded : pool.card ≤ capacity
  eligible : ℕ → Candidate → Prop
  stamp : ℕ → Candidate → ℕ
  selected : ℕ → Candidate
  maintained : ∀ t < capacity, eligible t target
  serviceEligible : ∀ t < capacity, eligible t (selected t)
  leastTimestamp : ∀ t < capacity, ∀ i, eligible t i → stamp t (selected t) ≤ stamp t i
  waiting : ∀ t < capacity, selected t ≠ target → stamp (t + 1) target = stamp t target
  served : ∀ t < capacity, stamp 0 target < stamp (t + 1) (selected t)
  chronological : ∀ i, Monotone (fun t ↦ stamp t i)
  arrivals : ∀ t < capacity, ∀ i, eligible t i → i ∉ pool → stamp 0 target < stamp t i

theorem ServiceWindow.nonstarvation {Candidate : Type*} [DecidableEq Candidate]
    (w : ServiceWindow Candidate) : ∃ t < w.capacity, w.selected t = w.target :=
  least_recently_served w.capacity w.pool w.target w.present w.bounded w.eligible w.stamp w.selected
    w.maintained w.serviceEligible w.leastTimestamp w.waiting w.served w.chronological w.arrivals

/-- A certified convex branch of the integrated result. `project` is the
comparison property of the supplied exact Euclidean projection onto the next
retention-compatible set. The moving comparator is held fixed on the final
comparison if required by the chosen indexing. -/
structure ConvexRun (V : Type*) [NormedAddCommGroup V] [InnerProductSpace ℝ V] where
  (loss : ℕ → V → ℝ)
  (iterate feasibleBest unconstrainedBest gradient : ℕ → V)
  (η D G : ℝ)
  horizon : ℕ
  rate : 0 < η
  initial : ‖iterate 0 - feasibleBest 0‖ ≤ D
  diameterNow : ∀ t < horizon, ‖iterate t - feasibleBest t‖ ≤ D
  diameterNext : ∀ t < horizon, ‖iterate t - feasibleBest (t + 1)‖ ≤ D
  gradBound : ∀ t < horizon, ‖gradient t‖ ≤ G
  firstOrder : ∀ t < horizon, loss t (iterate t) - loss t (feasibleBest t) ≤
    @inner ℝ V _ (gradient t) (iterate t - feasibleBest t)
  project : ∀ t < horizon, ‖iterate (t + 1) - feasibleBest (t + 1)‖ ≤
    ‖iterate t - η • gradient t - feasibleBest (t + 1)‖
  feasibleMinimum : ∀ t < horizon, loss t (feasibleBest t) ≤ loss t (iterate t)

namespace ConvexRun

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] (c : ConvexRun V)

def regret : ℝ := ∑ t ∈ Finset.range c.horizon, (c.loss t (c.iterate t) - c.loss t (c.unconstrainedBest t))

def price : ℝ := ∑ t ∈ Finset.range c.horizon, (c.loss t (c.feasibleBest t) - c.loss t (c.unconstrainedBest t))

def path : ℝ := ∑ t ∈ Finset.range c.horizon, ‖c.feasibleBest (t + 1) - c.feasibleBest t‖

theorem bounds : c.price ≤ c.regret ∧ c.regret ≤
    c.price + c.D ^ 2 / (2 * c.η) + (c.D / c.η + c.G) * c.path + c.η * c.G ^ 2 * c.horizon / 2 :=
  ⟨compatibility_cost _ _ _ _ _ c.feasibleMinimum,
    dynamic_regret _ _ _ _ _ _ _ _ _ c.rate c.initial c.diameterNow c.diameterNext
      c.gradBound c.firstOrder c.project⟩

end ConvexRun

/-- Per-history data for the deterministic parts of `thm:main`. Finite row
counts are allowed to vary across time. Certificates are premises about the
chosen trajectory, and no executable arithmetic is presumed exact. -/
structure FrontierTrace (X V W Route Candidate Policy : Type*)
    [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [NormedAddCommGroup W] [NormedSpace ℝ W] [DecidableEq Candidate] where
  (T : ℕ)
  (routing : ℕ → Option (SeparatedAssignment X Route))
  (service : ℕ → Option (ServiceWindow Candidate))
  (accepted normalized : ℕ → Prop)
  (nodeCount batchCount activeCount safeguardCount selectedCount : ℕ → ℕ)
  program : ∀ t, EndpointProgram X W (Fin (nodeCount t)) (Fin (batchCount t))
    (Fin (activeCount t)) (Fin (safeguardCount t)) (Fin (selectedCount t))
  validEndpoint : ∀ t < T, accepted t → (program t).Admissible
  deployed : ℕ → X → W
  endpointIsDeployed : ∀ t < T, accepted t → deployed (t + 1) = (program t).deploy
  preIsDeployed : ∀ t < T, accepted t → (program t).pre = deployed t
  abstention : ∀ t < T, ¬accepted t → deployed (t + 1) = deployed t
  memoryCount : ℕ → ℕ
  memory : ∀ t, MemoryDirection (Fin (memoryCount t)) W
  memoryChecks : ∀ t < T, accepted t → (memory t).Admissible
  behavior : ℕ → BehaviorRound W
  certificates : ∀ t < T, accepted t → (behavior t).Certified
  assimilation : ℕ → NormalizedRound V
  acceptedModels : ∀ t < T, accepted t → normalized t → (assimilation t).Certified
  (preLoss baseLoss size projectedNorm : ℕ → ℝ)
  floor : ℝ
  lossBound : ∀ t ≤ T, floor ≤ preLoss t
  acceptedDescent : ∀ t < T, accepted t → ¬normalized t →
    size t * projectedNorm t / 2 ≤ preLoss t - baseLoss t
  normalizedObservation : ∀ t < T, accepted t → normalized t →
    size t = ‖(assimilation t).baseDelta‖ ∧
      projectedNorm t = ‖(assimilation t).compatible.toLinearMap (assimilation t).gradient‖ ∧
      preLoss t - baseLoss t = (assimilation t).Δbase
  noStep : ∀ t < T, ¬accepted t → size t = 0 ∧ baseLoss t = preLoss t
  wholeInterval : ℕ → ℕ → Prop
  evidence : ℕ → X
  covered : ∀ j t, t < T → wholeInterval j t → accepted t →
    ∃ row : Fin (activeCount t), (program t).features (.protectedRow row) = evidence j
  (truth predicted : ℕ → Policy → ℝ)
  (oracle policy : ℕ → Policy)
  traceError : ℕ → ℝ
  optimal : ∀ t < T, ∀ p, truth t p ≤ truth t (oracle t)
  predictedOptimal : ∀ t < T, ∀ p, predicted t p ≤ predicted t (policy t)
  traceEnvelope : ∀ t < T, ∀ p, |truth t p - predicted t p| ≤ traceError t
  (renewing : ℕ → Prop)
  (base oldModule newModule : ℕ → X → W)
  slot : ℕ → V →ₗ[ℝ] V
  trialGradient : ℕ → V
  trialRate : ℕ → ℝ
  motion : ℕ → V
  trialDirection : ∀ t < T, renewing t → motion t = (-trialRate t) • trialGradient t
  trialPositive : ∀ t < T, renewing t → 0 < trialRate t
  resources : ResourceLimits
  storage : StorageLedger resources
  convex : Option (ConvexRun V)

namespace FrontierTrace

variable {X V W Route Candidate Policy : Type*}
    [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [NormedAddCommGroup W] [NormedSpace ℝ W] [DecidableEq Candidate]
    (s : FrontierTrace X V W Route Candidate Policy)

/-- The pathwise package for items (i)–(viii). The probability-dependent parts
of (i), (iv), (v), and (vi) appear in `StatisticalProtocol.Conclusions`. -/
structure Guarantees : Prop where
  routing : ∀ t q, s.routing t = some q → ∀ i,
    dist q.signature (q.centroids i) ≤ 2 * q.radius ↔ i = q.correct
  serve : ∀ t q, s.service t = some q → ∃ j < q.capacity, q.selected j = q.target
  endpoint : ∀ t < s.T, s.accepted t → (s.program t).Guarantee
  memory : ∀ t < s.T, s.accepted t →
    (s.memory t).empiricalNorm ≤ (s.memory t).empiricalCertificate ∧
      (s.memory t).populationNorm ≤ (s.memory t).empiricalCertificate + (s.memory t).populationAllowance
  retention : ∀ t < s.T, s.accepted t → (s.behavior t).Guarantee
  interval : ∀ j start n, start + n ≤ s.T → (∀ t < n, s.wholeInterval j (start + t)) →
    s.deployed (start + n) (s.evidence j) = s.deployed start (s.evidence j)
  stationarity : ∀ n ≤ s.T, (∑ t ∈ Finset.range n, s.size t * s.projectedNorm t) ≤ 2 *
    (s.preLoss 0 - s.floor + ∑ t ∈ Finset.range n, max (s.preLoss (t + 1) - s.baseLoss t) 0)
  assimilation : ∀ t < s.T, s.accepted t → s.normalized t → (s.assimilation t).Guarantee
  multiscale : ∀ α > (0 : ℝ), α ≤ 1 →
    ∃ c C : ℝ, 0 < c ∧ c ≤ C ∧ ∀ K age : ℕ, 2 ≤ K → 1 ≤ age → age ≤ 2 ^ (K - 2) →
      c * (age : ℝ) ^ (-α) ≤ emaKernel α K age ∧ emaKernel α K age ≤ C * (age : ℝ) ^ (-α)
  singleScale : ∀ α a q C : ℝ, ∀ k : ℕ, 0 < k → 0 < α → 0 < a → 0 < q → 0 < C →
    (∀ n : ℕ, 1 ≤ n → n ≤ 2 * k + 1 →
      (n : ℝ) ^ (-α) / C ≤ a * q ^ (n - 1) ∧ a * q ^ (n - 1) ≤ C * (n : ℝ) ^ (-α)) →
    (((2 * k + 1 : ℕ) : ℝ) / 4) ^ α ≤ C ^ 4
  allocation : ∀ t < s.T, 0 ≤ s.truth t (s.oracle t) - s.truth t (s.policy t) ∧
    s.truth t (s.oracle t) - s.truth t (s.policy t) ≤ 2 * s.traceError t
  reset : ∀ t < s.T, s.renewing t → ∀ x,
    s.base t x + (0 : ℝ) • s.oldModule t x = s.base t x + (0 : ℝ) • s.newModule t x
  renewalMotion : ∀ t < s.T, s.renewing t → (s.slot t) (s.trialGradient t) ≠ 0 →
    (s.slot t) (s.motion t) ≠ 0
  resources : ∀ t, (∑ c, s.storage.occupied t c) ≤ s.storage.multiplier * s.resources.totalWords ∧
    ∀ i, (s.storage.counters t i).size ≤ (t + i + 1).size
  convex : ∀ c, s.convex = some c → c.price ≤ c.regret ∧ c.regret ≤
    c.price + c.D ^ 2 / (2 * c.η) + (c.D / c.η + c.G) * c.path + c.η * c.G ^ 2 * c.horizon / 2

theorem guarantees [ProperSpace X] : s.Guarantees := by
  have he : ∀ t < s.T, s.accepted t → (s.program t).Guarantee :=
    fun t ht ha ↦ (s.program t).complete (s.validEndpoint t ht ha)
  refine ⟨fun _ q _ ↦ q.unique, fun _ q _ ↦ q.nonstarvation,
    he, fun t ht ha ↦ (s.memory t).leakage (s.memoryChecks t ht ha),
    fun t ht ha ↦ (s.behavior t).bounded (s.certificates t ht ha), ?_, ?_,
    fun t ht ha hn ↦ (s.assimilation t).estimates (s.acceptedModels t ht ha hn),
    ema_kernel_power_law, single_exponential_distortion, ?_, ?_, ?_,
    resource_bound s.resources s.storage, fun c _ ↦ c.bounds⟩
  · intro j start n htime hactive
    let obs (t : ℕ) := s.deployed (start + t) (s.evidence j)
    apply interval_exact obs n
    intro t ht
    have ht' : start + t < s.T := by omega
    change s.deployed (start + (t + 1)) (s.evidence j) = s.deployed (start + t) (s.evidence j)
    rw [← Nat.add_assoc]
    by_cases ha : s.accepted (start + t)
    · obtain ⟨row, hrow⟩ := s.covered j (start + t) ht' (hactive t ht) ha
      rw [s.endpointIsDeployed _ ht' ha, ← s.preIsDeployed _ ht' ha, ← hrow]
      exact (he _ ht' ha).finiteProtected row
    · rw [s.abstention _ ht' ha]
  · intro n hn
    apply projected_stationarity _ _ _ _ _ _ (s.lossBound n hn)
    intro t ht
    by_cases ha : s.accepted t
    · by_cases hmode : s.normalized t
      · obtain ⟨hs, hg, hl⟩ := s.normalizedObservation t (ht.trans_le hn) ha hmode
        rw [hs, hg, hl]
        exact ((s.assimilation t).estimates (s.acceptedModels t (ht.trans_le hn) ha hmode)).halfSlope
      · exact s.acceptedDescent t (ht.trans_le hn) ha hmode
    · obtain ⟨hz, hl⟩ := s.noStep t (ht.trans_le hn) ha
      simp [hz, hl]
  · intro t ht
    exact allocation_transfer _ _ _ _ _ (s.optimal t ht) (s.predictedOptimal t ht) (s.traceEnvelope t ht)
  · intro t _ _ x
    simp
  · intro t ht hr hn
    rw [s.trialDirection t ht hr, map_smul]
    exact smul_ne_zero (neg_ne_zero.mpr (s.trialPositive t ht hr).ne') hn

end FrontierTrace

/-- `thm:main`, as the joint theorem for a certified pathwise trace and a law
with the declared statistical certificates. No compactness premise on the raw
features is added to the unconditional acceptance path. -/
theorem integrated_frontier {Ω X V W Route Candidate Policy : Type*}
    [MeasurableSpace Ω] [StandardBorelSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    [NormedAddCommGroup X] [NormedSpace ℝ X] [ProperSpace X]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [NormedAddCommGroup W] [NormedSpace ℝ W] [DecidableEq Candidate]
    (trace : Ω → FrontierTrace X V W Route Candidate Policy)
    (tests : StatisticalProtocol μ) (δ : ℝ≥0∞) (hδ : (∑' j, (tests.event j).budget) ≤ δ) :
    (∀ ω, (trace ω).Guarantees) ∧
    μ {ω | ¬((trace ω).Guarantees ∧ tests.Conclusions ω)} ≤ δ := by
  have hp : ∀ ω, (trace ω).Guarantees := fun ω ↦ (trace ω).guarantees
  refine ⟨hp, ?_⟩
  have he : {ω | ¬((trace ω).Guarantees ∧ tests.Conclusions ω)} = {ω | ¬tests.Conclusions ω} := by
    ext ω
    simp [hp ω]
  rw [he]
  exact tests.joint_bound δ hδ

end AFM

namespace AFM

open MeasureTheory
open scoped ENNReal

/-- The probability-at-least form of the same integrated conclusion. The
exceptional-event bound also holds when only outer measures are available. -/
theorem integrated_frontier_probability {Ω X V W Route Candidate Policy : Type*}
    [MeasurableSpace Ω] [StandardBorelSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    [NormedAddCommGroup X] [NormedSpace ℝ X] [ProperSpace X]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [NormedAddCommGroup W] [NormedSpace ℝ W] [DecidableEq Candidate]
    (trace : Ω → FrontierTrace X V W Route Candidate Policy)
    (tests : StatisticalProtocol μ) (δ : ℝ≥0∞) (hδ : (∑' j, (tests.event j).budget) ≤ δ)
    (hm : MeasurableSet {ω | ¬((trace ω).Guarantees ∧ tests.Conclusions ω)}) :
    1 - δ ≤ μ {ω | (trace ω).Guarantees ∧ tests.Conclusions ω} := by
  have h := (integrated_frontier trace tests δ hδ).2
  have hc : {ω | (trace ω).Guarantees ∧ tests.Conclusions ω} =
      {ω | ¬((trace ω).Guarantees ∧ tests.Conclusions ω)}ᶜ := by ext ω; simp
  rw [hc, prob_compl_eq_one_sub hm]
  exact tsub_le_tsub_left h 1

end AFM
