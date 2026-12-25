import AFM.CompactSupport
import AFM.Routing
import AFM.Transfer

noncomputable section

namespace AFM

/-- The four endpoint request classes in `eq:priority-transfer-program`. -/
inductive RequestRow (Batch Active Safeguard Selected : Type*) where
  | current : Batch → RequestRow Batch Active Safeguard Selected
  | protectedRow : Active → RequestRow Batch Active Safeguard Selected
  | safeguard : Safeguard → RequestRow Batch Active Safeguard Selected
  | selected : Selected → RequestRow Batch Active Safeguard Selected

variable {X W I B P U S : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [NormedAddCommGroup W] [NormedSpace ℝ W]

/-- A fixed safe-base endpoint and its finite interpolation program. -/
structure EndpointProgram (X W I B P U S : Type*) where
  (ε radius contraction : ℝ)
  nodes : I → X
  nodeTargets : I → W
  owner : RequestRow B P U S → I
  features : RequestRow B P U S → X
  base : X → W
  ordinary : B → W
  pre : X → W
  target : S → W

namespace EndpointProgram

variable (p : EndpointProgram X W I B P U S)

def request : RequestRow B P U S → W
  | .current b => p.ordinary b
  | .protectedRow j => p.pre (p.features (.protectedRow j))
  | .safeguard j => p.pre (p.features (.safeguard j))
  | .selected j => (1 - p.contraction) • p.pre (p.features (.selected j)) + p.contraction • p.target j

/-- These are input checks, including successful merging into distinct nodes.
The raw-feature equality makes the base evaluation unambiguous. -/
structure Admissible : Prop where
  envelope_nonneg : 0 ≤ p.ε
  radius_gt : p.ε < p.radius
  owned : ∀ row, p.features row = p.nodes (p.owner row)
  consistent : ∀ row, p.request row = p.nodeTargets (p.owner row)
  separated : ∀ i j, i ≠ j → 2 * p.radius < dist (address (p.nodes i)) (address (p.nodes j))

variable [Fintype I]

def correction : X → W :=
  residual p.ε p.radius (address ∘ p.nodes) (fun i ↦ p.nodeTargets i - p.base (p.nodes i))

def deploy (z : X) : W := p.base z + p.correction (address z)

/-- Atomic completion is modeled as a pure replacement. The caller supplies
the old predictive state and candidate state, including any mutable components. -/
def commitIf {State : Type*} (accepted : Bool) (old candidate : State) : State :=
  if accepted then candidate else old

@[simp] theorem commitIf_rejected {State : Type*} (old candidate : State) :
    commitIf false old candidate = old := rfl

@[simp] theorem commitIf_accepted {State : Type*} (old candidate : State) :
    commitIf true old candidate = candidate := rfl

/-- The corrected exact-arithmetic oracle. Compact support in ambient address
coordinates requires no additional restriction on program acceptance. -/
structure Guarantee [Fintype S] : Prop where
  current : ∀ b, p.deploy (p.features (.current b)) = p.ordinary b
  finiteProtected : ∀ j, p.deploy (p.features (.protectedRow j)) = p.pre (p.features (.protectedRow j))
  candidateSafeguards : ∀ j, p.deploy (p.features (.safeguard j)) = p.pre (p.features (.safeguard j))
  selectedContraction :
    transferLoss (fun j ↦ p.deploy (p.features (.selected j))) p.target =
      (1 - p.contraction) ^ 2 * transferLoss (fun j ↦ p.pre (p.features (.selected j))) p.target
  selectedComplete : p.contraction = 1 → ∀ j, p.deploy (p.features (.selected j)) = p.target j
  offSupport : ∀ z, (∀ i, p.radius ≤ dist (address z) (address (p.nodes i))) → p.deploy z = p.base z
  guardSilence : ∀ u, (∀ i, p.radius ≤ dist u (address (p.nodes i))) → p.correction u = 0
  coefficientBound : ∀ M ≥ 0, (∀ i, ‖p.nodeTargets i - p.base (p.nodes i)‖ ≤ M) →
    ∀ u, ‖p.correction u‖ ≤ M
  supportSeparation : Pairwise (fun i j ↦ Disjoint
    (Metric.closedBall (address (p.nodes i)) p.radius) (Metric.closedBall (address (p.nodes j)) p.radius))
  compactInAddress : HasCompactSupport p.correction
  compactInRawIfMargin : (∀ i, p.nodeTargets i ≠ p.base (p.nodes i) →
      ‖address (p.nodes i)‖ + p.radius < 1) → HasCompactSupport (p.correction ∘ address)
  genuineProgress : ∀ loss : (B → W) → ℝ, ∀ preLoss : ℝ, 0 < preLoss - loss p.ordinary →
    (preLoss - loss (fun b ↦ p.deploy (p.features (.current b)))) / (preLoss - loss p.ordinary) = 1

theorem complete [Fintype S] [ProperSpace X] (h : p.Admissible) : p.Guarantee := by
  have heq : ∀ row, p.deploy (p.features row) = p.request row :=
    endpoint_matches address p.nodes p.base p.nodeTargets p.features p.owner p.request p.ε p.radius
      h.envelope_nonneg h.radius_gt (fun row ↦ congrArg address (h.owned row))
      (fun row ↦ congrArg p.base (h.owned row)) h.consistent h.separated
  have hcur : (fun b ↦ p.deploy (p.features (.current b))) = p.ordinary := funext (fun b ↦ heq (.current b))
  have hsel (j : S) := heq (.selected j)
  refine ⟨fun b ↦ heq (.current b), fun j ↦ heq (.protectedRow j), fun j ↦ heq (.safeguard j),
    transfer_contraction _ _ _ _ hsel, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro hc j
    simpa [request, hc] using hsel j
  · intro z hz
    unfold deploy correction
    have hzero := residual_zero p.ε p.radius (address ∘ p.nodes)
      (fun i ↦ p.nodeTargets i - p.base (p.nodes i)) (address z) h.radius_gt hz
    rw [hzero, add_zero]
  · exact fun u hu ↦ residual_zero p.ε p.radius _ _ u h.radius_gt hu
  · exact fun M hM hcoeff u ↦ residual_norm_bound p.ε p.radius M _ _ u h.radius_gt hM hcoeff h.separated
  · exact shield_closed_balls_disjoint _ p.radius h.separated
  · exact address_residual_compact p.ε p.radius _ _ h.radius_gt
  · intro hm
    exact raw_residual_compact_of_margin p.ε p.radius _ _ h.envelope_nonneg h.radius_gt
      (fun i hi ↦ hm i (sub_ne_zero.mp hi))
  · intro loss preLoss hp
    rw [hcur, div_self hp.ne']

end EndpointProgram

/-- A capped calibration reports the obstruction and withholds its positive
routing certificate. A feasible threshold has the declared calibrated value. -/
theorem calibration_report (required ceiling : ℝ) :
    (required ≤ ceiling → min required ceiling = required) ∧
    (ceiling < required → min required ceiling = ceiling ∧ ¬required ≤ ceiling) := by
  exact ⟨min_eq_left, fun h ↦ ⟨min_eq_right h.le, h.not_ge⟩⟩

/-- A split only replaces the routing component of this state. -/
theorem split_preserves_protection {Route Protected : Type*} (before : Route × Protected)
    (newRoute : Route) : (newRoute, before.2).2 = before.2 := rfl

end AFM
