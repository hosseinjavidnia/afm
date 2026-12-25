# AFM formalization in Lean

This project formalizes the mathematical guarantees of Adaptive Functional Metaplasticity (AFM). The root module `AFM.lean` imports the full development. [Root module](AFM.lean)

## Build and inspect the proofs

Lean and Mathlib are pinned to 4.24.0 by `lean-toolchain` and the Lake configuration. A fresh checkout needs Git and network access to fetch dependencies and the Mathlib cache. With Elan installed, or with the `bin` directory of a Lean 4.24.0 installation on `PATH`, run these commands from the repository root.

```sh
cd lean
lake exe cache get
lake build AFM
```

On a fresh setup, `lake exe cache get` downloads the prebuilt Mathlib modules. With matching dependencies already cached, run `lake build AFM` directly from `lean/`. The build treats warnings as errors. Lake stores dependencies and compiled artifacts in the Git-ignored `.lake/` directory, which can take several gigabytes locally. Distribute the source folder without `.lake/`.

To inspect the main theorem and the compact-support criterion, run this from `lean/` after building.

```sh
lake env lean --stdin <<'EOF'
import AFM
#check AFM.integrated_frontier
#check AFM.raw_residual_compact_iff
#print axioms AFM.integrated_frontier
EOF
```

The axiom report for `AFM.integrated_frontier` lists `propext`, `Classical.choice`, and `Quot.sound`.

## The integrated theorem

`AFM.integrated_frontier` formalizes the eight clauses of `thm:main` over a finite horizon. Given a certified trace for each outcome and a statistical protocol with a total error budget of at most `δ`, it proves the deterministic guarantees on every modeled trajectory and bounds the measure of joint failure by `δ`. The bound combines the failure events using a union bound. `AFM.integrated_frontier_probability` gives the corresponding success probability of at least `1 − δ` when the failure event is measurable. [Main theorem](AFM/Integrated.lean)

`FrontierTrace` records the deterministic premises, including the directional Taylor bounds, sketch and trace bounds, routing and service invariants, and resource capacities. `StatisticalProtocol` records the conditional moment-generating-function and supermartingale hypotheses, admission checks, and error allocations. [Trace hypotheses](AFM/Integrated.lean) · [Statistical hypotheses](AFM/Lifecycle.lean)

Applying the theorem to a Python run requires checking that the trainer and its floating-point computations satisfy those premises. Benchmark measurements require validation against the run outputs.

## Proof map

| Clause of `thm:main` | Guarantees and supporting lemmas | Lean files |
| --- | --- | --- |
| (i) Routing, transfer, and consolidation | `SeparatedAssignment.unique` proves separated routing. `ServiceWindow.nonstarvation` bounds the waiting window from eligibility and timestamps. `EndpointProgram.complete` proves current and protected equality, candidate safeguards, and the selected transfer contraction. `StatisticalProtocol.onGood` gives the commitment and activation guarantees. | [Routing](AFM/Routing.lean), [Shield](AFM/Shield.lean), [Transfer](AFM/Transfer.lean), [Operational](AFM/Operational.lean), [Lifecycle](AFM/Lifecycle.lean) |
| (ii) Whole-behavior retention | `MemoryDirection.leakage` derives a leakage bound from weighted sketch energy and transport certificates. `BehaviorRound.bounded` bounds fixed-shield, deployed, and evaluator drift. `FrontierTrace.guarantees` gives exact finite retention for covered rows and atomic abstention. | [Memory](AFM/Memory.lean), [Retention](AFM/Retention.lean), [Trajectory](AFM/Trajectory.lean) |
| (iii) Non-convex adaptation | `NormalizedRound.estimates` proves the normalized path bound, full assimilation at `η = 1`, half-slope descent, and the persistent progress ratio from the Taylor inputs. `movement_liminf_zero` gives arbitrarily small projected norms arbitrarily late under the movement and variation hypotheses. | [Charge](AFM/Charge.lean), [Assimilation](AFM/Assimilation.lean), [Trajectory](AFM/Trajectory.lean) |
| (iv) Metaplastic allocation | `ema_kernel_power_law` bounds the dyadic EMA bank and `single_exponential_distortion` gives a lower bound for a single exponential. `allocation_transfer` transfers a trace perturbation bound to the policy score. `spectral_frontier` proves the minimax value from the Rayleigh bounds. `hedge_potential` and `hedge_on_good_event` give the deterministic and sampled regret bounds. | [Timescales](AFM/Timescales.lean), [Frontier](AFM/Frontier.lean), [Spectral](AFM/Spectral.lean), [Hedge](AFM/Hedge.lean) |
| (v) Reopening and refinement | `ville_crossing` bounds first-crossing probabilities. `split_error_budget` charges split decisions to signature evidence. The delay proof accounts for existing history and late noise. `delay_count_suffices` checks the constant `C = 32`. | [Evidence](AFM/Evidence.lean), [Statistical](AFM/Statistical.lean), [Delay](AFM/Delay.lean), [Lifecycle](AFM/Lifecycle.lean) |
| (vi) Renewal | `zero_gated_reset` preserves the deployed function at reset. `FrontierTrace.guarantees` gives nonzero trial-slot movement under the stated positivity and compatibility hypotheses. `renewalEvent` uses the survival wealth certificate at a cumulative-richness crossing. | [Renewal](AFM/Renewal.lean), [Statistical](AFM/Statistical.lean) |
| (vii) Bounded resources | `resource_bound` counts words and bounds counter bit lengths using fixed capacities. `shield_node_capacity` checks merge counts against the evidence and batch limits. | [Resources](AFM/Resources.lean) |
| (viii) Convex global performance | `ConvexRun.bounds` proves the compatibility-price lower bound and the dynamic-regret upper bound using convex first-order and next-feasible-comparator projection inequalities. | [Regret](AFM/Regret.lean), [Integrated](AFM/Integrated.lean) |

## Compact support of the shield

The shield acts on transformed addresses `u = ι(z)`, where `ι(z) = z / √(1 + ‖z‖²)`. `AFM.address_residual_compact` shows that the address-space shield has compact support inside the finite union of its closed support balls. The deployed predictor follows the base wherever the transformed address falls outside that union. [Support proofs](AFM/CompactSupport.lean) · [Endpoint theorem](AFM/Operational.lean)

In positive-dimensional Euclidean feature space, take centers in the open unit ball, a common outer radius `r`, and a plateau radius `0 ≤ ε < r`. When distinct centers are more than `2r` apart, `AFM.raw_residual_compact_iff` proves that the raw-space pullback has compact support exactly when `‖uᵢ‖ + r < 1` for every center `uᵢ` whose bump coefficient is nonzero. The address map approaches the unit sphere along raw rays, so even a ball tangent to the sphere can yield nonzero residuals arbitrarily far out. [Raw-space criterion](AFM/CompactSupport.lean)

Exact interpolation, guard silence, transfer contraction, and a deployed progress ratio of one for a loss-decreasing ordinary step follow from the endpoint program's admissibility conditions. If the interior margin were added as an execution requirement, it could also reject transactions that satisfy those conditions. [Endpoint theorem](AFM/Operational.lean)

## Python transfer ledger

`tolerance_admits_increase` shows that an objective increase can pass a positive acceptance tolerance. `certified_signed_increment` shows that subtracting a valid error envelope from the observed decrease gives a lower bound on the exact decrease. The Python ledger uses certified endpoint errors to round that lower bound outward and account for possible damage. [Numerical lemmas](AFM/Evidence.lean) · [Python implementation](../afmvision/afm/transfer_ledger.py)
