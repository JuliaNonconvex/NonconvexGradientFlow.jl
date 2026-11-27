# NEWS

## 0.1.0

Initial release: `NullSpaceAlg`, the null-space gradient flow of
Feppon–Allaire–Dapogny (ESAIM: COCV 26 (2020) 90).

- **The null-space gradient flow**: the search direction combines a
  null-space step (the projection of the objective gradient onto the null
  space of the tangency set, identified by a dual quadratic program whose
  size equals the number of active or violated constraints) with a
  *coupled* Gauss–Newton range-space step, giving exponential feasibility
  decay. Forward Euler and Heun integrators, adaptive steps via the
  paper's Lemma 4.1 merit function (whose gradient is exactly the flow
  direction), ε-softened constraint sets, KKT termination via the
  dual-QP multipliers, warm starts, callbacks, `keep_all` trajectories
  and full `NullSpaceResult` reporting (equality, inequality and conic
  multipliers, tangency sets, violation history, flow time).
- **Exact derivatives for converted models**: the AD runs on the raw
  (FlattenedFunction) constraints and objective, hitting Core's
  specialized JuMP-evaluator Jacobians and the ChainRules rrules —
  differentiating closures instead can silently return wrong gradients
  for JuMP-converted models.
- **Objective auto-scaling** (`objective_scale = :auto`): the scheme is
  invariant under constraint rescaling but not under objective rescaling,
  so badly scaled objectives (e.g. AC-OPF costs) destabilize the flow;
  the objective is minimized scaled by `max(1, ‖∇J(x₀)‖∞)` with the
  minimum and multipliers mapped back.
- **Semidefinite support** (`NonconvexSemidefiniteGradientFlowExt`, a
  weak-dep extension of NonconvexSemidefinite.jl that loads when both
  packages are loaded): the conic dual QP over the tangent cone of the
  positive semidefinite cone identifies the PSD blocks the trajectory
  stays tangent to; violated blocks re-enter the feasible domain or stay
  tangent per the dual's decision; boundary-near blocks are stabilized
  onto the barrier; step-size safety near the boundary prevents discrete
  limit cycles.
- **Ecosystem integration**: Core 2 capabilities declaration, the
  Workspace/`optimize!` protocol, linear-equality elimination via
  `NonconvexCore.nullspace_transform` (opt-in), composability as a
  sub-solver of the other meta-algorithms.
- **Benchmarked on the rosetta suite's smallest problem** (PGLib
  `case5` AC-OPF): converges to the Ipopt reference
  (`f = 17551.891`, violation `5e-11`, 1488 iterations, ~10 s) where the
  augmented Lagrangian reference stalls at 200 outer iterations.
- Full test coverage: analytic direction checks, property tests of the
  dual QP against brute-force KKT enumeration, KKT multiplier-sign
  checks, the paper's geometric violation decay, known-optimum NLP/SDP
  benchmarks, rank-degenerate boundary problems, capability rejections,
  Aqua and JET.
- Full documentation: DocumenterFragments fragment (introduction, quick
  start, options, theory, semidefinite constraints, result, docstrings).
