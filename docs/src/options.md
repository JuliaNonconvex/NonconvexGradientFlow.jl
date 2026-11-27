# Options

`NullSpaceAlg` is configured through [`NullSpaceOptions`](@ref)
(see the [docstrings](docstrings.md) for the full reference).

## Tuning guidance

- `αJ` and `αC` are the (dimensionless) scales of the objective-decreasing
  and feasibility-driving steps. Along the flow, the constraint violation
  decays at least like `e^(-αC t)`; larger `αC` relative to `αJ` favors
  feasibility over objective progress. The defaults (`1`, `1`) are
  appropriate for most problems; on badly scaled benchmarks (e.g. AC-OPF)
  deviating from the balanced ratio can end at poor stationary points —
  tune with care.
- `Δt = :adaptive` (the default) uses the merit function of the paper's
  Lemma 4.1 — `φ(x) = αJ J(x) + ΛᵀC_Ĩ(x) + (αC/2) C_Ĩ(x)ᵀ S C_Ĩ(x)` with
  `S = (DC_Ĩ DC_Ĩᵀ)⁻¹` — halving the step up to `max_step_trials` times
  until the merit decreases. The `S` normalization makes the scheme
  invariant under rescaling of the constraints, so `Δt_init = 1.0` is the
  natural scale. A fixed `Δt` (a positive number) skips the merit check and
  is useful to reproduce the paper's geometric violation decay exactly.
- `integrator = :heun` uses the second-order Heun scheme instead of
  forward Euler (slightly more robust on stiff constraints, at the cost of
  one extra direction evaluation per step).
- `tangency_tol` is the softening distance of the paper's Section 4.1:
  inequality outputs with violation `g_i ≥ -ε_i`, `ε_i = tangency_tol ·
  max(1, ‖∇g_i‖)`, enter the dual QP and the range-space step — the
  constraints are felt slightly before their boundary is crossed, which
  smooths the discontinuity of the vector field at `g_i = 0`.
- `multiplier_tol` is the paper's `tolLag`: dual-QP multipliers below it
  are considered zero when building the tangency set.
- `eliminate_linear_eq = true` eliminates linear equality constraints
  exactly up front with `NonconvexCore.nullspace_transform` (the result is
  mapped back automatically). The flow handles linear equalities natively
  as well; the pre-pass shrinks the per-iterate projections.
- `dual_solver = :activeset` solves the dual QP with an exact active-set
  iteration on the multipliers; `:projected` uses a projected-gradient
  iteration on the dual (warm-started across iterations). Both give the
  same tangency set; the null-space direction itself is always computed
  by an exact (machine-precision) projection.
