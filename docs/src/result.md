# Result

See [`NullSpaceResult`](@ref) in the [docstrings](docstrings.md) for the
full field reference.

## Interpreting the result

- `status` is `:converged` when the KKT residual
  `max(‖ξ_J‖_∞, violation)` and the maximum violation are below the
  tolerances of the `NonconvexCore.Tolerance`,
  `:stalled` when the step size collapsed, and `:max_iter` otherwise.
- `multipliers` is the tuple `(λ, μ, Λ)` of the last iterate: `λ` are the
  equality multipliers, `μ ≥ 0` the inequality multipliers (full length —
  zeros on the inactive outputs), and `Λ` the conic multipliers of the
  semidefinite blocks (`nothing` when there are none), each negative
  semidefinite and supported on the zero eigenspace of its block.
- `active_sets` is the last inequality working set — the tangency set `Î`
  the trajectory stayed tangent to.
- `violation_history` has one entry per iteration (the violation after
  each step); with `keep_all = true`, `trajectory` stores
  `(x, f(x), violation)` for every iterate.
- `flow_time` is the total discrete flow time `Σ Δt`.

## Composition

`NullSpaceAlg` is a regular `NonconvexCore.AbstractOptimizer` and composes
with the ecosystem: it can be the sub-solver of `AugLagAlg`, `BarrierAlg`
or `HyperoptAlg`, restarted with `NonconvexMultistart`, and its terminal
multipliers can warm-start other algorithms.
