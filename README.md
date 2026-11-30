<p align="center">
  <img src="assets/logo.png" width="400" alt="NonconvexGradientFlow.jl logo">
</p>

[![Documentation (stable)](https://img.shields.io/badge/docs-stable-blue.svg)](https://julianonconvex.github.io/NonconvexGradientFlow.jl/stable)
[![Documentation (dev)](https://img.shields.io/badge/docs-dev-blue.svg)](https://julianonconvex.github.io/NonconvexGradientFlow.jl/dev)
[![Build Status](https://github.com/JuliaNonconvex/NonconvexGradientFlow.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaNonconvex/NonconvexGradientFlow.jl/actions)
[![Coverage](https://codecov.io/gh/JuliaNonconvex/NonconvexGradientFlow.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaNonconvex/NonconvexGradientFlow.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![Code Style: Blue](https://img.shields.io/badge/code%20style-Blue-4473c9.svg)](https://github.com/invenia/BlueStyle)
[![JET](https://img.shields.io/badge/%F0%9F%9B%A9%EF%B8%8F_tested_with-JET.jl-233f9a)](https://github.com/aviatesk/JET.jl)

# NonconvexGradientFlow.jl

Gradient flow optimization algorithms in pure Julia, for the
[Nonconvex.jl](https://julianonconvex.github.io/Nonconvex.jl/stable/)
ecosystem.

`NullSpaceAlg` implements the **null-space gradient flow** of
Feppon–Allaire–Dapogny (*Null space gradient flows for constrained
optimization with applications to shape optimization*, ESAIM: COCV 26
(2020) 90): a first-order ODE-based solver for nonlinear equality- and
inequality-constrained problems, with a semidefinite generalization. The
search direction combines a null-space step (the objective gradient
projected onto the null space of the tangency set, identified by a dual
QP) with a Gauss–Newton range-space step, giving exponential feasibility
decay.

```julia
using NonconvexGradientFlow, NonconvexCore

model = Model(x -> sum(abs2, x .- [2.0, 1.0]))
addvar!(model, [-3.0, -3.0], [3.0, 3.0]; init=[0.0, 0.0])
add_ineq_constraint!(model, x -> sum(abs2, x) - 1.0, 0.0)

result = optimize(model, NullSpaceAlg(), [0.0, 0.0])
result.minimizer  # ≈ [0.894, 0.447]
```

Semidefinite constraints are supported when
[NonconvexSemidefinite.jl](https://github.com/JuliaNonconvex/NonconvexSemidefinite.jl)
is loaded (conic dual QP over the tangent cone of the PSD cone).

## Benchmark: pglib-opf (Rosetta AC-OPF)

Default options on the PGLib AC-OPF cases (JuMP-converted models, flat
start), vs Ipopt:

| Case | status | objective | violation | time | Ipopt |
|---|---|---|---|---|---|
| case5 | `:converged` | 17551.89 | 1.1e-7 | 15 s | 17551.89 |
| case14 | `:converged` | 2178.08 | 6.8e-10 | 1 s | 2178.08 |
| case118 | `:max_iter` | 97247.7 | 1.1e-7 | 71 s | 129660 (flow finds a better local optimum) |
| case300 | `:max_iter` | 567272 | 1.0e-5 | 315 s | 565220 (+0.36%) |
| case1354_pegase | `:max_iter` | 1.2644e6 | 1.9e-5 | ~100 min | 1.2611e6 / 1.3e-8 / 193 s |

The large cases end at feasible, near-Ipopt-quality points; the
stationarity residual (the flow's convergence certificate) crawls near
the boundary and is currently closed only partially by the endpoint
Newton polish (`polish = true`), which drives it down while keeping the
violation within tolerance. The published global optima (e.g.
~1.164e6 for case1354_pegase) are not reached from the flat start by
either solver.

See the [documentation](https://julianonconvex.github.io/NonconvexGradientFlow.jl/dev/)
for the quick start, options, theory and the semidefinite extension.

## License

MIT
