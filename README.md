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

See the [documentation](https://julianonconvex.github.io/NonconvexGradientFlow.jl/dev/)
for the quick start, options, theory and the semidefinite extension.

## License

MIT
