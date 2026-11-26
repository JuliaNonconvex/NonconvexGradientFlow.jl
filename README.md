# NonconvexGradientFlow.jl

Gradient flow optimization algorithms in pure Julia, for the
[Nonconvex.jl](https://github.com/JuliaNonconvex/Nonconvex.jl) ecosystem.

## Status

**Planning** — see [`PLAN.md`](PLAN.md) for the development plan.

`NullSpaceAlg` will implement the null-space gradient flow of
Feppon–Allaire–Dapogny (*Null space gradient flows for constrained
optimization with applications to shape optimization*, ESAIM: COCV 26
(2020) 90): a first-order ODE-based solver for nonlinear equality- and
inequality-constrained problems, combining a null-space step (projection of
the objective gradient onto the cone of feasible directions via a dual QP)
with a range-space Gauss–Newton step. A semidefinite generalization (conic
dual QP over the tangent cone of the PSD cone) is planned as a weak
dependency on
[NonconvexSemidefinite.jl](https://github.com/JuliaNonconvex/NonconvexSemidefinite.jl).

## License

MIT
