# NonconvexGradientFlow.jl

```@docs
NonconvexGradientFlow
```

Gradient flow optimization algorithms in pure Julia, for the
[Nonconvex.jl](https://julianonconvex.github.io/Nonconvex.jl/stable/)
ecosystem.

`NullSpaceAlg` implements the **null-space gradient flow** of
Feppon–Allaire–Dapogny (*Null space gradient flows for constrained
optimization with applications to shape optimization*, ESAIM: COCV 26
(2020) 90): a first-order, ordinary-differential-equation (ODE) based
solver for nonlinear equality- and inequality-constrained problems. The
search direction combines

- a **null-space step** `ξ_J` — the projection of the objective gradient
  onto the null space of the *tangency set* (the active or violated
  constraints aligned with the gradient, identified by a dual quadratic
  program whose size equals the number of active or violated constraints),
  and
- a **range-space step** `ξ_C` — a Gauss–Newton direction that decreases
  the violation of the constraints at (at least) an exponential rate
  `e^(-αC t)`.

The ODE is integrated with forward Euler (or Heun) and an adaptive step
size based on the paper's merit function, whose gradient is exactly the
flow direction. Semidefinite constraints (`P(x) ⪰ 0`) are supported
through the `NonconvexSemidefiniteGradientFlowExt` extension, which lives
in [NonconvexSemidefinite.jl](https://github.com/JuliaNonconvex/NonconvexSemidefinite.jl)
and loads automatically when both packages are loaded: the dual QP becomes
conic, over the tangent cone of the positive semidefinite cone.

## Installation

```julia
import Pkg
Pkg.add("NonconvexGradientFlow")
```

## Related packages

- [NonconvexCore.jl](https://github.com/JuliaNonconvex/NonconvexCore.jl) — the model layer
- [NonconvexSemidefinite.jl](https://github.com/JuliaNonconvex/NonconvexSemidefinite.jl) — the semidefinite extension
- [NonconvexAugLagLab.jl](https://github.com/JuliaNonconvex/NonconvexAugLagLab.jl) — the augmented Lagrangian meta-algorithm

## License

MIT
