"""
    NonconvexGradientFlow.jl

Gradient flow optimization algorithms in pure Julia, for the
[Nonconvex.jl](https://github.com/JuliaNonconvex/Nonconvex.jl) ecosystem.

The package implements the null-space gradient flow of Feppon–Allaire–Dapogny
(*Null space gradient flows for constrained optimization with applications to
shape optimization*, ESAIM: COCV 26 (2020) 90): a first-order ODE-based solver
for nonlinear equality- and inequality-constrained problems. The search
direction combines

- a **null-space step** `ξ_J`: the projection of the objective gradient onto
  the cone of feasible directions, computed by solving a dual quadratic
  program whose size equals the number of active or violated constraints, and
- a **range-space step** `ξ_C`: a Gauss–Newton direction that decreases the
  violation of the constraints at (at least) an exponential rate.

Semidefinite constraints (`P(x) ⪰ 0`) are supported through the
`NonconvexSemidefiniteGradientFlowExt` extension, which lives in
[NonconvexSemidefinite.jl](https://github.com/JuliaNonconvex/NonconvexSemidefinite.jl)
and loads automatically when both packages are loaded: the cone of
feasible directions becomes conic, over the tangent cone of the positive
semidefinite cone.

Main entry points:

- [`NullSpaceAlg`](@ref) — the optimizer,
- [`NullSpaceOptions`](@ref) — its options,
- [`NullSpaceResult`](@ref) — the result with multipliers and trajectory.
"""
module NonconvexGradientFlow

export NullSpaceAlg, NullSpaceOptions, NullSpaceResult

using Reexport, Parameters, LinearAlgebra, SparseArrays, Random
@reexport using NonconvexCore
using NonconvexCore:
    VecModel,
    AbstractOptimizer,
    AbstractModel,
    Objective,
    VectorOfFunctions,
    AbstractResult,
    GenericResult,
    Tolerance,
    ConvergenceState,
    NoCallback
import NonconvexCore: Workspace, optimize!

include("options.jl")
include("dualqp.jl")
include("flow.jl")

end
