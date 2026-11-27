# Semidefinite constraints

Semidefinite constraints `P(x) ⪰ 0` (`add_sd_constraint!`) are supported
through the `NonconvexSemidefiniteGradientFlowExt` extension, which lives
in [NonconvexSemidefinite.jl](https://github.com/JuliaNonconvex/NonconvexSemidefinite.jl)
and loads automatically when both packages are loaded. Without it, a model
with semidefinite constraints raises an informative error:

```julia
julia> using NonconvexGradientFlow, NonconvexCore

julia> m = Model(x -> sum(abs2, x))
       addvar!(m, fill(-2.0, 4), fill(2.0, 4))
       add_sd_constraint!(m, x -> x, 2)
       optimize(m, NullSpaceAlg(), ones(4))
ERROR: ArgumentError: The model has semidefinite constraints but NonconvexSemidefinite is not loaded; ...
```

## The conic null-space projection

For a semidefinite constraint `P(x) ⪰ 0` the cone of feasible directions at
`x` is `{d : DP(x)[d] ∈ T_{S₊ⁿ}(P(x))}` where the tangent cone of the PSD
cone at `A` is

```math
T_{S_+^n}(A) = \{ H = H^\mathsf{T} : q^\mathsf{T} H q \geq 0 \ \forall\, q \in \ker A \}.
```

With `Q₀` the eigenvectors of `A` with eigenvalue ≤ `rank_tol`,
`H ∈ T(A) ⇔ Q₀ᵀ H Q₀ ⪰ 0`. The conic dual QP

```math
\min_{\lambda,\ \mu \geq 0,\ S_j \preceq 0}
\Big\| ∇J + Dg^\mathsf{T}\lambda + Dh^\mathsf{T}\mu
      + \sum_j DP_j[\,\cdot\,]^*\big(Q_{0,j} S_j Q_{0,j}^\mathsf{T}\big) \Big\|^2
```

identifies the PSD blocks the trajectory stays tangent to: the conic
multipliers `Λ_j = Q_{0,j} S_j Q_{0,j}^\mathsf{T} ⪯ 0` (reported in the
result) are nonzero exactly for the tangency blocks.

## Violated and rank-deficient blocks

- **Violated blocks** (`λmin(P) < -rank_tol`) enter the conic QP like the
  active ones: the tangent cone at `Π_{S₊ⁿ}(P)` is spanned by the
  eigenvectors of `P` with eigenvalue ≤ `rank_tol`, so the dual decides
  whether the flow stays tangent to the block or lets it re-enter the
  feasible domain. The range-space step is the Gauss–Newton direction on
  `Π_{S₋ⁿ}(P)`, driving the violation down exponentially.
- **Boundary-near blocks** (`0 ≤ λmin(P) ≤ tangency_tol`) receive a signed
  range step `λmin · u_min u_minᵀ` that stabilizes them onto the barrier
  (the PSD analogue of the paper's `Ĩ_ε` stabilization of the scalar
  constraints).
- **Step-size safety**: near the boundary, the eigenvector rotation can
  regenerate violation faster than the Gauss–Newton pull when the step is
  too large (a discrete 2-cycle around the boundary). The flow caps the
  step so the per-step change of a violated block stays within half its
  violation scale.

## Example

Projecting a symmetric matrix onto the PSD cone (requires a
NonconvexSemidefinite release shipping the
`NonconvexSemidefiniteGradientFlowExt` extension):

```julia
using NonconvexGradientFlow, NonconvexCore, NonconvexSemidefinite, LinearAlgebra

M = [1.0 0.5; 0.5 -1.0]
model = Model(x -> sum(abs2, x - vec(M)))
addvar!(model, fill(-5.0, 4), fill(5.0, 4); init=[1.0, 0.0, 0.0, 1.0])
add_sd_constraint!(model, x -> x, 2)

result = optimize(model, NullSpaceAlg(), [1.0, 0.0, 0.0, 1.0])
X = reshape(result.minimizer, 2, 2)
println("λ(X) = ", eigvals(Symmetric(X)))
```

A linear SDP against its known optimum — `max tr(C X)` s.t. `X ⪰ 0`,
`tr(X) ≤ 1` with `C = diag(2, 1)` has the solution `X* = diag(1, 0)`:

```julia
using NonconvexGradientFlow, NonconvexCore, NonconvexSemidefinite, LinearAlgebra

C = [2.0 0.0; 0.0 1.0]
model = Model(x -> -dot(vec(C), x))
addvar!(model, fill(-3.0, 4), fill(3.0, 4); init=[0.5, 0.0, 0.0, 0.5])
add_sd_constraint!(model, x -> x, 2)
add_ineq_constraint!(model, x -> x[1] + x[4] - 1.0, 0.0)

result = optimize(model, NullSpaceAlg(), [0.5, 0.0, 0.0, 0.5])
reshape(result.minimizer, 2, 2), -result.minimum
```
