# Quick start

## Nonlinear inequality constraints

```@example circle
using NonconvexGradientFlow, NonconvexCore

model = Model(x -> sum(abs2, x .- [2.0, 1.0]))
addvar!(model, [-3.0, -3.0], [3.0, 3.0]; init=[0.0, 0.0])
add_ineq_constraint!(model, x -> sum(abs2, x) - 1.0, 0.0)

result = optimize(model, NullSpaceAlg(), [0.0, 0.0])
result.minimizer
```

The optimum is the point of the unit circle closest to `[2, 1]`:

```@example circle
result.minimizer .- [2.0, 1.0] ./ sqrt(5)
```

## Nonlinear equality constraints

```@example eq
using NonconvexGradientFlow, NonconvexCore

model = Model(x -> sum(abs2, x .- [1.0, 2.0, 3.0]))
addvar!(model, fill(-10.0, 3), fill(10.0, 3); init=zeros(3))
add_eq_constraint!(model, x -> sum(x) - 3.0, 0.0)

result = optimize(model, NullSpaceAlg(), zeros(3))
result.minimizer
```

The projection of `[1, 2, 3]` onto the plane `x₁ + x₂ + x₃ = 3` is
`[0, 1, 2]`.

## Semidefinite constraints

With NonconvexSemidefinite.jl loaded, the flow handles `P(x) ⪰ 0`
constraints — here, the projection of a symmetric matrix onto the positive
semidefinite cone (requires a NonconvexSemidefinite release shipping the
`NonconvexSemidefiniteGradientFlowExt` extension):

```julia
using NonconvexGradientFlow, NonconvexCore, NonconvexSemidefinite, LinearAlgebra

M = [1.0 0.5; 0.5 -1.0]
model = Model(x -> sum(abs2, x - vec(M)))
addvar!(model, fill(-5.0, 4), fill(5.0, 4); init=[1.0, 0.0, 0.0, 1.0])
add_sd_constraint!(model, x -> x, 2)

result = optimize(model, NullSpaceAlg(), [1.0, 0.0, 0.0, 1.0])
reshape(result.minimizer, 2, 2)  # ≈ project_psd(M)
```
