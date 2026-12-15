"""
    NullSpaceOptions(; kwargs...)

Options for [`NullSpaceAlg`](@ref):

- `αJ = 1.0`: scaling of the null-space (objective decreasing) step.
- `αC = 1.0`: scaling of the range-space (feasibility driving) step. Along
  the flow, the violation of the constraints decreases at least like
  `e^(-αC t)` in the (continuous) flow time `t`.
- `Δt = :adaptive`: the integration step. Either `:adaptive` (the merit
  halving of the paper's Algorithm 1: each iteration starts from `Δt_init`
  and halves the step up to `max_step_trials` times until the merit
  function decreases, accepting the smallest step otherwise) or a positive
  number (a fixed step with no merit check).
- `Δt_init = 1.0`: the initial step size of the adaptive policy. The
  merit-based normalization makes the scheme invariant under rescaling of
  the constraints, so a step of order `1` is the natural scale.
- `max_step_trials = 20`: the maximum number of step halvings per iteration.
- `integrator = :euler`: the ODE integrator, `:euler` (forward Euler) or
  `:heun` (second-order Heun). Note: the Heun *map* has slightly distorted
  fixed points (the averaged direction, not the flow direction, vanishes
  at its equilibria), so on stiff problems it may reach a near-optimal
  point with a tiny violation without ever declaring convergence; the
  step size is selected on the Euler trial, keeping the merit descent
  exact. Euler is the paper's integrator and the recommended one.
- `max_iter = 2000`: the maximum number of flow iterations.
- `tol = nothing`: a `NonconvexCore.Tolerance`; defaults to
  `Tolerance()` (KKT tolerance `1e-5`, infeasibility tolerance `1e-5`).
  Stationarity is measured by the norm of the null-space direction `ξ_J`,
  feasibility by the maximum violation.
- `tangency_tol = 1e-8`: the softening distance of the paper's Section 4.1:
  inequality outputs with violation `g_i ≥ -ε_i`, `ε_i = tangency_tol *
  max(1, ‖∇g_i‖)`, enter the dual QP and the range-space step, so the
  constraints are felt slightly before their boundary is crossed (this
  smooths the discontinuity of the vector field at `g_i = 0`).
- `multiplier_tol = 1e-8`: the `tolLag` threshold: dual-QP multipliers
  below it are considered zero; the tangency set is the set of inequality
  outputs with a multiplier above it.
- `rank_tol = 1e-8`: eigenvalue threshold below which an eigenvalue of a
  semidefinite constraint `P(x)` is considered zero (defines the tangent
  cone; the SDP extension only).
- `rank_tol = 1e-8`: eigenvalue threshold below which an eigenvalue of a
  semidefinite constraint `P(x)` is considered zero (defines the tangent
  cone; the SDP extension only). Violated (indefinite) blocks enter the
  conic QP like the active ones — the tangent cone at `Π_{S₊ⁿ}(P)` is
  spanned by the eigenvectors of `P` with eigenvalue ≤ `rank_tol`, so the
  conic QP decides whether the flow stays tangent to a violated block or
  lets it re-enter the feasible domain.
- `eliminate_linear_eq = true`: eliminate linear equality constraints
  exactly up front with `NonconvexCore.nullspace_transform` (applied only
  when the model has linear equalities and no set constraints beyond
  variable bounds; the result is mapped back automatically).
- `dual_solver = :activeset`: how the dual QP is solved: `:activeset` (an
  active-set iteration on the multipliers, exact; the default) or
  `:projected` (a projected-gradient iteration on the dual).
- `dual_solver_iters = 2000`: the iteration cap of the `:projected` dual
  solver and of the conic dual QP of the SDP extension.
- `polish = true`: after the flow stops, run the endpoint Newton polish on
  JuMP-converted models with the shared evaluator's Lagrangian Hessian:
  active-set SQP steps (QP subproblems over the linearized equalities and
  candidate inequalities, solved on the KKT systems) with an
  exact-penalty line search whose violation bound keeps the endpoint
  feasible to tolerance. Any failure leaves the flow's endpoint
  untouched. `false` disables it.
- `preconditioner = :none`: the metric of the null-space step. `:lbfgs`  applies a limited-memory BFGS inverse-Hessian approximation to the
  reduced gradient `ξ_J` (curvature pairs on the null-space displacement
  and the change of `ξ_J`, taken only across steps with a stable working
  set), making the objective descent quasi-Newton — the paper's flow with
  a Newton-type metric. The constraint handling (dual QP and
  Gauss–Newton) is unchanged; the quasi-Newton content is damped so the
  step still descends the merit (the Lemma 4.1 identity). Note: on large
  nonconvex problems with a churning active set (e.g. AC-OPF) the reduced
  curvature is unreliable and the plain flow is the safer choice.
- `objective_scale = :auto`: the scheme is invariant under rescaling of
  the *constraints* but not of the objective, so badly scaled objectives
  (e.g. AC-OPF cost functions with gradients of magnitude ~1e3-1e6)
  destabilize the flow. `:auto` minimizes `J / s` with
  `s = max(1, ‖∇J(x₀)‖∞, |J(x₀)|, curvature)` (a finite-difference
  curvature estimate bounds the gradient by the deviation, covering
  flat-start quadratic costs; the reported minimum and the multipliers are
  mapped back to the original objective; the `tol` tolerances are
  interpreted in the scaled space, like Ipopt's scaling); `:none` disables
  the scaling.
- `step_safety = 0.5`: the fraction of a constraint's violation scale
  that one step may move it *away from feasibility* by (a violated output
  growing, or a feasible output heading toward the boundary) — a discrete
  safeguard against overshooting inactive constraints into violation. The
  Gauss–Newton direction (always toward feasibility) is never capped, so
  the exponential feasibility decay is preserved in the tail. `Inf`
  disables the cap. If the flow crawls far from the boundary (violation
  above 1.0) for 200 steps without progress, the cap is loosened
  (doubled per stall event, up to `8 * step_safety`) — there the safety
  cap throttles the gross-infeasibility repair rather than protecting
  the boundary.
- `tail_Δt = 0.05`: when the adaptive (merit-based) step selection
  *stalls* (the best violation has not dropped by 10% over the last 200
  steps while well above the infeasibility tolerance, *and* the objective
  has settled — stopped changing in either direction by more than 0.1%
  over the same window — for 50 consecutive steps: the boundary-layer
  stall of large problems), the flow enters a tail regime
  where the trial step is capped at `tail_Δt` (the paper's small-step
  discretization) while the merit check stays active, and the weights tilt
  toward the range-space step (`αC` ×1.5 up, capped at `10⁴ αC`; `αJ`
  ÷1.5 down, floored at `10⁻⁴ αJ`) until the Gauss–Newton pull breaks the
  boundary-layer balance and the violation decays. The merit is
  re-weighted with the same values, so the Lemma 4.1 descent identity
  holds at every weight and the line search keeps guarding the steps.
  `tail_Δt = nothing` keeps the adaptive selection throughout.
- `keep_all = false`: when `true`, the full trajectory (iterate, objective
  value and violation) is stored in the [`NullSpaceResult`](@ref).
"""
mutable struct NullSpaceOptions
    αJ::Float64
    αC::Float64
    Δt::Any
    Δt_init::Float64
    max_step_trials::Int
    integrator::Symbol
    max_iter::Int
    tol::Union{Nothing,Tolerance}
    tangency_tol::Float64
    multiplier_tol::Float64
    rank_tol::Float64
    eliminate_linear_eq::Bool
    dual_solver::Symbol
    dual_solver_iters::Int
    preconditioner::Symbol
    polish::Bool
    objective_scale::Symbol
    step_safety::Float64
    tail_Δt::Union{Nothing,Float64}
    keep_all::Bool
end

function NullSpaceOptions(;
    αJ=1.0,
    αC=1.0,
    Δt=:adaptive,
    Δt_init=1.0,
    max_step_trials=20,
    integrator=:euler,
    max_iter=2000,
    tol=nothing,
    tangency_tol=1e-8,
    multiplier_tol=1e-8,
    rank_tol=1e-8,
    eliminate_linear_eq=true,
    dual_solver=:activeset,
    dual_solver_iters=2000,
    preconditioner=:none,
    polish=true,
    objective_scale=:auto,
    step_safety=0.5,
    tail_Δt=0.05,
    keep_all=false,
)
    αJ > 0 || throw(ArgumentError("αJ must be positive"))
    αC > 0 || throw(ArgumentError("αC must be positive"))
    Δt === :adaptive ||
        (Δt isa Real && Δt > 0) ||
        throw(ArgumentError("Δt must be :adaptive or a positive number"))
    Δt_init > 0 || throw(ArgumentError("Δt_init must be positive"))
    integrator in (:euler, :heun) ||
        throw(ArgumentError("integrator must be :euler or :heun"))
    dual_solver in (:activeset, :projected) ||
        throw(ArgumentError("dual_solver must be :activeset or :projected"))
    preconditioner in (:none, :lbfgs) ||
        throw(ArgumentError("preconditioner must be :none or :lbfgs"))
    objective_scale in (:auto, :none) ||
        throw(ArgumentError("objective_scale must be :auto or :none"))
    step_safety > 0 || throw(ArgumentError("step_safety must be positive"))
    (tail_Δt === nothing || (tail_Δt isa Real && tail_Δt > 0)) ||
        throw(ArgumentError("tail_Δt must be nothing or a positive number"))
    max_iter >= 0 || throw(ArgumentError("max_iter must be non-negative"))
    max_step_trials >= 1 || throw(ArgumentError("max_step_trials must be positive"))
    multiplier_tol > 0 || throw(ArgumentError("multiplier_tol must be positive"))
    dual_solver_iters >= 0 || throw(ArgumentError("dual_solver_iters must be non-negative"))
    return NullSpaceOptions(
        Float64(αJ),
        Float64(αC),
        Δt,
        Float64(Δt_init),
        max_step_trials,
        integrator,
        max_iter,
        tol,
        Float64(tangency_tol),
        Float64(multiplier_tol),
        Float64(rank_tol),
        eliminate_linear_eq,
        dual_solver,
        dual_solver_iters,
        preconditioner,
        polish,
        objective_scale,
        Float64(step_safety),
        tail_Δt === nothing ? nothing : Float64(tail_Δt),
        keep_all,
    )
end

"""
    NullSpaceResult

The result of a [`NullSpaceAlg`](@ref) optimization:

- `minimizer`: the best solution found (mapped back to the original
  variables when linear equalities were eliminated),
- `minimum`: the objective value at `minimizer` (`0` in feasibility-only
  mode),
- `results`: the underlying `NonconvexCore.GenericResult`,
- `trajectory`: the stored trajectory when `keep_all = true` (a vector of
  `(x, f, violation)` tuples), otherwise empty,
- `multipliers`: the KKT multipliers `(λ, μ, Λ)` of the last iterate —
  `λ` for the equality constraints, `μ ≥ 0` for the inequality outputs
  (zero on the inactive ones), `Λ` for the semidefinite blocks (`nothing`
  without the SDP extension),
- `active_sets`: the last inequality working set (the tangency set),
- `violation_history`: the maximum violation at each iteration,
- `flow_time`: the total (discrete) flow time `Σ Δt`,
- `status`: `:converged`, `:max_iter`, `:stalled` or `:invalid` (the
  model evaluated non-finitely). Convergence is assessed by the
  independent KKT certificate at the returned point (stationarity from
  the multipliers, complementarity, dual feasibility and the unscreened
  primal violation), honoring the convergence criteria passed to
  `optimize` (`KKTCriteria`, `ScaledKKTCriteria`, `IpoptCriteria` or
  `GenericCriteria`); the workspace's `convstate` reports the residuals
  in original units.
"""
struct NullSpaceResult{M1,M2,R,TR,MU,AS,VH} <: AbstractResult
    minimizer::M1
    minimum::M2
    results::R
    trajectory::TR
    multipliers::MU
    active_sets::AS
    violation_history::VH
    flow_time::Float64
    status::Symbol
end
