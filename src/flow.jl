# ------------------------------------------------------------------
# NullSpaceAlg: the null-space gradient flow of Feppon–Allaire–Dapogny
# (ESAIM: COCV 26 (2020) 90).
#
# The search direction is
#     d = -(αJ ξ_J + αC ξ_C)
# where ξ_J is the projection of the objective gradient onto the cone of
# feasible directions (a dual QP over the active ∪ violated constraints)
# and ξ_C is a Gauss–Newton range-space step on the violated constraints,
# giving exponential feasibility decay along the flow. The ODE is
# integrated with forward Euler (or Heun) and an adaptive step size.
# ------------------------------------------------------------------

"""
    NullSpaceAlg

The null-space gradient flow optimizer of Feppon–Allaire–Dapogny (ESAIM:
COCV 26 (2020) 90): a first-order ODE-based solver for nonlinear
equality- and inequality-constrained problems (and semidefinite
constraints through the NonconvexSemidefinite extension). The search
direction is `-(αJ ξ_J + αC ξ_C)` with `ξ_J` the null-space step (the
projection of the objective gradient onto the null space of the tangency
set identified by a dual QP) and `ξ_C` the Gauss–Newton range-space step
(exponential feasibility decay). Configure with [`NullSpaceOptions`](@ref);
the result is a [`NullSpaceResult`](@ref).

```julia
result = optimize(model, NullSpaceAlg(), x0; options=NullSpaceOptions())
```
"""
struct NullSpaceAlg <: AbstractOptimizer end

# `NullSpaceAlg` supports linear and nonlinear equality, inequality and
# semidefinite constraints (semidefinite through the
# NonconvexSemidefiniteGradientFlowExt extension of NonconvexSemidefinite,
# loaded when NonconvexSemidefinite.jl is loaded), box bounds and unbounded
# continuous variables. Integer variables are not supported.
function NonconvexCore.solver_capabilities(::NullSpaceAlg)
    return ConstraintCapabilities(;
        linear_eq=true,
        nonlinear_eq=true,
        linear_ineq=true,
        nonlinear_ineq=true,
        linear_sd=true,
        nonlinear_sd=true,
        box=true,
        continuous=true,
        binary=false,
        integer=false,
        infinite_bounds=true,
    )
end

mutable struct NullSpaceWorkspace{M,X,O} <: Workspace
    model::M
    x0::X
    optimizer::NullSpaceAlg
    options::O
    callback::Any
    convcriteria::Any
    state::Any
end

function Workspace(
    model::VecModel,
    optimizer::NullSpaceAlg,
    x0::AbstractVector,
    args...;
    options::NullSpaceOptions=NullSpaceOptions(),
    callback=NoCallback(),
    convcriteria=KKTCriteria(),
    kwargs...,
)
    any(model.integer) && throw(
        ArgumentError(
            "NullSpaceAlg cannot handle integer variables: the gradient flow " *
            "requires continuous variables.",
        ),
    )
    isempty(model.set_constraints.fs) || throw(
        ArgumentError(
            "NullSpaceAlg does not support function-in-set constraints; use " *
            "classical equality/inequality/semidefinite constraints " *
            "(`add_eq_constraint!`, `add_ineq_constraint!`, " *
            "`add_sd_constraint!`).",
        ),
    )
    return NullSpaceWorkspace(
        model, copy(x0), optimizer, options, callback, convcriteria, nothing
    )
end

# ------------------------------------------------------------------
# Linear-equality pre-elimination (Core's nullspace_transform)
# ------------------------------------------------------------------

# Apply Core's nullspace_transform when the model has linear equalities.
# Conservative guard: only when there are no function-in-set constraints and
# all variable blocks are plain intervals, so the transformed model stays
# inside the classical eq/ineq/sd feature set of the flow.
function _pre_eliminate(model::VecModel, x0::AbstractVector, flag::Bool)
    flag || return model, copy(x0), identity
    all_intervals = all(v -> v.set isa Interval, model.set_variables)
    isempty(model.set_constraints.fs) && all_intervals || return model, copy(x0), identity
    rows = NonconvexCore._linear_equality_rows(model)
    rows === nothing && return model, copy(x0), identity
    # An inconsistent linear system (no x satisfies A x = rhs) cannot be
    # eliminated: the pre-pass assumes consistency and would hide the
    # constant violation. Skip it so the flow reports the violation.
    A, rhs = rows
    xls = A \ rhs
    if norm(A * xls - rhs, Inf) > 1e-8 * max(norm(rhs, Inf), 1.0)
        return model, copy(x0), identity
    end
    rm, z0, mapz = NonconvexCore.nullspace_transform(model)
    return rm, z0, mapz
end

# ------------------------------------------------------------------
# Evaluation helpers
# ------------------------------------------------------------------

_jac(f, x, fcalls) = begin
    v, J = NonconvexCore.value_jacobian(f, x)
    fcalls[] += 1
    return v, J
end

function _eval_eq(eq_fs, x, n, fcalls)
    h = Float64[]
    Jh = Matrix{Float64}(undef, 0, n)
    for c in eq_fs
        if c.f isa LinearFunction
            # First-class linear constraints: analytic Jacobian (also
            # avoids AD through the offset branch of LinearFunction).
            v = c(x)
            fcalls[] += 1
            append!(h, v)
            Jh = vcat(Jh, Matrix{Float64}(c.f.A))
        else
            v = c(x)
            fcalls[] += 1
            # AD on the raw function, not on `z -> c(z)`: Core's
            # specialized JuMP Jacobian and the FlattenedFunction rrules
            # give the exact Jacobian.
            _, Jc = NonconvexCore.value_jacobian(c.f, x)
            fcalls[] += 1
            append!(h, v)
            Jh = vcat(Jh, Matrix{Float64}(Jc))
        end
    end
    return h, Jh
end

function _eval_ineq(ineq_fs, x, n, fcalls)
    g = Float64[]
    Jg = Matrix{Float64}(undef, 0, n)
    for c in ineq_fs
        if c.f isa LinearFunction
            # First-class linear constraints: analytic Jacobian (also
            # avoids AD through the offset branch of LinearFunction).
            v = c(x)
            fcalls[] += 1
            append!(g, v)
            Jg = vcat(Jg, Matrix{Float64}(c.f.A))
        else
            v = c(x)
            fcalls[] += 1
            # AD on the raw function, not on `z -> c(z)`: Core's
            # specialized JuMP Jacobian and the FlattenedFunction rrules
            # give the exact Jacobian.
            _, Jc = NonconvexCore.value_jacobian(c.f, x)
            fcalls[] += 1
            append!(g, v)
            Jg = vcat(Jg, Matrix{Float64}(Jc))
        end
    end
    return g, Jg
end

# The box bounds as first-class inequality rows: l - x ≤ 0 and x - u ≤ 0.
function _box_rows(m::VecModel, x::AbstractVector)
    n = length(x)
    l = m.box_min
    u = m.box_max
    g = Float64[]
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    for i in 1:n
        if isfinite(l[i])
            push!(g, l[i] - x[i])
            push!(rows, length(g))
            push!(cols, i)
            push!(vals, -1.0)
        end
        if isfinite(u[i])
            push!(g, x[i] - u[i])
            push!(rows, length(g))
            push!(cols, i)
            push!(vals, 1.0)
        end
    end
    J = sparse(rows, cols, vals, length(g), n)
    return g, J
end

# ------------------------------------------------------------------
# Directions
# ------------------------------------------------------------------

# Gauss–Newton direction Jᵀ (J Jᵀ)⁺ r: the minimal-norm d with J d = r on
# the reachable subspace (rank-safe; sparse via the Cholesky path of
# `_solve_normal`, or the blocked solver when provided — `S`, when given,
# is the precomputed Schur complement of the candidate block).
function _gauss_newton(J::AbstractMatrix, r::AbstractVector; bs=nothing, S=nothing)
    if bs === nothing
        return J' * _solve_normal(J, r)
    end
    m_eq = size(bs.Jh, 1)
    C = J[(m_eq + 1):end, :]
    z1, z2 = _apply_schur(
        bs, C, S === nothing ? _schur(bs, C) : S, r[1:m_eq], r[(m_eq + 1):end]
    )
    return J' * [z1; z2]
end

# The limited-memory BFGS inverse-Hessian-vector product (the two-loop
# recursion, Nocedal & Wright Algorithm 7.4) over the reduced-space
# curvature pairs (s, y) = (x_{k+1} - x_k, ξJ_{k+1} - ξJ_k): q = B⁻¹ g.
function _lbfgs_two_loop(
    s_list::Vector{Vector{Float64}}, y_list::Vector{Vector{Float64}}, g::AbstractVector
)
    q = collect(float.(g))
    m = length(s_list)
    m == 0 && return q
    ρ = Vector{Float64}(undef, m)
    α = Vector{Float64}(undef, m)
    for i in m:-1:1
        ρ[i] = 1 / dot(s_list[i], y_list[i])
        α[i] = ρ[i] * dot(s_list[i], q)
        q .-= α[i] .* y_list[i]
    end
    sl = s_list[end]
    yl = y_list[end]
    γ = dot(sl, yl) / max(dot(yl, yl), 1e-300)
    q .*= max(γ, 1e-300)
    for i in 1:m
        β = ρ[i] * dot(y_list[i], q)
        q .+= (α[i] - β) .* s_list[i]
    end
    return q
end

# The ℓ² norm of every row of a (possibly sparse) Jacobian.
function _row_norms(J::Matrix)
    return vec(sqrt.(sum(abs2, J; dims=2)))
end

function _row_norms(J::SparseMatrixCSC)
    m = size(J, 1)
    r = zeros(m)
    nz = nonzeros(J)
    rv = rowvals(J)
    @inbounds for j in 1:size(J, 2)
        for k in nzrange(J, j)
            r[rv[k]] += abs2(nz[k])
        end
    end
    return sqrt.(r)
end

# Drop the rows of (value, Jacobian) with a numerically zero Jacobian row:
# such constraints have no first-order effect and their Gauss–Newton
# pseudo-inverses blow up (e.g. linear equalities re-composed with the
# nullspace-transform mapper). A row is kept iff its norm is at least
# `tol` times the largest row norm (and at least `tol` absolutely).
# Returns `(values, J, keep)` with `keep` the row mask.
function _screen_rows(values::AbstractVector, J::AbstractMatrix; tol=1e-12)
    m = size(J, 1)
    m == 0 && return values, J, trues(0)
    rn = _row_norms(J)
    scale = maximum(rn; init=0.0)
    keep = rn .>= tol * max(1.0, scale)
    all(keep) && return values, J, keep
    return values[keep], J[keep, :], keep
end

# The null-space step ξ_J: with Ĩ the saturated ∪ violated inequality set and
# Î ⊂ Ĩ the tangency subset identified by the paper's dual QP (3.9) —
# min ‖∇f + Aᵀλ + Cᵀμ‖² over λ free and μ ≥ 0 (the projection of −∇f onto
# the normal cone; μ*_i > 0 iff plain gradient descent would increase
# h_i) — ξ_J is the projection of ∇f onto the *null space* of the tangency
# set, {d : A d = 0, C_Î d = 0} (formula (3.24) of the paper). The
# range-space step ξ_C is the Gauss–Newton direction over all of Ĩ
# (formula (3.7)), giving exponential feasibility decay. Returns
# (ξJ, λ, μ, Λ, W) where the multipliers are those of the dual QP.
function _null_direction(∇f, A, C, ::Nothing, options, warm; bs=nothing)
    p = collect(float.(∇f))
    # The solver projects -∇f onto the cone {d : A d = 0, C d ≤ 0}:
    # ‖-∇f - Aᵀλ′ - Cᵀμ′‖² = ‖∇f + Aᵀλ′ + Cᵀμ′‖² (the norm is even), so
    # λ′ and μ′ ARE the paper's dual-QP multipliers and ξ_J = -d′.
    if options.dual_solver === :activeset
        W0 = warm === nothing ? nothing : warm.W
        d′, λ′, μ, W = project_feasible_direction(.-p, A, C; W0=W0, bs=bs)
        # ξ_J = -d′: the dual QP gives d′ = -∇f - Aᵀλ′ - Cᵀμ′ (projection of
        # -∇f onto the cone), so -d′ = ∇f + Aᵀλ′ + Cᵀμ′ is the paper's ξ_J
        # with *the same multipliers* — the exact form the Lemma 4.1 merit
        # identity ∇φ = αJ ξJ + αC ξC requires (an orthogonal re-projection
        # would only coincide when [A; C_W] is full row rank, and re-solves
        # the same blocked system at extra cost).
        ξJ = .-d′
    else
        λ0 = if warm === nothing || length(warm.λ) != size(A, 1)
            nothing
        else
            warm.λ
        end
        μ0 = if warm === nothing || length(warm.μ) != size(C, 1)
            nothing
        else
            warm.μ
        end
        d′, λ′, μ, W = project_feasible_direction_pg(
            .-p, A, C; λ0=λ0, μ0=μ0, maxit=options.dual_solver_iters
        )
        # The projected-gradient iterate identifies the tangency set
        # W = {μ > 0} but only approximates the projection; the exact
        # null-space projection over W (the paper's formula (3.24) with
        # Î = W) is taken on top.
        ξJ = _null_space_projection(p, A, C[W, :]; bs=bs)
    end
    return ξJ, λ′, μ, nothing, W
end

# The projection of p onto {d : M d = 0}: p - Mᵀ(M Mᵀ)⁺ M p (rank-safe).
function _null_space_projection(
    p::AbstractVector, A::AbstractMatrix, C::AbstractMatrix; bs=nothing
)
    M = _stack(A, C)
    isempty(M) && return copy(float.(p))
    ν = if bs === nothing
        _solve_normal(M, M * collect(float.(p)))
    else
        z1, z2 = _blocked_solve(bs, C, A * collect(float.(p)), C * collect(float.(p)))
        [z1; z2]
    end
    return collect(float.(p)) .- M' * ν
end

function _stack(A::AbstractMatrix, C::AbstractMatrix)
    return size(A, 1) == 0 ? C : (size(C, 1) == 0 ? A : vcat(A, C))
end

function _null_direction(∇f, A, C, sd, options, warm)
    return throw(
        ArgumentError(
            "The model has semidefinite constraints but the " *
            "NonconvexSemidefiniteGradientFlowExt extension is not available; " *
            "load NonconvexSemidefinite (with the gradient-flow extension) to " *
            "enable the conic null-space projection.",
        ),
    )
end

# ------------------------------------------------------------------
# Semidefinite hooks (implemented by the NonconvexSemidefiniteGradientFlowExt
# extension of NonconvexSemidefinite)
# ------------------------------------------------------------------

# The per-block data of the semidefinite constraints at x, or `nothing`
# when the model has none. Base: error when semidefinite constraints are
# present without the extension (the extension's `VecModel` method is more
# specific and takes over).
function _sd_blocks(m, x, fcalls, options)
    isempty(m.sd_constraints.fs) && return nothing
    return throw(
        ArgumentError(
            "The model has semidefinite constraints but the " *
            "NonconvexSemidefiniteGradientFlowExt extension is not available; " *
            "load NonconvexSemidefinite (with the gradient-flow extension) to " *
            "enable the conic null-space projection.",
        ),
    )
end

_sd_violation(m::VecModel, x, ::Nothing) = 0.0
_sd_range(m::VecModel, x, ::Nothing) = zeros(length(m.box_min))

# ------------------------------------------------------------------
# The main loop
# ------------------------------------------------------------------

function optimize!(w::NullSpaceWorkspace)
    @unpack model, x0, optimizer, options, callback = w
    convcriteria = w.convcriteria
    tol = options.tol === nothing ? Tolerance() : options.tol
    # The linear-elimination pre-pass derives its reduced starting point
    # from the model's own init; the user's x0 must be honored (the
    # workspace's converted VecModel is private to this solve).
    model.init .= float.(x0)
    m, x, mapz = _pre_eliminate(model, x0, options.eliminate_linear_eq)
    # The linear-equality pre-pass re-composes the eliminated rows as
    # zero-Jacobian artifacts in the reduced model; their (structural)
    # feasibility is screened from the violation measure. On the plain
    # path the unscreened values must be used: a genuinely violated
    # constraint with a zero Jacobian row (e.g. a constant one) must
    # never disappear from the feasibility check.
    eliminated = mapz !== identity
    obj = m.objective
    n = length(m.box_min)
    fcalls = Ref(0)
    x = float.(collect(x))
    x0r = copy(x)   # the initial point in the (possibly reduced) space

    # Objective scaling: the scheme is constraint-scale-invariant but not
    # objective-scale-invariant; badly scaled objectives (e.g. AC-OPF
    # costs) destabilize the flow. :auto minimizes J/s with
    # s = max(1, ‖∇J(x0)‖∞); the result is mapped back below.
    fscale = 1.0
    if options.objective_scale === :auto && obj !== nothing
        # The objective's scale. For a quadratic objective the curvature is
        # the right measure: it bounds the gradient by the deviation, so a
        # single static scale normalizes the whole trajectory (the gradient
        # and value at the flat start can sit exactly at a cost center and
        # underestimate the scale, as in AC-OPF). A finite-difference
        # curvature estimate at a perturbed point backs the direct measures.
        fx0, g0 = _eval_objective(obj, x, fcalls)
        δ = 1e-4 * max(1.0, norm(x, Inf))
        u = ones(n) ./ sqrt(n)
        _, gp = _eval_objective(obj, x .+ δ .* u, fcalls)
        fscale = max(norm(g0, Inf), abs(fx0), norm(gp .- g0, Inf) / δ, 1.0)
        if fscale > 1.0
            obj0 = obj
            obj = Objective(x -> obj0(x) / fscale, obj0.multiple, obj0.flags)
        end
    end

    eq_fs = m.eq_constraints.fs
    ineq_fs = m.ineq_constraints.fs

    # Fast path: a JuMP-converted model's shared MathOptInterface Nonlinear
    # evaluator provides values, gradients and Jacobians in single calls
    # (the same machinery NonconvexIpopt and the other packages use).
    # Guarded: the shared evaluator API exists on NonconvexCore master
    # (newer than the latest registered release).
    jump = if isdefined(NonconvexCore, :jump_evaluator)
        NonconvexCore.jump_evaluator(m)
    else
        nothing
    end
    jstate = if jump === nothing
        nothing
    else
        rows, cols = NonconvexCore.jump_jacobian_structure(jump)
        (
            m=jump,
            n9=jump.nineq,
            nrows=jump.nineq + jump.neq,
            gbuf=zeros(jump.nineq + jump.neq),
            grad=zeros(n),
            jvals=zeros(length(rows)),
            rows=rows,
            cols=cols,
            sign=jump.objective_sign,
        )
    end

    # The objective (value and gradient) through the shared evaluator.
    function _jump_objective(x, fcalls)
        v = jstate.sign * NonconvexCore.jump_objective_value(jstate.m, x)
        NonconvexCore.jump_objective_gradient!(jstate.m, jstate.grad, x)
        fcalls[] += 1
        k = obj.multiple[] / fscale
        return v * k, jstate.grad .* k
    end

    # The full constraint value vector and Jacobian (inequality rows
    # first), each in one evaluator call; the Jacobian stays sparse.
    function _jump_constraints(x, fcalls)
        NonconvexCore.jump_constraint_values!(jstate.m, jstate.gbuf, x)
        NonconvexCore.jump_jacobian!(jstate.m, jstate.jvals, x)
        fcalls[] += 2
        J = sparse(jstate.rows, jstate.cols, jstate.jvals, jstate.nrows, n)
        return copy(jstate.gbuf), J
    end

    # The direction at a point: full evaluation + the null/range steps,
    # plus the merit function of the paper's Lemma 4.1 whose gradient at x
    # equals αJ ξJ + αC ξC.
    warm = w.state
    tail_mode = Ref(false)      # the fixed-step tail regime (stall-triggered)
    tail_αC = Ref(0.0)          # the ramped αC once the tail regime is on
    tail_αJ = Ref(0.0)          # the ramped-down αJ once the tail regime is on
    viol_best = Ref(Inf)        # the best violation seen (stall reference)
    vbr = zeros(200)            # ring of the best-violation history
    vbr_i = Ref(0)
    stall_count = Ref(0)        # consecutive stalled snapshots (violation)
    f_stall_count = Ref(0)      # consecutive stalled snapshots (objective)
    f_ring = zeros(200)         # sliding window of the last 200 objectives
    f_ring_i = Ref(0)
    θ_eff = Ref(options.step_safety)   # the (adaptively loosened) step safety
    bs_cache = Ref{Union{Nothing,Tuple{Vector{Int64},Vector{Int64},Any}}}(nothing)
    s_bfgs = Vector{Vector{Float64}}()   # reduced-space L-BFGS pairs
    y_bfgs = Vector{Vector{Float64}}()
    prev_bfgs = Ref{Union{Nothing,Tuple{Vector{Float64},Vector{Float64},Vector{Int}}}}(
        nothing
    )
    function dirfun(x)
        fx, ∇f = if jstate === nothing
            _eval_objective(obj, x, fcalls)
        else
            _jump_objective(x, fcalls)
        end
        h, Jh, g, Jg = if jstate === nothing
            h0, Jh0 = _eval_eq(eq_fs, x, n, fcalls)
            g0, Jg0 = _eval_ineq(ineq_fs, x, n, fcalls)
            h0, Jh0, g0, Jg0
        else
            gv, J = _jump_constraints(x, fcalls)
            gv[(jstate.n9 + 1):end],
            J[(jstate.n9 + 1):end, :], gv[1:jstate.n9],
            J[1:jstate.n9, :]
        end
        h_raw = h
        h, Jh, kept_eq = _screen_rows(h, Jh)
        gb, Jb = _box_rows(m, x)
        g_raw = vcat(g, gb)
        g = g_raw
        Jg = vcat(Jg, Jb)
        g, Jg, kept_g = _screen_rows(g, Jg)
        # Non-finite model data (values or Jacobian) at this point: no
        # valid direction exists, and the sparse KKT solves would crash on
        # NaN. Return a zero direction with an infinite violation so the
        # step selection stalls gracefully. (The check runs before the
        # blocked-solver factorization, which would also crash on NaN.)
        if !(all(isfinite, h) && all(isfinite, g) && all(isfinite, Jh) && all(isfinite, Jg))
            return (
                d=zeros(n),
                dJ=zeros(n),
                αJeff=options.αJ,
                ξJ=zeros(n),
                viol=Inf,
                fx=NaN,
                λ=Float64[],
                μI=Float64[],
                μfull=zeros(length(g)),
                Λ=nothing,
                W=Int[],
                φ=NaN,
                mer=(x -> NaN),
                Δt_cap=0.0,
                ∇f=zeros(n),
                h=h,
                Jh=Jh,
                g=g,
                Jg=Jg,
                kept_eq=kept_eq,
                kept_g=kept_g,
                I=Int[],
                sd=nothing,
            )
        end
        # The blocked solver for the equality block (factorized once per
        # direction evaluation; large models only).
        bs = jstate === nothing ? nothing : BlockedSolver(Jh; cache=bs_cache)
        sd = _sd_blocks(m, x, fcalls, options)
        # The violation uses the *unscreened* values on the plain path: a
        # violated constraint with a (numerically) zero Jacobian row must
        # never disappear from the feasibility measure — the screening is
        # only for the numerical systems. The eliminated path screens the
        # transform's re-composed zero-Jacobian artifacts (their original
        # feasibility holds structurally on the mapped subspace).
        viol = _violation(
            eliminated ? h : h_raw, eliminated ? g : g_raw, _sd_violation(m, x, sd)
        )
        # Ĩ_ε: the constraints felt from a short distance (paper §4.1),
        # ε_i = tangency_tol * max(1, ‖∇g_i‖).
        ε = options.tangency_tol .* max.(1.0, _row_norms(Jg))
        I = findall(g .>= .-ε)
        C = Jg[I, :]
        # Range-space step: the *coupled* Gauss–Newton direction over the
        # equalities and Ĩ_ε (the paper's I* = Ĩ ∪ Î_ε, formula (4.5)):
        # ξ_C = DCᵀ (DC DCᵀ)⁺ C_Ĩ with DC = [Jh; C]. The coupling is what
        # makes the merit identity ∇φ = αJ ξ_J + αC ξ_C exact (Lemma 4.1).
        DC = _stack(Jh, C)
        r = isempty(I) ? copy(h) : vcat(h, g[I])
        # The candidate Schur complement is shared by the Gauss–Newton step
        # and the merit's S-application (both use DC = [Jh; C] over Ĩ_ε):
        # built once per iterate.
        SC = (bs === nothing || isempty(DC)) ? nothing : _schur(bs, C)
        ξC = (isempty(DC) || isempty(r)) ? zeros(n) : _gauss_newton(DC, r; bs=bs, S=SC)
        ξC .+= _sd_range(m, x, sd)
        # Null-space step: the tangency set from the dual QP, then the
        # projection of ∇f onto its null space (formula (4.4)).
        cand = nothing
        if obj === nothing
            ξJ = zeros(n)
            λ = zeros(size(Jh, 1))
            μI = zeros(length(I))
            Λ = nothing
            W = Int[]
        else
            cand = _candidate_sd(sd, options)
            ξJ, λ, μI, Λ, W = _null_direction(∇f, Jh, C, cand, options, warm; bs=bs)
        end
        # The effective weights inside the tail regime (see the stall logic
        # below): αC is ramped up and αJ ramped down to break the
        # boundary-layer balance. The merit below uses the same weights, so
        # the Lemma 4.1 identity ∇φ = αJ_eff ξJ + αC_eff ξC = -d holds at
        # every weight and the merit line search stays a valid descent
        # check. (Ramping αC alone is canceled by the scalar step cap —
        # the cap scales like 1/|d| — while ramping αJ down directly
        # reduces the violation-regenerating null-space push and loosens
        # the cap.)
        αCeff = tail_mode[] ? tail_αC[] : options.αC
        αJeff = tail_mode[] ? tail_αJ[] : options.αJ
        # The null-space step, with the optional quasi-Newton metric: the
        # reduced-space L-BFGS two-loop applied to ξJ (the paper's flow
        # with a Newton-type metric). The quasi-Newton direction must
        # remain a descent direction for the reduced gradient (stale or
        # nonconvex curvature pairs). The Lemma 4.1 identity
        # ∇φ = αJ ξJ + αC ξC is exact only for the unpreconditioned
        # direction, so along the segment d(ω) = -αJ (ξJ + ω (q - ξJ)) -
        # αC ξC (with the directional derivative linear in ω) the largest
        # ω with a guaranteed merit descent is found in closed form: the
        # maximum quasi-Newton content the line search can still guard.
        dJ = ξJ
        d = .-αJeff .* dJ .- αCeff .* ξC
        if options.preconditioner === :lbfgs && !isempty(s_bfgs)
            q = _lbfgs_two_loop(s_bfgs, y_bfgs, ξJ)
            if dot(q, ξJ) > 1e-12 * max(norm(q) * norm(ξJ), 1e-300)
                gφ = .-(αJeff .* ξJ .+ αCeff .* ξC)   # -∇φ
                dq = .-αJeff .* q .- αCeff .* ξC
                nd = -dot(gφ, dq)                     # ∇φᵀd(1)
                if nd >= 0
                    denom = αJeff * dot(q .- ξJ, gφ)
                    ω = denom > 0 ? min(1.0, 0.9 * dot(gφ, gφ) / denom) : 0.0
                    dJ = ξJ .+ ω .* (q .- ξJ)
                else
                    dJ = q
                end
                d = .-αJeff .* dJ .- αCeff .* ξC
            end
        end
        Δt_cap = min(
            _sd_step_cap(sd, d, tol), _scalar_step_cap(h, Jh, g, Jg, I, d, tol; θ=θ_eff[])
        )
        # The full-length inequality multipliers (zeros on the inactive
        # outputs) for the result; μI is the QP-level vector (length |I|)
        # used for warm starts.
        μfull = zeros(length(g))
        μfull[I] .= μI
        # The merit (Lemma 4.1): φ(x) = αJ J + ΛᵀC_Ĩ + (αC/2) C_Ĩᵀ S C_Ĩ with
        # S = (DC_Ĩ DC_Ĩᵀ)⁻¹ and Λ the dual-QP multipliers; ∇φ(x) = αJ ξJ + αC ξC.
        # The S-application is factorized once (sparse Cholesky) and reused
        # by the merit evaluations, so no dense normal matrix is formed.
        applyS = _merit_S(DC; bs=bs, S=SC)
        Λvec = [λ; μI]
        CI_x = isempty(I) ? copy(h) : vcat(h, g[I])
        Λfull = _pad_sd_multipliers(sd, cand, Λ)
        sdlin, sdquad = _sd_merit_terms(m, x, Λfull)
        φ =
            αJeff * fx +
            αJeff * dot(Λvec, CI_x) +
            (αCeff / 2) * dot(CI_x, applyS(CI_x)) +
            αJeff * sdlin +
            (αCeff / 2) * sdquad
        mer = function (xt)
            fxt = obj === nothing ? 0.0 : obj(xt)
            fcalls[] += 1
            ht, gt = if jstate === nothing
                _eval_values(eq_fs, xt, fcalls), _eval_values(ineq_fs, xt, fcalls)
            else
                gvt = NonconvexCore.jump_constraint_values!(jstate.m, jstate.gbuf, xt)
                fcalls[] += 1
                gvt[(jstate.n9 + 1):end], gvt[1:jstate.n9]
            end
            ht = ht[kept_eq]
            gbt, _ = _box_rows(m, xt)
            gscreened = vcat(gt, gbt)[kept_g]
            CIt = isempty(I) ? ht : vcat(ht, gscreened[I])
            sl, sq = _sd_merit_terms(m, xt, Λfull)
            return αJeff * fxt +
                   αJeff * dot(Λvec, CIt) +
                   (αCeff / 2) * dot(CIt, applyS(CIt)) +
                   αJeff * sl +
                   (αCeff / 2) * sq
        end
        return (
            d=d,
            dJ=dJ,
            αJeff=αJeff,
            ξJ=ξJ,
            viol=viol,
            fx=fx,
            λ=λ,
            μI=μI,
            μfull=μfull,
            Λ=Λfull,
            W=W,
            φ=φ,
            mer=mer,
            Δt_cap=Δt_cap,
            ∇f=∇f,
            h=h,
            Jh=Jh,
            g=g,
            Jg=Jg,
            kept_eq=kept_eq,
            kept_g=kept_g,
            I=I,
            sd=sd,
        )
    end

    # One step of the ODE integrator starting from x along d1.
    function step_with(x, d1, Δt)
        options.integrator === :euler && return x .+ Δt .* d1
        xt = x .+ Δt .* d1
        d2 = dirfun(xt).d
        return x .+ (Δt / 2) .* (d1 .+ d2)
    end

    # The objective value and the maximum violation at a point (used after
    # each step, with the shared evaluator when available).
    function final_eval(x)
        fx = if obj === nothing
            0.0
        elseif jstate === nothing
            v = obj(x)
            fcalls[] += 1
            v
        else
            _jump_objective(x, fcalls)[1]
        end
        h, g = if jstate === nothing
            _eval_values(eq_fs, x, fcalls), _eval_values(ineq_fs, x, fcalls)
        else
            gvt = NonconvexCore.jump_constraint_values!(jstate.m, jstate.gbuf, x)
            fcalls[] += 1
            gvt[(jstate.n9 + 1):end], gvt[1:jstate.n9]
        end
        gb, _ = _box_rows(m, x)
        sd = _sd_blocks(m, x, fcalls, options)
        return fx, _violation(h, vcat(g, gb), _sd_violation(m, x, sd))
    end

    trajectory = Tuple{typeof(x),Float64,Float64}[]
    viol_history = Float64[]
    status = :max_iter
    maxiter_reached = true
    flow_time = 0.0
    iter = 0
    λ = Float64[]
    μI = Float64[]
    μfull = Float64[]
    Λ = nothing
    W = Int[]
    fx = 0.0
    viol = Inf
    ξJ = zeros(n)
    info = nothing
    x_last = copy(x)        # the previous accepted iterate (last-step changes)
    fx_last = 0.0
    Δx_last = Inf

    for k in 1:options.max_iter
        info = dirfun(x)
        if !isfinite(info.viol)
            # The model evaluates non-finitely at the current iterate:
            # no valid direction exists.
            status = :invalid
            maxiter_reached = false
            break
        end
        d = info.d
        ξJ = info.ξJ
        viol = info.viol
        fx = info.fx
        λ = info.λ
        Λ = info.Λ
        W = info.W
        μI = info.μI
        μfull = info.μfull
        φ = info.φ
        mer = info.mer

        # The reduced-space L-BFGS curvature pair: the tangent displacement
        # of the previous step (Δt·αJ·dJ, not the full step — the
        # range-space correction would contaminate the reduced curvature)
        # and the change of the reduced gradient. Pairs are taken only when
        # the working set is unchanged across the step (the reduced
        # gradient jumps discontinuously when the tangency set churns, so
        # such steps carry no objective curvature) and only with positive
        # curvature (indefinite regions are skipped).
        if options.preconditioner === :lbfgs && obj !== nothing
            if prev_bfgs[] !== nothing
                sp, ξJp, Wp = prev_bfgs[]
                if W == Wp
                    y = ξJ .- ξJp
                    sy = dot(sp, y)
                    if sy > 1e-10 * max(norm(sp) * norm(y), 1e-300)
                        push!(s_bfgs, copy(sp))
                        push!(y_bfgs, copy(y))
                        while length(s_bfgs) > 10
                            popfirst!(s_bfgs)
                            popfirst!(y_bfgs)
                        end
                    end
                end
            end
        end

        # Convergence assessment on the CURRENT iterate (the reported
        # minimizer is the point where the KKT conditions hold, not the
        # point one step past it). The certificate is independent of the
        # flow's ξJ: the stationarity is recomputed from the multipliers
        # and Jacobians, plus complementarity and dual feasibility; the
        # tolerances are interpreted in the scaled space (see
        # NullSpaceOptions).
        cert = _kkt_certificate(
            info.∇f,
            info.Jh,
            info.λ,
            info.Jg,
            info.μfull,
            info.g,
            viol;
            ξJ=info.ξJ,
            conic=info.sd !== nothing,
        )
        converged = if obj === nothing
            viol <= tol.infeas
        elseif convcriteria isa GenericCriteria
            (iter > 0) &&
                (
                    Δx_last < tol.x ||
                    abs(fx - fx_last) * fscale < tol.fabs ||
                    abs(fx - fx_last) * fscale < tol.frel * abs(fx * fscale)
                ) &&
                viol <= tol.infeas
        else
            cert.stationarity <= tol.kkt &&
                cert.complementarity <= tol.kkt &&
                cert.dual <= tol.kkt &&
                viol <= tol.infeas
        end
        if converged
            status = :converged
            maxiter_reached = false
            break
        end

        Δt = if options.Δt === :adaptive
            t = 0.0
            t0 = min(options.Δt_init, info.Δt_cap)
            # The tail regime (engaged when the adaptive selection stalls
            # in the boundary layer) keeps the merit-based selection but
            # caps the trial size at tail_Δt: the paper's small-step
            # discretization, still with the exact-descent check (which
            # remains valid under the ramped weight, since the merit uses
            # the same αC_eff as the direction).
            tail_mode[] && (t0 = min(t0, Float64(options.tail_Δt)))
            for kk in 1:options.max_step_trials
                tt = t0 / 2^(kk - 1)
                # The merit check uses the Euler trial point: the Lemma 4.1
                # exact-descent property holds for the Euler direction, so
                # the size selection is sound for every integrator; the
                # Heun step then applies the selected size.
                if mer(x .+ tt .* d) < φ
                    t = tt
                    break
                end
            end
            # A step is taken only when a trial decreases the merit: if
            # every trial fails, the direction is not a descent direction
            # for the frozen merit (stale model or weights) and the step
            # is skipped — the stall detection then handles the situation
            # instead of accepting an ascent move.
            t == 0.0 ? 0.0 : t
        else
            Float64(options.Δt)
        end
        # NaN safety: an unguarded trajectory (e.g. the fixed-step mode)
        # can reach a state where the model evaluates non-finitely; halve
        # the step until the trial point is finite (otherwise the sparse
        # KKT solves crash on NaN).
        x_new = step_with(x, d, Δt)
        f_new, viol_new = final_eval(x_new)
        if !(isfinite(f_new) && isfinite(viol_new))
            while !(isfinite(f_new) && isfinite(viol_new)) && Δt > 1e-14
                Δt /= 2
                x_new = step_with(x, d, Δt)
                f_new, viol_new = final_eval(x_new)
            end
        end
        # The actual Heun endpoint must descend the merit too: the size
        # selection used the Euler predictor, and the averaged step can
        # fail it on curved merit landscapes.
        if options.integrator === :heun && Δt > 0
            while mer(x_new) >= φ && Δt > 1e-14 && isfinite(f_new) && isfinite(viol_new)
                Δt /= 2
                x_new = step_with(x, d, Δt)
                f_new, viol_new = final_eval(x_new)
            end
        end
        flow_time += Δt
        iter = k

        Δx = norm(x_new .- x, Inf)
        # Stall detection: when the violation stops improving at a
        # meaningful rate — the best violation has not dropped by 10% over
        # the last 200 steps while still well above the infeasibility
        # tolerance — the flow is stalling, and the response depends on
        # the regime. A crawl far from the boundary (best violation above
        # 1.0) means the boundary-safety cap is throttling the
        # gross-infeasibility repair: the cap is loosened (step_safety
        # doubled per stall event, capped at 8x). Otherwise the flow is in
        # the boundary layer, and once the *objective* has also stopped
        # improving for a stretch, the fixed small-step tail regime
        # engages and tilts the weights toward the range-space step (αC up
        # and αJ down) so the Gauss–Newton pull breaks the balance and the
        # violation decays. Both conditions require persistence (50
        # consecutive stalled snapshots): transient spikes must not fire
        # the regime change.
        if options.Δt === :adaptive && options.tail_Δt !== nothing
            if !tail_mode[]
                vbr_i[] = vbr_i[] % 200 + 1
                vbr[vbr_i[]] = viol_best[]
                viol_best[] = min(viol_best[], viol_new)
                # Far from the boundary (best violation above 5.0 — the
                # gross-infeasibility regime where the safety cap can
                # throttle the repair) the crawl is unambiguous: a shorter
                # window and persistence detect it faster, so the
                # safety-cap ramp fires sooner. Otherwise the longer
                # window keeps the tuned behavior.
                lag = viol_best[] > 5.0 ? 100 : 200
                vprev = vbr[mod1(vbr_i[] - lag, 200)]
                stalled = viol > 10 * tol.infeas && vprev > 0 && viol_best[] >= vprev * 0.9
                stall_count[] = stalled ? stall_count[] + 1 : 0
                f_ring_i[] = f_ring_i[] % 200 + 1
                f_prev = f_ring[f_ring_i[]]   # the objective 200 steps ago
                f_ring[f_ring_i[]] = f_new
                # Symmetric: the objective has settled only when it has
                # stopped changing in either direction (a sustained rise is
                # the flow trading the objective for feasibility — still
                # useful work, not a stall).
                f_stalled =
                    obj === nothing || abs(f_new - f_prev) <= 1e-3 * max(abs(f_prev), 1.0)
                f_stall_count[] = f_stalled ? f_stall_count[] + 1 : 0
                if stall_count[] >= (viol_best[] > 5.0 ? 20 : 50)
                    if viol_best[] > 5.0 && θ_eff[] < 8 * options.step_safety
                        # Gross-infeasibility crawl: loosen the safety cap
                        # (the stall reference restarts under the new cap).
                        θ_eff[] = min(θ_eff[] * 2, 8 * options.step_safety)
                        stall_count[] = 0
                        viol_best[] = Inf
                    elseif viol_best[] <= 1.0 && f_stall_count[] >= 50
                        tail_mode[] = true
                        tail_αC[] = options.αC
                        tail_αJ[] = options.αJ
                    end
                end
            elseif viol_new > 10 * tol.infeas
                if viol_new < viol_best[] * 0.999
                    viol_best[] = min(viol_best[], viol_new)
                else
                    tail_αC[] = min(tail_αC[] * 1.5, 1e4 * options.αC)
                    tail_αJ[] = max(tail_αJ[] / 1.5, 1e-4 * options.αJ)
                end
            end
        end
        push!(viol_history, viol_new)
        options.keep_all && push!(trajectory, (copy(x_new), f_new, viol_new))
        callback(copy(x_new))

        stalled = Δx <= tol.x && viol_new <= tol.infeas
        if stalled
            status = :stalled
            maxiter_reached = false
            x_last = x
            fx_last = fx
            Δx_last = Δx
            x = x_new
            fx = f_new
            viol = viol_new
            break
        end
        x_last = x
        fx_last = fx
        Δx_last = Δx
        x = x_new
        fx = f_new
        viol = viol_new
        warm = (; W=copy(W), λ=copy(λ), μ=copy(μI), Λ=Λ)
        # The tangent displacement of this step for the L-BFGS pairing
        # (the Euler tangent component, whichever integrator ran): the
        # step moves along -dJ, so the curvature displacement carries the
        # minus sign.
        if options.preconditioner === :lbfgs
            prev_bfgs[] = (-Δt .* info.αJeff .* info.dJ, copy(ξJ), copy(W))
        end
    end

    # ------------------------------------------------------------------
    # The endpoint Newton polish: the first-order flow stalls in a
    # boundary layer near the feasible boundary (the stationarity residual
    # crawls), so from a near-feasible endpoint a few Newton steps on the
    # active-set KKT system drive the residual to the tolerance. The
    # Lagrangian Hessian comes from the shared JuMP evaluator (the
    # non-JuMP path has no Hessian machinery); semidefinite models are
    # left to the extension's conic path. The polish is a refinement: any
    # failure (singular KKT system, an unsuccessful line search, non-finite
    # data) leaves the flow's endpoint untouched.
    # ------------------------------------------------------------------
    if jstate !== nothing &&
        obj !== nothing &&
        options.polish &&
        status in (:max_iter, :stalled) &&
        info !== nothing &&
        info.sd === nothing &&
        isfinite(viol) &&
        viol <= 1e-2 &&
        # The polish re-solves the (n + m_eq + |W|) KKT system per
        # working-set change with a fresh factorization: fine at
        # case300 scale, unboundedly expensive on the largest models
        # (the blocked elimination of the polish's KKT is future work).
        n + size(info.Jh, 1) <= 8000 &&
        isdefined(NonconvexCore, :jump_hessian_lagrangian!) &&
        isdefined(NonconvexCore, :jump_hessian_structure)
        hrows, hcols = NonconvexCore.jump_hessian_structure(jstate.m)
        hvals = zeros(length(hrows))
        n9 = jstate.n9
        neq = jstate.nrows - n9
        ρ = 1.0
        for _ in 1:50
            info = dirfun(x)
            info.sd !== nothing && break
            isfinite(info.viol) || break
            viol = info.viol
            ξJp = info.ξJ
            cert_p = _kkt_certificate(
                info.∇f,
                info.Jh,
                info.λ,
                info.Jg,
                info.μfull,
                info.g,
                viol;
                ξJ=info.ξJ,
                conic=info.sd !== nothing,
            )
            if cert_p.stationarity <= tol.kkt &&
                cert_p.complementarity <= tol.kkt &&
                cert_p.dual <= tol.kkt &&
                viol <= tol.infeas
                status = :converged
                maxiter_reached = false
                fx = info.fx
                viol = info.viol
                break
            end
            W = info.W
            m_eq = size(info.Jh, 1)
            (m_eq == 0 && isempty(W)) && break
            # The Lagrangian multipliers in the evaluator's row order
            # (inequalities first, then equalities); the screened-out rows
            # carry zero multipliers and the box rows have no Hessian term
            # (they are linear).
            lam_eval = zeros(n9 + neq)
            pos = 0
            for k in 1:n9
                if info.kept_g[k]
                    pos += 1
                    lam_eval[k] = info.μfull[pos]
                end
            end
            pos = 0
            for k in 1:neq
                if info.kept_eq[k]
                    pos += 1
                    lam_eval[n9 + k] = info.λ[pos]
                end
            end
            # The Hessian of the scaled Lagrangian: the objective term is
            # scaled like the flow's (obj_factor = 1/fscale).
            NonconvexCore.jump_hessian_lagrangian!(
                jstate.m, hvals, x, 1.0 / fscale, lam_eval
            )
            H = sparse(hrows, hcols, hvals, n, n)
            Hs = Symmetric(H, :L)
            δ0 = 1e-6 * max(maximum(abs, diag(Hs); init=0.0), 1.0)
            # The exact-penalty weight grows adaptively: it must dominate
            # the KKT multipliers so the merit prices the constraint drift
            # of the Newton step (the dual-QP multipliers alone do not —
            # the flow's endpoint is not a KKT point). Updated from the
            # KKT solution's own multiplier estimates.
            ρ = max(
                ρ,
                1.0 +
                max(maximum(abs, info.λ; init=0.0), maximum(abs, info.μfull; init=0.0)),
            )
            # A tight bound: the polish may improve the objective but must
            # not trade away feasibility — each accepted step keeps the
            # violation at the tolerance floor, so the endpoint stays as
            # feasible as the flow left it.
            viol_bound = max(tol.infeas, viol)
            ψ = xt -> begin
                fxt, violt = final_eval(xt)
                (fxt + ρ * violt, violt)
            end
            ψx, _ = ψ(x)
            acc = false
            d_acc = zeros(n)
            t_acc = 0.0
            # Levenberg-style escalation: the Lagrangian Hessian of a
            # nonconvex problem is indefinite, and a raw Newton direction
            # can be an ascent direction for the exact-penalty merit; the
            # damping grows until the step descends (recovering the plain
            # gradient direction in the limit).
            for lvl in 0:8
                δ = δ0 * 10.0^lvl
                # The pivot H + δI: block-eliminate the KKT systems (the
                # pivot is factorized once per damping level; the working
                # set changes only redo the small candidate Schur). An
                # indefinite pivot (damping not yet large enough) skips to
                # the next level.
                Aδ = Hs + δ * sparse(I, n, n)
                Fδ = try
                    cholesky(Symmetric(Aδ); check=false)
                catch
                    continue
                end
                issuccess(Fδ) || continue
                # The QP subproblem of the SQP step: minimize
                # ½ dᵀ(H + δI)d + ∇fᵀd subject to the linearized
                # equalities and candidate inequalities, solved by an
                # active-set loop over the KKT systems. The working set
                # starts from the dual QP's and adapts (drop rows with
                # negative multipliers, add the most violated candidate
                # row) until the linearized constraints hold; the actual
                # step then drifts only through second-order curvature,
                # which the exact penalty prices.
                W_qp = copy(W)
                ok = true
                d_qp = zeros(n)
                ν_qp = zeros(0)
                for _ in 1:100
                    mW = length(W_qp)
                    M_qp = _stack(info.Jh, info.Jg[info.I[W_qp], :])
                    isempty(M_qp) && (ok=false; break)
                    r_qp = vcat(info.h, info.g[info.I[W_qp]])
                    try
                        d_qp, ν_qp = _kkt_blocked_solve(Fδ, M_qp, .-info.∇f, .-r_qp)
                    catch
                        ok = false
                        break
                    end
                    if mW > 0
                        j = argmin(@view ν_qp[(m_eq + 1):end])
                        if ν_qp[m_eq + j] < -1e-10
                            deleteat!(W_qp, j)
                            continue
                        end
                    end
                    # The linearized values of the candidate rows at x + d:
                    # the most violated one joins the working set.
                    iw, _ = _most_violated((info.Jg * d_qp .+ info.g)[info.I], 1e-10)
                    iw == 0 && break
                    iw in W_qp && break
                    push!(W_qp, iw)
                end
                ok || break
                d = d_qp
                # The exact-penalty weight is anchored to the dual QP's
                # multipliers (stable) — the KKT multipliers of the damped
                # system at a non-KKT point explode (10²–10³) and would
                # freeze the polish — and the tight violation bound below
                # does the drift control the penalty cannot.
                t = 1.0
                for _ in 1:options.max_step_trials
                    ψt, violt = ψ(x .+ t .* d)
                    if ψt < ψx && violt <= viol_bound
                        acc = true
                        d_acc = d
                        t_acc = t
                        break
                    end
                    t /= 2
                end
                acc && break
            end
            acc || break
            x_last = x
            fx_last = info.fx
            Δx_last = norm(t_acc .* d_acc, Inf)
            x = x .+ t_acc .* d_acc
        end
        fx = info.fx
        viol = info.viol
        ξJ = info.ξJ
        # The reported multipliers and working set follow the polished
        # point (the result maps them back to the original objective).
        λ = info.λ
        μI = info.μI
        μfull = info.μfull
        Λ = info.Λ
        W = info.W
    end

    # The final re-evaluation: every reported quantity (objective,
    # violation, multipliers, derivatives) must describe the returned x
    # after every exit path — the last accepted step (in the main loop or
    # the polish) can leave the cached evaluation at the previous point.
    if info !== nothing
        info_f = dirfun(x)
        if isfinite(info_f.viol)
            info = info_f
            fx = info.fx
            viol = info.viol
            ξJ = info.ξJ
            λ = info.λ
            μI = info.μI
            μfull = info.μfull
            Λ = info.Λ
            W = info.W
        end
    end

    # The independent KKT certificate at the returned point, honoring
    # the workspace's convergence criteria. The reported residuals are in
    # original units (the scaled certificate is the tolerance space, as
    # documented in NullSpaceOptions); the changes are those of the last
    # accepted step.
    convstate = if info === nothing || !isfinite(info.viol)
        ConvergenceState{Float64}(;
            kkt_residual=Inf, ipopt_residual=Inf, infeas=viol, converged=false
        )
    else
        cert = _kkt_certificate(
            info.∇f,
            info.Jh,
            info.λ,
            info.Jg,
            info.μfull,
            info.g,
            viol;
            ξJ=info.ξJ,
            conic=info.sd !== nothing,
        )
        Δx_c = Δx_last
        Δf_c = (iter == 0 || obj === nothing) ? Inf : abs(fx - fx_last) * fscale
        relΔf_c = obj === nothing ? Inf : Δf_c / (abs(fx * fscale) + tol.frel)
        x_conv = Δx_c < tol.x
        fabs_conv = Δf_c < tol.fabs
        frel_conv = relΔf_c < tol.frel
        kkt_conv =
            cert.stationarity <= tol.kkt &&
            cert.complementarity <= tol.kkt &&
            cert.dual <= tol.kkt
        infeas_conv = viol <= tol.infeas
        converged = if obj === nothing
            infeas_conv
        elseif convcriteria isa GenericCriteria
            (x_conv || fabs_conv || frel_conv) && infeas_conv
        else
            kkt_conv && infeas_conv
        end
        kkt_orig = fscale * max(cert.stationarity, cert.complementarity, cert.dual)
        ConvergenceState{Float64}(;
            Δx=Δx_c,
            Δf=Δf_c,
            relΔf=relΔf_c,
            kkt_residual=kkt_orig,
            ipopt_residual=kkt_orig,
            infeas=viol,
            x_converged=x_conv,
            fabs_converged=fabs_conv,
            frel_converged=frel_conv,
            kkt_converged=kkt_conv,
            ipopt_converged=kkt_conv,
            infeas_converged=infeas_conv,
            f_increased=(iter > 0) && obj !== nothing && fx > fx_last,
            converged=converged,
        )
    end
    if convstate.converged && status !== :converged
        status = :converged
        maxiter_reached = false
    end
    w.state = (; W=copy(W), λ=copy(λ), μ=copy(μI), Λ=Λ)
    fmin = obj === nothing ? 0.0 : fx * fscale
    gr = GenericResult(
        optimizer,
        copy(x0),
        mapz(copy(x)),
        fmin,
        iter,
        maxiter_reached,
        tol,
        convstate,
        fcalls[],
    )
    return NullSpaceResult(
        mapz(copy(x)),
        fmin,
        gr,
        trajectory,
        (λ .* fscale, μfull .* fscale, Λ === nothing ? nothing : [L .* fscale for L in Λ]),
        copy(W),
        viol_history,
        flow_time,
        status,
    )
end

function _eval_objective(obj::Nothing, x, fcalls)
    return 0.0, zeros(length(x))
end

function _eval_objective(obj, x, fcalls)
    # AD on the raw function (the FlattenedFunction): this hits Core's
    # exact rrule/JuMP-evaluator paths; differentiating a closure
    # `z -> obj(z)` would route through the unflattening and can return
    # wrong gradients (ReverseDiff) for converted models.
    v, J = NonconvexCore.value_jacobian(obj.f, x)
    fcalls[] += 1
    g = vec(Matrix(J))
    return v * obj.multiple[], g .* obj.multiple[]
end

# Value-only evaluation of a collection of constraints (no Jacobians).
function _eval_values(fs, x, fcalls)
    out = Float64[]
    for c in fs
        append!(out, c(x))
        fcalls[] += 1
    end
    return out
end

function _violation(h, g, v_sd)
    v_eq = isempty(h) ? 0.0 : maximum(abs, h)
    v_ineq = isempty(g) ? 0.0 : maximum(max.(g, 0.0); init=0.0)
    return max(v_eq, v_ineq, v_sd)
end

# The independent KKT certificate at a point (scaled space): stationarity
# recomputed from the multipliers and Jacobians (not taken from the flow's
# ξJ), complementarity max|μ·g|, dual feasibility (negative inequality
# multipliers) and the primal violation passed in (the unscreened value).
struct KKTCertificate
    stationarity::Float64
    complementarity::Float64
    dual::Float64
    primal::Float64
end

function _kkt_certificate(∇f, Jh, λ, Jg, μ, g, viol; ξJ=nothing, conic=false)
    if conic && ξJ !== nothing
        # With semidefinite blocks the stationarity includes the conic
        # dual term Σ DP_j*Λ_j, which the extension's conic projection
        # provides (ξJ is its residual).
        stat∞ = isempty(ξJ) ? 0.0 : maximum(abs, ξJ)
    else
        n = length(∇f)
        stat = collect(float.(∇f))
        if !isempty(λ) && size(Jh, 1) > 0
            stat .+= Jh' * λ
        end
        if !isempty(μ) && size(Jg, 1) > 0
            stat .+= Jg' * μ
        end
        stat∞ = n == 0 ? 0.0 : maximum(abs, stat)
    end
    comp = isempty(μ) ? 0.0 : maximum(abs, μ .* g)
    dual = isempty(μ) ? 0.0 : max(0.0, -minimum(μ))
    return KKTCertificate(stat∞, comp, dual, viol)
end

# The semidefinite terms of the merit function: the linear part
# Σ⟨Λ_j, P_j(x)⟩ and the quadratic part Σ‖P_j(x) - Π_{S₊ⁿ}(P_j(x))‖²_F.
# Base: no semidefinite constraints. The SDP extension adds the `Vector`
# method (dispatched on the multiplier list).
_sd_merit_terms(m, x, ::Nothing) = (0.0, 0.0)

# The upper bound on the step size imposed by the semidefinite constraints:
# `Inf` in the base package (no semidefinite constraints). The SDP
# extension caps Δt for violated blocks so the per-step change of the
# block stays within a fraction of its violation scale — near the PSD
# boundary the eigenvector rotation regenerates violation faster than the
# Gauss–Newton pull when the step is too large (a discrete 2-cycle), so
# the step is limited to keep the feasibility dynamics stable.
_sd_step_cap(sd, d, tol) = Inf

# The S-application of the merit's quadratic term: v ↦ (DC DCᵀ)⁺ v.
# Dense: the pseudo-inverse. Sparse: a Cholesky factor of the
# ridge-regularized normal equations (the paper's Remark 3.9 path), so no
# dense normal matrix is ever formed; the factor is built once per
# iterate and reused by the merit evaluations.
function _merit_S(DC::AbstractMatrix; bs=nothing, S=nothing)
    if isempty(DC)
        return v -> v
    elseif DC isa SparseMatrixCSC && size(DC, 1) <= 500
        # Small candidate blocks: the dense rank-revealing path (the
        # ridge-regularized sparse solves amplify the near-null
        # directions of degenerate stacks, blowing up the merit on
        # linearly dependent rows).
        return _merit_S(Matrix(DC))
    elseif bs !== nothing
        m_eq = size(bs.Jh, 1)
        C = DC[(m_eq + 1):end, :]
        # Built once (or shared with the Gauss–Newton step) and reused by
        # every merit evaluation.
        S = S === nothing ? _schur(bs, C) : S
        return v -> begin
            z1, z2 = _apply_schur(bs, C, S, v[1:m_eq], v[(m_eq + 1):end])
            [z1; z2]
        end
    elseif DC isa SparseMatrixCSC
        return v -> _solve_normal(DC, v)
    else
        # Dense: factorize qr(DCᵀ) once and apply (DC DCᵀ)⁺ v with two
        # triangular solves on the cached R₁ = the leading m×m block of R
        # (DC DCᵀ = R₁ᵀ R₁). Rank-deficient blocks fall back to a cached
        # pseudo-inverse (matvec only).
        m = size(DC, 1)
        n2 = size(DC, 2)
        if m <= n2
            F = qr(Matrix(DC'))
            R = Matrix(F.R)
            r1 = R[1:m, 1:m]
            dmax = maximum(abs, diag(r1); init=1.0)
            if all(i -> abs(r1[i, i]) > 1e-12 * max(dmax, 1.0), 1:m)
                return v -> r1 \ (r1' \ v)
            end
        end
        Sd = pinv(DC * DC')
        return v -> Sd * v
    end
end

# The step-size cap imposed by the scalar constraints: a step may move a
# constraint away from feasibility (a violated output growing, or a
# feasible output heading toward the boundary) by at most a fraction θ of
# its violation scale (floor: a tenth of the infeasibility tolerance) —
# the discrete analogue of the paper's small-step descent guarantee. The
# Gauss–Newton direction, which moves every output *toward* feasibility,
# is never capped, so the exponential feasibility decay is preserved in
# the tail; only the cross-terms (the null-space step pushing against the
# constraints) are limited.
function _scalar_step_cap(h, Jh, g, Jg, I, d, tol; θ=0.5)
    cap = Inf
    rd = Jh * d
    for i in eachindex(h)
        r = rd[i]
        h[i] * r > 0 || continue
        cap = min(cap, θ * max(abs(h[i]), 0.1 * tol.infeas) / abs(r))
    end
    rg = Jg * d
    for i in I
        r = rg[i]
        g[i] * r > 0 || continue
        cap = min(cap, θ * max(abs(g[i]), 0.1 * tol.infeas) / abs(r))
    end
    return cap
end

# Pad the per-candidate conic multipliers into one matrix per semidefinite
# constraint (zeros for the blocks outside the tangency set).
function _pad_sd_multipliers(sd, cand, Λ)
    (Λ === nothing || sd === nothing) && return nothing
    out = [zeros(b.dim, b.dim) for b in sd]
    for (b, Λj) in zip(cand, Λ)
        out[b.idx] = Λj
    end
    return out
end

# The semidefinite blocks entering the conic QP: the active ∪ violated
# blocks (the paper's Ĩ_ε; the dual QP decides whether the flow stays
# tangent to a violated block or lets it re-enter the feasible domain).
# The tangent-cone basis Q0 (eigenvectors with eigenvalue ≤ rank_tol) is
# the same for both: T_{S₊ⁿ}(Π(P)) for a violated P.
function _candidate_sd(::Nothing, options)
    return nothing
end

function _candidate_sd(sd::Vector, options)
    out = Any[b for b in sd if b.active || b.violated]
    return isempty(out) ? nothing : out
end
