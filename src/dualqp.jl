# ------------------------------------------------------------------
# The dual QP: the projection of a vector p onto the cone of feasible
# directions {d : A d = 0, C d ≤ 0} (A: equality Jacobian rows, C: the
# Jacobian rows of the active ∪ violated inequality outputs).
#
# Two solvers:
#  - `project_feasible_direction`: an active-set iteration on the
#    multipliers (Goldfarb–Idnani style): the working set W holds the rows
#    of C currently at equality, the projection onto {d : A d = 0,
#    C_W d = 0} is solved in closed form (normal equations with a
#    pseudo-inverse, rank-safe), negative multipliers are dropped and the
#    most violated row is added until the KKT system holds.
#  - `project_feasible_direction_pg`: a projected-gradient iteration on the
#    dual variables (λ free, μ ≥ 0) of the equivalent least-squares
#    problem min ‖p - Aᵀλ - Cᵀμ‖² — the fallback and the workhorse of the
#    semidefinite extension (which adds PSD-cone blocks).
# ------------------------------------------------------------------

# The projection of p onto {d : M d = 0} (M = [A; C_W]): d = p - Mᵀν with
# ν = (M Mᵀ)⁺ (M p). Returns (d, λ, μ_W) splitting ν into the equality and
# working-set parts.
function _eq_projection(
    p::AbstractVector,
    A::AbstractMatrix,
    C::AbstractMatrix,
    W::Vector{Int};
    bs=nothing,
    S=nothing,
)
    m_eq = size(A, 1)
    if m_eq == 0 && isempty(W)
        return copy(p), zeros(m_eq), zeros(0)
    end
    if bs === nothing
        M = if m_eq == 0
            C[W, :]
        elseif isempty(W)
            A
        else
            vcat(A, C[W, :])
        end
        ν = _solve_normal(M, M * p)
        d = p .- M' * ν
        return d, ν[1:m_eq], ν[(m_eq + 1):end]
    end
    # Blocked path: C stays full (no C[W, :] slice) and the Schur complement
    # is either the maintained one or built once.
    S = S === nothing ? _schur(bs, C[W, :]) : S
    Ap = A * p
    Cp = C * p
    z1, z2 = _apply_schur(bs, C, W, S, Ap, Cp[W])
    s = zeros(size(C, 1))
    s[W] .= z2
    d = p .- A' * z1 .- C' * s
    return d, z1, z2
end

# Least-squares solution of M Mᵀ ν = y (consistent whenever y ∈ range(M)).
# Dense: the QR-based normal solve — with M Mᵀ = RᵀR from qr(Mᵀ), two
# triangular solves give ν = (M Mᵀ)⁻¹ y without ever forming the normal
# matrix or squaring the condition number (backward-stable at ~κ(M)·ε);
# rank-deficient or wide (m > n) matrices fall back to the pseudo-inverse.
# Sparse: the augmented KKT / blocked-solver paths.
function _solve_normal(M::Matrix, y::AbstractVector)
    m, n = size(M)
    if m <= n
        F = qr(Matrix(M'))
        R = Matrix(F.R)
        r1 = R[1:m, 1:m]
        dmax = maximum(abs, diag(r1); init=1.0)
        if all(i -> abs(r1[i, i]) > 1e-12 * max(dmax, 1.0), 1:m)
            return r1 \ (r1' \ y)
        end
    end
    return pinv(M * M') * y
end

function _solve_normal(M::AbstractMatrix, y::AbstractVector)
    return pinv(M * M') * y
end

function _solve_normal(M::SparseMatrixCSC, y::AbstractVector)
    m, n = size(M)
    d = sum(abs2, M; dims=2)
    # The ridge must stay far below the convergence tolerances: relative
    # to the largest normal-equation diagonal (a too-large ridge leaves a
    # residual M·ν - y of the ridge scale, freezing the tail).
    λ = 1e-12 * max(maximum(d; init=0.0), 1.0)
    # The paper's Remark 3.9: solve the sparse augmented (KKT) system
    # instead of the normal equations — condition ~κ(M) rather than
    # κ(M)², and no M Mᵀ densification (a direct factorization of the
    # normal equations fills in and blows memory on large AC-OPF models).
    # The Schur complement gives z = -(M Mᵀ + λI)⁻¹ y, so ν = -z.
    K = [sparse(I, n, n) M'; M -λ * sparse(I, m, m)]
    z = (K \ vcat(zeros(n), y))[(n + 1):end]
    return .-z
end

# ------------------------------------------------------------------
# The blocked normal-equation solver for large models: the stacked
# matrices are [Jh; C] with the equality Jacobian Jh fixed across a
# direction evaluation (the coupled Gauss–Newton step, the null-space
# projection and every dual-QP working set share it). The big equality
# block Jh Jhᵀ + λI is factorized once (its fill is the network
# structure, which a sparse Cholesky handles); the small candidate block
# is eliminated densely through the Schur complement. This avoids the
# fill-in explosion of factorizing the full stacked system.
# ------------------------------------------------------------------

struct BlockedSolver{F}
    F::F                  # the sparse Cholesky of Jh Jhᵀ + λI
    Jh::SparseMatrixCSC   # the equality Jacobian
    λ::Float64
end

function BlockedSolver(Jh::SparseMatrixCSC; cache=nothing)
    d = sum(abs2, Jh; dims=2)
    λ = 1e-12 * max(maximum(d; init=0.0), 1.0)
    A = Jh * Jh' + λ * sparse(I, size(Jh, 1), size(Jh, 1))
    # The sparsity pattern of Jh Jhᵀ changes only when the row screening
    # (or the Jacobian coloring) changes, which is rare relative to the
    # iterate count: reuse CHOLMOD's symbolic factorization across
    # constructions, redoing only the numeric factorization.
    F =
        if cache !== nothing &&
            cache[] !== nothing &&
            cache[][1] == A.colptr &&
            cache[][2] == A.rowval
            try
                cholesky!(cache[][3], A; check=false)
            catch
                cholesky(Symmetric(A); check=false)
            end
        else
            cholesky(Symmetric(A); check=false)
        end
    if cache !== nothing &&
        (cache[] === nothing || cache[][1] !== A.colptr || cache[][2] !== A.rowval)
        cache[] = (A.colptr, A.rowval, F)
    end
    return BlockedSolver(F, Jh, λ)
end

# Solve (M Mᵀ + λI) ν = y for M = [Jh; C] (block elimination): with
# A = Jh Jhᵀ + λI, B = Jh Cᵀ, D = C Cᵀ + λI,
#   z₂ = S⁻¹ (y₂ - C (Jhᵀ A⁻¹ y₁)),  S = C (Jhᵀ A⁻¹ Jh) Cᵀ + λI
#   z₁ = A⁻¹ y₁ - A⁻¹ (Jh (Cᵀ z₂))
# Returns (z₁, z₂).
# The Schur complement of the blocked system for a given candidate block:
# S = C Cᵀ + λI - C (Jhᵀ A⁻¹ Jh) Cᵀ (built once; reused by the merit
# evaluations, which otherwise redo the |I| triangular solves per trial).
# The A⁻¹ applications are batched: Y = A⁻¹ (Jh Cᵀ) is one sparse Cholesky
# backsolve with |I| right-hand sides per chunk rather than |I| separate
# solves, and C G Cᵀ = C (Jhᵀ Y) is a sparse-dense product (the old
# per-row dot products meant m² sparse row extractions).
function _schur(bs::BlockedSolver, C::AbstractMatrix)
    Jh = bs.Jh
    m = size(C, 1)
    S = Matrix{Float64}(C * C')
    b = 128
    for j0 in 1:b:m
        j1 = min(j0 + b - 1, m)
        W = Jh * Matrix(C[j0:j1, :])'   # m_eq × k
        Y = bs.F \ W                    # batched backsolve
        S[:, j0:j1] .-= C * (Jh' * Y)  # sparse-dense: (i, k) = c_i G c_{j0+k}
    end
    S[diagind(S)] .+= bs.λ
    return S
end

# Apply the blocked solve with a precomputed Schur complement.
function _apply_schur(
    bs::BlockedSolver,
    C::AbstractMatrix,
    S::Matrix{Float64},
    y1::AbstractVector,
    y2::AbstractVector,
)
    Jh = bs.Jh
    t1 = bs.F \ y1
    z2 = S \ (y2 .- C * (Jh' * t1))
    z1 = t1 .- bs.F \ (Jh * (C' * z2))
    return z1, z2
end

# The indexed form: C is the *full* candidate matrix and W the working-set
# rows, so C[W, :] is never materialized (sparse row slicing costs a binary
# search per stored entry — the dominant overhead of the active-set loop).
function _apply_schur(
    bs::BlockedSolver,
    C::AbstractMatrix,
    W::Vector{Int},
    S::Matrix{Float64},
    y1::AbstractVector,
    y2::AbstractVector,
)
    Jh = bs.Jh
    t1 = bs.F \ y1
    z2 = S \ (y2 .- (C * (Jh' * t1))[W])
    s = zeros(size(C, 1))
    s[W] .= z2
    z1 = t1 .- bs.F \ (Jh * (C' * s))
    return z1, z2
end

function _blocked_solve(
    bs::BlockedSolver, C::AbstractMatrix, y1::AbstractVector, y2::AbstractVector
)
    return _apply_schur(bs, C, _schur(bs, C), y1, y2)
end

# Rank-1 update of the Schur complement when the working-set row i is
# appended: S_new = [S  u; uᵀ  v] with u = C_W(c - Gc), v = c·c + λ - c·Gc,
# G = Jhᵀ A⁻¹ Jh (one backsolve for Gc).
function _schur_add!(
    bs::BlockedSolver, C::AbstractMatrix, W::Vector{Int}, S::Matrix{Float64}, i::Int
)
    Jh = bs.Jh
    cv = Vector(C[i, :])
    Gc = Jh' * (bs.F \ (Jh * cv))
    u = (C * (cv .- Gc))[W]
    v = dot(cv, cv) + bs.λ - dot(cv, Gc)
    m = length(W)
    S2 = Matrix{Float64}(undef, m + 1, m + 1)
    S2[1:m, 1:m] .= S
    S2[1:m, m + 1] .= u
    S2[m + 1, 1:m] .= u
    S2[m + 1, m + 1] = v
    return S2
end

# Deleting working-set row j deletes row/column j of the Schur complement
# (each term of S restricts exactly to the remaining rows).
_schur_delete!(S::Matrix{Float64}, j::Int) = S[1:(size(S, 1)) .!= j, 1:(size(S, 2)) .!= j]

# The Schur complement of a generic blocked KKT system [A M'; M 0] with
# a factorized symmetric positive-definite pivot A: S = M A⁻¹ M', built
# with chunked batched solves (like `_schur`).
function _kkt_schur(F, M::AbstractMatrix)
    m = size(M, 1)
    S = Matrix{Float64}(undef, m, m)
    b = 64
    for j0 in 1:b:m
        j1 = min(j0 + b - 1, m)
        Y = F \ Matrix(M[j0:j1, :])'    # n × k, batched
        S[:, j0:j1] .= M * Y            # m × k
    end
    return S
end

# Solve [A M'; M 0][d; ν] = [b1; b2] by block elimination with the
# factorized pivot A: z = A⁻¹b1, ν = S⁻¹(Mz - b2), d = z - A⁻¹(M'ν).
function _kkt_blocked_solve(F, M::AbstractMatrix, b1::AbstractVector, b2::AbstractVector)
    z = F \ b1
    ν = _kkt_schur(F, M) \ (M * z .- b2)
    d = z .- F \ (M' * ν)
    return d, ν
end

# The row of C d violating C d ≤ 0 the most (or nothing).
function _most_violated(Cd::AbstractVector, tol::Real)
    idx = findall(>(tol), Cd)
    isempty(idx) && return 0, nothing
    j = argmax(@view Cd[idx])
    return idx[j], Cd[idx[j]]
end

"""
    project_feasible_direction(p, A, C; W0 = nothing, tol = 1e-10, bs = nothing)

Projects `p` onto the cone of feasible directions `{d : A d = 0, C d ≤ 0}`
via an active-set iteration on the inequality multipliers (Goldfarb–Idnani
style). Returns `(d, λ, μ, W)` with `d = p - Aᵀλ - Cᵀμ`, `μ ≥ 0` supported
on the working set `W`, `A d = 0` and `C d ≤ 0` up to `tol`. `W0` (an
iterable of row indices) warm-starts the working set. With a `BlockedSolver`
`bs`, the Schur complement of the candidate block is maintained across the
active-set loop (rank-1 update on adds, row/column drop on deletes) instead
of being rebuilt per working-set change.
"""
function project_feasible_direction(
    p::AbstractVector,
    A::AbstractMatrix,
    C::AbstractMatrix;
    W0=nothing,
    tol=1e-10,
    bs=nothing,
)
    p = collect(float.(p))
    m = size(C, 1)
    m_eq = size(A, 1)
    if m == 0 && m_eq == 0
        return copy(p), Float64[], Float64[], Int[]
    end
    # Sanitize the warm start: the working set indexes the *previous*
    # candidate set, which may differ from the current one (and may carry
    # duplicates from earlier degenerate solves).
    W = if W0 === nothing
        Int[]
    else
        filter!(w -> 1 <= w <= m, sort!(unique(Int[W0...])))
    end
    # The maintained Schur complement of the blocked system: its rows and
    # columns correspond one-to-one with W *in insertion order* (a delete
    # drops row/column j, an add appends one), so W must never be sorted
    # while S is maintained.
    S = bs === nothing ? nothing : _schur(bs, C[W, :])
    d, λ, μW = _eq_projection(p, A, C, W; bs=bs, S=S)
    maxiter = min(max(10 * (m + m_eq) + 20, 100), 500)
    for _ in 1:maxiter
        if !isempty(W)
            j = argmin(μW)
            if μW[j] < -tol
                deleteat!(W, j)
                S = bs === nothing ? nothing : _schur_delete!(S, j)
                d, λ, μW = _eq_projection(p, A, C, W; bs=bs, S=S)
                continue
            end
        end
        i, _ = _most_violated(C * d, tol)
        i == 0 && break
        # A row already in the working set can only violate through the
        # numerical residue of a degenerate (linearly dependent) system;
        # re-adding it cannot improve the projection.
        i in W && break
        S = bs === nothing ? nothing : _schur_add!(bs, C, W, S, i)
        push!(W, i)
        d, λ, μW = _eq_projection(p, A, C, W; bs=bs, S=S)
    end
    μ = zeros(m)
    μ[W] .= μW
    return d, λ, μ, W
end

# The KKT residual of the dual least-squares problem: primal feasibility
# (A d = 0, C d ≤ 0), dual feasibility (μ ≥ 0) and complementarity.
function _dual_kkt_residual(d, A, C, μ)
    r1 = size(A, 1) == 0 ? 0.0 : maximum(abs, A * d)
    r2 = size(C, 1) == 0 ? 0.0 : maximum(max.(C * d, 0.0); init=0.0)
    r3 = isempty(μ) ? 0.0 : maximum(-μ; init=0.0)
    r4 = isempty(μ) ? 0.0 : maximum(μ .* max.(-(C * d), 0.0); init=0.0)
    return max(r1, r2, r3, r4)
end

"""
    project_feasible_direction_pg(p, A, C; λ0 = nothing, μ0 = nothing,
                                  maxit = 2000, tol = 1e-10)

Projects `p` onto the cone of feasible directions `{d : A d = 0, C d ≤ 0}`
by a projected-gradient iteration on the dual of the equivalent
least-squares problem `min ‖p - Aᵀλ - Cᵀμ‖²` over `λ` free and `μ ≥ 0`
(the dual of the projection QP; strong duality holds since `d = 0` is
always feasible). Returns `(d, λ, μ, W)`. `λ0`/`μ0` warm-start the
multipliers.
"""
function project_feasible_direction_pg(
    p::AbstractVector,
    A::AbstractMatrix,
    C::AbstractMatrix;
    λ0=nothing,
    μ0=nothing,
    maxit=2000,
    tol=1e-10,
)
    p = collect(float.(p))
    m_eq = size(A, 1)
    m_in = size(C, 1)
    λ = λ0 === nothing ? zeros(m_eq) : collect(float.(λ0))
    μ = μ0 === nothing ? zeros(m_in) : collect(float.(μ0))
    m_eq == length(λ) && m_in == length(μ) ||
        throw(DimensionMismatch("warm-start multipliers do not match the constraint rows"))
    d = p .- A' * λ .- C' * μ
    # The Lipschitz constant of the dual quadratic is ‖[A; C]‖². Dense:
    # (‖A‖₂ + ‖C‖₂)². Sparse: the 2-norm is unavailable and the
    # 1/∞-norm bound is far too loose for OPF-scale Jacobians (steps ~100×
    # too small), so estimate it with power iterations on M Mᵀ (a few
    # matvecs, O(nnz)); the backtracking bound stays valid because the
    # line search rejects any step violating the quadratic upper bound.
    L = if A isa SparseMatrixCSC || C isa SparseMatrixCSC
        # Power iterations on M Mᵀ (M = [A; C]), which acts on the row
        # space: w = Mᵀ v, v ← M w (a few matvecs, O(nnz)). Converged to a
        # relative tolerance: a rough estimate makes the projected-gradient
        # steps tiny on badly conditioned dual QPs (OPF-scale Jacobians
        # have a wide spectrum) and the solver would never reach the KKT
        # tolerance. The backtracking line search remains the correctness
        # backstop (it rejects any step violating the quadratic bound).
        ma = size(A, 1)
        m = ma + size(C, 1)
        # A fixed seed keeps the Lipschitz estimate (and hence the whole
        # :projected path) deterministic.
        v = randn(MersenneTwister(42), m)
        v ./= max(norm(v), 1e-30)
        est = 0.0
        for _ in 1:300
            w = A' * view(v, 1:ma) + C' * view(v, (ma + 1):m)
            u = vcat(A * w, C * w)
            nu = norm(u)
            nu < 1e-30 && break
            v = u ./ nu
            est_new = norm(w)^2    # the Rayleigh quotient ‖Mᵀ v‖²
            if est > 0 && abs(est_new - est) <= 1e-4 * est
                est = est_new
                break
            end
            est = est_new
        end
        max(1.01 * est, 1e-12)
    else
        # Exact: the largest singular value of the stacked matrix.
        opnorm(vcat(A, C))^2
    end
    L = max(L, 1e-12)
    res = Inf
    for _ in 1:maxit
        gλ = .-A * d
        gμ = .-C * d
        q = sum(abs2, d) / 2
        t = 1 / L
        λt, μt, dt = λ, μ, d
        while true
            λt = λ .- t .* gλ
            μt = max.(μ .- t .* gμ, 0.0)
            dt = p .- A' * λt .- C' * μt
            qt = sum(abs2, dt) / 2
            Δλ = λt .- λ
            Δμ = μt .- μ
            # The exact quadratic upper bound (L-Lipschitz gradient).
            if qt <=
                q +
               dot(gλ, Δλ) +
               dot(gμ, Δμ) +
               (sum(abs2, Δλ) + sum(abs2, Δμ)) / (2t) +
               1e-16
                break
            end
            t /= 2
            t < 1e-16 && break
        end
        λ, μ, d = λt, μt, dt
        res = _dual_kkt_residual(d, A, C, μ)
        res <= tol && break
    end
    W = findall(>(tol), μ)
    return d, λ, μ, W
end
