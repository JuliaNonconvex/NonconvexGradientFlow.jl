# The semidefinite extension: tangent-cone construction, the conic dual
# QP, the PSD range step, rank degeneracy and violated starts. The
# extension lives in NonconvexSemidefinite.jl
# (NonconvexSemidefiniteGradientFlowExt); the `sd`-tagged testitems are
# filtered out by `runtests.jl` when the installed NonconvexSemidefinite
# predates it.

@testitem "SDP extension: tangent cone and conic projection" tags = [:sd] begin
    using NonconvexGradientFlow, NonconvexCore, NonconvexSemidefinite, LinearAlgebra, Test
    using NonconvexCore: VecModel, VectorOfFunctions
    using NonconvexGradientFlow: _sd_blocks, _null_direction

    opts = NullSpaceOptions()

    # T_{S₊ⁿ}(A) = {H : qᵀHq ≥ 0 ∀ q ∈ ker A}: for A = diag(1, 0) the zero
    # eigenspace basis is e₂, so Q0 must be [0; ±1].
    m = VecModel(
        nothing,
        VectorOfFunctions(NonconvexCore.EqConstraint[]),
        VectorOfFunctions(NonconvexCore.IneqConstraint[]),
        VectorOfFunctions([NonconvexCore.SDConstraint(x -> x, 2)]),
        VectorOfFunctions(NonconvexCore.FunctionInSet[]),
        VariableInSet[],
        fill(-1.0, 4),
        fill(1.0, 4),
        [1.0, 0.0, 0.0, 0.0],
        falses(4),
    )
    blocks = _sd_blocks(m, [1.0, 0.0, 0.0, 0.0], Ref(0), opts)
    @test length(blocks) == 1
    b = blocks[1]
    @test b.λmin ≈ 0.0 atol = 1e-12
    @test b.active
    @test !b.violated
    @test size(b.Q0) == (2, 1)
    # the zero eigenspace is spanned by e₂ (eigenvector sign is arbitrary)
    @test abs(b.Q0[1]) <= 1e-12
    @test abs(b.Q0[2]) ≈ 1.0 atol = 1e-12

    # The conic dual QP on this block: with ∇f = [0, 0, 0, 1] (pushing the
    # (2,2) entry), the block is aligned and ξ_J must stay tangent, i.e.
    # ξ_J[4] = 0 and Λ ⪯ 0 on the zero eigenspace.
    cand = NonconvexGradientFlow._candidate_sd(blocks, opts)
    ∇f = [0.0, 0.0, 0.0, 1.0]
    ξJ, λ, μ, Λ, W = _null_direction(∇f, zeros(0, 4), zeros(0, 4), cand, opts, nothing)
    @test ξJ[4] ≈ 0 atol = 1e-8
    @test length(Λ) == 1
    @test Λ[1] ≈ [0.0 0.0; 0.0 -1.0] atol = 1e-6  # Λ = -∇f on the zero space
    @test isempty(W)
end

@testitem "SDP extension: projection onto the PSD cone" tags = [:sd] begin
    using NonconvexGradientFlow, NonconvexCore, NonconvexSemidefinite, LinearAlgebra, Test

    # min ‖X - M‖²_F s.t. X ⪰ 0 is the projection Π_{S₊ⁿ}(M).
    M = [1.0 0.5; 0.5 -1.0]
    m = Model(x -> sum(abs2, x - vec(M)))
    addvar!(m, fill(-5.0, 4), fill(5.0, 4); init=[1.0, 0.0, 0.0, 1.0])
    add_sd_constraint!(m, x -> x, 2)
    r = optimize(
        m, NullSpaceAlg(), [1.0, 0.0, 0.0, 1.0]; options=NullSpaceOptions(max_iter=10000)
    )
    @test r.status == :converged
    X = reshape(r.minimizer, 2, 2)
    @test X ≈ project_psd(M) atol = 1e-4
    @test r.violation_history[end] <= 1e-4
    # the conic multipliers are negative semidefinite (polar cone)
    Λ = r.multipliers[3]
    @test Λ !== nothing
    @test length(Λ) == 1
    @test maximum(eigvals(Symmetric(Λ[1]))) <= 1e-8
end

@testitem "SDP extension: violated start" tags = [:sd] begin
    using NonconvexGradientFlow, NonconvexCore, NonconvexSemidefinite, LinearAlgebra, Test

    # Start outside the cone (indefinite X0): the range step drives the
    # violation down exponentially and the flow converges to Π_{S₊ⁿ}(M).
    M = [1.0 0.5; 0.5 -1.0]
    x0 = [1.0, 0.5, 0.5, -0.9]  # indefinite
    m = Model(x -> sum(abs2, x - vec(M)))
    addvar!(m, fill(-5.0, 4), fill(5.0, 4); init=x0)
    add_sd_constraint!(m, x -> x, 2)
    r = optimize(m, NullSpaceAlg(), x0; options=NullSpaceOptions(max_iter=10000))
    @test r.status == :converged
    X = reshape(r.minimizer, 2, 2)
    @test X ≈ project_psd(M) atol = 1e-4
    @test r.violation_history[end] <= 1e-4
    # the violation at the start is positive and decays monotonically-ish
    @test r.violation_history[1] > 1e-2
end

@testitem "SDP extension: linear SDP against known optimum" tags = [:sd] begin
    using NonconvexGradientFlow, NonconvexCore, NonconvexSemidefinite, LinearAlgebra, Test

    # max tr(C X) s.t. X ⪰ 0, tr(X) ≤ 1 with C = diag(2, 1): the optimum
    # is X* = diag(1, 0) with value 2.
    C = [2.0 0.0; 0.0 1.0]
    m = Model(x -> -dot(vec(C), x))
    addvar!(m, fill(-3.0, 4), fill(3.0, 4); init=[0.5, 0.0, 0.0, 0.5])
    add_sd_constraint!(m, x -> x, 2)
    add_ineq_constraint!(m, x -> x[1] + x[4] - 1.0, 0.0)
    r = optimize(
        m, NullSpaceAlg(), [0.5, 0.0, 0.0, 0.5]; options=NullSpaceOptions(max_iter=10000)
    )
    @test r.status == :converged
    X = reshape(r.minimizer, 2, 2)
    @test X ≈ [1.0 0.0; 0.0 0.0] atol = 1e-4
    @test abs(-r.minimum - 2.0) < 1e-4
end

@testitem "SDP extension: rank-degenerate boundary" tags = [:sd] begin
    using NonconvexGradientFlow, NonconvexCore, NonconvexSemidefinite, LinearAlgebra, Test

    # The optimum Π(diag(1, -1)) = diag(1, 0) is rank 1: the flow must
    # converge to the boundary with the tangent cone at rank 1 (Q0 = e₂).
    M = [1.0 0.0; 0.0 -1.0]
    m = Model(x -> sum(abs2, x - vec(M)))
    addvar!(m, fill(-3.0, 4), fill(3.0, 4); init=[1.0, 0.0, 0.0, 0.1])
    add_sd_constraint!(m, x -> x, 2)
    r = optimize(
        m, NullSpaceAlg(), [1.0, 0.0, 0.0, 0.1]; options=NullSpaceOptions(max_iter=10000)
    )
    @test r.status == :converged
    X = reshape(r.minimizer, 2, 2)
    @test X ≈ [1.0 0.0; 0.0 0.0] atol = 1e-4
    # X is on the boundary: its smaller eigenvalue is ~0.
    @test minimum(eigvals(Symmetric(X))) >= -1e-5
    @test minimum(eigvals(Symmetric(X))) <= 1e-3
end

@testitem "SDP extension: mixed SDP, inequality and equality" tags = [:sd] begin
    using NonconvexGradientFlow, NonconvexCore, NonconvexSemidefinite, LinearAlgebra, Test

    # min ‖X - M‖²_F s.t. X ⪰ 0 and tr(X) = 1 with M = diag(2, -1). The
    # trace constraint tr X = 1 makes the optimum X* = diag(1, 0): the KKT
    # system ∇f + λI = Λ ⪰ 0, Λ ⊥ X gives λ = 2, Λ = diag(0, 4).
    M = [2.0 0.0; 0.0 -1.0]
    m = Model(x -> sum(abs2, x - vec(M)))
    addvar!(m, fill(-3.0, 4), fill(3.0, 4); init=[1.0, 0.0, 0.0, 0.0])
    add_sd_constraint!(m, x -> x, 2)
    add_eq_constraint!(m, x -> x[1] + x[4] - 1.0, 0.0)
    r = optimize(
        m, NullSpaceAlg(), [1.0, 0.0, 0.0, 0.0]; options=NullSpaceOptions(max_iter=20000)
    )
    @test r.status == :converged
    X = reshape(r.minimizer, 2, 2)
    @test X ≈ [1.0 0.0; 0.0 0.0] atol = 1e-4
    @test abs(r.minimum - 2.0) < 1e-4
end
