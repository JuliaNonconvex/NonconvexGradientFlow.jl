# The sparse path (Cholesky on the normal equations, the paper's
# Remark 3.9 route) must agree with the dense pseudo-inverse path.

@testitem "Dual QP and projections: sparse matrices" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test, SparseArrays, Random
    using NonconvexGradientFlow:
        project_feasible_direction, _null_space_projection, _gauss_newton

    Random.seed!(7)
    for trial in 1:20
        n = 20
        p = randn(n)
        A = sprandn(rand(1:8), n, 0.3)
        m = rand(1:10)
        C = sprandn(m, n, 0.4)
        d1, λ1, μ1, W1 = project_feasible_direction(p, A, C)
        d2, λ2, μ2, W2 = project_feasible_direction(p, Matrix(A), Matrix(C))
        @test d1 ≈ d2 atol = 1e-6
        @test λ1 ≈ λ2 atol = 1e-6
        @test μ1 ≈ μ2 atol = 1e-6
        @test W1 == W2
        ξ1 = _null_space_projection(p, A, C)
        ξ2 = _null_space_projection(p, Matrix(A), Matrix(C))
        @test ξ1 ≈ ξ2 atol = 1e-6
        r = randn(m)
        g1 = _gauss_newton(C, r)
        g2 = _gauss_newton(Matrix(C), r)
        @test g1 ≈ g2 atol = 1e-6
    end
end

@testitem "Projected-gradient dual QP: sparse matrices" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test, SparseArrays, Random
    using NonconvexGradientFlow: project_feasible_direction_pg, project_feasible_direction

    Random.seed!(13)
    for trial in 1:10
        n = 20
        p = randn(n)
        A = sprandn(rand(1:8), n, 0.3)
        m = rand(1:10)
        C = sprandn(m, n, 0.4)
        d1, _, μ1, W1 = project_feasible_direction_pg(p, A, C)
        d2, _, μ2, W2 = project_feasible_direction_pg(p, Matrix(A), Matrix(C))
        # The sparse and dense iterations use different (both valid)
        # Lipschitz estimates, so the raw iterates agree only loosely;
        # the flow's exact re-projection over the identified working set
        # is what must agree (the projected-gradient iteration is a
        # working-set identifier, like the dense dual QP tests).
        @test d1 ≈ d2 atol = 5e-3
        @test W1 == W2
        M1 = size(A, 1) == 0 ? C[W1, :] : (isempty(W1) ? A : vcat(A, C[W1, :]))
        d1p = isempty(M1) ? copy(p) : p .- M1' * (pinv(Matrix(M1 * M1')) * (M1 * p))
        d3, _, _, _ = project_feasible_direction(p, Matrix(A), Matrix(C))
        @test d1p ≈ d3 atol = 1e-6
    end
end

@testitem "Blocked solver: maintained Schur matches the direct solve" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test, SparseArrays, Random
    using NonconvexGradientFlow:
        BlockedSolver,
        project_feasible_direction,
        _schur,
        _schur_add!,
        _schur_delete!,
        _apply_schur

    Random.seed!(11)
    for trial in 1:10
        n = 25
        p = randn(n)
        Jh = sprandn(rand(1:8), n, 0.3)
        m = rand(7:12)
        C = sprandn(m, n, 0.4)
        bs = BlockedSolver(Jh)

        # The blocked active-set projection must agree with the unblocked one,
        # including the working-set churn (warm start forces deletes and adds).
        d1, λ1, μ1, W1 = project_feasible_direction(p, Jh, C)
        W0 = W1[1:min(end, 2)]
        d2, λ2, μ2, W2 = project_feasible_direction(p, Jh, C; W0=W0, bs=bs)
        d3, λ3, μ3, W3 = project_feasible_direction(p, Jh, C; W0=W0)
        @test d2 ≈ d3 atol = 1e-6
        @test λ2 ≈ λ3 atol = 1e-6
        @test μ2 ≈ μ3 atol = 1e-6
        @test W2 == W3
        @test d2 ≈ d1 atol = 1e-6

        # The rank-1 maintenance reproduces a rebuilt Schur complement.
        W = sort!(shuffle([1, 3, 5]))
        S = _schur(bs, C[W, :])
        W2r = copy(W)
        push!(W2r, 7)
        S2r = _schur(bs, C[W2r, :])
        S2u = _schur_add!(bs, C, W, S, 7)
        @test S2u ≈ S2r atol = 1e-8
        deleteat!(W, 2)
        @test _schur_delete!(S, 2) ≈ _schur(bs, C[W, :]) atol = 1e-8

        # The maintained Schur applies like a fresh one.
        y1 = randn(size(Jh, 1))
        y2 = randn(length(W))
        z1, z2 = _apply_schur(bs, C[W, :], _schur(bs, C[W, :]), y1, y2)
        z1b, z2b = _apply_schur(bs, C[W, :], _schur_delete!(S, 2), y1, y2)
        @test z1 ≈ z1b atol = 1e-8
        @test z2 ≈ z2b atol = 1e-8
    end
end
