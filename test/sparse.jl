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
