# The dual QP: the projection of p onto the cone of feasible directions
# {d : A d = 0, C d ≤ 0}, solved by the active-set iteration and by the
# projected-gradient iteration. Property tests against a brute-force KKT
# enumeration on seeded random instances, plus analytic special cases.

@testitem "Dual QP: active-set and projected-gradient solvers" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test, Random
    using NonconvexGradientFlow: project_feasible_direction, project_feasible_direction_pg

    # Brute-force reference: enumerate every working set W ⊆ rows of C,
    # solve the equality projection, and keep the KKT-feasible point
    # (for the convex projection QP any KKT point is optimal and d unique).
    function brute(p, A, C)
        m = size(C, 1)
        m_eq = size(A, 1)
        found = nothing
        for mask in 0:(2 ^ m - 1)
            W = [i for i in 1:m if (mask >> (i - 1)) & 1 == 1]
            M = m_eq == 0 ? C[W, :] : (isempty(W) ? A : vcat(A, C[W, :]))
            if isempty(M)
                d = copy(p)
                ν = zeros(0)
            else
                ν = pinv(M * M') * (M * p)
                d = p .- M' * ν
            end
            μW = ν[(m_eq + 1):end]
            Cd = C * d
            if all(μW .>= -1e-8) && all(Cd .<= 1e-8)
                found = d
                break
            end
        end
        @assert found !== nothing "no KKT working set found (degenerate instance)"
        return found
    end

    Random.seed!(42)
    for trial in 1:50
        n = 3
        p = randn(n)
        A = randn(rand(0:2), n)
        m = rand(1:5)
        C = randn(m, n)
        d1, λ1, μ1, W1 = project_feasible_direction(p, A, C)
        d2, λ2, μ2, W2 = project_feasible_direction_pg(p, A, C)
        db = brute(p, A, C)
        @test d1 ≈ db atol = 1e-6
        # The projected-gradient iteration identifies the same working set;
        # its exact quality comes from the subsequent null-space projection
        # (the flow recomputes ξ_J exactly from W).
        M = size(A, 1) == 0 ? C[W2, :] : (isempty(W2) ? A : vcat(A, C[W2, :]))
        d2p = isempty(M) ? copy(p) : p .- M' * (pinv(M * M') * (M * p))
        @test d2p ≈ db atol = 1e-8
        # KKT conditions at the returned point.
        @test maximum(abs, A * d1; init=0.0) <= 1e-8
        @test maximum(max.(C * d1, 0.0); init=0.0) <= 1e-8
        @test all(μ1 .>= -1e-8)
        @test all(μ2 .>= -1e-8)
        # Complementarity: positive multipliers only on binding rows.
        for (i, wi) in enumerate(W1)
            @test abs((C * d1)[wi]) <= 1e-7
            @test μ1[wi] > 0
        end
        @test all(μ1[i] == 0 for i in 1:m if !(i in W1))
    end

    # Analytic special cases.
    # 1. No constraints: the projection is the identity.
    p = [1.0, -2.0]
    d, λ, μ, W = project_feasible_direction(p, zeros(0, 2), zeros(0, 2))
    @test d == p && isempty(λ) && isempty(μ) && isempty(W)

    # 2. Pure equality: the closed-form Yamashita projection
    #    d = (I - A'(AA')⁻¹A) p.
    A = [1.0 1.0 1.0]
    p = [1.0, 2.0, 3.0]
    d, λ, μ, W = project_feasible_direction(p, A, zeros(0, 3))
    @test d ≈ p .- A' * ((A * A') \ (A * p))
    @test A * d ≈ zeros(1) atol = 1e-12
    @test isempty(W)

    # 3. A single half-space: d = p - max(C·p, 0) C' / ‖C‖².
    C = reshape([2.0, -1.0], 1, 2)
    p = [1.0, 1.0]
    c = vec(C)
    d, λ, μ, W = project_feasible_direction(p, zeros(0, 2), C)
    @test d ≈ p .- max(dot(c, p), 0.0) .* c ./ dot(c, c)
    @test W == [1]

    # 4. Inside the cone: the projection is the identity (W empty).
    C = [1.0 0.0; 0.0 1.0]
    p = [-1.0, -1.0]
    d, λ, μ, W = project_feasible_direction(p, zeros(0, 2), C)
    @test d ≈ p && isempty(W)

    # 5. Warm starting from the previous working set.
    d5, _, _, W5 = project_feasible_direction(p, zeros(0, 2), C)
    d6, _, _, W6 = project_feasible_direction(p, zeros(0, 2), C; W0=[1])
    @test d5 ≈ d6

    # 6. Rank-deficient equality rows: the pseudo-inverse projection still
    #    satisfies the constraints and matches the minimum-norm correction.
    A2 = [1.0 1.0; 2.0 2.0]  # rank 1
    p2 = [1.0, 0.0]
    d7, λ7, μ7, W7 = project_feasible_direction(p2, A2, zeros(0, 2))
    @test A2 * d7 ≈ zeros(2) atol = 1e-10
    @test d7 ≈ [0.5, -0.5]
end
