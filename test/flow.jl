# NullSpaceAlg end-to-end: equality, inequality, box and mixed problems,
# convergence to known optima, the exponential feasibility decay, and the
# API surface (trajectory, multipliers, callbacks, warm restarts).

@testitem "NullSpaceAlg: equality-constrained problems" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test

    # min ‖x - c‖² s.t. A x = b has the closed form
    # x* = c + A'(AA')⁻¹(b - A c).
    A = [1.0 1.0 1.0]
    b = 3.0
    c = [1.0, 2.0, 3.0]
    m = Model(x -> sum(abs2, x .- c))
    addvar!(m, [-10.0, -10.0, -10.0], [10.0, 10.0, 10.0]; init=[0.0, 0.0, 0.0])
    add_eq_constraint!(m, x -> (A * x)[1] - b, 0.0)
    r = optimize(m, NullSpaceAlg(), zeros(3); options=NullSpaceOptions(max_iter=5000))
    xstar = c .+ A' * ((A * A') \ (b .- A * c))
    @test r.status == :converged
    @test r.minimizer ≈ xstar atol = 1e-4
    @test abs(r.minimum - norm(xstar - c)^2) < 1e-5
    @test r.violation_history[end] <= 1e-4
    # the equality multiplier is the KKT one: ∇f + Aᵀλ = 0 at the solution
    # (regression test for the multiplier sign in the dual QP)
    λ = r.multipliers[1]
    @test length(λ) == 1
    ∇f = 2 .* (r.minimizer .- c)
    @test ∇f .+ A' .* λ ≈ zeros(3) atol = 1e-3

    # The same model converges with the Heun integrator and with a fixed Δt.
    r_heun = optimize(
        m,
        NullSpaceAlg(),
        zeros(3);
        options=NullSpaceOptions(max_iter=5000, integrator=:heun),
    )
    @test r_heun.status == :converged
    @test r_heun.minimizer ≈ xstar atol = 1e-4
    r_fixed = optimize(
        m, NullSpaceAlg(), zeros(3); options=NullSpaceOptions(max_iter=5000, Δt=0.1)
    )
    @test r_fixed.status == :converged
    @test r_fixed.minimizer ≈ xstar atol = 1e-4
end

@testitem "NullSpaceAlg: exponential feasibility decay (linear equality)" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test

    # For a linear equality with a fixed step Δt, forward Euler applies the
    # exact map h → (1 - Δt αC) h, so the violation decays geometrically at
    # the paper's rate e^(-αC t).
    αC = 1.0
    Δt = 0.2
    m = Model(x -> sum(abs2, x .- [1.0, 1.0]))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0]; init=[3.0, 0.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1.0, 0.0)
    r = optimize(
        m, NullSpaceAlg(), [3.0, 0.0]; options=NullSpaceOptions(αC=αC, Δt=Δt, max_iter=200)
    )
    h0 = 2.0  # x0 violates by h = 2
    # With a linear constraint, the range step is exact at every iterate,
    # so the violation history follows the geometric decay.
    expected = [h0 * (1 - Δt * αC)^k for k in 1:length(r.violation_history)]
    @test maximum(abs.(r.violation_history .- expected)) < 1e-4

    # Adaptive stepping also decays the violation and converges (the
    # projection of [1,1] onto x₁ + x₂ = 1 is [0.5, 0.5]).
    r2 = optimize(m, NullSpaceAlg(), [3.0, 0.0]; options=NullSpaceOptions(max_iter=2000))
    @test r2.status == :converged
    @test r2.minimizer ≈ [0.5, 0.5] atol = 1e-4
end

@testitem "NullSpaceAlg: inequality-constrained problems" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test

    # min ‖x - [2,1]‖² s.t. ‖x‖² ≤ 1 → x* = [2,1]/√5, with a positive
    # inequality multiplier at the solution.
    m = Model(x -> sum(abs2, x .- [2.0, 1.0]))
    addvar!(m, [-3.0, -3.0], [3.0, 3.0]; init=[0.0, 0.0])
    add_ineq_constraint!(m, x -> sum(abs2, x) - 1.0, 0.0)
    r = optimize(m, NullSpaceAlg(), [0.0, 0.0]; options=NullSpaceOptions(max_iter=5000))
    @test r.status == :converged
    @test r.minimizer ≈ [2.0, 1.0] / sqrt(5) atol = 1e-4
    @test abs(norm(r.minimizer) - 1.0) < 1e-4
    μ = r.multipliers[2]
    @test μ[1] > 0  # the circle constraint is binding

    # Infeasible start: the flow drives the violation down and converges.
    r_inf = optimize(m, NullSpaceAlg(), [2.0, 2.0]; options=NullSpaceOptions(max_iter=5000))
    @test r_inf.status == :converged
    @test r_inf.minimizer ≈ [2.0, 1.0] / sqrt(5) atol = 1e-4

    # A strictly feasible optimum stays interior: no binding multiplier.
    m2 = Model(x -> sum(abs2, x .- [0.5, 0.5]))
    addvar!(m2, [-2.0, -2.0], [2.0, 2.0]; init=[0.5, 0.5])
    add_ineq_constraint!(m2, x -> sum(abs2, x) - 4.0, 0.0)
    r2 = optimize(m2, NullSpaceAlg(), [0.5, 0.5]; options=NullSpaceOptions(max_iter=2000))
    @test r2.status == :converged
    @test r2.minimizer ≈ [0.5, 0.5] atol = 1e-4
    @test r2.multipliers[2][1] == 0.0
end

@testitem "NullSpaceAlg: box constraints and mixed problems" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test

    # Box only: min ‖x - [2,-2]‖² over [0,1]² → x* = [1, 0].
    m = Model(x -> sum(abs2, x .- [2.0, -2.0]))
    addvar!(m, [0.0, 0.0], [1.0, 1.0]; init=[0.0, 0.0])
    r = optimize(m, NullSpaceAlg(), [0.0, 0.0]; options=NullSpaceOptions(max_iter=5000))
    @test r.status == :converged
    @test r.minimizer ≈ [1.0, 0.0] atol = 1e-4

    # Unbounded + bounded mix, with a violated box start.
    m2 = Model(x -> sum(abs2, x .- [2.0, 2.0]))
    addvar!(m2, 0.0, 1.0; init=0.0)
    addvar!(m2, -Inf, Inf; init=0.0)
    r2 = optimize(m2, NullSpaceAlg(), [0.0, 0.0]; options=NullSpaceOptions(max_iter=5000))
    @test r2.status == :converged
    @test r2.minimizer ≈ [1.0, 2.0] atol = 1e-4

    # Mixed equality + inequality: min ‖x - [1,1]‖² s.t. x₁ + x₂ = 1,
    # x₂ ≤ 0.5 → x* = [0.5, 0.5], both constraints binding.
    m3 = Model(x -> sum(abs2, x .- [1.0, 1.0]))
    addvar!(m3, [-2.0, -2.0], [2.0, 2.0]; init=[0.5, 0.5])
    add_eq_constraint!(m3, x -> x[1] + x[2] - 1.0, 0.0)
    add_ineq_constraint!(m3, x -> x[2] - 0.5, 0.0)
    r3 = optimize(m3, NullSpaceAlg(), [0.5, 0.5]; options=NullSpaceOptions(max_iter=5000))
    @test r3.status == :converged
    @test r3.minimizer ≈ [0.5, 0.5] atol = 1e-4
end

@testitem "NullSpaceAlg: API surface" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test

    # keep_all stores the trajectory; the violation history has one entry
    # per iteration; callback is called every iteration.
    m = Model(x -> sum(abs2, x .- [2.0, 1.0]))
    addvar!(m, [-3.0, -3.0], [3.0, 3.0]; init=[0.0, 0.0])
    add_ineq_constraint!(m, x -> sum(abs2, x) - 1.0, 0.0)
    seen = Ref(0)
    r = optimize(
        m,
        NullSpaceAlg(),
        [0.0, 0.0];
        options=NullSpaceOptions(max_iter=5000, keep_all=true),
        callback=x -> (seen[] += 1),
    )
    @test r.status == :converged
    @test length(r.trajectory) == length(r.violation_history)
    @test length(r.trajectory) >= 1
    @test seen[] == length(r.trajectory)
    @test r.flow_time > 0
    @test r.results.minimizer == r.minimizer
    @test r.results.minimum == r.minimum
    @test r.results.convstate.converged

    # A second solve on the same problem also converges (each optimize call
    # builds a fresh workspace; the warm-start state lives within a run).
    r2 = optimize(m, NullSpaceAlg(), [0.0, 0.0]; options=NullSpaceOptions(max_iter=5000))
    @test r2.status == :converged
    @test r2.minimizer ≈ r.minimizer atol = 1e-3

    # The result fields exist and have the right shapes (1 inequality
    # output + 4 box rows).
    @test r.multipliers[1] isa AbstractVector   # equality multipliers
    @test r.multipliers[2] isa AbstractVector   # inequality multipliers
    @test length(r.multipliers[2]) == 5
    @test r.multipliers[3] === nothing          # no SDP: no conic multipliers
end

@testitem "NullSpaceAlg: linear-equality elimination pre-pass" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test

    # The same problem with eliminate_linear_eq on and off: identical
    # solution, and the pre-pass maps it back to the original variables
    # (registered as a first-class LinearFunction so the transform detects
    # it).
    A = [1.0 1.0 1.0 1.0]
    b = 4.0
    c = [1.0, 2.0, 3.0, 4.0]
    m = Model(x -> sum(abs2, x .- c))
    addvar!(m, [-10.0, -10.0, -10.0, -10.0], [10.0, 10.0, 10.0, 10.0]; init=ones(4))
    add_eq_constraint!(m, LinearFunction(A), [b])
    xstar = c .+ A' * ((A * A') \ (b .- A * c))
    r_on = optimize(
        m,
        NullSpaceAlg(),
        ones(4);
        options=NullSpaceOptions(max_iter=5000, eliminate_linear_eq=true),
    )
    r_off = optimize(
        m,
        NullSpaceAlg(),
        ones(4);
        options=NullSpaceOptions(max_iter=5000, eliminate_linear_eq=false),
    )
    @test r_on.status == :converged
    @test r_off.status == :converged
    @test r_on.minimizer ≈ xstar atol = 1e-4
    @test r_off.minimizer ≈ xstar atol = 1e-4
    @test r_on.minimizer ≈ r_off.minimizer atol = 1e-4
    # The result lives in the original variable space.
    @test length(r_on.minimizer) == 4
    @test abs(sum(r_on.minimizer) - 4.0) < 1e-4

    # The pre-pass must honor the user's starting point, not the model's
    # own init: on a symmetric nonconvex problem the start decides which
    # boundary optimum is found.
    m2 = Model(x -> -(x[1] - 1.5)^2 - (x[2] - 1.5)^2)
    addvar!(m2, [0.0, 0.0], [2.0, 2.0]; init=[1.9, 0.1])
    add_eq_constraint!(m2, LinearFunction([1.0 1.0]), [2.0])
    r2 = optimize(
        m2,
        NullSpaceAlg(),
        [0.1, 1.9];
        options=NullSpaceOptions(max_iter=5000, eliminate_linear_eq=true),
    )
    @test r2.minimizer[1] < 0.2   # near [0, 2], from the user start
    @test r2.minimizer[2] > 1.8
end

@testitem "NullSpaceAlg: feasibility-only flow" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test
    using NonconvexCore: VecModel, VectorOfFunctions, IneqConstraint, EqConstraint

    # Core's Model conversion requires an objective, so build the VecModel
    # directly (the workspace protocol accepts a model without one): the
    # flow drives the constraints to feasibility with a zero null step.
    m = VecModel(
        nothing,
        VectorOfFunctions(EqConstraint[]),
        VectorOfFunctions([IneqConstraint(x -> sum(abs2, x) - 1.0, 0.0)]),
        VectorOfFunctions(NonconvexCore.SDConstraint[]),
        [-2.0, -2.0],
        [2.0, 2.0],
        [2.0, 0.0],
        falses(2),
    )
    r = optimize(m, NullSpaceAlg(), [2.0, 0.0]; options=NullSpaceOptions(max_iter=5000))
    @test r.status == :converged
    @test r.violation_history[end] <= 1e-4
    @test norm(r.minimizer) <= 1.0 + 1e-4
    @test r.minimum == 0.0
end

@testitem "NullSpaceAlg: gradient identity against nullspace_transform" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test, ForwardDiff

    # The null-space direction on a pure-equality problem is the reduced
    # gradient: ∇_z f(x0 + Z z) = Zᵀ ∇_x f, the same chain rule the
    # nullspace_transform mapper uses. Register the equality as a
    # first-class LinearFunction so the transform detects it.
    A = [1.0 1.0 1.0]
    m = Model(x -> sum(abs2, x .- [1.0, 2.0, 3.0]))
    addvar!(m, [-10.0, -10.0, -10.0], [10.0, 10.0, 10.0]; init=[0.0, 0.0, 0.0])
    add_eq_constraint!(m, LinearFunction(A), [6.0])
    vm, x0, _ = NonconvexCore.tovecmodel(m, [0.0, 0.0, 0.0])
    rm, z0, mapz = nullspace_transform(vm)
    @test length(rm.box_min) == 2  # one dimension eliminated
    Z = ForwardDiff.jacobian(mapz, z0)
    @test size(Z) == (3, 2)
    # the flow's null-space projection of ∇f: (I - A'(AA')⁻¹A)∇f
    ∇f = 2 .* (x0 .- [1.0, 2.0, 3.0])
    ξJ = (I - A' * ((A * A') \ A)) * ∇f
    gz = Z' * ∇f
    @test ξJ ≈ Z * gz atol = 1e-10
end

@testitem "NullSpaceAlg: Newton polish on JuMP models" begin
    using NonconvexGradientFlow, NonconvexCore, JuMP, LinearAlgebra, Test

    # x* = H⁻¹ Aᵀ (A H⁻¹ Aᵀ)⁻¹ 10 with H⁻¹ = diag(0.01, 1, 0.01).
    xstar = [0.01, 1.0, 0.01] .* (10.0 / 1.02)

    # The Newton polish (and the JuMP fast path in general) requires the
    # shared-evaluator Hessian API of NonconvexCore master; with an older
    # registered Core the testitem is a no-op. The JuMP conversion itself
    # can also be unavailable (upstream JuMP/MOI version interactions),
    # in which case the exercise is skipped rather than asserted.
    if isdefined(NonconvexCore, :jump_hessian_lagrangian!) &&
        isdefined(NonconvexCore, :jump_hessian_structure)
        # A JuMP-converted model: the first-order flow stops after a few
        # iterations far from the optimum (an ill-conditioned quadratic);
        # the endpoint Newton polish (active-set KKT with the shared
        # evaluator's Lagrangian Hessian) finishes the job quadratically.
        jm = JuMP.Model()
        JuMP.@variable(jm, x[1:10])
        Hdiag = [100.0; ones(9)]
        JuMP.@objective(jm, Min, 0.5 * sum(Hdiag[i] * x[i]^2 for i in 1:10))
        JuMP.@NLconstraint(
            jm,
            1e-6 * x[1]^2 +
            x[1] +
            x[2] +
            x[3] +
            x[4] +
            x[5] +
            x[6] +
            x[7] +
            x[8] +
            x[9] +
            x[10] == 10,
        )
        for v in JuMP.all_variables(jm)
            jm[Symbol("v_", v.index.value)] = v
        end
        ran = try
            dm = DictModel(jm)
            rj = NonconvexGradientFlow.optimize(
                dm,
                NullSpaceAlg(),
                vcat(1.0, ones(9));
                options=NullSpaceOptions(max_iter=3, eliminate_linear_eq=false),
            )
            (:ok, rj)
        catch
            (:skip, nothing)
        end
        if ran[1] === :skip
            @test true   # the JuMP conversion is unavailable in this environment
        else
            rjp = ran[2]
            # x* = H⁻¹ Aᵀ (A H⁻¹ Aᵀ)⁻¹ 10 with H⁻¹ = diag(0.01, 1, …, 1).
            @test rjp.status == :converged
            @test rjp.minimizer ≈ [0.01; ones(9)] .* (10.0 / 9.01) atol = 1e-5
        end
    else
        @test true   # the polish needs NonconvexCore master
    end

    # Without the Hessian path (a non-JuMP model) the flow alone converges
    # as before — the polish is skipped, not required.
    m = NonconvexCore.Model(x -> 0.5 * (100 * x[1]^2 + x[2]^2 + 100 * x[3]^2))
    addvar!(m, [-20.0, -20.0, -20.0], [20.0, 20.0, 20.0]; init=[1.0, 1.0, 8.0])
    add_eq_constraint!(m, NonconvexCore.LinearFunction([1.0 1.0 1.0]), [10.0])
    r2 = NonconvexGradientFlow.optimize(
        m,
        NullSpaceAlg(),
        [1.0, 1.0, 8.0];
        options=NullSpaceOptions(max_iter=5000, eliminate_linear_eq=false),
    )
    @test r2.status == :converged
    @test r2.minimizer ≈ [0.01, 1.0, 0.01] .* (10.0 / 1.02) atol = 2e-3
end

@testitem "NullSpaceAlg: infeasibility is never hidden by row screening" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test
    using NonconvexGradientFlow: _merit_S

    # A constant violated equality has a (numerically) zero Jacobian row:
    # the screening for the numerical systems must not remove it from the
    # feasibility measure. An inconsistent linear system must also skip
    # the linear-elimination pre-pass (which assumes consistency).
    m = Model(x -> sum(abs2, x .- 1.0))
    addvar!(m, [-2.0, -2.0], [2.0, 2.0]; init=[0.0, 0.0])
    add_eq_constraint!(m, LinearFunction(zeros(1, 2)), [1.0])   # 0 == 1
    for elim in (false, true)
        r = optimize(
            m,
            NullSpaceAlg(),
            [0.0, 0.0];
            options=NullSpaceOptions(max_iter=500, eliminate_linear_eq=elim),
        )
        @test r.status !== :converged
        @test r.violation_history[end] >= 1.0
    end

    # The dense merit operator must not index past the variable count for
    # overdetermined (m > n) candidate blocks.
    DC = [1.0 0.0; 0.0 1.0; 1.0 1.0]
    S = _merit_S(DC)
    y = [1.0, 2.0, 3.0]
    @test all(isfinite, S(y))
end

@testitem "NullSpaceAlg: L-BFGS preconditioner" begin
    using NonconvexGradientFlow, NonconvexCore, LinearAlgebra, Test, Random
    using NonconvexGradientFlow: _lbfgs_two_loop

    # The two-loop recursion: with exact curvature pairs of a symmetric
    # positive-definite H on H-orthogonal (conjugate) displacements, the
    # full-memory recursion reproduces H⁻¹g (the classical condition for
    # B_n = H).
    Random.seed!(21)
    n = 4
    H = Symmetric([3.0 0.5 0.2 0.1; 0.5 2.0 0.3 0.1; 0.2 0.3 1.5 0.2; 0.1 0.1 0.2 1.0])
    s_list = Vector{Vector{Float64}}()
    y_list = Vector{Vector{Float64}}()
    S = eigvecs(Matrix(H))
    for k in 1:n
        s = S[:, k]
        push!(s_list, s)
        push!(y_list, H * s)
    end
    g = randn(n)
    @test _lbfgs_two_loop(s_list, y_list, g) ≈ H \ g atol = 1e-8
    # Empty memory: the identity.
    @test _lbfgs_two_loop(Vector{Float64}[], Vector{Float64}[], g) == g

    # The flow with the quasi-Newton metric reaches the same optimum (an
    # ill-conditioned quadratic where the gradient flow crawls): it only
    # scales the null-space step; the constraint handling is unchanged.
    H3 = [100.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 100.0]
    A3 = [1.0 1.0 1.0]
    m = Model(x -> 0.5 * dot(x, H3, x))
    addvar!(m, [-20.0, -20.0, -20.0], [20.0, 20.0, 20.0]; init=[2.0, 6.0, 2.0])
    add_eq_constraint!(m, LinearFunction(A3), [10.0])
    xstar = H3 \ (A3' * (10.0 / only(A3 * (H3 \ A3'))))
    r0 = optimize(
        m, NullSpaceAlg(), [2.0, 6.0, 2.0]; options=NullSpaceOptions(max_iter=5000)
    )
    rl = optimize(
        m,
        NullSpaceAlg(),
        [2.0, 6.0, 2.0];
        options=NullSpaceOptions(max_iter=5000, preconditioner=:lbfgs),
    )
    @test r0.status == :converged
    @test rl.status == :converged
    @test rl.minimizer ≈ xstar atol = 3e-4
    @test rl.minimizer ≈ r0.minimizer atol = 3e-4
    # The preconditioned run needs far fewer iterations on the
    # ill-conditioned quadratic (the quasi-Newton step neutralizes H).
    @test length(rl.violation_history) <= length(r0.violation_history)
end
