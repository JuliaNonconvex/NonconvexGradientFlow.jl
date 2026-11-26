# Capability declarations and validation: NullSpaceAlg declares support
# for eq/ineq/sd/box/unbounded continuous problems and rejects integer
# variables and unsupported set features. The semidefinite-without-extension
# error path is tested in a fresh subprocess (loading NonconvexSemidefinite
# anywhere in the process enables the extension).

@testitem "Capabilities: declaration and validation" begin
    using NonconvexGradientFlow, NonconvexCore, Test

    caps = NonconvexCore.solver_capabilities(NullSpaceAlg())
    @test caps.linear_eq && caps.nonlinear_eq
    @test caps.linear_ineq && caps.nonlinear_ineq
    @test caps.linear_sd && caps.nonlinear_sd
    @test caps.box && caps.continuous && caps.infinite_bounds
    @test !caps.binary && !caps.integer
    @test !caps.sets_eq && !caps.sets_ineq && !caps.sets_sd
    @test !caps.sets_simplex && !caps.sets_product && !caps.sets_chance
    @test !caps.variable_sets_sd && !caps.variable_sets_simplex

    # Integer variables are rejected at the capability check (box [0,2] so
    # the variable is integer, not binary).
    m = Model(x -> x[1]^2)
    addvar!(m, 0.0, 2.0; integer=true)
    err = try
        optimize(m, NullSpaceAlg(), [0.5])
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("integer", sprint(showerror, err))

    # Simplex variables are rejected (the synthetic cone part is a
    # function-in-set constraint the flow does not support).
    m2 = Model(x -> sum(abs2, x))
    add_set_variable!(m2, Simplex(3); init=[1 / 3, 1 / 3, 1 / 3])
    err2 = try
        optimize(m2, NullSpaceAlg(), [1 / 3, 1 / 3, 1 / 3])
        nothing
    catch e
        e
    end
    @test err2 isa ArgumentError
    @test occursin("function-in-set", sprint(showerror, err2))

    # Options validation.
    @test_throws ArgumentError NullSpaceOptions(αJ=0.0)
    @test_throws ArgumentError NullSpaceOptions(αC=-1.0)
    @test_throws ArgumentError NullSpaceOptions(Δt=-0.5)
    @test_throws ArgumentError NullSpaceOptions(integrator=:rk4)
    @test_throws ArgumentError NullSpaceOptions(dual_solver=:sdp)
    @test NullSpaceOptions(max_iter=0) isa NullSpaceOptions
end

@testitem "Capabilities: semidefinite guidance without the extension" begin
    using Test

    # A fresh Julia process that does not load NonconvexSemidefinite: the
    # model's SD constraint must raise the guidance error naming the
    # extension.
    julia = joinpath(Sys.BINDIR, Base.julia_exename())
    project = dirname(Base.active_project())
    code =
        "using NonconvexGradientFlow, NonconvexCore\n" *
        "m = Model(x -> sum(abs2, x))\n" *
        "addvar!(m, fill(-2.0, 4), fill(2.0, 4); init=ones(4))\n" *
        "add_sd_constraint!(m, x -> x, 2)\n" *
        "optimize(m, NullSpaceAlg(), ones(4))\n"
    stderr_buf = IOBuffer()
    cmd = `$julia --startup-file=no --project=$project -e $code`
    ok = success(pipeline(cmd; stdout=devnull, stderr=stderr_buf))
    @test !ok
    @test occursin("NonconvexSemidefinite", String(take!(stderr_buf)))
end
