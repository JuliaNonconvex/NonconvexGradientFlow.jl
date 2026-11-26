@testitem "JET" begin
    using NonconvexGradientFlow, Test
    # Analyze in a fresh subprocess to keep the test process intact for the
    # remaining testitems (JET's report_package can corrupt loaded method
    # tables on newer Julia versions).
    julia = joinpath(Sys.BINDIR, Base.julia_exename())
    project = dirname(Base.active_project())
    code =
        "using JET, NonconvexGradientFlow\n" *
        "JET.test_package(NonconvexGradientFlow; target_modules=(NonconvexGradientFlow,))"
    @test success(
        pipeline(
            `$julia --startup-file=no --project=$project -e $code`;
            stdout=devnull,
            stderr=devnull,
        ),
    )
end
