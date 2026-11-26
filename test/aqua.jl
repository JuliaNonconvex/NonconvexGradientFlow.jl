@testitem "Aqua" begin
    using Aqua, NonconvexGradientFlow
    Aqua.test_all(NonconvexGradientFlow)
end
