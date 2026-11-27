using TestItemRunner

# The semidefinite testitems (tags=[:sd]) exercise the
# NonconvexSemidefiniteGradientFlowExt extension, which lives in
# NonconvexSemidefinite.jl; they only run when the installed
# NonconvexSemidefinite ships it.
using NonconvexSemidefinite: NonconvexSemidefinite
# Loading NonconvexGradientFlow alongside NonconvexSemidefinite triggers
# the NonconvexSemidefiniteGradientFlowExt extension (when the installed
# NonconvexSemidefinite ships it).
using NonconvexGradientFlow: NonconvexGradientFlow
const SD_EXT_AVAILABLE =
    Base.get_extension(NonconvexSemidefinite, :NonconvexSemidefiniteGradientFlowExt) !==
    nothing
@info "NonconvexSemidefiniteGradientFlowExt available: $SD_EXT_AVAILABLE"

@run_package_tests filter = ti -> !(:sd in ti.tags) || SD_EXT_AVAILABLE
