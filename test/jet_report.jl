"""
    jet_report.jl

Run JET analysis on NonconvexGradientFlow and write a structured report to
stdout and a file. Designed for CI: outputs a diff-friendly report that can
be compared across commits. Non-blocking — intended for PR comments and
tracking, not CI gates.

Usage:
    julia --project=test jet_report.jl [--output file.json]
"""

using JET, NonconvexGradientFlow, Dates

output_file = nothing
for arg in ARGS
    if startswith(arg, "--output=")
        global output_file = split(arg, "=")[2]
    elseif startswith(arg, "--output")
        global output_file = ARGS[findfirst(==(arg), ARGS) + 1]
    end
end

# Run JET analysis
report = JET.report_package(NonconvexGradientFlow; target_modules=(NonconvexGradientFlow,))

# Restrict the report to issues that originate in NonconvexGradientFlow's
# own source. `report_package` also analyzes the dependency closure,
# surfacing errors that are entirely inside third-party packages; those
# cannot be fixed here and would drown out the real signal.
src = dirname(pathof(NonconvexGradientFlow))
pkg_root = dirname(src)

is_owned(file) = startswith(string(file), src)

function owned(r)
    if r isa JET.InferenceErrorReport
        # `vst` is ordered entry point -> error point; the last frame is
        # where the error was detected.
        isempty(r.vst) && return true
        return is_owned(r.vst[end].file)
    elseif r isa JET.ToplevelErrorReport
        return is_owned(Symbol(r.file))
    end
    return true
end

all_reports = vcat(report.res.inference_error_reports, report.res.toplevel_error_reports)
owned_reports = filter(owned, all_reports)
n_filtered = length(all_reports) - length(owned_reports)

# Print summary
println("="^60)
println("JET Analysis Report for NonconvexGradientFlow.jl")
println("="^60)
println("Date: ", Dates.now())
println("Julia version: ", VERSION)
println("JET version: ", pkgversion(JET))
println()

n_errors = count(r -> r isa JET.InferenceErrorReport, owned_reports)
n_warnings = length(owned_reports) - n_errors
println(
    "Total issues: ",
    n_errors + n_warnings,
    " (",
    n_filtered,
    " filtered from dependencies)",
)
println("  Errors:   ", n_errors)
println("  Warnings: ", n_warnings)
println()

# Print issues grouped by file
if !isempty(owned_reports)
    println("Issues by file:")
    by_file = Dict{String,Vector}()
    for r in owned_reports
        file = if r isa JET.InferenceErrorReport && !isempty(r.vst)
            string(r.vst[1].file)
        else
            string(r.sig)
        end
        file = replace(file, r"\.jl$" => "")
        file = basename(file)
        push!(get!(by_file, file, []), r)
    end
    for (file, issues) in sort(collect(by_file); by=first)
        println("  $file: $(length(issues)) issues")
    end
    println()

    # Print first 20 issues in detail
    println("Detailed issues (first 20):")
    for (i, r) in enumerate(owned_reports)
        i > 20 && break
        println("  [$i] $(r)")
    end
end

# Write JSON report if requested
if output_file !== nothing
    using JSON
    json_report = Dict(
        "date" => string(Dates.now()),
        "julia_version" => string(VERSION),
        "jet_version" => string(pkgversion(JET)),
        "total_issues" => n_errors + n_warnings,
        "filtered_dependency_issues" => n_filtered,
        "errors" => n_errors,
        "warnings" => n_warnings,
        "issues" => [
            Dict(
                "type" => string(typeof(r)),
                "signature" => string(r.sig),
                "message" => string(r),
            ) for r in owned_reports
        ],
    )
    write(output_file, JSON.json(json_report))
    println("Wrote ", output_file)
end
