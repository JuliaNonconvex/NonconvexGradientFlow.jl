# NonconvexGradientFlow.jl — Null-Space Gradient Flow Solver Plan

Date: 2026-11-27
Repo: `JuliaNonconvex/NonconvexGradientFlow.jl` (branch `main`)
Basis: Feppon–Allaire–Dapogny, *Null space gradient flows for constrained
optimization with applications to shape optimization*, ESAIM: COCV 26 (2020)
90 (open access, CC-BY). Lineage: Tanabe (1980), Yamashita (1980),
Schropp & Singer (2000).

## 1. Goals

1. **`NullSpaceAlg`** — a finite-dimensional ODE/gradient-flow solver for
   general nonlinear programming (nonlinear equality + inequality + box
   constraints), implementing the FAD scheme: a null-space step (projection
   of ∇J onto the cone of feasible directions via a dual QP) plus a
   range-space Gauss–Newton step (exponential feasibility decay),
   integrated by forward Euler with adaptive step size.
2. **SDP generalization (new, unpublished)** — a conic extension of the dual
   QP over the tangent cone of the PSD cone, delivered as
   `NonconvexSemidefiniteGradientFlowExt`, a weak-dep extension of
   **NonconvexSemidefinite.jl** (the SDP code lives in NonconvexSemidefinite;
   it loads when both packages are loaded).
   This is the package's research contribution: no null-space-flow method
   for nonlinear SDP exists in the published literature.
3. Ecosystem citizenship: Core 2 capabilities declaration, the
   Workspace/`optimize!` protocol, composability as a sub-solver inside
   AugLagAlg / BarrierAlg / Hyperopt / Multistart, full test coverage
   (§8), full documentation (§9), and Nonconvex.jl `@load` registration.

**Non-goals**: the Hilbert-space / shape-optimization generalization (that
belongs to FreeFem/level-set tooling, not Nonconvex); integer variables;
the continuous interior-point and double-bracket SDP flows (different
families).

## 2. Where it sits

```
NonconvexCore  (model layer, AD utilities, nullspace_transform, capabilities)
    ▲                          ▲
    │                          │ weak dep; SDP extension
NonconvexGradientFlow ───────► NonconvexSemidefinite
  NullSpaceAlg (NLP)            tangent cones, project_psd,
                                conic dual QP, psd_infeasibility
```

- Deps: NonconvexCore + stdlibs only (LinearAlgebra, SparseArrays,
  Parameters, Reexport). **No new AD deps** — use Core
  `value_jacobian`/`value_gradient` (AutoReverseDiff default backend →
  functional closures only).
- No weak dependencies of its own: the semidefinite support is the
  `NonconvexSemidefiniteGradientFlowExt` extension of NonconvexSemidefinite
  (which has NonconvexGradientFlow as a weak dep); the base package errors
  with guidance when the model contains `SDConstraint`s without it. The
  SDP capability is declared `true` (the extension takes over at runtime,
  same pattern as NonconvexAugLagLab).
- The flow is a *first-order feasible-direction* method — closest to the
  SQP/feasible-direction family, **not** to proximal/splitting methods. No
  prox operators appear anywhere.

## 3. Repository structure (identical conventions to the sibling packages)

Final layout, mirroring NonconvexAugLagLab.jl:

```
NonconvexGradientFlow.jl/
├── Project.toml                  # name/uuid/deps/weakdeps/extensions/compat
├── LICENSE                       # MIT, org convention
├── README.md                     # badges, overview, quick example
├── NEWS.md                       # changelog per release
├── .gitignore                    # *.jl.*.cov, Manifest.toml, docs/build
├── codecov.yml                   # coverage config
├── assets/                       # logo (docs)
├── src/
│   ├── NonconvexGradientFlow.jl  # module, exports, includes
│   ├── flow.jl                   # NullSpaceAlg: direction, integration, loop
│   ├── dualqp.jl                 # polyhedral active-set dual QP
│   ├── options.jl                # NullSpaceOptions, NullSpaceResult
│   └── capabilities.jl           # solver_capabilities declaration
├── test/
│   ├── runtests.jl               # using TestItemRunner; @run_package_tests
│   ├── Project.toml              # test deps + NonconvexSemidefinite extra
│   ├── flow.jl                   # @testitem sets (§8)
│   ├── dualqp.jl
│   ├── sd.jl
│   ├── capabilities.jl
│   ├── aqua.jl                   # Aqua quality checks
│   └── jet.jl                    # JET static-analysis smoke tests
├── docs/
│   ├── Project.toml / make.jl / fragment.toml   # DocumenterFragments
│   └── src/                      # index, quickstart, options, theory,
│                                 # semidefinite, result, docstrings (§9)
└── .github/workflows/            # CI.yml, Documentation.yml, TagBot.yml,
                                  # CompatHelper.yml, format-check.yml,
                                  # formatter.yml, JET.yml
```

Phase 0 creates everything above with the working equality-only core;
each later phase extends `src/`, `ext/`, `test/` and `docs/` together
(feature lands only when its tests and docs land — the org's
code-tests-docs atomicity rule).

## 4. Algorithm (finite-dimensional NLP)

Model after `tovecmodel`: minimize J(x) s.t. h(x) = 0, g(x) ≤ 0, box
(box treated as inequalities so they participate in the dual QP; open
decision §10).

Direction at iterate x:

```
d = −(α_J ξ_J(x) + α_C ξ_C(x))
```

- **ξ_J (null-space step)** — projection of ∇J(x) onto the cone of feasible
  directions

  ```
  C(x) = { d : Dh(x) d = 0,  Dg_i(x) d ≤ 0 for i ∈ I(x) }
  ```

  with `I(x)` = active ∪ violated inequality indices (the solve's output).
  Computed via the **dual QP** (size = #I + #eq — the paper's key property):

  ```
  ξ_J = ∇J − Dhᵀλ − Dg_Iᵀμ
  KKT: Dh ξ_J = 0,  Dg_I ξ_J ≤ 0 ⊥ μ ≥ 0
  I_final = { i : μ_i > 0 }        (tangency set)
  ```

  Pure-equality case has the closed form `ξ_J = (I − Dhᵀ(DhDhᵀ)⁻¹Dh)∇J`
  (Yamashita); the general case uses the dual QP of §5.

- **ξ_C (range-space step)** — Gauss–Newton on the violated part:

  ```
  ξ_C = Dhᵀ(DhDhᵀ)⁻¹ h(x)   +   Dg_Vᵀ(Dg_V Dg_Vᵀ)⁻¹ [g_V(x)]₊
  ```

  with V = violated inequalities (or all, capped at their positive part),
  giving `‖violation‖ ≤ O(e^{−α_C t})` along the flow. Rank-deficient
  Jacobians: QR-with-pivot dropping (tested in §8).

- **Integration**: forward Euler `x_{n+1} = x_n + Δt d` (default) or Heun
  (option); Δt fixed or adaptive via backtracking on the merit
  `φ = J + (α_C/α_J)·(violation)` (Armijo halving — the paper's only real
  tuning knob). α_J, α_C normalized dynamically by Jacobian norms
  (finite-dimensional analogue of the paper's mesh-scaled coefficients,
  §5.3.2 of the paper).
- **Termination**: feasibility ≤ tol_f, dual-QP residual/‖ξ_J‖ ≤ tol_s
  (KKT stationarity — flow equilibria are KKT points, cf. Schropp & Singer),
  or step stagnation; `max_iter`. Multipliers λ, μ from the last dual QP
  solve are reported in the result.
- Optional preprocessing: Core's `nullspace_transform` to eliminate linear
  equalities exactly (opt-in, default on when linear equalities detected) —
  shrinks per-iterate projections and is cheap.

## 5. SDP generalization (conic extension — the new part)

Constraint: `P(x) ⪰ 0` (`SDConstraint`). The cone of feasible directions
becomes conic:

```
C(x) = { d : Dh d = 0, Dg_I d ≤ 0, DP_j(x) d ∈ T_j }
T_j = T_{S₊ⁿ}(P_j(x)) = { H = Hᵀ : qᵀHq ≥ 0 ∀ q ∈ ker P_j(x) }
```

Computed from the eigendecomposition `P_j = Q diag(λ) Qᵀ`: with `Q₀` the
eigenvectors of λ ≈ 0 (below `rank_tol`), `H ∈ T_j ⇔ Q₀ᵀ H Q₀ ⪰ 0`.

The projection of ∇J onto C(x) is a **conic QP** whose KKT system is

```
ξ_J = ∇J − Dhᵀλ − Dg_Iᵀμ − Σ_j DP_j*[Λ_j]
Dh ξ_J = 0,  Dg_I ξ_J ≤ 0 ⊥ μ ≥ 0
Λ_j ∈ T_j°,  ⟨Λ_j, DP_j ξ_J⟩ = 0
```

where `T_j°` is the polar cone = PSD cone on the zero eigenspace of P_j(x):
`Λ_j = Q₀ S Q₀ᵀ`, `S ⪰ 0`. The **conic multipliers Λ_j identify the active
PSD blocks and their constraining eigen-directions** — the matrix analogue
of FAD's positive-multiplier active-set rule.

- **Range step for violated PSD blocks**: Gauss–Newton on the negative
  spectral part, `ξ_C ∋ DP_j*[project_psd_neg(P_j(x))]`, giving exponential
  decay of `psd_infeasibility(P_j(x(t)))` along the flow.
- **Violated vs active blocks (open decision, §10)**: for indefinite P_j(x)
  the tangent cone is the whole space, so a violated block constrains
  nothing at first order. Options: (a) violated blocks enter the *range*
  step only, joining the conic QP once P_j reaches the boundary
  (default — matches the scalar case's "don't increase violation"
  semantics); (b) violated blocks enter the conic QP with the cone
  `T(Π_{S₊ⁿ}(P_j))`.
- **Rank degeneracy**: the tangent cone changes discontinuously when P_j
  drops rank — the conic-SQP "active rank" issue. Mitigations: `rank_tol`
  eig threshold; optional ε-regularized cone (λ > tol_ε treated as active);
  per-iterate re-evaluation (eigendecomposition of P_j(x) per step — the
  main cost; chordal blocks in Phase 4 cut it).
- Reuses NonconvexSemidefinite's `project_psd` eigendecomposition
  machinery; the conic QP solver is shared with §6.

## 6. Dual (conic) QP solver — the engineering core

Self-contained, dependency-light, sized by #active/violated constraints +
zero-eigenspace dimensions:

1. **Pure equality**: closed-form nullspace projection (SVD/QR of Dh).
2. **Polyhedral (NLP)**: active-set dual QP (Goldfarb–Idnani-style
   iteration over the active set, or projected gradient on μ, warm-started
   from the previous iterate's active set).
3. **Conic (SDP blocks)**: reduce each PSD block to its zero-eigenspace
   block (`S ⪰ 0`, small), then active-set iteration where entering/leaving
   a block triggers an eigendecomposition; fallback: primal projected
   gradient on d with alternating projections onto C(x).

Warm start from the previous iterate (the active set is nearly constant
near a solution — this is where the flow's efficiency comes from).

## 7. API

```julia
NullSpaceAlg()
NullSpaceOptions(;
    αJ = 1.0, αC = 1.0,             # objective / feasibility scaling
    Δt = :adaptive, Δt_init = 0.1,  # or a fixed number; Armijo halving
    integrator = :euler,            # :euler | :heun
    max_iter = 2000,
    tol = nothing,                  # NonconvexCore.Tolerance()
    tangency_tol = 1e-8,            # multiplier threshold → active set
    rank_tol = 1e-8,                # PSD zero-eigenspace threshold (SDP ext)
    violated_policy = :range,       # :range | :cone (SDP ext, §5)
    eliminate_linear_eq = true,     # Core nullspace_transform pre-pass
    dual_solver = :activeset,       # :activeset | :projected
    keep_all = false,
)
NullSpaceResult        # GenericResult + λ, μ, Λ multipliers, violation
                       # history, flow time, active sets
```

- `solver_capabilities(::NullSpaceAlg)`: `eq = ineq = box = true`,
  `integer = false`, `sd = true` iff the SDP ext is loaded (else `false`
  with hint), infinite bounds OK.
- Composable: valid as `sub_alg` in AugLagAlg/BarrierAlg/Hyperopt;
  Multistart for nonconvex restarts; terminal multipliers warm-start
  AugLagAlg.

## 8. Test coverage (full — feature ↔ test matrix)

Layout: `test/runtests.jl` runs `@run_package_tests` (TestItems, as in the
sibling packages); each `@testitem` declares the units it exercises. CI
runs the full matrix (Julia 1.x × ubuntu/macOS/windows), codecov enforced
at ≥ 90% line coverage, plus Aqua (ambiguities, deps, piracies, stale
deps) and JET smoke checks. **A feature is not merged unless its row below
is green.**

| # | Test file | Covers | Reference checks |
|---|---|---|---|
| T1 | `flow.jl` | equality-only flow: direction equals the closed-form Yamashita projection (analytic), Euler/Heun integration, adaptive Δt, α normalization | gradient identity against Core `nullspace_transform` (JᵀZ), solution vs Ipopt/Percival on equality NLPs |
| T2 | `dualqp.jl` | polyhedral dual QP: active-set solve vs brute-force KKT enumeration on small random instances; tangency-set identification; warm starts; rank-deficient Dh | dual QP vs a dense QP reference on random polytopes (property test) |
| T3 | `flow.jl` | inequalities: feasible/violated/infeasible starts, tangency behavior (trajectory stays on identified active faces), box handling, exponential feasibility decay (log-linear regression on violation history) | solutions + KKT points vs Ipopt/ALM on the AugLagLab benchmark set |
| T4 | `flow.jl` | edge cases: zero constraints (reduces to gradient flow), all-eq, all-ineq, linear-only, unbounded variables, `nothing` objective (feasibility-only flow), integer variables → informative error, model with unsupported features → capability error | — |
| T5 | `capabilities.jl` | `solver_capabilities` declaration; sd=true only with ext loaded; checksubproblem! rejections | — |
| T6 | `sd.jl` | SDP ext: tangent-cone construction vs analytic T(A) for fixed-rank A; conic QP vs brute force on small blocks; PSD range step; `violated_policy` both modes | linear SDPs vs known optima; NSDP (matrix completion / covariance MLE) vs `SQSDPAlg` / AugLagLab-SDP |
| T7 | `sd.jl` | rank degeneracy: problems converging to rank-deficient P_j; rank_tol sensitivity; ε-regularized cone; violated PSD start | — |
| T8 | `flow.jl`, `sd.jl` | composition: as sub_alg of AugLagAlg/Hyperopt; Multistart restarts; `nullspace_transform` pre-pass equivalence | — |
| T9 | all | AD discipline: AutoReverseDiff end-to-end (no mutation errors); gradients via Core utilities finite-diff-checked | — |
| T10 | `aqua.jl`, `jet.jl` | package hygiene: no ambiguities, no stale deps, JET-clean core paths | — |

Convergence-rate tests (T1/T3/T6) assert the paper's signatures:
‖violation‖ ~ e^(−α_C t) and ‖ξ_J‖ → 0; property tests (T2) run seeded
random instances so failures are reproducible.

## 9. Documentation (full — same fragment structure as the siblings)

`docs/` follows the org's DocumenterFragments pattern (`fragment.toml` +
`make.jl`, assembled into the Nonconvex.jl site, standalone build verified
locally before merge):

| Page | Content |
|---|---|
| `index.md` | package overview, install, badge row |
| `quickstart.md` | runnable examples: equality NLP, mixed NLP, SDP (ext) — every code block doctested |
| `options.md` | `NullSpaceOptions` reference with defaults and tuning guidance (α_J/α_C, Δt, tolerances) |
| `theory.md` | the ODE derivation (null/range space steps), the dual QP, KKT-stationarity of equilibria, convergence properties, citations to FAD/Tanabe/Yamashita/Schropp–Singer, and the SDP conic extension (tangent cones, polar multipliers) |
| `semidefinite.md` | the SDP extension: capabilities, violated-policy modes, rank degeneracy caveats, examples vs AugLagLab-SDP |
| `result.md` | `NullSpaceResult` fields (multipliers, trajectory, violation history, active sets) |
| `docstrings.md` | auto-collected docstrings — every public symbol documented (no docstring = CI warning, BlueStyle-formatted) |

Plus: README with a working example and badge row, NEWS.md entries per
release, `@load` registration in Nonconvex.jl (`NonconvexGradientFlow` →
`NullSpaceAlg`, added to the Nonconvex.jl algorithms table), and a
doctest-setup block so all examples run in CI.

## 10. Open decisions

1. **Box handling**: native bounds vs. inequalities in the dual QP.
   Default: inequalities in the QP (uniform treatment, matches the paper's
   shape examples).
2. **Violated SDP blocks**: range-only (default) vs. cone with T(Π(P)).
3. **Dual QP solver**: hand-rolled active-set (default, zero deps) vs.
   optional weak dep on a QP solver. Hand-rolled first; benchmark on the
   T2/T3 suites.
4. **Δt policy**: Armijo-on-merit (default) vs. filter; keep the paper's
   guarantee-friendly small-Δt mode available for tests.
5. **α normalization**: per-iterate Jacobian-norm scaling (the paper's
   dynamic α_J,n/α_C,n) — default on (finite-dimensional problems have no
   mesh scale).

## 11. Risks

- **Custom conic QP robustness** — the biggest engineering risk. Mitigate
  with the projected-gradient fallback and cross-checks against
  AugLagLab-SDP on the T6/T7 benchmarks.
- **Rank discontinuity** of tangent cones (eig-tol sensitivity) — the
  classic conic-SQP failure mode; ε-regularization + per-iterate
  re-evaluation.
- **Step size on stiff constraints** — Euler can stall on badly scaled
  Jacobians; Heun + merit backtracking + α normalization address this.
- **Multiplier quality** — `tangency_tol` misclassification near KKT;
  termination tests report the KKT residual, not a binary active-set.
- **AD discipline** — AutoReverseDiff rejects mutation; all direction/dual
  closures written functionally (existing org-wide hazard).

## 12. Phases

| Phase | Deliverable |
|---|---|
| 0 | Full repo scaffold (§3): Project.toml, module, capabilities, Workspace/optimize! protocol, equality-only flow (closed-form Yamashita direction, Euler + adaptive step); T1, T4 (eq part), T5, T9, T10 green; docs pages index/quickstart/options/theory (eq part)/result/docstrings; CI + codecov + Aqua/JET wired |
| 1 | Dual QP (polyhedral): active-set solver, tangency-set identification, Gauss–Newton range step, KKT termination via multipliers; T2, T3, T4 complete; options/theory pages extended |
| 2 | **SDP extension**: tangent-cone machinery, conic QP, `project_psd_neg` range step, rank-degeneracy handling; T6, T7 green; `semidefinite.md` page |
| 3 | Polish: `nullspace_transform` pre-pass (T8), warm starts, callback/keep_all trajectory, Nonconvex.jl `@load` + algorithms table, README/NEWS, release via JuliaRegistrator + TagBot |
| 4 | (optional) chordal PSD blocks from NonconvexSemidefinite (per-clique tangent cones — big cost win for sparse SDP); RK2/RK4 integrators; Newton-type null-space step; active-set-jump safeguards |

## 13. Progress log

- 2026-11-27: Plan committed to `main` (this file).
- 2026-11-27: **Full implementation landed** (Phases 0–3, plus the optional
  conic extension of Phase 4's scope as designed):
  - `NullSpaceAlg` with the paper's two-step direction (dual-QP tangency
    identification + exact null-space projection, Gauss–Newton range step),
    ε-softened constraint sets (`tangency_tol`), the Lemma 4.1 merit with
    step halving, Euler/Heun integrators, KKT termination via multipliers,
    warm starts, callbacks, `keep_all`, `NullSpaceResult` with
    `(λ, μ, Λ)` multipliers.
  - `NonconvexSemidefiniteGradientFlowExt` (lives in NonconvexSemidefinite
    as a weak-dep extension on NonconvexGradientFlow): conic dual QP on the
    negative polar cone of the PSD tangent cone (projected gradient),
    exact tangency projection, signed boundary stabilization for
    boundary-near blocks, and a violation-scale step cap that prevents
    discrete limit cycles near the PSD boundary.
  - Linear-equality pre-elimination via `NonconvexCore.nullspace_transform`
    (conservative guard + degenerate-row screening), analytic Jacobians
    for `LinearFunction` constraints, functional AD-safe closures.
  - Full test coverage (594 tests, all green): analytic direction checks,
    brute-force KKT property tests of the dual QP, the paper's geometric
    decay rate, known-optimum NLP/SDP benchmarks, rank-degenerate and
    violated PSD starts, capability rejections, Aqua, JET.
  - Full documentation: DocumenterFragments fragment (index, quickstart,
    options, theory, semidefinite, result, docstrings), built locally.
  - CI (3-OS matrix + codecov), Documentation, TagBot, CompatHelper,
    format-check workflows; Blue-style formatting enforced.
