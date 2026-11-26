# Theory

## The null-space gradient flow

Consider the constrained problem

```math
\min_x J(x) \quad \text{s.t.} \quad g(x) = 0, \quad h(x) \leq 0
```

with `J`, `g`, `h` smooth. The null-space gradient flow of
Feppon–Allaire–Dapogny (2020) — an extension of the ODE methods of Tanabe
(1980) and Yamashita (1980) to inequality constraints — evolves

```math
\dot x(t) = -\alpha_J \xi_J(x(t)) - \alpha_C \xi_C(x(t))
```

where:

- **`ξ_J` (the null-space step)** is the projection of `∇J(x)` onto the
  null space of the *tangency set* `Î ⊆ Ĩ`,

  ```math
  ξ_J(x) = (I - DC_{Î}^\mathsf{T}(DC_{Î} DC_{Î}^\mathsf{T})^{-1} DC_{Î}) ∇J(x),
  ```

  with `Ĩ = {i : h_i(x) ≥ -ε_i}` the saturated ∪ violated inequality
  outputs (felt from a short distance `ε_i`), and `Î` the subset aligned
  with the gradient — identified by the **dual quadratic program**

  ```math
  \min_{\lambda \in \mathbb{R}^p,\, \mu \in \mathbb{R}_+^{\tilde q}}
  \big\| ∇J(x) + Dg(x)^\mathsf{T}\lambda + Dh_{\tilde I}(x)^\mathsf{T}\mu \big\|^2,
  ```

  whose size equals the number of active or violated constraints.
  `Î = {i : \mu_i^* > 0}`: these are exactly the constraints that plain
  gradient descent would push into violation, so the trajectory stays
  tangent to them.

- **`ξ_C` (the range-space step)** is the Gauss–Newton direction over the
  equalities and `Ĩ`,

  ```math
  ξ_C(x) = DC_{I^*}^\mathsf{T}(DC_{I^*} DC_{I^*}^\mathsf{T})^{-1} C_{I^*}(x),
  \qquad I^* = Ĩ \cup Î,
  ```

  which drives each violated constraint value to zero at rate `e^{-αC t}`.

### Properties

1. **Feasibility decays exponentially**: along the flow,
   `g(x(t)) = e^{-αC t} g(x_0)` and `h_Ĩ(x(t)) ≤ e^{-αC t} h_Ĩ(x_0)`
   (componentwise, while `Ĩ` stays constant and the constraints remain
   qualified).
2. **The objective decreases** as soon as the violation is sufficiently
   small and the projected gradient does not vanish.
3. **Stationary points of the flow are KKT points**: the equilibria
   `ξ_J = ξ_C = 0` satisfy the full KKT system, with the multipliers of
   the dual QP.

### Discretization and the merit function

The ODE is integrated with forward Euler, `x_{n+1} = x_n - Δt(αJ ξ_J + αC
ξ_C)`, with the step halved until the **merit function** (Lemma 4.1 of the
paper)

```math
\varphi(x) = αJ\, J(x) + Λ^\mathsf{T} C_{\tilde I}(x) + \frac{αC}{2} C_{\tilde I}(x)^\mathsf{T} S\, C_{\tilde I}(x),
\qquad S = (DC_{\tilde I} DC_{\tilde I}^\mathsf{T})^{-1}
```

decreases, where `Λ = (λ*, μ*)` are the dual-QP multipliers. The gradient
identity `∇φ(x_n) = αJ ξ_J(x_n) + αC ξ_C(x_n)` makes every accepted step a
descent step for the merit. The `S` normalization makes the whole scheme
invariant under positive rescaling of the constraints.

## The semidefinite extension

For a semidefinite constraint `P(x) ⪰ 0`, the cone of feasible directions
is

```math
C(x) = \{ d : DP(x)[d] \in T_{S_+^n}(P(x)) \},
\qquad
T_{S_+^n}(A) = \{ H = H^\mathsf{T} : q^\mathsf{T} H q \geq 0\ \forall q \in \ker A \}.
```

With `Q_0` the eigenvectors of `A` with (near-)zero eigenvalues,
`H ∈ T(A) ⇔ Q_0^\mathsf{T} H Q_0 ⪰ 0`, and the polar cone of the tangent
cone is `{Q_0 S Q_0^\mathsf{T} : S ⪯ 0}`. The conic analogue of the dual
QP is therefore

```math
\min_{\lambda, \mu \geq 0, S_j \preceq 0}
\big\| ∇J + Dg^\mathsf{T}\lambda + Dh^\mathsf{T}\mu
      + \sum_j DP_j[\,\cdot\,]^*\!\big(Q_{0,j} S_j Q_{0,j}^\mathsf{T}\big) \big\|^2,
```

solved by projected gradient (μ onto the nonnegative orthant, `S_j` onto
the negative semidefinite cone via `project_psd`). The conic multipliers
`Λ_j = Q_{0,j} S_j Q_{0,j}^\mathsf{T} ⪯ 0` identify the active PSD blocks
and their constraining eigen-directions; the null-space step is the exact
projection of `∇J` onto `{d : Dg d = 0, Dh_Î d = 0, Q_{0,j}^\mathsf{T} DP_j[d] Q_{0,j} = 0}`.
Violated (indefinite) blocks enter the QP like active ones — the tangent
cone at `Π_{S_+^n}(P)` is spanned by the eigenvectors of `P` with
eigenvalue ≤ `rank_tol` — and the dual decides whether the flow stays
tangent to the block or lets it re-enter the feasible domain.

## References

- F. Feppon, G. Allaire, C. Dapogny, *Null space gradient flows for
  constrained optimization with applications to shape optimization*,
  ESAIM: COCV 26 (2020) 90.
- H. Yamashita, *A differential equation approach to nonlinear
  programming*, Math. Program. 18 (1980) 155–168.
- K. Tanabe, *A geometric method in nonlinear programming*, J. Optim.
  Theory Appl. 30 (1980) 181–210.
- J. Schropp, I. Singer, *A dynamical systems approach to constrained
  minimization*, Numer. Funct. Anal. Optim. 21 (2000) 537–551.
