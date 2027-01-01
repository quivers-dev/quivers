# Sparse Precisions, Matrix Manifolds, and Stationary Series

Three families of laws share one computational core. A
[Gaussian Markov random field](https://en.wikipedia.org/wiki/Markov_random_field#Gaussian)
(GMRF) has a sparse precision matrix; a stationary series has a banded or Toeplitz covariance
that a filter or a sparse precision evaluates; and a latent on a matrix manifold is sampled in
coordinates whose volume factor is a determinant. This guide states the densities each law
computes, then shows the same quantities as builtins in QVR programs.

```mermaid
flowchart LR
    S["SparseMatrix: pattern + values"] --> F["sparse factorization (fill-reducing LDLᵀ)"]
    F --> L["log det, solves, selected inverse"]
    L --> G["GaussianMarkov"]
    L --> R["SarSeries"]
    K["Kalman filter / closed-form AR"] --> A["ArmaSeries"]
    C["dense Cholesky per segment"] --> V["CovarianceSeries"]
    A --> T["segment Gaussian or Student densities"]
    V --> T
    R --> T
    M["Cayley, Householder, matrix exponential"] --> B["manifold bijectors"]
```

## Sparse matrices and their factorization

A [`SparseMatrix`][quivers.continuous.sparse.SparseMatrix] stores a fixed coordinate pattern and a
tensor of values. Everything structural (canonical ordering, products, Kronecker products,
restriction to principal submatrices) is planned once per pattern and cached, so a model that
rebuilds a precision at every evaluation pays only for the value arithmetic.

The log determinant of a symmetric positive-definite $A$ comes from a fill-reducing factorization
$P A P^\top = L D L^\top$, as $\log\det A = \sum_i \log D_{ii}$. Its gradient with respect to a
stored entry is $\partial \log\det A / \partial A_{ij} = (A^{-1})_{ji}$, which needs the inverse
only on the pattern of $A$. The Takahashi recursion, in the form of
[Erisman and Tinney (1975)](https://doi.org/10.1145/360680.360704), computes that *selected
inverse* from the factor without forming $A^{-1}$; [`logdet`][quivers.continuous._sparse_factor.logdet]
runs it in its backward pass. Solves differentiate by the adjoint system: with $x = A^{-1} b$
and incoming gradient $g$, $u = A^{-\top} g$ is the gradient in $b$ and $-u_r x_c$ the gradient
in the stored entry $(r, c)$.

## Gaussian Markov random fields

[`GaussianMarkov`][quivers.continuous.gmrf.GaussianMarkov] with location $\mu$ and precision $Q$
has the log density

$$\log p(x) = -\tfrac{n}{2}\log 2\pi + \tfrac{1}{2}\log\det Q - \tfrac{1}{2}(x - \mu)^\top Q (x - \mu),$$

and draws $x = \mu + P^\top L^{-\top} D^{-1/2} z$ by back-substitution
([Rue 2001](https://doi.org/10.1111/1467-9868.00288)). The canonical parameterization
[`from_canonical`][quivers.continuous.gmrf.GaussianMarkov.from_canonical] takes $b$ and $Q$ with
mean $Q^{-1} b$.

**Intrinsic fields.** A random-walk or ICAR precision is singular with a known null space
$V \in \mathbb{R}^{n \times k}$ (constants for RW1 and ICAR on a connected graph, polynomials of
degree below $r$ for RW$r$, component indicators on a disconnected graph). The density is
defined on the complement of the null space, with the pseudo-determinant in place of the
determinant and $n - k$ in place of $n$. The pseudo-determinant is computed exactly from a
nonsingular principal submatrix: with $I$ a set of $k$ rows on which $V$ is invertible,

$$\log{\det}^{*} Q = \log\det Q_{-I,-I} + \log\det(V^\top V) - 2\log\lvert\det V_I\rvert.$$

**Linear constraints.** A proper field conditioned on $A x = e$ has density on the affine
subspace $\{A x = e\}$:

$$\log p(x \mid A x = e) = \log p(x) - \log N(e;\, A\mu,\, A Q^{-1} A^\top) - \tfrac{1}{2}\log\det(A A^\top),$$

and samples are corrected by kriging, $x - Q^{-1}A^\top (A Q^{-1} A^\top)^{-1}(A x - e)$.

The proper CAR precision $\tau(D - \alpha W)$, the ICAR precision $\tau(D - W)$ (a
[`laplacian`][quivers.continuous.sparse.laplacian] with its
[`component_null_space`][quivers.continuous.sparse.component_null_space]), the SAR precision
$(I - \rho W)^\top (I - \rho W)/\sigma^2$, and the RW$r$ precision
([`random_walk_precision`][quivers.continuous.sparse.random_walk_precision] with its
[`polynomial_null_space`][quivers.continuous.sparse.polynomial_null_space]) are all built from
these operations. A BYM field is the sum of an ICAR field and an independent Gaussian field.

## Matrix manifolds

A latent on a manifold $\mathcal{M} \subset \mathbb{R}^{n \times k}$ of dimension $d$ is sampled
in coordinates $x \in \mathbb{R}^d$ through an injective map $f$. Densities on $\mathcal{M}$ are
taken with respect to the [Hausdorff measure](https://en.wikipedia.org/wiki/Hausdorff_measure)
that the Frobenius inner product induces, so the volume factor is
$\tfrac{1}{2}\log\det(J_f^\top J_f)$ for the ambient Jacobian $J_f$.

[`CayleyBijector`][quivers.continuous.manifold_bijectors.CayleyBijector] maps coordinates onto the
[Stiefel manifold](https://en.wikipedia.org/wiki/Stiefel_manifold) $V(n, k)$ of orthonormal
$k$-frames by the [Cayley transform](https://en.wikipedia.org/wiki/Cayley_transform)
$Q = (I - A)(I + A)^{-1} E$ of a skew-symmetric $A$
([Jauch, Hoff and Dunson 2020](https://doi.org/10.3150/19-BEJ1176)), with volume factor
$\bigl(d + \tfrac{k(k-1)}{4}\bigr)\log 2 - (n - 1)\log\det(I + A)$. For $k = n$ its image is the
rotation group $SO(n)$. The [`Stiefel`][quivers.continuous.manifold_bijectors.Stiefel] constraint
registers this map with `biject_to`, so an inference registry samples a Stiefel or rotation latent
by HMC; [`StiefelUniform`][quivers.continuous.manifold_bijectors.StiefelUniform] is the Haar law,
with draws by sign-corrected QR. For positive-definite matrices,
[`SymmetricExpBijector`][quivers.continuous.manifold_bijectors.SymmetricExpBijector] is the matrix
exponential of a symmetric matrix and
[`CholeskyBijector`][quivers.continuous.manifold_bijectors.CholeskyBijector] the Cholesky
parameterization; [`HouseholderBijector`][quivers.continuous.manifold_bijectors.HouseholderBijector]
is a volume-preserving orthogonal map.

A program writes these maps in a pushforward as `Cayley(n=..., k=...)`, `SymmetricExp(n=...)`,
`CholeskyProduct(n=...)` and `Householder(vectors=...)`. The sizes are integer literals, which fix
the shape of the value: `Cayley(n=3, k=2)` takes a law on $\mathbb{R}^3$ ($d = nk - k(k+1)/2$)
and its draws land on $V(3, 2)$ as $3 \times 2$ frames, while `SymmetricExp(n=2)` and
`CholeskyProduct(n=2)` take a law on $\mathbb{R}^3$ ($n(n+1)/2$ coordinates) and their draws land
on the cone of $2 \times 2$ positive-definite matrices. The checker refuses a base whose
coordinates do not number $d$. An observed frame is scored at its Hausdorff density and an observed
positive-definite matrix at its density over the lower triangle.

```qvr
object D : FinSet 3

object Values : Real 1

program frame(y : Real[Fin 3, Fin 2], m : Real[Fin D]) : D -> Values
    let s <- sample Normal(loc=0.0, scale=1.0)
    observe y <- Transformed(base=MultivariateNormal(loc=m, scale_tril=[[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.2, 0.1, 1.0]]), transforms=Cayley(n=3, k=2))
    return s

program spd(m : Real[Fin D]) : D -> Values
    let sigma <- sample Transformed(base=MultivariateNormal(loc=m, scale_tril=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), transforms=SymmetricExp(n=2))
    return sigma
```

## Stationary series

Each series law scores a residual with an `observed` mask and `first` segment starts. Segments
are independent and start from the stationary distribution; missing samples are integrated out.
Per segment the law computes the number of observed samples $m_s$, $\log\det\Sigma_s$ and
$\delta_s = y_s^\top \Sigma_s^{-1} y_s$; Gaussian innovations give
$-\tfrac{1}{2}(m_s \log 2\pi + \log\det\Sigma_s + \delta_s)$ and Student innovations make the
segment multivariate Student with the same scale matrix, the formulation of the formula layer's
residual structures (see [Residual Dependence Structures](formula-dependence.md)).

- [`ArmaSeries`][quivers.continuous.stationary.ArmaSeries] runs the Kalman filter in the
  state-space form of [Harvey and Phillips (1979)](https://doi.org/10.1093/biomet/66.1.49) for
  ARMA($p$, $q$) with optional white noise, and the closed form
  $N(y_{1:k}; 0, \Gamma_k)\prod_{t>k} N(e_t; 0, \sigma^2)$ for a fully observed AR($p$).
- [`CovarianceSeries`][quivers.continuous.stationary.CovarianceSeries] takes any covariance:
  compound symmetry, unstructured, fixed, ARMA Toeplitz
  ([`toeplitz_covariance`][quivers.continuous.stationary.toeplitz_covariance]) or covariance
  components $\sum_k \lambda_k C_k$.
- [`SarSeries`][quivers.continuous.stationary.SarSeries] scores a simultaneous autoregression
  through its sparse precision, integrating out missing samples with
  $\log p(y_O) = \log p(y_O, y^*_M) - \log p(y^*_M \mid y_O)$ at the conditional mean $y^*_M$.

[`pacf_to_ar`][quivers.continuous.stationary.pacf_to_ar] maps $(-1, 1)^p$ onto the stationary
region ([Barndorff-Nielsen and Schou 1973](https://doi.org/10.1016/0047-259x(73)90030-4);
[Monahan 1984](https://doi.org/10.1093/biomet/71.2.403)), and
[`whittle_log_likelihood`][quivers.continuous.stationary.whittle_log_likelihood] is the spectral
approximation of [Whittle (1953)](https://doi.org/10.1007/bf02590998).

## In QVR programs

The same computations are builtins of a program. A sparse matrix is passed as coordinate triples
over a static nonzero axis: `rows : Int[Fin K]`, `cols : Int[Fin K]` and values
`Real[..., Fin K]`, with repeated coordinates summed.

```qvr
object Time : FinSet 4

object Values : Real 1

program model(rows : Int[Fin 10], cols : Int[Fin 10], vals : Real[Fin 10], r : Real[Fin 4], obs : Bool[Fin 4], fst : Bool[Fin 4]) : Time -> Values
    let s <- sample HalfNormal(scale=1.0)
    let pacf <- sample Uniform(low=-1.0, high=1.0)
    let ar = pacf_to_ar([pacf])
    score noise = arma_log_density(r, obs, fst, ar, [0.0], s)
    score field = gmrf_log_density(r, 0.0 * r, rows, cols, vals)
    let m = sparse_matvec(rows, cols, vals, r)
    observe y : Time <- Normal(loc=m, scale=s)
    return y

export model
```

| Builtin | Result |
| --- | --- |
| `sparse_matvec(rows, cols, values, x)` | $A x$ |
| `sparse_quadratic_form(rows, cols, values, x)` | $x^\top A x$ |
| `sparse_solve(rows, cols, values, b, positive_definite=false)` | $A^{-1} b$ |
| `sparse_logdet(rows, cols, values, order=N)` | $\log\det A$, $A$ positive definite |
| `gmrf_log_density(x, loc, rows, cols, values[, null_space])` | GMRF log density, intrinsic with a null space |
| `arma_log_density(residual, observed, first, ar, ma, scale[, white[, df]])` | ARMA series log density |
| `series_covariance_log_density(residual, observed, first, covariance[, df])` | covariance-structure log density |
| `sar_log_density(residual, observed, rows, cols, weights, rho, scale[, df])` | SAR log density |
| `pacf_to_ar(pacf)`, `ar_to_pacf(ar)`, `pacf_to_ma(pacf)` | coefficient maps |
| `arma_autocovariance(ar, ma, scale, lags=L)` | $\gamma_0, \ldots, \gamma_{L-1}$ |
| `arma_log_spectral_density(ar, ma, scale, frequencies)` | $\log f(\omega)$ |
| `whittle_log_likelihood(y, log_spectral_density)` | Whittle log likelihood |

### As families

The sparse field and the series laws are also families, so a program draws or observes them
directly. A family takes the same arguments as the class, with the precision or the SAR weights
as coordinate triples and the masks as `Bool` data:

| Family | Arguments |
| --- | --- |
| [`GaussianMarkov`][quivers.continuous.gmrf.GaussianMarkov] | `loc`, `rows`, `cols`, `values`, and optionally `null_space`, or `constraint_matrix` with `constraint_value` |
| [`ArmaSeries`][quivers.continuous.stationary.ArmaSeries] | `loc`, `scale`, optional `ar`, `ma`, `white`, `observed`, `first`, `df` |
| [`CovarianceSeries`][quivers.continuous.stationary.CovarianceSeries] | `loc`, `covariance`, optional `observed`, `first`, `df` |
| [`SarSeries`][quivers.continuous.stationary.SarSeries] | `loc`, `rho`, `scale`, `rows`, `cols`, `values`, optional `observed`, `df` |

```qvr
object Resp : FinSet 1

object Values : Real 1

program model(x : Real[Fin 4], obs : Bool[Fin 4], a : Real[Fin 1]) : Resp -> Values
    let s <- sample HalfNormal(scale=1.0)
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let m = mu * x
    observe y <- ArmaSeries(loc=m, scale=s, ar=a, ma=[0.3], observed=obs)
    return y

export model
```

A sample outside `observed` is integrated out, so it may hold any value, `nan` included. The
coordinate triples share one `entries` axis, and the location, masks and null space share the
event axis. A scalar location under `[over=Time]` is that number at every site, as for every
family with a vector location. Copies of a null space along the batch must be equal, since the
null space is structure the whole batch shares.

A field given `constraint_matrix` $A$ and `constraint_value` $e$ is the field conditioned on
$Ax = e$. Its density is taken on the affine subspace $\{x : Ax = e\}$:
$\log p(x) - \log p_{Ax}(e) - \tfrac{1}{2}\log\det(AA^\top)$. Draws are corrected onto the
subspace by conditioning by kriging, $x - Q^{-1}A^\top(AQ^{-1}A^\top)^{-1}(Ax - e)$, so an
observed or ancestrally sampled constrained field is exact. A latent constrained field drawn by
gradient-based inference would need coordinates of the subspace, which the family does not
provide; observe it, or sample it ancestrally.

Each family's learned-parameter kernel fixes the structure a parameter source cannot emit:
[`ConditionalGaussianMarkov`][quivers.continuous._structured_conditionals.ConditionalGaussianMarkov]
learns a first-order chain precision $Q = BB^\top$ with $B$ lower bidiagonal,
[`ConditionalArmaSeries`][quivers.continuous._structured_conditionals.ConditionalArmaSeries] an
AR(1) series through its partial autocorrelation,
[`ConditionalCovarianceSeries`][quivers.continuous._structured_conditionals.ConditionalCovarianceSeries]
a full covariance through its Cholesky factor, and
[`ConditionalSarSeries`][quivers.continuous._structured_conditionals.ConditionalSarSeries] a SAR
on the chain of coordinates with row-normalized weights.

Assembling a pattern, factoring it and grouping a batch by mask read data on the host, so each
law scores and draws through one recorded call that rebuilds it from its tensor arguments: the
compiled runtime traces a program that uses these families, and every replay reads the current
parameters.

No transpile target has these families, so each target refuses them by capability.

A matrix that is not positive definite, or a singular system, stops the run with the code
`linalg:singular-system`; an index outside the matrix stops it with `sparse:index`. Derivatives
flow to the values and the real operands; indices and masks are constants. No transpile target
spells these builtins, so each target refuses a program that uses them and reports the builtin.
