# Dense linear algebra

QVR's dense linear-algebra builtins act on the last one or two axes of their operands. Any axes before those are *batch axes*, and the builtin is applied independently at each batch position. Each builtin is a tensor kernel ([`TensorKernelSpec`][quivers.qiec.tensor_kernels.TensorKernelSpec]). The kernel declares a shape rule, which the checker applies to the operands' named axes; one batched implementation, which both the reference machine and the compiled runtime run; and a spelling for each transpile target. This page states each builtin's type, the mathematics it computes, where its derivative is undefined, and how it fails.

```qvr
define whiten(cov : Real[Fin 4, Fin 4], x : Real[Fin 4]) : Real !{} =
    let lower = cholesky(cov)
    let z = triangular_solve(lower, x, lower=true)
    let e = eigh(cov)
    return sum(z * z) + logdet_pd(cov) + sum(e.values)
```

## Types and batching

Write `F` for the scalar field of the entries, `Real` or [`Complex`](complex-numbers.md). Every rule is stated over `F`, and the operands of one call share it: a call mixing the fields is refused with `kernel:<name>:field`, and `complex(a, 0.0 * a)` converts a real operand. A result that is real for every field (the eigenvalues of a [self-adjoint](https://en.wikipedia.org/wiki/Self-adjoint_operator) matrix, singular values, norms, log absolute determinants) is typed `Real`.

An operand of type `F[..., M, N]` is a tensor of `M`-by-`N` matrices; the axes `...` are its batch axes. Two operands' batch axes are aligned from the right and must be the same axis wherever both have one, so `solve` on `F[B, N, N]` and `F[N, K]` yields `F[B, N, K]`. An axis is an index term (a literal, a finite type's extent, or a static binder), and two axes match only when their terms are equal. Where a result axis is the shorter of two axes (the rank axis of `svd` and `qr`, and the axis of `diagonal`), the two must be equal or of known size. The Kronecker product's axes are product axes, `A * C`.

The right-hand side `b` of a solve is a tensor of vectors when it has one axis, or when its axes are exactly the matrices' axes without the last. Otherwise it is a tensor of matrices whose rows are the system's rows.

A call that does not fit its rule is refused when the module is checked, with a code of the form `kernel:<name>:<reason>`:

| Code | Meaning |
| --- | --- |
| `kernel:<name>:arity` | wrong number of operands; `pinv(a)` without its tolerance is one |
| `kernel:<name>:rank` | an operand has too few axes |
| `kernel:<name>:axis` | two axes that must agree do not, such as a solve whose right-hand side has the wrong rows |
| `kernel:<name>:field` | entries outside a scalar field, or operands over different fields |
| `kernel:<name>:option` | a static option missing, unknown, or outside its choices |

## Static options

A static option is a named argument whose value is a literal, or in a checked module a static `Nat` binder. Its value is stored in the checked term, where it enters the term's content hash. The tolerance of `pinv`, `lstsq` and `matrix_rank` is an operand rather than an option, so it may be a computed value. It is always required: no call of these builtins has a hidden default tolerance.

## Catalogue

### Structure

| Builtin | Type | Value |
| --- | --- | --- |
| `transpose(a)` | `F[..., M, N] -> F[..., N, M]` | $a^\top$ |
| `adjoint(a)` | `F[..., M, N] -> F[..., N, M]` | the [conjugate transpose](https://en.wikipedia.org/wiki/Conjugate_transpose) $a^*$ |
| `diag(v)` | `F[..., N] -> F[..., N, N]` | the diagonal matrix with diagonal $v$ |
| `diagonal(a)` | `F[..., M, N] -> F[..., K]` | $(a_{11}, \ldots, a_{KK})$, $K = \min(M, N)$ |
| `trace(a)` | `F[..., N, N] -> F[...]` | $\sum_i a_{ii}$ |
| `outer(u, v)` | `F[..., M], F[..., N] -> F[..., M, N]` | $u v^\top$ |
| `kron(a, b)` | `F[..., A, B], F[..., C, D] -> F[..., A * C, B * D]` | the [Kronecker product](https://en.wikipedia.org/wiki/Kronecker_product) $[a_{ij} b]$ |

### Factorizations and solves

| Builtin | Type | Value |
| --- | --- | --- |
| `cholesky(a)` | `F[..., N, N] -> F[..., N, N]` | lower $l$ with $l l^* = a$, reading the lower triangle |
| `solve(a, b)` | `F[..., N, N], F[..., N(, K)] -> F[..., N(, K)]` | $a^{-1} b$ by LU with partial pivoting |
| `triangular_solve(a, b, lower=, unit_diagonal=false)` | as `solve` | $a^{-1} b$ by substitution, reading one triangle |
| `cholesky_solve(factor, b, lower=true)` | as `solve` | $(l l^*)^{-1} b$ from a [Cholesky factor](https://en.wikipedia.org/wiki/Cholesky_decomposition) |
| `inverse(a)` | `F[..., N, N] -> F[..., N, N]` | $a^{-1}$ |
| `lstsq(a, b, rtol)` | `F[..., M, N], F[..., M(, K)], Real -> F[..., N(, K)]` | the minimum-norm [least-squares](https://en.wikipedia.org/wiki/Linear_least_squares) solution $a^+ b$ |
| `pinv(a, rtol, hermitian=false)` | `F[..., M, N], Real -> F[..., N, M]` | the [Moore-Penrose pseudo-inverse](https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse) |
| `matrix_rank(a, rtol)` | `F[..., M, N], Real -> Int[...]` | the number of singular values above the cut |

`pinv`, `lstsq` and `matrix_rank` treat a singular value $\sigma_i$ as zero when $\sigma_i \le \mathrm{rtol} \cdot \sigma_1$, with $\sigma_1$ the largest. `rtol` may carry batch axes of its own.

### Determinants

| Builtin | Type | Value |
| --- | --- | --- |
| `det(a)` | `F[..., N, N] -> F[...]` | $\det a$ |
| `slogdet(a)` | `F[..., N, N] -> {logabs : Real[...], sign : F[...]}` | $\det a = \mathrm{sign} \cdot e^{\mathrm{logabs}}$ |
| `logdet_pd(a)` | `F[..., N, N] -> Real[...]` | $2 \sum_i \log l_{ii}$ for the Cholesky factor $l$ of a positive-definite $a$ |

### Spectral decompositions

| Builtin | Type | Value |
| --- | --- | --- |
| `eigh(a)` | `F[..., N, N] -> {values : Real[..., N], vectors : F[..., N, N]}` | $a = v \, \mathrm{diag}(w) \, v^*$, $w$ ascending, eigenvectors in columns |
| `eigvalsh(a)` | `F[..., N, N] -> Real[..., N]` | the eigenvalues, ascending |
| `svd(a, full=false)` | `F[..., M, N] -> {s, u, v}` | the [singular value decomposition](https://en.wikipedia.org/wiki/Singular_value_decomposition) $a = u \, \mathrm{diag}(s) \, v^*$, $s$ descending |
| `svdvals(a)` | `F[..., M, N] -> Real[..., K]` | the singular values, descending |
| `qr(a, mode="reduced")` | `F[..., M, N] -> {q, r}` | the [QR decomposition](https://en.wikipedia.org/wiki/QR_decomposition) $a = q r$ |

The reduced `svd` has `u : F[..., M, K]`, `s : Real[..., K]` and `v : F[..., N, K]` with $K = \min(M, N)$, and `full=true` makes `u` square over `M` and `v` square over `N`. `svd` returns $v$ itself, not its adjoint. The reduced `qr` has `q : F[..., M, K]` and `r : F[..., K, N]`, and `mode="complete"` makes `q` square over `M`. A record result is read by projection, `eigh(a).values`, or by destructuring, `let {values = w, vectors = v} = eigh(a)`.

### Matrix functions

| Builtin | Type | Value |
| --- | --- | --- |
| `matrix_power(a, n=)` | `F[..., N, N] -> F[..., N, N]` | $a^n$, through $a^{-1}$ for negative $n$ and $I$ for $n = 0$ |
| `expm(a)` | `F[..., N, N] -> F[..., N, N]` | the [matrix exponential](https://en.wikipedia.org/wiki/Matrix_exponential) by scaling and squaring with Pade approximants |
| `logm_spd(a)` | `F[..., N, N] -> F[..., N, N]` | the principal [logarithm](https://en.wikipedia.org/wiki/Logarithm_of_a_matrix) $v \, \mathrm{diag}(\log w) \, v^*$ |
| `sqrtm_spd(a)` | `F[..., N, N] -> F[..., N, N]` | the positive-definite [square root](https://en.wikipedia.org/wiki/Square_root_of_a_matrix) $v \, \mathrm{diag}(\sqrt{w}) \, v^*$ |
| `powm_spd(a, p)` | `F[..., N, N], Real -> F[..., N, N]` | $v \, \mathrm{diag}(w^p) \, v^*$ |

The `_spd` functions are defined for symmetric (Hermitian) positive-definite matrices through the eigendecomposition $a = v \, \mathrm{diag}(w) \, v^*$.

### Norms

| Builtin | Type | Value |
| --- | --- | --- |
| `vector_norm(v, ord="2")` | `F[..., N] -> Real[...]` | $(\sum_i \lvert v_i \rvert^{p})^{1/p}$, with `ord` a number, `"inf"` or `"-inf"` |
| `matrix_norm(a, ord="fro")` | `F[..., M, N] -> Real[...]` | the Frobenius (`"fro"`), nuclear (`"nuc"`), induced 1, 2 and infinity norms and their negative counterparts |
| `cond(a, ord="2")` | `F[..., M, N] -> Real[...]` | the [condition number](https://en.wikipedia.org/wiki/Condition_number) $\lVert a \rVert \lVert a^{-1} \rVert$; the spectral one, $\sigma_1 / \sigma_K$, for any shape, and the others for square $a$ |

### Gaussian messages

These builtins are the steps of the [Kalman filter](https://doi.org/10.1115/1.3662552)
[@kalman1960filtering] and the [Rauch-Tung-Striebel smoother](https://doi.org/10.2514/3.3166)
[@rauch1965smoothing] on one Gaussian message $\mathcal{N}(m, P)$ over a state of dimension $D$,
observed in dimension $K$. Each returns a record. The covariance forms carry $P$; the square-root
(`_factor`) forms carry a lower Cholesky factor $S$ with $S S^\top = P$ and noise factors $L$ with
$L L^\top = Q$ or $R$, so that every covariance they imply is symmetric positive semidefinite in
floating point. [`std.statespace`](../stdlib/statespace.qvr.md) composes them into filters, smoothers,
and log likelihoods, and a [marginalized chain](probabilistic-programs.md#gaussian-messages) runs
them on its own.

| Builtin | Operands | Result |
| --- | --- | --- |
| `kalman_predict(mean, covariance, transition, offset, noise)` | $m$, $P$, $F$, $c$, $Q$ | `{mean, covariance}` $= (F m + c,\ F P F^\top + Q)$ |
| `kalman_update(mean, covariance, observation, loading, offset, noise, weight)` | $m$, $P$, $y$, $H$, $d$, $R$, $w$ | `{mean, covariance, log_evidence}`: the message conditioned on $y$, updated in Joseph form, and $\log \mathcal{N}(y; H m + d, H P H^\top + R)$ |
| `kalman_predict_factor(mean, factor, transition, offset, noise_factor)` | $m$, $S$, $F$, $c$, $L_Q$ | `{mean, factor}`: $F m + c$ and the lower factor of $F S S^\top F^\top + L_Q L_Q^\top$, by QR of $[F S,\ L_Q]^\top$ |
| `kalman_update_factor(mean, factor, observation, loading, offset, noise_factor, weight)` | $m$, $S$, $y$, $H$, $d$, $L_R$, $w$ | `{mean, factor, log_evidence}` by the QR array algorithm |
| `rts_step(filtered_mean, filtered_covariance, predicted_mean, predicted_covariance, transition, smoothed_mean, smoothed_covariance)` | $m_t$, $P_t$, $m_{t+1}^-$, $P_{t+1}^-$, $F$, $m_{t+1}^s$, $P_{t+1}^s$ | `{mean, covariance}` $= (m_t + J (m_{t+1}^s - m_{t+1}^-),\ P_t + J (P_{t+1}^s - P_{t+1}^-) J^\top)$ with $J = P_t F^\top (P_{t+1}^-)^{-1}$ |

The state mean $m$ has type `F[..., D]`, and its covariance $P$ and factor $S$
have type `F[..., D, D]`. The transition $F$ has type `F[..., E, D]`, and the
state offset $c$ has type `F[..., E]`, where $E$ is the next state's dimension.
The observation $y$ and offset $d$ have type `F[..., K]`, the loading $H$ has
type `F[..., K, D]`, and the noise $R$ and its factor $L_R$ have type `F[..., K, K]`.

The optional real weight $w$ defaults to $1$. A weight of $0$ represents a missing
observation, leaves the message unchanged, and contributes zero evidence.
Other weights temper the density to the power $w$. The update uses noise
$R / w$ and adds
$\tfrac12 \log\lvert 2\pi R / w\rvert - \tfrac{w}{2} \log\lvert 2\pi R\rvert$
to its log evidence. A weight of $1$ never factors $R$, so an exact observation ($R$ singular)
is admitted.

## Failure

A factorization or solve whose input has no unique answer raises a typed failure with the stable code `linalg:singular-system`; no builtin returns a NaN in its place. The failing inputs are:

- `cholesky` and `logdet_pd` at a matrix that is not numerically positive definite;
- `solve`, `inverse`, `slogdet`, and `matrix_power` with a negative exponent, at a singular matrix;
- `triangular_solve` and `cholesky_solve` at a factor with a zero on its diagonal;
- the `_spd` functions at a matrix with an eigenvalue that is not positive;
- `eigh`, `eigvalsh`, `svd` and `svdvals` when their iteration does not converge, and `expm` when it overflows;
- `kalman_update` and `kalman_update_factor` at an innovation covariance $H P H^\top + R$ that is not positive definite, or at a weight other than $0$ and $1$ with $R$ not positive definite, and `rts_step` at a predicted covariance that is not.

On the reference machine the run fails with this code
([`ExecutionFailure`][quivers.qiec.execution.ExecutionFailure], whose `diagnostic.code` holds it). The compiled runtime raises
[`SingularSystem`][quivers.qiec.tensor_kernels.SingularSystem], a
[`KernelAbort`][quivers.qiec.tensor_kernels.KernelAbort] carrying the same code. When a density is evaluated at many positions at once, as batched inference does, the check is made at each position, and only a position whose input fails is refused.

A pure builtin cannot perform the `Abort` effect, so a failure ends the run. A model that should give an input zero probability rather than fail tests the input first, for instance with `eigvalsh(a)` against a threshold under an `observe`.

## Derivatives

Reverse-mode derivatives are those of the batched Torch routines, except for the `_spd` matrix functions. Their derivative is the [Daleckii-Krein formula](https://en.wikipedia.org/wiki/Matrix_function#Fr%C3%A9chet_derivative): with $\tilde g = v^* \, \mathrm{sym}(g) \, v$ the incoming gradient in the eigenbasis, the gradient is $v (L \circ \tilde g) v^*$. Here $L_{ij} = (f(w_i) - f(w_j)) / (w_i - w_j)$, replaced by $f'(w_i)$ where the eigenvalues coincide, so these derivatives are defined at repeated eigenvalues.

The derivative is undefined in these places:

| Builtin | Undefined where |
| --- | --- |
| `eigh` | two eigenvalues coincide: the eigenvectors of a repeated eigenvalue are not unique |
| `svd` | two singular values coincide, or one is zero |
| `qr` | the complete factorization of a matrix with more rows than columns, and dependent columns |
| `pinv`, `lstsq` | a singular value crosses the cut $\mathrm{rtol} \cdot \sigma_1$, where the result jumps |
| `vector_norm` | a zero vector for `ord` at most 1; a tie for the largest entry for `ord="inf"` |
| `matrix_norm`, `cond` | for the spectral and nuclear norms, as for `svd` |
| `matrix_rank` | everywhere: its result is an integer |

A derivative taken through `eigh` or `svd` that depends only on gauge-invariant quantities (eigenvalues, singular values, $v \, \mathrm{diag}(f(w)) \, v^*$) is well defined wherever those quantities are smooth.

## Transpilation

A target renders a builtin only if the target's library computes it exactly, with the same options and outputs. The Python targets pass options and tolerances by keyword, and read a record result field by field from the library's tuple. Stan and Turing call helpers their runtime files define (`qvr_cholesky` and its kin), which convert the arrays the program holds to the library's matrix types and take their operands, then their options, by position: a Boolean option as 1 or 0, `vector_norm`'s order as the number it names, and the order of `matrix_norm` and `cond` and the mode of `qr` as a code on Stan and as the name itself on Turing. A record result is computed field by field on these two targets, one helper per field (`qvr_eigh_values`, `qvr_eigh_vectors`), and each field is bound to a name of its own. PyMC computes the builtins PyTensor has no single function for by composing PyTensor functions in its runtime file (`_qvr_linalg_svd` and its kin). A helper that reads a self-adjoint operand reads its lower triangle, as the builtin does.

Stan computes `qr` and `slogdet` through a Householder factorization that reflects each column as LAPACK's `geqrf` does, so the factors of `qr` have the runtime's signs and `slogdet` reads the sign of the determinant from the reflections and the diagonal of $r$ without forming a product that can overflow. Stan's `svd` with `full=true` completes $u$ and $v$ to orthonormal bases of the whole space from the orthogonal complement of the reduced factors.

Several spellings are exact only on operands without batch axes: PyTensor's `kron`, `diag` and `matrix_power` and its solves, and every Stan and Turing helper. Such a spelling states the rank each operand must have (the bracketed ranks in the table; the Stan and Turing helpers take matrices, vectors for `diag`, `outer` and `vector_norm` and for the right-hand side of the solves and `lstsq`, and numbers for tolerances and exponents), and a call passing an operand of another rank is refused with the rank it passes.

Stan reads an elementwise expression one entry at a time, and Turing broadcasts its calls, so on these two targets every builtin call is computed as the whole value of a binding. A call written inside an expression, or as the operand of another call, is bound to a generated name first (`m_det` for a `det` call inside the binding `m`), inner calls before the calls that read them, and the expression reads the name. On every target, an operand of a function that states its operands' ranks is bound to a name first when it is another builtin call or a field of a record, so its rank is the one its type states. A builtin call written as a distribution's argument is bound to a name on every target (`y_loc` for the `loc` of the site `y`), and the distribution reads the name.

The singular vectors of `svd` and the eigenvectors of `eigh` are fixed only up to sign (up to a unit phase for complex input), and each library fixes them its own way, so these fields of a transpiled call may differ from the reference machine's column by column in sign while the decomposition they represent is the same.

| Builtin | Pyro | NumPyro | Edward2 | PyMC | Stan | Turing |
| --- | --- | --- | --- | --- | --- | --- |
| `adjoint` | `torch.adjoint` |  | `tf.linalg.adjoint` | `_qvr_linalg_adjoint` | `qvr_adjoint` | `qvr_adjoint` |
| `transpose` |  | `jnp.matrix_transpose` | `tf.linalg.matrix_transpose` | `pt.matrix_transpose` | `qvr_transpose` | `qvr_transpose` |
| `diag` | `torch.diag_embed` |  | `tf.linalg.diag` | `pt.diag` (1) | `qvr_diag` | `qvr_diag` |
| `diagonal` |  |  | `tf.linalg.diag_part` | `pt.diagonal` | `qvr_diagonal` | `qvr_diagonal` |
| `trace` |  |  | `tf.linalg.trace` | `pt.trace` | `qvr_trace` | `qvr_trace` |
| `outer` |  |  |  | `_qvr_linalg_outer` | `qvr_outer` | `qvr_outer` |
| `kron` |  |  |  | `pt.linalg.kron` (2, 2) | `qvr_kron` | `qvr_kron` |
| `cholesky` | `torch.linalg.cholesky` | `jnp.linalg.cholesky` | `tf.linalg.cholesky` | `pt.linalg.cholesky` | `qvr_cholesky` | `qvr_cholesky` |
| `solve` | `torch.linalg.solve` |  |  | `pt.linalg.solve` (2, any) | `qvr_solve` | `qvr_solve` |
| `triangular_solve` |  |  |  | `pt.linalg.solve_triangular` (2, any) | `qvr_triangular_solve` | `qvr_triangular_solve` |
| `cholesky_solve` |  |  |  | `_qvr_linalg_cholesky_solve` | `qvr_cholesky_solve` | `qvr_cholesky_solve` |
| `inverse` | `torch.linalg.inv` | `jnp.linalg.inv` | `tf.linalg.inv` | `pt.linalg.inv` | `qvr_inverse` | `qvr_inverse` |
| `det` | `torch.linalg.det` | `jnp.linalg.det` | `tf.linalg.det` | `pt.linalg.det` | `qvr_det` | `qvr_det` |
| `logdet_pd` | `torch.logdet` |  | `tf.linalg.logdet` | `_qvr_linalg_logdet_pd` | `qvr_logdet_pd` | `qvr_logdet_pd` |
| `eigvalsh` | `torch.linalg.eigvalsh` | `jnp.linalg.eigvalsh` | `tf.linalg.eigvalsh` | `pt.linalg.eigvalsh` | `qvr_eigvalsh` | `qvr_eigvalsh` |
| `svdvals` | `torch.linalg.svdvals` | `jnp.linalg.svdvals` |  | `pt.linalg.svd` | `qvr_svdvals` | `qvr_svdvals` |
| `expm` | `torch.linalg.matrix_exp` | `jax.scipy.linalg.expm` | `tf.linalg.expm` | `pt.linalg.expm` | `qvr_expm` | `qvr_expm` |
| `logm_spd` |  |  |  | `_qvr_linalg_logm_spd` | `qvr_logm_spd` | `qvr_logm_spd` |
| `sqrtm_spd` |  |  |  | `_qvr_linalg_sqrtm_spd` | `qvr_sqrtm_spd` | `qvr_sqrtm_spd` |
| `powm_spd` |  |  |  | `_qvr_linalg_powm_spd` | `qvr_powm_spd` | `qvr_powm_spd` |
| `slogdet` | `torch.linalg.slogdet` | `jnp.linalg.slogdet` | `tf.linalg.slogdet` | `pt.linalg.slogdet` | `qvr_slogdet_*` | `qvr_slogdet_*` |
| `eigh` | `torch.linalg.eigh` | `jnp.linalg.eigh` | `tf.linalg.eigh` | `pt.linalg.eigh` | `qvr_eigh_*` | `qvr_eigh_*` |
| `svd` |  |  |  | `_qvr_linalg_svd` | `qvr_svd_*` | `qvr_svd_*` |
| `qr` | `torch.linalg.qr` | `jnp.linalg.qr` |  | `pt.linalg.qr` | `qvr_qr_*` | `qvr_qr_*` |
| `pinv` | `torch.linalg.pinv` | `jnp.linalg.pinv` |  | `_qvr_linalg_pinv` | `qvr_pinv` | `qvr_pinv` |
| `lstsq` |  |  |  | `_qvr_linalg_lstsq` | `qvr_lstsq` | `qvr_lstsq` |
| `matrix_rank` | `torch.linalg.matrix_rank` |  |  | `_qvr_linalg_matrix_rank` | `qvr_matrix_rank` | `qvr_matrix_rank` |
| `matrix_power` | `torch.linalg.matrix_power` | `jnp.linalg.matrix_power` |  | `pt.linalg.matrix_power` (2) | `qvr_matrix_power` | `qvr_matrix_power` |
| `vector_norm` |  |  |  | `_qvr_linalg_vector_norm` | `qvr_vector_norm` | `qvr_vector_norm` |
| `matrix_norm` |  |  |  | `_qvr_linalg_matrix_norm` | `qvr_matrix_norm` | `qvr_matrix_norm` |
| `cond` |  |  |  | `_qvr_linalg_cond` | `qvr_cond` | `qvr_cond` |

PyMC refuses every builtin on complex operands, since PyTensor's gradients do not pass through complex values. Stan holds complex tables. Its structural helpers take them, and so do the helpers it computes through its complex Hermitian eigendecomposition and singular value decomposition: `eigh`, `eigvalsh`, `logdet_pd`, `logm_spd`, `sqrtm_spd`, `powm_spd`, `svd`, `svdvals`, `pinv`, `lstsq`, `matrix_rank` and the norms. Stan computes LU and Cholesky factorizations, triangular division, QR, the matrix exponential and powers on real matrices only, so on Stan a complex operand of `solve`, `triangular_solve`, `cholesky_solve`, `cholesky`, `inverse`, `det`, `slogdet`, `qr`, `expm`, `matrix_power` or `cond` is refused, and the refusal reports the kernel and the operand. Turing's helpers are generic over the field. A blank cell in the Pyro, NumPyro and Edward2 columns is a builtin that target refuses by name, quoting the kernel's declaration that it declares no spelling.

The table covers builtins in a program's `let` steps. A computation (`define`) that applies one of these builtins runs on a target's QIEC runtime, and no runtime implements them, so every target refuses such a computation with the kind `qiec:capability:tensor-kernel:<computation>`.

A transpiled program fails the way its target library fails. JAX's factorizations return NaN for an input they cannot factor, so a NumPyro density at such an input is NaN rather than a failure.

## Extending the catalogue

A builtin of this kind is one [`TensorKernelSpec`][quivers.qiec.tensor_kernels.TensorKernelSpec] in a catalogue module under `quivers.qiec.kernels`. The checker, the reference machine, the compiled runtime, serialization, substitution and transpilation all read the registry ([`TENSOR_KERNELS`][quivers.qiec.kernels.TENSOR_KERNELS]), so no other part of the compiler refers to a kernel by name.
