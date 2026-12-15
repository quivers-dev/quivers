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

Write `F` for the scalar field of the entries. Every rule is stated over `F`; the field is `Real` today, and the rules are written so that extending them to complex matrices does not change their statements. A result that is real for every field (the eigenvalues of a [self-adjoint](https://en.wikipedia.org/wiki/Self-adjoint_operator) matrix, singular values, norms, log absolute determinants) is typed `Real`.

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

## Failure

A factorization or solve whose input has no unique answer raises a typed failure with the stable code `linalg:singular-system`; no builtin returns a NaN in its place. The failing inputs are:

- `cholesky` and `logdet_pd` at a matrix that is not numerically positive definite;
- `solve`, `inverse`, `slogdet`, and `matrix_power` with a negative exponent, at a singular matrix;
- `triangular_solve` and `cholesky_solve` at a factor with a zero on its diagonal;
- the `_spd` functions at a matrix with an eigenvalue that is not positive;
- `eigh`, `eigvalsh`, `svd` and `svdvals` when their iteration does not converge, and `expm` when it overflows.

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

A target renders a builtin only if the target's library computes it exactly on batched operands, with the same options and outputs. Options and tolerances are passed by keyword, and a record result is read field by field from the library's tuple; only the Python targets render keyword calls and tuple results. `svd` is not spelled because the libraries return $v^*$ where the builtin returns $v$. `lstsq` is not spelled because their solvers are not the pseudo-inverse's minimum-norm solution at a cut. The norms are not spelled because the libraries do not take `ord` as a string, and the triangular and Cholesky solves because the libraries take no vector right-hand side. Every target without a spelling refuses a builtin by name, quoting the kernel's declaration.

| Builtin | Pyro | NumPyro | Edward2 |
| --- | --- | --- | --- |
| `adjoint` | `torch.adjoint` | | `tf.linalg.adjoint` |
| `transpose` | | `jnp.matrix_transpose` | `tf.linalg.matrix_transpose` |
| `diag` | `torch.diag_embed` | | `tf.linalg.diag` |
| `diagonal` | | | `tf.linalg.diag_part` |
| `trace` | | | `tf.linalg.trace` |
| `cholesky` | `torch.linalg.cholesky` | `jnp.linalg.cholesky` | `tf.linalg.cholesky` |
| `solve` | `torch.linalg.solve` | | |
| `inverse` | `torch.linalg.inv` | `jnp.linalg.inv` | `tf.linalg.inv` |
| `det` | `torch.linalg.det` | `jnp.linalg.det` | `tf.linalg.det` |
| `logdet_pd` | `torch.logdet` | | `tf.linalg.logdet` |
| `eigvalsh` | `torch.linalg.eigvalsh` | `jnp.linalg.eigvalsh` | `tf.linalg.eigvalsh` |
| `svdvals` | `torch.linalg.svdvals` | `jnp.linalg.svdvals` | |
| `expm` | `torch.linalg.matrix_exp` | `jax.scipy.linalg.expm` | `tf.linalg.expm` |
| `slogdet` | `torch.linalg.slogdet` | `jnp.linalg.slogdet` | `tf.linalg.slogdet` |
| `eigh` | `torch.linalg.eigh` | `jnp.linalg.eigh` | `tf.linalg.eigh` |
| `qr` | `torch.linalg.qr` | `jnp.linalg.qr` | |
| `pinv` | `torch.linalg.pinv` | `jnp.linalg.pinv` | |
| `matrix_rank` | `torch.linalg.matrix_rank` | | |
| `matrix_power` | `torch.linalg.matrix_power` | `jnp.linalg.matrix_power` | |

The table covers builtins in a program's `let` steps. A computation (`define`) that applies one of these builtins runs on a target's QIEC runtime, and no runtime implements them, so every target refuses such a computation with the kind `qiec:capability:tensor-kernel:<computation>`.

A transpiled program fails the way its target library fails. JAX's factorizations return NaN for an input they cannot factor, so a NumPyro density at such an input is NaN rather than a failure.

## Extending the catalogue

A builtin of this kind is one [`TensorKernelSpec`][quivers.qiec.tensor_kernels.TensorKernelSpec] in a catalogue module under `quivers.qiec.kernels`. The checker, the reference machine, the compiled runtime, serialization, substitution and transpilation all read the registry ([`TENSOR_KERNELS`][quivers.qiec.kernels.TENSOR_KERNELS]), so no other part of the compiler names a kernel.
