# Complex numbers

`Complex` is a scalar type beside `Bool`, `Int` and `Real`. Its values are the [complex numbers](https://en.wikipedia.org/wiki/Complex_number) $z = x + i y$ with $x, y$ real, and `Complex[...]` is a tensor of them over the same finite axes any scalar type takes. The reference machine holds a `Complex` value as a Python `complex` (or a `complex128` tensor), and the compiled runtime holds it as a `complex128` tensor, or `complex64` when its real parts are `float32`.

<!-- compile: qiec -->
```qvr
define spiral(r : Real[Fin 4], t : Real[Fin 4]) : Complex !{} =
    let z = polar(r, t)
    return sum(z * conj(z)) + exp(complex(0.0, 3.14159)) / 2
```

## Constructors and parts

| Builtin | Type | Value |
| --- | --- | --- |
| `complex(x, y)` | `Real, Real -> Complex` | $x + i y$ |
| `polar(r, t)` | `Real, Real -> Complex` | $r e^{i t}$, for $r \ge 0$ |
| `cis(t)` | `Real -> Complex` | $e^{i t} = \cos t + i \sin t$ |
| `re(z)` | `Complex -> Real` | $\operatorname{Re} z$ |
| `im(z)` | `Complex -> Real` | $\operatorname{Im} z$ |
| `conj(z)` | `Complex -> Complex` | the [complex conjugate](https://en.wikipedia.org/wiki/Complex_conjugate) $\bar z = x - i y$ |
| `abs(z)` | `Complex -> Real` | the modulus $\lvert z \rvert$ |
| `arg(z)` | `Complex -> Real` | the principal argument, in $(-\pi, \pi]$ |

Each builtin applies entrywise to tensors, so `complex(x, y)` with `x, y : Real[Fin 3]` is a `Complex[Fin 3]`. The imaginary unit is `complex(0.0, 1.0)`. `polar` refuses a negative modulus at run time.

## Promotion

The numeric types are ordered `Int < Real < Complex`. An arithmetic operator, an elementwise builtin or `matmul` that receives operands of two numeric types converts the lower one to the higher, as an integer $n$ becomes the real $n$ and a real $x$ becomes the complex $x + 0i$. A function whose declared result is `Real` cannot return a `Complex`, and no conversion runs downward: `re`, `im`, `abs` and `arg` are the ways from `Complex` to `Real`.

```qvr
define promote(n : Int, x : Real, z : Complex) : Complex !{} =
    return n + x * z - n / z
```

## Arithmetic and functions

`+`, `-`, `*`, `/`, unary `-`, `pow` and `square`, `==` and `!=`, and `select` take `Complex` operands. The analytic functions `exp`, `log`, `sqrt`, `reciprocal`, `sin`, `cos`, `tan`, `sinh`, `cosh` and `tanh` take them on their principal branches, with branch cuts along the negative real axis for `log`, `sqrt` and a non-integer `pow`. Division and `reciprocal` by zero, and zero raised to a power with negative real part, abort with a code naming the primitive.

The complex numbers have no ordering compatible with their arithmetic, so `<`, `<=`, `>`, `>=`, `min`, `max`, `amin`, `amax`, the sorting builtins and the functions defined only on the real line (`sigmoid`, `log1p`, `erf`, `lgamma` and the like) refuse a `Complex` operand when the module is checked. `sum`, `mean` and `prod` reduce complex tensors.

An exact run ([`NumberDomain.exact`][quivers.qiec.numbers.NumberDomain.exact]) computes over the rationals, which contain no square root of $-1$, so it refuses complex arithmetic with [`InexactOperation`][quivers.core.exact.InexactOperation].

## Derivatives

The compiled runtime differentiates complex computations by [Wirtinger calculus](https://en.wikipedia.org/wiki/Wirtinger_derivatives), as PyTorch does: the gradient of a real loss $L$ with respect to $z$ is $\partial L / \partial \bar z$ (conjugated by PyTorch's convention), which for a real input is the ordinary gradient. A program whose log density is real may thus take a complex intermediate between two real quantities and differentiate through it. `abs` has no derivative at zero and `arg` none at zero or across the negative real axis.

## Linear algebra over the complex field

Every [dense linear-algebra builtin](linear-algebra.md) is stated over a scalar field `F`, and `F` may be `Complex`. `matmul` contracts complex matrices and promotes a `Real` operand beside a `Complex` one. The other builtins take operands of one field and refuse a mixed call with `kernel:<name>:field`; `complex(a, 0.0 * a)` converts a real operand. `adjoint` is the conjugate transpose $a^*$. `cholesky`, `cholesky_solve`, `eigh`, `eigvalsh` and `logdet_pd` read a [Hermitian](https://en.wikipedia.org/wiki/Hermitian_matrix) matrix, and the eigenvalues of `eigh` and the singular values of `svd` are `Real`.

```qvr
define gram(a : Complex[Fin 3, Fin 2]) : Real[Fin 2] !{} =
    return eigvalsh(matmul(adjoint(a), a))
```

## Complex distribution families

Two families draw complex values. Their densities are with respect to Lebesgue measure on the real coordinates: $(\operatorname{Re} z, \operatorname{Im} z)$ for a vector, and the diagonal with the real and imaginary parts of the strict lower triangle for a Hermitian matrix.

`ComplexNormal(loc, covariance_matrix)` (or `scale_tril` for a lower factor $L$ with $\Gamma = L L^*$) is the circularly symmetric [complex normal](https://en.wikipedia.org/wiki/Complex_normal_distribution) on $\mathbb{C}^n$ with mean $\mu$ and covariance $\Gamma = \mathrm{E}[(z - \mu)(z - \mu)^*]$:

$$
\log p(z) = -n \log \pi - \log \det \Gamma - (z - \mu)^* \Gamma^{-1} (z - \mu).
$$

Given `pseudo_covariance` $C = \mathrm{E}[(z - \mu)(z - \mu)^\top]$ as well, it is the general complex normal, the real normal of $(\operatorname{Re} z, \operatorname{Im} z)$ with covariance

$$
\Sigma = \frac{1}{2}
\begin{pmatrix}
\operatorname{Re}(\Gamma + C) & \operatorname{Im}(C - \Gamma) \\
\operatorname{Im}(\Gamma + C) & \operatorname{Re}(\Gamma - C)
\end{pmatrix},
$$

and a pseudo-covariance that leaves $\Sigma$ indefinite is refused.

`ComplexWishart(df, covariance_matrix)` (or `scale_tril`) is the complex [Wishart](https://en.wikipedia.org/wiki/Complex_Wishart_distribution) law of $\sum_{k=1}^{\nu} z_k z_k^*$ for independent circular draws $z_k$ with covariance $\Sigma$, extended to real $\nu > p - 1$. On $p \times p$ Hermitian positive-definite matrices its density is Goodman's,

$$
\log p(W) = (\nu - p) \log \det W - \operatorname{tr}(\Sigma^{-1} W) - \nu \log \det \Sigma - \log \tilde\Gamma_p(\nu),
\qquad
\tilde\Gamma_p(\nu) = \pi^{p(p-1)/2} \prod_{k=1}^{p} \Gamma(\nu - k + 1),
$$

which for $p = 1$ is the gamma law with shape $\nu$ and scale $\sigma^2$. Draws use the complex Bartlett decomposition $W = L A A^* L^*$, with $A$ lower triangular, $\lvert A_{kk} \rvert^2 \sim \mathrm{Gamma}(\nu - k + 1, 1)$ and standard circular normal entries below the diagonal.

Both families take a `Real` argument wherever they take a `Complex` one (a real symmetric positive-definite matrix is Hermitian), and both draw by reparameterization. A complex Wishart draw lands on the [`HermitianCovariance`][quivers.continuous.spaces.HermitianCovariance] space.

```qvr
object Dim : FinSet 2
object One : FinSet 1

program spectral(mu : Complex[Fin Dim]) : One -> One
    let z <- sample ComplexNormal(loc=mu, covariance_matrix=[[2.0, 0.5], [0.5, 1.0]]) [over=Dim]
    return z

export spectral
```

The torch classes are [`ComplexNormal`][quivers.continuous.families.ComplexNormal] and [`ComplexWishart`][quivers.continuous.families.ComplexWishart].

## Transpilation

No transpile target declares complex numbers, so a module that computes with `Complex` values, or draws from a complex family, is refused for every target with a capability refusal that names the construct.
