# Proximal MAP

[`ProximalMAP`][quivers.inference.proximal_map.ProximalMAP] finds the
posterior mode of a program whose log joint is not differentiable everywhere,
such as a [lasso](https://en.wikipedia.org/wiki/Lasso_(statistics)) under a
Laplace prior or a mixed-norm source estimate under a group Laplace prior,
and returns it with exact zeros. Gradient-based mode finding
([`ModeMethod`][quivers.modeling.methods.ModeMethod]) cannot do this: at a
kink of the objective it oscillates around zero and never lands on it.

## The split objective

Write the negative log joint over the latents $\theta$ as

$$
F(\theta) = f(\theta) + \sum_{k} g_k(\theta_{s_k}),
$$

where each $g_k$ is the negative log density of one latent site $s_k$ whose
family declares a
[proximal operator](https://en.wikipedia.org/wiki/Proximal_operator)

$$
\operatorname{prox}_{t g}(v) = \arg\min_{u} \; g(u) + \tfrac{1}{2t}\lVert u - v\rVert^2,
$$

and $f$ is everything else, which must be differentiable. A family's
declaration
([`ProximalDeclaration`][quivers.inference.proximal.ProximalDeclaration])
states its operator and the parameters its density is not differentiable in,
in the way a family declares its support. The declared operators are:

| Family | $g$ up to a constant | $\operatorname{prox}_{tg}(v)$ |
| --- | --- | --- |
| `Laplace(loc, scale)` | $\lVert u - \mu\rVert_1 / b$ | soft thresholding at $t/b$ around $\mu$ |
| `GroupLaplace(loc, scale)` | $\lVert u - \mu\rVert_2 / b$ per group | group soft thresholding: $(1 - \tfrac{t/b}{\lVert v-\mu\rVert_2})_+ (v - \mu) + \mu$ |
| `Exponential(rate)` | $\lambda u + \iota_{u \ge 0}$ | $\max(v - t\lambda, 0)$ |
| `HalfNormal`, `HalfCauchy` | smooth part plus $\iota_{u\ge 0}$ | projection onto $[0, \infty)$ |
| `Uniform(low, high)`, `TruncatedNormal` | $\iota_{[a,b]}$ (plus the smooth part) | projection onto the interval |
| `Restrict` of a scalar family to a closed interval | the base's $g$ plus $\iota_{[a,b]}$ | the base's operator, then the projection |

Here $\iota_C$ is the
[indicator](https://en.wikipedia.org/wiki/Characteristic_function_(convex_analysis))
of the set $C$. An
[elastic net](https://en.wikipedia.org/wiki/Elastic_net_regularization)
needs no operator of its own: a Laplace prior supplies the $\ell_1$ term,
and a Gaussian pseudo-observation of the weights at zero supplies the
$\ell_2^2$ term, which belongs to $f$. Smooth latents that are not
proximal sites are optimized in their unconstrained coordinates, without
the change-of-variables Jacobian, so the estimate is the mode of the
posterior density over the constrained values.

## Accelerated proximal gradient

When every proximal term's parameters are constants or data, the estimator
runs an accelerated proximal gradient method: the
[FISTA](https://doi.org/10.1137/080716542) family [@beck2009fast], in the
Auslender and Teboulle form that TFOCS uses
[@auslender2006interior; @becker2011templates]. Each iteration takes a step
$1/L$ with

$$
\theta^{+} = \operatorname{prox}_{g/L}\!\left(y - \tfrac{1}{L}\nabla f(y)\right),
$$

backtracking $L$ upward until the quadratic upper bound
$f(\theta^+) \le f(y) + \langle \nabla f(y), \theta^+ - y\rangle + \tfrac{L}{2}\lVert\theta^+ - y\rVert^2$
holds, up to a few machine epsilons of the precision the log joint is
computed in. Without that slack, rounding near the minimizer rejects every
step and inflates $L$ without bound. Unless `lipschitz` gives a starting
value, $L$ starts at the curvature of $f$ along a first unit step, a lower
bound of its Lipschitz constant, and only grows from there: an estimate that
also shrank between momentum steps would keep the iterate from settling.
The momentum restarts when the step turns against the generalized gradient,
$(y - \theta^+)^\top(\theta^+ - \theta) > 0$ [@odonoghue2015adaptive], which
restores linear convergence on strongly convex problems.

The iteration stops when the relative change of the iterate falls below the
tolerance, floored at four machine epsilons of the working precision, or
when the iteration budget runs out. Either way the last step is a plain
proximal gradient step, so the returned estimate is in the range of the
operators and its zeros are exact. The norm of the gradient mapping
$L\lVert\theta - \operatorname{prox}_{g/L}(\theta - \nabla f(\theta)/L)\rVert$
is reported as a first-order optimality measure; it is zero exactly at a
minimizer of a convex $F$.

## Alternating minimization

A proximal term whose parameters are themselves latents, such as a Laplace
prior whose scale has a prior, couples the operator to the smooth part. The
estimator then alternates between the blocks by
[PALM](https://doi.org/10.1007/s10107-013-0701-9) [@bolte2014proximal]: a
proximal gradient step on the proximal sites at the current parameters,
then a gradient step on the remaining latents, each with its own
backtracked step, whose estimate `relax` shrinks before each step so that
the step can grow again. PALM converges to a critical point of $F$, not
necessarily a global minimum, since the joint objective is no longer convex.

## Refusals

The estimator refuses, with a code on
[`ProximalRefusal`][quivers.inference.proximal_map.ProximalRefusal], every
program it cannot split soundly:

| Code | Condition |
| --- | --- |
| `proximal-nonsmooth-likelihood` | an observed site's family is non-differentiable in a parameter that depends on the latents (a least absolute deviations likelihood) |
| `proximal-unsupported` | a latent's family is non-differentiable and declares no operator (`AsymmetricLaplace`), or its declaration refuses the given parameters (a `Restrict` of a vector family, or to a half-open interval) |
| `proximal-dependent-parameter` | a non-differentiable parameter of a proximal term (a Laplace location) depends on the latents |
| `proximal-composite` | one latent carries two non-smooth terms, whose sum has no declared operator |
| `proximal-unknown-family` | a site is not drawn from a tensor law with a native distribution, so whether its density is smooth cannot be read |
| `proximal-layout` | an operator does not preserve the shape of a proximal site's value, because the law's parameters do not match it |

## Example

<!-- python: run -->
```python
import torch
from quivers.inference.proximal_map import ProximalMAP
from quivers.modeling import Model, ProximalMAPMethod

source = """object Row : FinSet _
object Feat : FinSet _
object Out : Real 1
program lasso(y : Real[Fin Row], X : Real[Fin Row, Fin Feat]) : Row -> Out
    let w : Feat <- sample Laplace(loc=0.0, scale=0.5)
    let mean = matmul(X, w)
    observe y : Row <- Normal(loc=mean, scale=1.0)
    return y
export lasso
"""
generator = torch.Generator().manual_seed(0)
X = torch.randn(40, 8, generator=generator)
truth = torch.tensor([2.0, 0.0, 0.0, -1.5, 0.0, 0.0, 0.75, 0.0])
y = X @ truth + 0.3 * torch.randn(40, generator=generator)
fitted = Model(source).fit(
    {"y": y, "X": X}, method=ProximalMAPMethod(estimator=ProximalMAP())
)
estimate = fitted.posterior
assert estimate.zeros["w"] >= 2
assert estimate.stopped_by == "tolerance"
```

In an experiment the method is `infer proximal_map(...)`, with options
`iterations`, `tolerance`, `lipschitz` (the initial $L$; the curvature
estimate when absent) and `restart`.

Cost per iteration: one evaluation of $f$ and its gradient per backtracking
trial, plus the operators, which are linear in the size of the proximal
sites. On a mixed-norm source estimate [@gramfort2012mixed] with $M$
sensors, $S$ sources and $T$ times, the gradient is two dense products,
$O(MST)$. At 306 sensors, 8196 sources and 100 times the estimator solves
the problem in about as much time as a direct PyTorch FISTA at the exact
Lipschitz constant, with fewer iterations; the parity suite
(`tests/benchmarks/parity/test_proximal.py`) pins that ratio.

::: quivers.inference.proximal

::: quivers.inference.proximal_map
