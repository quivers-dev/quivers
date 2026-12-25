# Pushforwards and bijectors

`Transformed(base=d, transforms=b)` is the law of $f(X)$ for $X \sim d$, where $f$ is the
[bijection](https://en.wikipedia.org/wiki/Bijection) `b` names. The law is the
[pushforward measure](https://en.wikipedia.org/wiki/Pushforward_measure) $f_{*}d$. `Pushforward`
is another spelling of the same family, with `bijector` in place of `transforms`. A sample or
observe step draws from the pushforward as from any family, a `define` body can build one, and
a pushforward can sit inside another construction such as a mixture component or a restriction.

## Change of variables

For a base law with density $p_X$ and a differentiable bijection $f$ with differentiable inverse,
the [change of variables formula](https://en.wikipedia.org/wiki/Probability_density_function#Function_of_random_variables_and_change_of_variables_in_the_probability_density_function)
gives the density of $Y = f(X)$:

$$
\log p_Y(y) = \log p_X\bigl(f^{-1}(y)\bigr) + \log \left| \det J_{f^{-1}}(y) \right|,
$$

where $J_{f^{-1}}$ is the [Jacobian matrix](https://en.wikipedia.org/wiki/Jacobian_matrix_and_determinant)
of the inverse. A bijection acting entrywise has a diagonal Jacobian, so the log determinant is
the sum of $\log |(f^{-1})'(y_i)|$ over the entries. A bijection acting jointly on the last axis,
such as a linear map, has a full Jacobian over that axis. A bijection onto the
[simplex](https://en.wikipedia.org/wiki/Simplex) returns one coordinate more than it takes, and
its density is over the chart that drops the last coordinate.

A chain `[b1, b2, ..., bn]` applies `b1` first and `bn` last, so it denotes
$f = f_n \circ \cdots \circ f_1$. Its inverse undoes the links in the reverse order, and the
log determinants add along the way:

$$
\log \left| \det J_{f^{-1}}(y) \right|
= \sum_{k=1}^{n} \log \left| \det J_{f_k^{-1}}(y_k) \right|,
\qquad y_n = y,\; y_{k-1} = f_k^{-1}(y_k).
$$

An atom of the base law, such as the point mass of a mixture component, moves to its image
under $f$ and keeps its mass, with no Jacobian term.

## Naming bijectors

A link is a bijector's name, such as `Exp`, or its application to parameters, such as
`Affine(loc=t0, scale=2.0)`. Parameters are given by name or in the order the bijector declares
them. A parameter may be a literal, a data input, a sampled value, or a value computed with
`let`, so the map can depend on the run.

<!-- compile: qiec -->
```qvr
object Row : FinSet 3

object Values : Real 1

program shifted_wald(y : Real[Fin Row], t0 : Real) : Row -> Values
    let mu <- sample HalfNormal(scale=1.0)
    observe y : Row <- Transformed(base=InverseGaussian(mu=mu, shape=2.5), transforms=Affine(loc=t0, scale=1.0))
    return mu

program shifted_lognormal(y : Real[Fin Row], x : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Transformed(base=Normal(loc=mu, scale=0.5), transforms=[Exp, Affine(loc=x, scale=2.0)])
    return mu

export shifted_wald
export shifted_lognormal
```

`shifted_wald` scores each response time as a [Wald](https://en.wikipedia.org/wiki/Inverse_Gaussian_distribution)
time shifted by a non-decision time `t0`, so its density at $y$ is the inverse Gaussian density at
$y - t_0$. In `shifted_lognormal`, the location `x` has one entry per row of the observation's
plate: row $i$ is pushed through $u \mapsto 2e^{u} + x_i$, exactly as a family parameter over the
plate is read at its row.

The checker types each link as a `Bijection[Real](domain, codomain)` between value shapes. The
first link's domain is the shape of one value of the base law, and each later link's domain is the
codomain of the link before it. A chain that does not fit, a name that no bijector registers, a
missing or unknown parameter, and a base law over a carrier other than `Real` are refused when the
module is checked, with code `qiec-program` in a program and `qiec-distribution` in a `define`
body.

## Registered bijectors

| Bijector | Parameters | Maps | Acts on |
| --- | --- | --- | --- |
| `Identity` | | reals to reals | entries |
| `Exp` | | reals to positive reals | entries |
| `Log` | | positive reals to reals | entries |
| `Sigmoid` | | reals to $(0, 1)$ | entries |
| `Logit` | | $(0, 1)$ to reals | entries |
| `Softplus` | | reals to positive reals | entries |
| `Affine` | `loc` real, `scale` positive | $x \mapsto \mathrm{loc} + \mathrm{scale} \cdot x$ | entries |
| `StickBreaking` | | $\mathbb{R}^{K-1}$ to the $K$-simplex | the last axis |
| `Linear` | `weight` square matrix | $x \mapsto W x$ | the last axis |
| `LowerTriangular` | `weight` square matrix | $x \mapsto \mathrm{tril}(W) x$ | the last axis |
| `UpperTriangular` | `weight` square matrix | $x \mapsto \mathrm{triu}(W) x$ | the last axis |
| `CholeskyAffine` | `loc` vector, `scale_tril` Cholesky factor | $x \mapsto \mathrm{loc} + L x$ | the last axis |

`Linear` computes its log determinant with a
[log-determinant](https://en.wikipedia.org/wiki/Determinant) of $W$ and its inverse by solving a
linear system. The triangular maps read only the stated triangle, so the log determinant is the
sum of $\log |W_{ii}|$ and the inverse is a triangular solve. An entrywise parameter of rank zero
may carry leading axes, which broadcast against the values mapped.

The registry is open. A subclass of [`Bijector`][quivers.continuous.bijectors.Bijector] that
declares a [`BijectorContract`][quivers.qiec.bijectors.BijectorContract] as its `contract` class
attribute is registered under the contract's name when the class is defined, and programs may
then name it. The contract gives the parameters with their constraints and ranks, the domain and
codomain supports, and how many trailing axes the map acts on jointly. A bijector that changes the
shape of the values it maps overrides
[`codomain_shape`][quivers.continuous.bijectors.Bijector.codomain_shape]. Every registered
bijector is checked against automatic differentiation: its inverse must undo its forward map, and
both log determinants must equal those computed from the Jacobian of the forward map.

## Recorded events and restrictions

An observation of a pushforward accepts the [recorded-event options](probabilistic-programs.md#recorded-events)
`cens`, `cens_upper`, `trunc_lower`, and `trunc_upper`. A censored row scores the probability the
pushforward gives its interval. For an increasing scalar map, that is the base law's probability
of the interval's preimage,

$$
P\bigl(f(X) \in (a, b]\bigr) = P\bigl(X \in (f^{-1}(a), f^{-1}(b)]\bigr),
$$

which the compiled runtime computes from the base law's distribution function. The reference
runtime integrates the pushforward's density over the interval. `Restrict` and `Truncated` of a
pushforward compute their normalizing mass the same way.

## Runtimes and targets

The reference runtime and the compiled runtime both score and sample pushforwards, including
chains whose parameters are read per plate row. The reference runtime computes each link from the
registered bijector at host numbers. The compiled runtime builds the bijector from the registry
when the step runs, so a parameter that depends on a sampled value keeps its gradient.

External transpilation targets refuse a pushforward observation with
`nested-distribution-arg:Transformed:<site>`; the
[measured support matrix](../../transpile-support.md) records the refusal.
