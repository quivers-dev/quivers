# Declared distributions and bijectors

A `distribution` declaration gives a [family of distributions](https://en.wikipedia.org/wiki/Parametric_family)
in QVR itself: its parameters, the type of its values, and the computations that score and draw
them. A declared family is used as a registered one is. A sample or observe step draws from it,
a `define` body builds one, and it can sit inside another construction, such as the base of a
censored observation. Its name is exported with the module and may appear in signatures.

<!-- compile: qiec -->
```qvr
instance random : Random

distribution Shifted(loc : Real, scale : Real) [scale=positive] : Real
    define log_density(y : Real) : Real !{} =
        let z = (y - loc) / scale
        return -0.5 * z * z - log(scale) - 0.9189385332046727
    define log_cdf(y : Real) : Real !{} =
        return log_ndtr((y - loc) / scale)
    define log_ccdf(y : Real) : Real !{} =
        return log_ndtr((loc - y) / scale)
    define sample() : Real !{random} =
        let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=1.0))
        return loc + scale * e

object Row : FinSet 3

object Values : Real 1

program fit(y : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Shifted(loc=mu, scale=2.0)
    return mu
```

## The declaration

`distribution NAME[binders](parameters) [options] : TYPE` is followed by an indented block of
`define` members. The binders are static, as a computation's are: `[n : Nat]` gives an extent
that parameter and value types may use. The parameters are named and typed, and their order is
the order a positional application supplies them in. The options give each parameter a
constraint (`scale=positive`) and the family a support (`support=nonnegative_integer`). A
parameter without a constraint option takes the whole carrier of its type, and a family without
a `support` option the whole carrier of its value type: the reals for `Real`, the integers for
`Int`, the Booleans for `Bool`. A parameter declared `Int` thus takes an integer argument, such
as the index of a state. `TYPE` is the type of one value.

A parameter can also be a record. For instance, a signature can declare
`family Params : Type` and `distribution Flip(p : Params) [support=nonnegative_integer] : Int`.
An implementation can take `Params` to be `{bias : Real}`. The declaration checks the
fields of `Flip(p={bias = 0.25})` against that type. A scalar constraint such as
`p=positive` cannot constrain an entire record. When checking this family from
Python, pass `{"p": {"bias": 0.25}}` to `check_declared_family`.

A law used as a value takes the same static arguments as a law used at a sample or
observation site. For instance, `Flip[2](p={bias = 0.25})` fixes `n` if the declaration
begins with `distribution Flip[n : Nat](p : Params)`.

Each member is a computation that takes the declaration's binders and parameters before its own
parameters, and the module holds it as `NAME.member`:

| Member | Own parameters | Result | Row | Required |
| --- | --- | --- | --- | --- |
| `log_density` | the value | `Real` | `!{}` | yes |
| `sample` | none | the value type | `!{random}` | no |
| `log_cdf` | the value | `Real` | `!{}` | no |
| `log_ccdf` | the value | `Real` | `!{}` | no |
| `quantile` | a probability | the value type | `!{}` | no |
| `mean`, `variance` | none | reals of the value's shape | `!{}` | no |

`log_density` is the log density of a continuous family, or the log
[mass function](https://en.wikipedia.org/wiki/Probability_mass_function) of a discrete one.
`log_cdf` is $\log P(X \le y)$ and `log_ccdf` is $\log P(X > y)$. A declaration may give the
tails together or not at all. A declaration without `sample` gives a family that can be
observed and scored but not drawn from: a draw from it is refused when it runs, and the refusal reports the
missing member.

### A waiting time that may be infinite

Suppose a clock rings after an exponential wait with probability $1-p$ and never
rings with probability $p$. The probability of observing a finite wait in a small
interval around $t$ depends on the density $(1-p)r\exp(-rt)$. The probability of
observing that the clock never rings is $p$.

```qvr
distribution Escaping(rate : Real, escape : Real) [rate=positive, support=extended_positive] : Real
    define log_density(y : Real) : Real !{} =
        return log(1.0 - escape) + log(rate) - rate * y
    define log_cdf(y : Real) : Real !{} =
        return log(1.0 - escape) + log(1.0 - exp(-rate * y))
    define log_ccdf(y : Real) : Real !{} =
        return log(escape + (1.0 - escape) * exp(-rate * y))
```

For `extended_positive`, the argument of `log_density` ranges over finite positive
times. At $+\infty$, `log_prob` evaluates `log_ccdf` there. Both tail members at
infinity give the limits of their finite-time values. Thus `log_cdf` there gives
the log probability of ever finishing. A sampler must return $+\infty$ for a clock
that never rings. This support requires a scalar `Real` and `log_ccdf`, and
precludes finite moment declarations.

`check_declared_family` adds the atom to the integral of the density, checks both
tails against the integral and compares the empirical distribution of draws with
the predicted one, including the jump at infinity.

## Checking

The checker refuses a declaration, and reports the member at fault, when:

* `log_density` is missing, a member is given twice, or a member has a role outside the table;
* a member's parameters, result, or row differ from its role's (only `sample` may perform, and
  only on `Random`);
* a member binds static binders of its own;
* a binder is fixed by no parameter's or value's shape, so a law at given arguments would not
  determine it;
* an option refers to no parameter and is not `support`;
* a parameter's constraint takes values of another type than the parameter's, as
  `[n=positive]` does for `n : Int`, whose constraint is an integer one such as
  `nonnegative_integer`.

Its contract, a [`DeclaredFamily`][quivers.qiec.declared_families.DeclaredFamily], enters the
module's family registry, so the arguments of every draw are checked against its parameters and
their shapes as a registered family's are. The declaration and each member are part of the
module's content hash.

## Running a declared family

The reference machine scores a law of a declared family by running `log_density` at every
position of the law's plate, and draws from it by running `sample` with its draws served by the
reference generator. The sampler's own draws record no site: a declared draw is one site, scored
by the declared density. The run serves every `Random` instance the sampler's row names, the
declaring module's `random` included, so a module that imports a declared family draws from it
as the declaring module does. Over floating numbers both run once over the whole plate, mapped
over its positions. A member that takes a branch, or gives a registered family an argument, by
a value that varies with the position, such as the point or one of its own draws, runs at each
position in turn instead.

The compiled runtime builds a [`DeclaredTorchDistribution`][quivers.continuous.declared_laws.DeclaredTorchDistribution]
for each declared draw. Its `log_prob` runs `log_density` and keeps its gradient in the
parameters, and its `cdf`, `icdf`, `mean`, and `variance` run the corresponding members.

A censored or truncated observation of a declared family is measured by `log_cdf` and `log_ccdf`
on both runtimes, as the difference of whichever pair of tails is the larger. A declaration that
gives no tails is measured by integrating its density, or summing its mass function, over each
interval.

## Generated consistency checks

Nothing in a declaration forces its members to agree, so
[`check_declared_family`][quivers.continuous.declared_checks.check_declared_family] tests them
against one another at a parameter point, with a fixed seed and pinned thresholds:

| Check | What it compares |
| --- | --- |
| `normalization` | the integral of the density, or the sum of the mass function, with one |
| `sampler` | the sampler's draws with the density, by a [Kolmogorov-Smirnov](https://en.wikipedia.org/wiki/Kolmogorov%E2%80%93Smirnov_test) test for a scalar family and by their mean for a vector one |
| `log_cdf`, `log_ccdf` | the declared tails with the integral of the density below and above a point |
| `quantile` | the distribution function at `quantile(u)` with `u` |
| `mean`, `variance` | the declared moments with the density's |

A scalar continuous family is integrated by [Gauss-Legendre quadrature](https://en.wikipedia.org/wiki/Gauss%E2%80%93Legendre_quadrature)
after a change of variables onto a bounded interval, a discrete family's mass is summed outward
from its draws, and a family with real vector values is integrated by
[importance sampling](https://en.wikipedia.org/wiki/Importance_sampling) from a Gaussian fitted
to its draws. A sampler that draws from the wrong law fails `sampler`, and a density missing its
normalizing constant fails `normalization`. A family without a sampler is checked without draws: its tails are
probed at the density's own quantiles, a discrete family's mass is summed outward from its declared
mean (or from zero), and a family with vector values, which has no draws to fit a proposal to, is
refused.

```python
from quivers.continuous.declared_checks import check_declared_family

report = check_declared_family(module, "Shifted", {"loc": 1.0, "scale": 2.0})
report.raise_for_failures()
```

## Series families

A declaration's value may be a series. The conditional
[ARMA](https://en.wikipedia.org/wiki/Autoregressive%E2%80%93moving-average_model)(2, 1) family below
filters the residuals into innovations with [`lfilter`](convolution-and-filtering.md#rational-filters)
and scores them as independent normals. It gives the score of the conditional ARMA structure of
[`ResidualResponse`][quivers.formulas._residual_dependence.ResidualResponse].

<!-- compile: qiec -->
```qvr
instance random : Random

define innovation(s : Real) : Real !{random} =
    let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=s))
    return e

distribution Arma[n : Nat](loc : Real[Fin n], ar : Real[Fin 2], ma : Real[Fin 1], scale : Real) [scale=positive] : Real[Fin n]
    define log_density(y : Real[Fin n]) : Real !{} =
        let eps = lfilter(reindex_axis[Fin 3](concat([1.0], 0.0 - ar)), reindex_axis[Fin 2](concat([1.0], ma)), y - loc)
        let z = eps / scale
        return 0.0 - sum(0.5 * z * z + log(scale) + 0.9189385332046727)
    define sample() : Real[Fin n] !{random} =
        let eps <- traverse(loc, m -> innovation(scale))
        return loc + lfilter(reindex_axis[Fin 2](concat([1.0], ma)), reindex_axis[Fin 3](concat([1.0], 0.0 - ar)), eps)
```

## Declared bijectors

A `bijector` declaration gives a [bijection](https://en.wikipedia.org/wiki/Bijection) in QVR, by
its map, its inverse, and the log absolute determinant of the map's
[Jacobian](https://en.wikipedia.org/wiki/Jacobian_matrix_and_determinant).
A pushforward refers to it as it does to a registered bijector
([pushforwards and bijectors](pushforwards.md)), alone, applied to parameters, or as a link of a
chain.

<!-- compile: qiec -->
```qvr
bijector Cube(scale : Real) [scale=positive] : Real -> Real
    define forward(x : Real) : Real !{} =
        return scale * x * x * x
    define inverse(y : Real) : Real !{} =
        return sign(y) * pow(abs(y) / scale, 1.0 / 3.0)
    define log_abs_det_jacobian(x : Real) : Real !{} =
        return log(3.0 * scale * x * x)

bijector Shear(scale : Real, slope : Real) [scale=positive] : Real[Fin 2] -> Real[Fin 2]
    define forward(x : Real[Fin 2]) : Real[Fin 2] !{} =
        return [scale * x[0], x[1] + slope * x[0]]
    define inverse(y : Real[Fin 2]) : Real[Fin 2] !{} =
        return [y[0] / scale, y[1] - slope * y[0] / scale]
    define log_abs_det_jacobian(x : Real[Fin 2]) : Real !{} =
        return log(scale)

object Row : FinSet 3

object Values : Real 1

program fit(y : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Transformed(base=Normal(loc=mu, scale=1.0), transforms=[Exp, Cube(scale=2.0)])
    return mu
```

`bijector NAME[binders](parameters) [options] : A -> B` declares a bijection from values of type
`A` to values of type `B`, and its block gives the three members, each once and each pure:

| Member | Own parameter | Result |
| --- | --- | --- |
| `forward` | a point of `A` | a point of `B` |
| `inverse` | a point of `B` | a point of `A` |
| `log_abs_det_jacobian` | a point of `A` | `Real`, $\log \lvert \det J_f(x) \rvert$ |

The options give each parameter a constraint and the bijection a `domain` and a `codomain`
support, both `real` unless given. The rank of `A` is the bijection's event rank: a bijector of
vectors maps each vector jointly. `B` may have more coordinates than `A`, as a map onto a
simplex does, and the shapes of `A` and `B` may share binders, which the parameters' and the
point's shapes fix.

The checker refuses a missing or repeated member, a member whose signature differs from its
role's, a binder no shape fixes, a parameter constraint that takes values of another type than
the parameter's, and a declaration that takes the name of a registered bijector.
The reference machine runs the members at each point, and the compiled runtime builds a
[`DeclaredTorchBijector`][quivers.continuous.declared_bijections.DeclaredTorchBijector], whose
map, inverse, and log determinant keep their gradients in the parameters and the points. A
declaration states no monotone direction, so a censored or truncated observation of a law
pushed through a declared bijector is refused, as for any registered bijector that is not
monotone.

[`check_declared_bijector`][quivers.continuous.declared_checks.check_declared_bijector] tests the
members against one another, at points drawn over the declared domain and codomain:

| Check | What it compares |
| --- | --- |
| `round_trip` | `inverse(forward(x))` with `x` |
| `inverse_round_trip` | `forward(inverse(y))` with `y` |
| `codomain` | `forward(x)` with the declared codomain, counting the points outside it |
| `log_abs_det_jacobian` | the declared member with the log determinant of the Jacobian that automatic differentiation computes from `forward` |

A member that refuses a point of its declared domain, as `log` refuses a negative number, fails
the check that gave it the point.

```python
from quivers.continuous.declared_checks import check_declared_bijector

check_declared_bijector(
    module, "Shear", {"scale": 2.0, "slope": 0.5}, domain_shape=(2,)
).raise_for_failures()
```
