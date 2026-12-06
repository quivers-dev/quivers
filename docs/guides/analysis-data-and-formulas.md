# Analysis: Data and Formulas

Start with a dataframe and a regression formula in the style of brms or lme4
[@burkner2017brms; @bates2015lme4]. After compilation, inspect the generated QVR to see which
response distribution and priors the formula uses and where the predictors and group effects
enter the program. [Fitting and Diagnostics](analysis-fitting-and-diagnostics.md) shows how to
estimate the posterior and check the fitted model.

## Architecture

The diagram shows how the formula compiler calls the data encoder and source emitter, and where
the diagnostics read the data and fit. The four subpackages can also be used on their own.

```mermaid
flowchart TB
    F["quivers.formulas<br/>brms-style formula to typed AST to QVR program"]
    D["quivers.data<br/>DataFrame to object cardinalities + observations"]
    G["quivers.diagnostics<br/>MCMCResult to ArviZ DataTree, compare, PPC"]
    E["quivers.dsl.emit<br/>Module AST to canonical .qvr source"]
    F --> D
    F --> E
    F --> G
    D --> G
    class F qv-input
    class D,E qv-checked
    class G qv-output
```

For the formula workflow, install `quivers[formulas]`. Its dependencies cover all four
subpackages. An installation of the DSL and inference alone needs no dataframe, ArviZ, or
formula libraries.

## Dataframes: `quivers.data`

A model needs the data's values and a fixed coding of their categories. If a subject
column holds `s1, s2, s1`, its index array is `0, 1, 0`, and the repeated zero makes
both rows use the same subject parameter. [`DatasetSchema`](../api/data/schema.md)
builds that coding, the finite object for the subjects, and the tensors passed at run
time, so the order of the categories is part of the model's interface to the data. It
is a typed [`didactic.api.Model`](https://didactic.dev/api/Model) and accepts a pandas,
polars, or any other [Narwhals](https://narwhals-dev.github.io/narwhals/)-compatible
dataframe.

<!-- python: skip -->
```python
import pandas as pd
from quivers.data import DatasetSchema, compose

df = pd.DataFrame({
    "verb": ["eat", "drink", "run", "eat", ...],
    "subject": ["s1", "s2", "s1", "s3", ...],
    "rt": [0.31, 0.42, 0.28, 0.55, ...],
    "response": [1, 0, 1, 1, ...],
})

schema = DatasetSchema(
    df=df,
    objects={"verb": "Verb", "subject": "Subject"},
    plate_indices={"verb": "verb_idx", "subject": "subj_idx"},
    covariates={"rt": "rt"},
    observations={"response": "y"},
)

print(schema.declarations())          # object Verb : FinSet 17 / object Subject : FinSet 50
print(schema.cardinalities)           # {"Verb": 17, "Subject": 50}
obs = schema.observations_dict()      # {"verb_idx": tensor, "subj_idx": tensor, ...}
```

The schema gives two things:

- [`declarations()`](../api/data/schema.md#quivers.data.schema.DatasetSchema.declarations)
  returns `.qvr` source with one `object X : FinSet N` line per categorical column. The
  cardinality is the column's number of distinct values, and the categories are coded
  in the sorted order of the distinct non-null values, so the indices are the same on
  every run.
- [`observations_dict()`](../api/data/schema.md#quivers.data.schema.DatasetSchema.observations_dict)
  returns the tensors, one entry per row, that inference reads (responses, index arrays, numeric
  covariates), ready for [`SVI.step`](../api/inference/svi.md) or
  [`MCMC.run`](../api/inference/mcmc.md).

[`compose(qvr_body, schema)`](../api/data/schema.md#quivers.data.schema.compose) puts
the schema's declarations before a program body and compiles the result, so the body
need not state the cardinalities.

[`MissingPolicy`](../api/data/encoding.md#quivers.data.encoding.MissingPolicy) sets how
a column's missing entries are handled: `RAISE` (the default) raises, `DROP` drops the
rows, `IMPUTE` replaces a missing entry with the column's mean or most frequent value,
and `MASK` codes it as `NaN` for a numeric column or `-1` for a categorical one, to be
paired with a likelihood that handles missing values.

## Layers snapshots: `quivers.data`

Install `quivers[data,layers]` to fit a Python model to rows selected by a
checked QVR computation. The computation takes one `std.layers.Snapshot`
and returns a list of records. The `values` field contains model columns,
and the remaining fields name the Layers records and token coordinates
from which the row was derived. The same computation can be called in an
[experiment binding](../reference/qvr/experiments.md#let-bindings).
A fallible computation can wrap the list in `Result`.

<!-- compile: qiec -->
```qvr
import std.data as D

record ReadingRow {reader : String, trial : Int, reading_time_ms : Real, tenure : Int}
record Location {role : String, record_id : String, tokenization : String, index : Int}
record ProjectedRow {values : ReadingRow, records : D.List[String], alignments : D.List[String], coordinates : D.List[Location]}
```

In this example `project_rows` in `study.qvr` returns a `D.List[ProjectedRow]`.
The Python caller names the columns that together identify a row and uses
the same mappings as the dataframe workflow to bind data to the model.

```python
from pathlib import Path

from quivers.data import project_layers
from quivers.experiments.layers import LayersSnapshot

snapshot = LayersSnapshot.from_repository(Path("corpus"))
projected = project_layers(
    snapshot, Path("study.qvr"), "project_rows", row_key=("reader", "trial"),
)
schema = projected.dataset_schema(
    objects={"reader": "Reader"},
    plate_indices={"reader": "reader_idx"},
    covariates={"tenure": "tenure"},
    observations={"reading_time_ms": "response"},
)
data = schema.observations_dict()
```

The checked result type defines the Didactic models in `projected.rows`.
`projected.row_provenance` follows the same order. It records a role for
each coordinate and the alignments used to connect distinct tokenizations
in a row. Decide which
rows to retain in QVR so that Python and experiments use the same policy.
A QVR `Option` column can represent a missing value independently of an
observed zero. `projected.provenance` identifies the snapshot, the checked
computation and its inputs, and the row schema. [Layers projection API](../api/data/schema.md#layers-projections)

### Check a reading-time projection

The [reading-time example](../examples/source/layers_reading_time/layers_reading_time.qvr)
uses a pinned snapshot with two synthetic responses. Its projection
aligns the presented region to a parser token, parses the canonical
sentence, and computes Tenure from the Minimalist Grammar derivation.
The subject and object relatives give Tenure values of 1 and 8 at
*followed*. The measured times are 385 and 412 milliseconds.

Both the QVR fit and the [Python check](../examples/source/layers_reading_time/check.py)
call `project_rows`. The Python check passes the projected rows through
`DatasetSchema` and compares the encoded Tenure and response tensors with
those prepared by the locked QVR experiment. The check then fits the
regression with and without Tenure. Run these commands from the repository
root to compare the posterior draws.

```sh
qvr experiment run docs/examples/source/layers_reading_time/layers_reading_time.qvr:reading_time --locked --json > reading-time-fit.json
python docs/examples/source/layers_reading_time/check.py --compare reading-time-fit.json
```

Pass `--inspect-only` to check the inputs and token coordinates without
running the fits.

## Formulas: `quivers.formulas`

For penalized `s(x, bs='ps')` bases, see
[structured predictor terms](formula-special-predictors.md). Their Gaussian
penalty coordinates remain separate from ordinary fixed-design columns.

`y ~ x + (1 | g)` predicts the response `y` from the predictor `x`, with an intercept
that may differ by group `g`. The intercept is the baseline, the slope multiplies `x`,
and the group offsets come from a shared distribution, which gives partial pooling
[@gelman2013bayesian]. The formula fixes the linear predictor, the family fixes the
response distribution, and priors describe the unknown coefficients. The
[link function](https://en.wikipedia.org/wiki/Generalized_linear_model#Link_function)
connects the linear predictor to a parameter of the response distribution
[@nelder1972glm]: for Bernoulli outcomes the inverse logit (sigmoid) turns any real
predictor into a probability. The `~` of a formula introduces a response model and is
unrelated to drawing a value with `sample` in QVR.

The [formula frontend](../api/formulas/index.md) compiles a formula into a typed QVR
[`Module`](../api/dsl/ast_nodes.md) AST, not into a string. The translation
[`FormulaToQVRModule`](../api/formulas/compile.md#quivers.formulas.compile.FormulaToQVRModule)
is a [`didactic.api.Lens`](https://didactic.dev/api/Lens) from `Formula` to `Module`, a
pair of maps between the two representations. The
[`formulae`](https://bambinos.github.io/formulae/) library, the formula parser of
[Bambi](https://bambinos.github.io/bambi/), parses the syntax, and the result becomes a
typed `Formula` record.

### Inspect or dump the generated QVR

<!-- python: skip -->
```python
from quivers.formulas import formula_to_qvr

src = formula_to_qvr("y ~ poly(x, 2) + (1 | g)", data=df)
print(src)                                  # canonical .qvr source
```

[`quivers.dsl.emit.module_to_source`](../api/dsl/emit.md) writes the `Module` AST as
`.qvr` source, and parsing that source with [`quivers.dsl.loads`](../api/dsl/parser.md)
gives a `Module` that compiles to the same program.

### R / brms conventions

- **Orthogonal polynomials by default.** `poly(x, k)` produces $k$
  orthonormal centered columns, matching R's
  [`stats::poly`](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/poly.html).
  Raw monomials remain available via `I(x**k)`.
- **One coefficient per column of the design matrix** (matches brms
  display). `poly(x, 2)` produces two named coefficients
  `beta_poly_x_2_1` and `beta_poly_x_2_2`, and `x*z` produces three
  named coefficients (`beta_x`, `beta_z`, `beta_x_z`). Each column's values reach the
  program as a [data input](inference-foundations.md#host-data-per-row-covariates-and-index-arrays).
- **R-style transforms** are available in formulas without registration: `log`, `exp`,
  `sqrt`, `abs`, `sin`, `cos`, `tan`, `log10`, `log2`, `log1p`, `expm1`, `asin`, `acos`,
  `atan`, `sinh`, `cosh`, `tanh`.
- **Random-effect groups** `(1 | g)`, `(1 + x | g)`, `(x | g)`,
  `(0 + x | g)` use one group coefficient per design column. Coefficients within
  a single-bar block share an LKJ correlation prior; `(1 + x || g)` makes them
  independent. Explicit IDs, as in `(1 + x | effects | g)`, can share a
  correlation block across location and auxiliary formulas.
- **Interactions** `x:z` (elementwise product, one coefficient) and
  `x*z` (expands to `x + z + x:z`, three coefficients).
- **Ordered factors use polynomial contrasts.** A pandas ordered
  categorical is R's ordered factor, which `model.matrix` codes by
  [orthogonal polynomial](https://en.wikipedia.org/wiki/Orthogonal_polynomials)
  contrasts (`contr.poly`). Its coefficients are the linear, quadratic,
  cubic, and higher trends, named `income.L`, `income.Q`, `income.C`, and
  `incomeE4` as brms names them. An unordered factor keeps treatment
  coding, and so does the indicator coding of a formula without intercept.
- **`factor(x)` reads a column as an unordered factor.** As in R,
  `factor(k)` and `as.factor(k)` code a numeric or string column by
  treatment contrasts against its first level. The levels are the sorted
  distinct training values, or `factor(k, levels = c(3, 1, 2))` in the order
  given, and the coefficients are named as brms names them (`b_factork2`).
  The training levels are retained, so new rows are coded against them and
  a value outside them is refused. `factor(k, ordered = TRUE)` is refused:
  an ordered pandas categorical column carries the polynomial contrasts.
- **An unknown name is reported with the formula.** A variable that is not
  a data column, or a call to a function the formula layer does not know,
  raises a `ValueError` that quotes the formula, names the variable or the
  function, and lists the data columns.
- **Addition-term arguments are evaluated in the data.** An argument that
  is not a column or a number is an R expression over columns, so
  `y | se(sqrt(1 / (n - 3))) ~ 1` computes the standard error from `n`, on
  the training rows and on new rows.

### A single-response `bf`

brms writes distributional and nonlinear parameter formulas inside
`bf(y ~ x, sigma ~ z)` and passes the result wherever it accepts a formula.
[`bf`](../api/formulas/index.md#quivers.formulas.bf) for one response does the same:
`fit`, `get_prior`, `formula_to_qvr`, `default_prior`, and `validate_prior`
accept it and read its family, parameter formulas, response roles, and
`center`, `decomp`, `cmc`, `sparse`, and `unused` options as the keywords of
the same names. The fit is the fit of the keyword form, a
[`BayesianFit`](../api/formulas/index.md#quivers.formulas.BayesianFit). An
option given both in `bf` and as a keyword with different values raises an
error.

A `bf` call that states no family takes the `family` of the entry point, as
`brm(bf(count ~ x, zi ~ z), family = zero_inflated_poisson())` does in brms.
The parameter formulas are classified once the family is known: `zi` is a
distributional parameter of the zero-inflated Poisson family, and it is
refused for a family without it.

brms also builds a formula from pieces added with `+`.
[`lf`](../api/formulas/index.md#quivers.formulas.lf) adds additive parameter
formulas, [`nlf`](../api/formulas/index.md#quivers.formulas.nlf) adds a
parameter defined by a nonlinear expression,
[`set_nl`](../api/formulas/index.md#quivers.formulas.set_nl) marks the main
formula as nonlinear, and a
[`Family`](../api/formulas/index.md#quivers.formulas.Family) sets the family,
so `bf("y ~ x") + lf("sigma ~ 0 + z") + brmsfamily("skew_normal")` reads as
its brms counterpart. `acformula` is not provided: an autocorrelation term
is written in the formula itself, as the
[dependence guide](formula-dependence.md) describes. A nonlinear parameter
defined by `nlf` requires a nonlinear main formula. A distributional parameter
defined by `nlf` does not: `bf("y ~ x") + nlf("sigma ~ a * exp(b * z)") + lf("a + b ~ 1")`
gives `sigma` a nonlinear expression over the parameters `a` and `b` beside a
linear location, and so does the same formula in a joint model.

<!-- python: run -->
```python
import numpy as np
import pandas as pd

from quivers.formulas import bf, fit, get_prior

rows = np.arange(20)
data = pd.DataFrame({"x": np.sin(rows), "z": np.cos(2 * rows)})
data["y"] = 1.0 + 0.5 * data["x"] + 0.2 * np.sin(5 * rows)

authored = bf("y ~ x", "sigma ~ z")
assert get_prior(authored, data=data) == get_prior(
    "y ~ x", data=data, distributional={"sigma": "~ z"}
)
fitted = fit(authored, data=data, method="svi", num_steps=5, seed=1)
assert list(fitted.variables(num_samples=2)) == [
    "b_Intercept", "b_sigma_Intercept", "b_x", "b_sigma_z",
]
```

<!-- python: run -->
```python
import numpy as np
import pandas as pd

from quivers.formulas import bf, brmsfamily, fit, lf

rows = np.arange(24)
counts = pd.DataFrame({"x": np.sin(rows), "z": np.cos(2 * rows)})
counts["count"] = (rows % 5) * (rows % 3 != 0)

# The family of fit classifies zi as a distributional parameter.
inflated = fit(
    bf("count ~ x", "zi ~ z"), data=counts,
    family="zero_inflated_poisson", method="svi", num_steps=5, seed=1,
)
assert "b_zi_z" in inflated.variables(num_samples=2)

# The same pieces brms adds with +.
counts["y"] = 1.0 + 0.5 * counts["x"]
skewed = fit(
    bf("y ~ x") + lf("sigma ~ 0 + z") + brmsfamily("skew_normal"),
    data=counts, method="svi", num_steps=5, seed=1,
)
assert skewed.family.name == "skew_normal"
assert "b_sigma_z" in skewed.variables(num_samples=2)
```

### Nonlinear parameter predictors

The `nonlinear` mapping assigns additive formulas or deterministic
expressions to named parameters. With this argument present, the main
formula's right side is a QVR value expression. Additive leaves use the
same design matrices, group blocks, priors, and retained new-data encodings
as ordinary regression; `NonlinearExpression` combines their values without
introducing additional coefficient sites.

```python
import pandas as pd
from quivers.formulas import NonlinearExpression, fit

curve_data = pd.DataFrame({
    "y": [0.2, 0.4, 0.7, 0.8], "x": [0.1, 0.5, 1.0, 1.5],
})
curve = fit(
    "y ~ amplitude * (1 - exp(-rate * x))", data=curve_data,
    nonlinear={
        "amplitude": "~1",
        "log_rate": "~1",
        "rate": NonlinearExpression(expression="exp(log_rate)"),
    },
    fixed_parameters={"sigma": 0.3},
    priors={
        "nlpar_amplitude_intercept": "Normal(1.0, 0.5)",
        "nlpar_log_rate_intercept": "Normal(0.0, 0.5)",
    },
    method="svi", num_steps=2, seed=7,
)
curve_mean = curve.posterior_epred(
    new_data=pd.DataFrame({"x": [0.25, 0.75]}), num_samples=3, seed=7,
)
assert curve_mean.shape == (1, 3, 2)
```

Intermediate parameters use the identity link. Each final family output
is evaluated on its link scale and receives its inverse link once.
For instance, `distributional={"sigma": NonlinearExpression(expression="s0+s1*x")}`
uses the sigma inverse link after that expression; define `s0` and `s1`
in `nonlinear`. Coefficients have the `nlpar_<parameter>_` namespace, and
`get_prior` and `formula_to_qvr` accept the same graph arguments.
QVR retains its proper default coefficient priors when no override is
provided; brms's [nonlinear workflow](https://paulbuerkner.com/brms/articles/brms_nonlinear.html)
instead requires explicit priors for nonlinear population coefficients.

The brms spelling builds the same graph. With `nl=True`,
[`bf`](../api/formulas/index.md#quivers.formulas.bf) reads the main formula
as an R expression over data columns and nonlinear parameters, and each
further formula defines one or more parameters: `"b1 + b2 ~ 1"` gives `b1`
and `b2` the same additive formula. The expression takes R's operators
(`^` and `**` are powers, and a power binds tighter than a sign) and the
mathematical functions of Stan that brms passes through, such as
`inv_logit`, `logit`, `log1m`, `Phi`, `fmin`, and `step`. Numeric literals
and integer columns are doubles, as in R. A malformed expression is
refused with its position in the formula, and a function outside this set
is checked as a QVR builtin. A prior selects a nonlinear parameter by
`nlpar`. brms gives the intercept of a nonlinear parameter the class `b`
with the coefficient `Intercept`, so `PriorSpec(..., nlpar="b1")` reaches
it.

<!-- python: run -->
```python
import numpy as np
import pandas as pd

from quivers.formulas import PriorSpec, bf, fit

x = np.linspace(-1.0, 1.0, 20)
growth = pd.DataFrame({"x": x, "y": 2.0 * np.exp(0.75 * x) + 0.1 * np.sin(9 * x)})
priors = PriorSpec(distribution="Normal(1, 2)", nlpar="b1") + PriorSpec(
    distribution="Normal(0, 2)", nlpar="b2"
)
exponential = fit(
    bf("y ~ b1 * exp(b2 * x)", "b1 + b2 ~ 1", nl=True),
    data=growth, priors=priors, method="svi", num_steps=5, seed=1,
)
assert list(exponential.variables(num_samples=2)) == [
    "b_b1_Intercept", "b_b2_Intercept", "sigma",
]
# R's power operator and Stan's inv_logit.
saturating = fit(
    bf("y ~ top * inv_logit(rate * x)^2", "top + rate ~ 1", nl=True),
    data=growth, method="svi", num_steps=5, seed=1,
)
assert saturating.posterior_epred(num_samples=2).shape == (1, 2, 20)
```

An explicit component mapping gives a vector-valued output. For
`family=families["multinomial"].with_reference("A")` and response
`cbind(A,B,C)`, use the main formula `cbind(A,B,C) ~ 0` and
`distributional={"mu": NonlinearExpression(expression={"B": "a*x", "C": "b*x"})}`,
with additive leaves `a` and `b`. Keys must match the retained free
coordinate labels exactly; extent equality cannot establish that mapping.
Intermediate component expressions retain the same labels. Unknown names,
dependency cycles, and references to another family output are refused
before inference. The generated QVR uses existing typed inputs and `let`
expressions; nonlinear formulas add no new language construct.

### Offsets and observation exposure

An offset is a known contribution to a linear predictor with coefficient one.
Write `offset(expr)` to add the evaluated expression, or `exposure(expr)` to
add its natural logarithm. With a log link, exposure multiplies the response
mean. For instance, this count model accounts for different observation times:

```python
import pandas as pd
from quivers.formulas import fit

counts = pd.DataFrame({
    "events": [0, 2, 1, 4],
    "temperature": [-1.0, 0.0, 0.5, 1.0],
    "hours": [0.5, 1.0, 2.0, 4.0],
})
rate_fit = fit(
    "events ~ temperature + exposure(hours)",
    data=counts,
    family="poisson",
    method="svi",
    num_steps=10,
    seed=7,
)
# The native predictor is intercept + beta_temperature * temperature + log(hours).
mean_counts = rate_fit.posterior_epred(num_samples=5)
assert mean_counts.shape == (1, 5, 4)
assert set(rate_fit.fixed_effects(num_samples=5)) == {"Intercept", "temperature"}
```

`offset(log(hours))` expresses the same model. Offset columns receive no prior
or fitted coefficient, and `get_prior` excludes them. Their evaluated values
are retained in `Formula.offsets`, the lens complement, and the fitted data;
posterior predictors use the same native bindings as fitting.

Offsets also work in auxiliary formulas, for instance
`distributional={"sigma": "~ z + offset(log(known_scale))"}`. They apply before
the selected inverse link. Several offset terms add together, and `~ 0 + offset(z)`
requires no population coefficient. Categorical models add a scalar row offset
to every non-reference-category logit; the reference logit remains zero.

Every offset must produce one finite numeric value per response row. Exposures
must additionally be strictly positive. Offset and exposure modifiers must be
standalone additive terms; interactions, wrappers around these modifiers, and
random coefficients on them raise errors. The modifiers' names are reserved in
the formula evaluation namespace.

### Response modifiers and recorded events

Response modifiers bind observation roles separately from predictor terms.
Their arguments are bare dataframe column names or scalar numeric/Boolean
literals; quoted column names and evaluated expressions are refused.
For instance, this fit combines recorded censoring events, a truncated
response law, known measurement errors, row selection, and likelihood weights:

```python
import pandas as pd
from quivers.formulas import fit

records = pd.DataFrame({
    "y": [0.2, 0.6, 0.4, 9.0], "x": [-1.0, 0.0, 1.0, 2.0],
    "status": [0, 1, 2, 0], "upper": [None, None, 0.8, None],
    "error": [0.1, 0.1, 0.2, 0.1], "keep": [True, True, True, False],
    "w": [1.0, 2.0, 1.0, 1.0],
})
event_fit = fit(
    "y | cens(status, upper) + trunc(lb=0, ub=3) + se(error) "
    "+ subset(keep) + weights(w, scale=True) ~ x",
    data=records, family="gaussian", method="svi", num_steps=2, seed=19,
)
assert event_fit.log_likelihood(num_samples=2)["y"].shape == (1, 2, 3)
fresh = pd.DataFrame({"x": [-0.5, 0.5], "error": [0.1, 0.2]})
responses = event_fit.posterior_predict(new_data=fresh, num_samples=2, seed=7)
assert responses.shape == (1, 2, 2)
assert ((responses >= 0) & (responses <= 3)).all()
```

`subset(keep)` runs first, before validating response roles or constructing
primary, auxiliary, neural, and group designs. The immutable `RowSelection`
retains the original row positions. Fresh prediction rows are not filtered
by the training subset again.

`cens(status, upper)` uses codes $-1$ for a left event $Y\leq y$,
$0$ for an exact observation, $1$ for a right event $Y>y$, and $2$ for
an interval $y<Y\leq\text{upper}$. The formula binder also accepts
matching status labels and Boolean false/true for exact/right. An active
interval requires a finite upper endpoint greater than its response;
missing upper values on other rows are permitted.

`trunc(lb=low, ub=high)` conditions the response law on inclusive bounds.
Bounds may be infinite, and equal bounds are valid only when they retain
positive mass. Predictions sample this conditional law; censoring instead
changes the recorded likelihood event. Thus raw `log_likelihood` reports
unweighted event log probabilities under the truncated law, including exact
response densities where status is zero.

The expected value of a truncated response is the mean of the truncated
law, computed without sampling, for bounds on one side or on both:

```python
import pandas as pd
from quivers.formulas import fit

waits = pd.DataFrame({
    "wait": [0.6, 1.1, 2.4, 0.9, 3.2, 1.7, 0.8, 2.1],
    "load": [-1.0, -0.5, 0.0, 0.5, 1.0, -0.2, 0.3, 0.8],
})
truncated_fit = fit(
    "wait | trunc(lb = 0.5) ~ load", data=waits, family="lognormal",
    method="svi", num_steps=3, seed=4,
)
expected_waits = truncated_fit.posterior_epred(num_samples=2)
assert expected_waits.shape == (1, 2, 8)
assert bool((expected_waits >= 0.5).all())
```

Three deterministic rules are used. The Gaussian, Student-t, lognormal,
shifted lognormal, gamma, exponential, Weibull, Fréchet, inverse Gaussian,
and beta laws, the hurdle and zero-inflated laws built on them, and the
Poisson, binomial, negative binomial, and geometric counts have closed
forms: the mean of the untruncated law times a ratio of two interval
probabilities, both taken from the log tails. These include every family for
which brms computes a truncated expectation, with the same formulas for the
continuous ones. brms sums a count law over a capped range, whereas the
count identities here hold for a range without an upper bound. Any other
count law is summed over its truncated range, or, without an upper bound,
taken as its untruncated mean less the sum below the lower bound. The
remaining continuous laws,
such as the skew-normal, exponentially modified Gaussian, asymmetric
Laplace, and generalized extreme-value laws, are integrated by
[Gauss-Legendre quadrature](https://en.wikipedia.org/wiki/Gauss%E2%80%93Legendre_quadrature)
on panels between quantiles of the truncated law. The rule also integrates
the density, and its result is accepted only when that integral reproduces
the probability of the interval.

Where no rule applies the error says why. This is the case for the spline
hazard of `cox`, for a count range of more than 65536 values, for an
unbounded count range that holds less than $10^{-6}$ of a law without a
closed form, and for an unbounded range of a law without a finite mean.
`mc_samples` then remains available for a bounded range.

`cens` and `trunc` are admitted for exactly the families whose brms family
list admits them; every other family, including `bernoulli`, `xbeta`,
`zero_one_inflated_beta`, `wiener`, the ordinal families, and the
compositional families, refuses them with an error naming the family and the
term. Every admitted family scores both tails of its law directly, so the
far tails stay finite at any data scale. Weibull and lognormal tails are
those of the exponential and Normal laws they transform. Student-t tails use
the regularized
[incomplete beta function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function),
von Mises tails use the Bessel series of the CDF on $[-\pi,\pi]$ with a
certified truncation bound, and Conway-Maxwell-Poisson tails sum the
normalizing series with a certified remainder. Zero-inflated and hurdle laws
add their atom at zero to the component tails. The Gaussian `mixture` family
follows brms in truncating each component separately: the score of a
truncated row is
$\log\sum_k w_k\,P_k(\text{event})/P_k(\text{lb}\leq Y\leq\text{ub})$, and
truncated predictions draw a component and then its truncated Normal law.

`se(error)` supports Gaussian, Student-t, and skew-normal responses and is
refused, naming the family, elsewhere. As in brms, the known errors alone
scale the likelihood by default: `se(error)` requires strictly positive
errors and omits the residual-scale latent and prior.
`se(error, sigma=True)` keeps the residual `sigma` and combines the two
through $\sqrt{\text{error}^2+\sigma^2}$.
`trials(n)` shares the finite-trial family's checked $0\ldots2^{53}$
integer contract and must agree with any `binomial_trials` keyword.
`weights(w, scale=True)` normalizes retained weights to the included row
count after subsetting and refuses zero total weight.

The single `Formula.modifiers` record retains these typed roles and their
column-or-constant sources. Fresh rows need predictors and the sampling-law
roles they use, such as measurement error, truncation bounds, and trials.
Response, censoring, likelihood-weight, and training-subset columns are
unnecessary. Constant roles are reused without new columns.

Native execution and the checked reference support recorded-event options.
The direct QVR form uses `observe` options `cens`, `cens_upper`,
`trunc_lower`, and `trunc_upper`; all 11 external targets refuse
these options explicitly.

### Missing values

As in brms, a row with a missing value in any variable the model uses is
removed before anything is built: the response, every predictor of the
location, distributional, and nonlinear formulas, grouping factors, and the
columns of `weights`, `trials`, `cens`, `subset`, and the other addition
terms. Only a variable inside `mi()` may be missing. One decision covers every
part of the model, and in a joint model every response, so all of them use
the same rows. A response's `subset` can keep a row that is missing a
variable only that response uses, as brms does. The fit warns which
variables removed rows, and `BayesianFit.included_rows` lists the positions
of the rows it used, in the order of pointwise likelihoods and training-row
predictions.

A value that does not apply to a row does not make the row incomplete. The
upper endpoint `y2` of `cens(status, y2)` is read only on interval-censored
rows, so a missing endpoint on an exact, left-censored, or right-censored row
keeps the row. On an interval-censored row it is required, and a missing
endpoint is refused with an error. This differs from brms, which removes any
row with a missing `y2` unless the user fills it with a placeholder value.

<!-- python: run -->
```python
import warnings

import numpy as np
import pandas as pd
from quivers.formulas import fit

data = pd.DataFrame(
    {
        "y": [1.0, 2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 8.1],
        "x": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "g": ["a", "b", "a", "b", "a", "b", None, "a"],
    }
)
with warnings.catch_warnings(record=True):
    warnings.simplefilter("always")
    model = fit("y ~ x + (1 | g)", data=data, method="svi", num_steps=5, seed=1)
assert model.included_rows == (0, 2, 3, 4, 5, 7)
```

Fresh rows passed as `new_data` must have every required value: a missing
predictor or factor level is refused with an error naming the term. A
missing grouping identity is a new level, so it needs
`allow_new_levels=True`.

### Likelihood weights

Pass `weights="column"` to multiply each response log density by its row's
weight. Priors retain their original scores. The weights keep their given
scale; the interface does not divide them by their sum or mean. For instance,
this count model includes both observation exposure and likelihood weights:

```python
import pandas as pd
from quivers.formulas import fit, get_prior

weighted_counts = pd.DataFrame({
    "events": [0, 2, 1, 4],
    "x": [-1.0, 0.0, 0.5, 1.0],
    "hours": [0.5, 1.0, 2.0, 4.0],
    "importance": [0.0, 0.5, 2.0, 1.0],
})
weighted_fit = fit(
    "events ~ x + exposure(hours)",
    data=weighted_counts,
    family="poisson",
    weights="importance",
    method="svi",
    num_steps=10,
    seed=7,
)
priors = get_prior(
    "events ~ x + exposure(hours)",
    data=weighted_counts,
    family="poisson",
    weights="importance",
)
assert set(priors) == {"intercept", "beta_x"}
assert weighted_fit.posterior_epred(num_samples=5).shape == (1, 5, 4)
```

The exposure changes the Poisson mean. The likelihood weight scales the log
density at that mean; fractional weights are allowed, and a zero weight excludes
the row's likelihood contribution. Group and auxiliary-parameter priors are
also unweighted. Changing weights changes the fitted posterior. At fixed
posterior coefficients, the response distribution used for predictions is
unchanged, and raw pointwise likelihoods retain the unweighted density.

A weight column must contain finite nonnegative real numbers. Boolean, string,
and complex columns are rejected. The evaluated response and weight rows must
remain aligned; missing model values that would drop weighted rows raise an
error. Prepare a common set of rows before fitting. The read-only column is
retained in `Formula.modifiers.weights` and its lens complement. Emitted QVR
declares a checked `Real[Fin Resp]` input and attaches
`[weights=formula_weights]` to the response observation, with no weight
coefficient or prior.

### Correlated group effects

A random-effects block assigns a joint distribution to its coefficients. For
`(1 + x | group)`, the group intercept and slope have separate positive scales
and a shared correlation. QVR emits an LKJ Cholesky draw `cor_group` and the
coefficient scales `sigma_group_Intercept` and `sigma_group_x`. Its covariance is
`diag(scale) @ cor_group @ cor_group.T @ diag(scale)`.

The default `correlation_prior="LKJCholesky(1.0)"` is uniform over correlation
matrices. `priors={"cor_group": "LKJCholesky(2.0)"}` changes one block's prior;
`correlation_prior` changes the default for every block. Both `fit` and
`formula_to_qvr` accept it. With `reparameterize="centered"`, each group
receives one multivariate Normal coefficient draw for the entire block.
The default `"noncentered"` draws standard Normal innovations and multiplies
by the same Cholesky factor and scales. Both coordinates define the same
conditional Gaussian law, including blocks that combine scalar,
category-specific, and response-component coefficients.

Separate blocks remain independent. For instance, `(1 | group) + (0 + x | group)`
has no intercept–slope correlation, while `(1 + x || group)` explicitly requests
independence within one block. To share a correlation across formulas, give the
blocks the same ID:

<!-- python: skip -->
```python
from quivers.formulas import formula_to_qvr

# Use the same dataframe for the location and scale predictors.
shared_source = formula_to_qvr(
    "y ~ x + (1 | effects | group)",
    data=frame,
    distributional={"sigma": "~ z + (1 | effects | group)"},
)
```

This emits a single `cor_shared_effects` matrix joining the location and scale
intercepts. Shared IDs require the same grouping factor and coding. Ambiguous
block names and repeated coefficients across blocks fail before fitting.

Categorical models expand each block over the non-reference logits, as brms does.
Without an ID, the coefficients of different response categories are independent: a
three-category `(1 + x | group)` model has one two-dimensional intercept and slope
correlation for each non-reference category, `cor_group_component1` and
`cor_group_component2`. With an ID, `(1 + x | p | group)` gives one four-dimensional
correlation `cor_shared_p` across the slopes and the categories. Both parameterizations
retain the chosen covariance.
Numeric transforms and categorical slope contrasts retain their
evaluated design columns, including when the corresponding fixed slope is absent.
The generated runtime telescope declares each group index array as
`Int[Fin Resp]`.

### Known covariance between grouping levels

`group_covariances` specifies dependence between named grouping levels. This
covariance is separate from the learned intercept/slope or response-component
correlations within each level. A `GroupCovariance` retains its labels, copies
its fixed matrix, and checks every fitted level against those labels. Its
matrix scale is preserved; normalization to a correlation matrix is optional.

<!-- python: run -->
```python
import pandas as pd
from quivers.formulas import GroupCovariance, fit

covariance = GroupCovariance(
    levels=("a", "b", "future"),
    matrix=((1.0, 0.3, 0.5), (0.3, 1.4, 0.2), (0.5, 0.2, 1.2)),
)
data = pd.DataFrame({"y": [0.1, 0.7, -0.2, 0.3], "group": ["a", "b", "a", "b"]})
result = fit(
    "y ~ 1 + (1 | group)", data=data,
    group_covariances={"group": covariance},
    fixed_parameters={"sigma": 1.0}, method="svi", num_steps=2, seed=7,
)
predictions = result.posterior_linpred(
    new_data=pd.DataFrame({"group": ["b", "future", "future"]}),
    allow_new_levels=True, sample_new_levels="gaussian", num_samples=3, seed=8,
)
assert predictions.shape == (1, 3, 3)
assert predictions[..., 1].equal(predictions[..., 2])
```

The compiler gives a coefficient matrix $B$ the law
$B\sim\operatorname{MatrixNormal}(0,A,\Sigma)$. The known level covariance is $A$, and $\Sigma$
retains the scale and LKJ hierarchy for the coefficients. All Gaussian blocks for that grouping
factor use the same level covariance, including independent terms, shared IDs, distributional
and nonlinear leaves, and coordinates indexed by a category or response component. Both
`formula_to_qvr` and `get_prior` accept the same mapping and pass its fixed factors as typed
matrix inputs.

The default requires positive definiteness. Explicit `rank=r` declares a
positive-semidefinite law of rank $r$, including zero. The compiler keeps only
its stochastic support coordinates. `reparameterize="centered"` samples the
Gaussian support deviations; `"noncentered"` samples standardized innovations.
A nonzero hierarchical mean remains outside the supported deviation subspace.
No artificial noise or extra latent dimension repairs a singular covariance.
Declared zero eigenvalues are checked using a relative Float64 numerical
tolerance; unresolved or inconsistent ranks raise an error. Known matrix
precision is retained through floating matrix operations and gradients return
to the original learned-head dtypes.

Preparation caches the support basis and its factors, and prediction prepares
the Schur factors once per request. The emitted MatrixNormal receives row and
column Cholesky factors directly, avoiding repeated factorization of the known
level covariance and covariance reconstruction from learned coefficient factors.

For a fresh label, compute the conditional mean and Schur covariance given **all** fitted
levels, including levels absent from the prediction request. Known labels keep their fitted
coefficients. The `gaussian` policy draws conditional Gaussian innovations. The `uncertainty`
and `old_levels` policies instead use empirical donors. With `uncertainty`, each draw resamples
standardized fitted **support-coordinate vectors** jointly across a group's coefficient blocks.
With `old_levels`, the donor indices stay fixed across the request. Both policies apply the
conditional mean and Schur factor to those innovations. If the fitted support has rank zero,
fresh stochastic levels require `gaussian`. A missing identity cannot index a covariance row and
is rejected. Observations with the same fresh identity share their sampled effect.

Include future labels in the retained matrix, as above. An extended immutable
mapping may be passed by `result.with_(group_covariances=...)`; prediction
checks that its fitted principal submatrix is unchanged before using any new
cross-covariances. Unknown labels or a changed fitted submatrix fail before
sampling. The model cannot infer absent cross-covariances from a group label.

Grouped ordinal threshold log-spacing profiles reuse the same mean-aware
Gaussian construction under flexible, equidistant, and sum-to-zero policies.
For cumulative category-specific effects, covariance transformations precede
the existing training-domain bounds and proper conditional log-slack priors.
Prediction retains fitted cutpoints and uses the existing explicit
`feasible_gaussian` or `feasible_uncertainty` policy for fresh profiles that
affect order. Passing a covariance does not replace those support checks.

### Inspecting priors

`get_prior` evaluates the design matrices and returns the actual overrideable
parameter names and distribution calls before inference. Default slope scales
include column autoscaling; explicit overrides retain their given scale.
Conditional group draws and standard Normal innovations define the group
parameterization and are excluded from the override mapping.

```python
import pandas as pd
from quivers.formulas import get_prior, formula_to_qvr

prior_data = pd.DataFrame({
    "y": [0.1, 0.5, 0.2, 0.7],
    "x": [1.0, 2.0, 3.0, 4.0],
    "group": ["a", "a", "b", "b"],
})
priors = get_prior("y ~ x + (1 + x | group)", data=prior_data)
assert "beta_x" in priors and "cor_group" in priors
source = formula_to_qvr(
    "y ~ x + (1 + x | group)",
    data=prior_data,
    priors={"beta_x": "Normal(0.0, 0.5)", "cor_group": "LKJCholesky(2.0)"},
)
```

Misspelled and unused prior names raise `ValueError` before fitting. This also
catches an override for a scalar auxiliary parameter after that parameter has
received a distributional formula: its coefficient names must be used instead.

### Family registry

`fit(..., family=...)` accepts a string name or a
[`Family`](../api/formulas/family.md#quivers.formulas.family.Family)
value. The built-in families:

| Family | Link (inverse) | Auxiliary parameters |
|---|---|---|
| `gaussian` | identity | `sigma ~ HalfCauchy(2.0)` |
| `bernoulli` | logit (sigmoid) | none |
| `binomial` | logit (sigmoid) | known trial count |
| `beta_binomial` | logit (sigmoid) | known trial count, precision `phi ~ HalfCauchy(2.0)` |
| `categorical` | reference-category multinomial logit | one coefficient and random effect per non-reference category |
| `multinomial` | softmax category probabilities | known or observed-row trial total |
| `dirichlet_multinomial` | softmax category probabilities | total concentration `phi ~ HalfCauchy(2.0)`, trial total |
| `dirichlet` | softmax compositional mean | total concentration `phi ~ HalfCauchy(2.0)` |
| `dirichlet2` | log for every concentration | no reference component |
| `logistic_normal` | identity for additive log ratios | coordinate scales `sigma`, LKJ response correlation |
| `poisson` | log (exp) | none |
| `com_poisson` | log for the rate, not response mean | `shape ~ Gamma(0.01, 0.01)` |
| `cox` | log for the proportional hazard rate | normalized spline weights `sbhaz ~ Dirichlet(1)` |
| `negative_binomial` | log (exp) | `disp ~ Gamma(2.0, 2.0)` |
| `negbinomial2` | log for response mean | reciprocal shape `sigma ~ Gamma(0.4, 0.3)` |
| `discrete_weibull` | logit for survival parameter `q` | `shape ~ HalfCauchy(2.0)` |
| `gamma` | log (exp) | `shape ~ Gamma(2.0, 2.0)` |
| `beta` | logit (sigmoid) | `phi ~ HalfCauchy(2.0)` |
| `student_t` | identity | `nu ~ Gamma(2.0, 0.1)`, `sigma ~ HalfCauchy(2.0)` |
| `cumulative` | cumulative logit | ordered cutpoints, discrimination `disc=1` |
| `acat` | adjacent-category logit | centered thresholds, `disc=1` |
| `sratio` | stopping-ratio logit | centered thresholds, `disc=1` |
| `cratio` | continuation-ratio logit | centered thresholds, `disc=1` |
| `hurdle_cumulative` | cumulative logit above category zero | ordered positive-category cutpoints, `disc=1`, `hu ~ Beta(2, 2)` |
| `zero_inflated_poisson` | log (exp) | `zi ~ Beta(2.0, 2.0)` |
| `zero_inflated_negbinomial` | log for the component mean | `shape ~ Gamma(2.0, 2.0)`, `zi ~ Beta(2.0, 2.0)` |
| `zero_inflated_binomial` | logit for the component success probability | known trial count, `zi ~ Beta(2.0, 2.0)` |
| `zero_inflated_beta_binomial` | logit for the component success probability | known trial count, `phi ~ HalfCauchy(2.0)`, `zi ~ Beta(2.0, 2.0)` |
| `hurdle_poisson` | log (exp) | `hu ~ Beta(2.0, 2.0)` |
| `hurdle_negbinomial` | log for the untruncated component mean | `shape ~ Gamma(2.0, 2.0)`, `hu ~ Beta(2.0, 2.0)` |
| `hurdle_gamma` | log | `shape`, `hu` (zero probability) |
| `hurdle_lognormal` | identity | `sigma` (log-scale), `hu` (zero probability) |
| `zero_inflated_beta` | logit | `phi` (precision), `zi` (zero probability) |
| `zero_one_inflated_beta` | logit (sigmoid) | precision `phi` and boundary probabilities `zoi`, `coi` |
| `xbeta` | logit (sigmoid) | Beta precision `phi` and symmetric extension `kappa`, both with log links |
| `asym_laplace` | identity for the selected quantile | `sigma ~ HalfCauchy(2.0)`, `quantile ~ Beta(2.0, 2.0)` unless fixed |
| `zero_inflated_asym_laplace` | identity for the continuous component's selected quantile | `sigma ~ HalfCauchy(2.0)`, `quantile ~ Beta(2.0, 2.0)`, `zi ~ Beta(2.0, 2.0)` |
| `lognormal` | identity for log-location | `sigma ~ HalfCauchy(2.0)` |
| `skew_normal` | identity for response mean | response SD `sigma ~ HalfCauchy(2.0)`, skewness `alpha ~ Normal(0, 4)` |
| `shifted_lognormal` | identity for log-location | `sigma ~ HalfCauchy(2.0)`, `ndt ~ Uniform(0, min(response))` |
| `frechet` | log for response mean | `nu ~ Gamma(2, 0.1)` conditioned on `nu > 1` |
| `gen_extreme_value` | identity for location | `sigma ~ HalfCauchy(2.0)`, `xi ~ Normal(0, 0.3)` |
| `exgaussian` | identity for the response mean | Normal scale `sigma`, Exponential mean `beta` |
| `inverse_gaussian` | log for the response mean | `shape ~ Gamma(2.0, 2.0)` |
| `exponential` | log for mean | none |
| `geometric` | log for mean count | none |
| `weibull` | log for mean | `shape ~ Gamma(2.0, 2.0)` |
| `von_mises` | tangent half-angle (`2 * atan`) | `kappa ~ Gamma(2.0, 2.0)` |
| `mixture` | identity | component logits, centered location offsets, and positive scales |

A new family is a [`Family`](../api/formulas/family.md#quivers.formulas.family.Family)
value with its own observation family and link. The table's priors on auxiliary
parameters are the library's defaults.

### Family names, links, and bounds that differ from brms

The registry names its families after the QVR laws they bind. Five names
differ from the brms family functions, and each brms name resolves to its
registered family: `family="negbinomial"` is `families["negative_binomial"]`.
Lookup follows brms's own reading of a family name. It ignores case, reads
`normal` as `gaussian`, and expands the prefixes `zi_` and `hu_` to
`zero_inflated_` and `hurdle_`. A fit reports the registered name.

| brms | registry name |
|---|---|
| `negbinomial()` | `negative_binomial` |
| `student()` | `student_t` |
| `Gamma()` | `gamma` |
| `Beta()` | `beta` |
| `inverse.gaussian()` | `inverse_gaussian` |

[`brmsfamily`](../api/formulas/index.md#quivers.formulas.brmsfamily) builds a
family from its brms name with a link, as brms's function of the same name
does: `brmsfamily("bernoulli", "identity")`,
`brmsfamily("sratio", "cloglog")`,
`brmsfamily("cumulative", threshold="equidistant")`, and
`brmsfamily("student", link_sigma="identity")`.

The shape of `negative_binomial` is the auxiliary parameter `disp`, where
brms names it `shape`. A distributional formula is thus `disp ~ z`, and a
prior on it selects `class_="disp"`.

Two defaults differ from brms.

- `inverse_gaussian` uses the log link for its response mean, where the
  brms default is `1/mu^2`. The log link maps every value of the linear
  predictor to a positive mean. brms's link remains available as
  `families["inverse_gaussian"].with_links(mu="inverse_square")`.
- The degrees of freedom `nu` of `student_t` have the prior
  `Gamma(2.0, 0.1)` on the positive reals, where brms bounds `nu` below at
  one. A Student-t law with `nu <= 1` has no mean, so `posterior_epred`
  raises for a draw in that region. `default_priors="brms"` applies brms's
  bound, and so does
  `PriorSpec(distribution="Gamma(2.0, 0.1)", class_="nu", lower=1.0)`.

brms exports a density, distribution function, quantile function, and
generator for each of its families as R functions, such as `dstudent_t`,
`pskew_normal`, `qasym_laplace`, and `rshifted_lnorm`. QVR has no such
function layer. The laws in
[`quivers.continuous`](../api/continuous/families.md) are
`torch.distributions.Distribution` objects, and their `log_prob`, `cdf`,
`icdf`, and `sample` methods take those roles. For instance,
`SkewNormal(loc, scale, skewness).cdf(value)` is brms's `pskew_normal`.
The Student-t, von Mises, and zero-inflated beta laws have no public `cdf`
or `icdf` method.

### Custom families

brms's `custom_family` declares the parameters of a new response family and
takes its density as Stan code.
[`custom_family`](../api/formulas/custom.md#quivers.formulas._custom_family.custom_family)
instead binds a `torch.distributions.Distribution` registered in a
[`FamilyCatalog`](../api/family-catalog.md). The catalog entry states each
parameter's constraint and the support of the response. The distribution's
`log_prob`, `sample`, and `mean` methods then give fitting, pointwise
likelihoods, `posterior_predict`, and `posterior_epred` without the
`log_lik`, `posterior_predict`, and `posterior_epred` functions that brms
asks its user to write.

The example is the beta-binomial family of the brms custom-family
vignette, parameterized by its mean probability `mu` and precision `phi`
with a known number of trials `T`. brms passes the trials as
`y | vint(size) ~ ...`. Here `data={"T": "size"}` reads them from the
column `size`, and `vint()` and `vreal()` in a formula are refused.

<!-- python: run -->
```python
import numpy as np
import pandas as pd
import torch
from torch.distributions import Beta, Binomial, Distribution, constraints

from quivers.family_catalog import FamilyCatalog
from quivers.formulas import AuxParam, custom_family, fit, links
from quivers.qiec.families import DistributionFamily, FamilyParameter
from quivers.qiec.types import INT


class BetaBinomial2(Distribution):
    arg_constraints = {}
    support = constraints.nonnegative_integer
    has_rsample = False

    def __init__(self, mu, phi, T):
        self.mu, self.phi, self.T = torch.broadcast_tensors(mu, phi, T)
        super().__init__(self.mu.shape, validate_args=False)

    @property
    def mean(self):
        return self.mu * self.T

    def log_prob(self, value):
        a, b = self.mu * self.phi, (1 - self.mu) * self.phi
        trials, y = self.T.to(a.dtype), value.to(a.dtype)
        choose = (
            torch.lgamma(trials + 1) - torch.lgamma(y + 1)
            - torch.lgamma(trials - y + 1)
        )
        return (
            choose + torch.lgamma(y + a) + torch.lgamma(trials - y + b)
            - torch.lgamma(trials + a + b)
            + torch.lgamma(a + b) - torch.lgamma(a) - torch.lgamma(b)
        )

    def sample(self, sample_shape=torch.Size()):
        a, b = self.mu * self.phi, (1 - self.mu) * self.phi
        probability = Beta(a, b).sample(sample_shape)
        trials = self.T.to(probability.dtype).expand(probability.shape)
        return Binomial(trials, probability).sample().to(torch.int64)


contract = DistributionFamily(
    name="beta_binomial2",
    parameters=(
        FamilyParameter(name="mu", constraint="unit_interval", rank=0),
        FamilyParameter(name="phi", constraint="positive", rank=0),
        FamilyParameter(name="T", constraint="integer", rank=0),
    ),
    support="integer", element=INT, event_rank=0, event_sources=(),
    discrete=True, reparameterizable=False, compositional=False,
)
beta_binomial_catalog = FamilyCatalog().with_family(
    contract,
    lambda parameters: BetaBinomial2(
        parameters["mu"], parameters["phi"], parameters["T"]
    ),
    support=BetaBinomial2.support,
)
beta_binomial2 = custom_family(
    "beta_binomial2", catalog=beta_binomial_catalog, location="mu", link="logit",
    auxiliary=(AuxParam(name="phi", prior="Gamma(2.0, 0.1)", link=links["log"]),),
    data={"T": "size"},
)
index = np.arange(24)
herds = pd.DataFrame({
    "period": np.array(["1", "2", "3", "4"])[index % 4],
    "herd": np.array(list("abcdef"))[index % 6],
    "size": 8 + index % 5,
})
herds["incidence"] = (index * 5) % 4
herd_fit = fit(
    "incidence ~ period + (1 | herd)", data=herds, family=beta_binomial2,
    method="svi", num_steps=5, seed=4,
)
fresh_herds = herds.iloc[:3].drop(columns="incidence")
assert herd_fit.posterior_epred(
    new_data=fresh_herds, num_samples=4, seed=5
).shape == (1, 4, 3)
counts = herd_fit.posterior_predict(new_data=fresh_herds, num_samples=4, seed=5)
assert bool((counts <= torch.tensor(fresh_herds["size"].tolist())).all())
```

The [custom family reference](../api/formulas/custom.md) describes
parameter roles, catalog ownership, and artifacts. Two limits differ from
brms. A custom family cannot be ordinal: brms's `type = "int"` with
thresholds has no counterpart, and the built-in ordinal families take that
role. `conditional_effects` refuses a `conditions` value for a column bound
through `data`, because the column keeps its fitted numeric carrier.

### Formulas on the parameters of a program

`fit`, `formula_to_qvr`, and `get_prior` take a QVR program and formulas
for named parameters. Pass source text to `program=` and use `entry=` to
select a program when the text declares several. To select a program in a
file, pass `program=(path, entry)`. A binder such as `[K : FinSet]` or
`[K : Nat]` takes its extent from `static={"K": 3}`. The row object takes the
number of included data rows. A saved fit retains the source text, entry
name, and extents, so it loads without the source file.

`response=` selects the observed site to report. `parameters=` maps sample
sites or program inputs to formulas. A row-indexed draw such as
`let mu : Trial <- sample Normal(...)` can take a constant or row-varying formula.
When `mu` has a formula, it serves as the fit's location predictor. A program
may keep its authored location and regress a different parameter, such as
`sigma`. Call
`posterior_linpred(parameter="sigma", transform=True)` to read the fitted
scale on its natural scale. `posterior_epred` and `log_likelihood` use the
location computed by the program, including on new rows.

#### Links and priors

The parameter's support determines its inverse link. A real parameter is its
predictor `eta`, a positive one is `exp(eta)`, and one on `(a, b)` is
`a + (b - a) * sigmoid(eta)`. A formula replaces the site's sampling
statement with the linked predictor. The joint density scores the regression
coefficients under their own priors, as in a distributional formula. An
intercept-only `noise ~ 1` on a `Beta(1, 20)` site thus induces a logit-normal
prior, and the default `Normal(0, 5)` intercept puts much of its mass near 0
and 1. `PriorSpec("Normal(-3.0, 1.0)", class_="Intercept", dpar="noise")`
sets a prior on that intercept. To change the law of an unregressed site,
edit its sampling statement in the program.

A [`NonlinearExpression`](../api/formulas/fit.md#quivers.formulas.NonlinearExpression)
in `parameters=` gives the parameter's value on the link scale. Its named
predictors can have their own formulas in that mapping. For instance,
`{"noise": NonlinearExpression(expression="a + b * x"), "a": "~ 1", "b": "~ 1"}`
lets the response-noise parameter depend on `x`. A vector parameter takes one
expression per free coordinate, keyed by its zero-based index. For a real
tensor parameter, the coefficients follow the declared axes in row-major
order, and the program receives the linked values on those axes. A
positive-definite matrix takes one predictor per entry of its lower Cholesky
factor, also in row-major order. The inverse link exponentiates the diagonal
and multiplies the factor by its transpose. Each matrix in a batch has its
own coordinates. The simplex link sets the first logit to zero and applies
the softmax separately to each simplex in a batch.

A neural `predictor=` module adds to the link-scale predictor of a scalar
`mu` with a formula, including a `NonlinearExpression`. For fresh rows, pass
the corresponding inputs as `predictor_data`.

#### Observations and response modifiers

Data read at each row come from columns of the same name. Scalars and data
on other axes come from `data2`. Additional observations contribute to the
joint likelihood. Include their values on fresh rows when predicting the
selected response. `log_likelihood()` returns pointwise scores for the named
response when its likelihood factors over rows.

A top-level observation takes `weights()` to scale its log likelihood. A
native law that declares recorded events takes `cens()` and `trunc()`, so
the event is scored before its enclosing marginalization sums out latent
values. A law with a declared error scale takes `se(error)` to use recorded
standard errors as the scale. `se(error, sigma = TRUE)` combines those errors
with the program's residual scale in quadrature. Poisson, negative binomial,
and geometric observations take `rate(exposure)` for counts accumulated
over the recorded exposure.

A top-level Gaussian observation can model residual dependence across rows
through its location formula. For instance, `~ x + ar(time=t, gr=series)`
declares a first-order autoregression within each series. With
`~ x + fcor(V)`, pass the fixed row covariance matrix `V` in `data2`.

In a joint formula, `set_rescor(True)` can correlate a top-level Gaussian or
Student observation with other responses declaring the same residual law.
The Student responses share the degrees of freedom of the joint observation.

The fit below reads a named program from a file and uses a formula for its
scale. New rows require the scale covariate `x`.

<!-- python: run -->
```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from quivers.formulas import fit

normal_source = """object Trial : FinSet 4
object Val : Real 1

program normal_with_scale : Trial -> Val
    let mu <- sample Normal(loc=0.0, scale=2.0)
    let sigma <- sample HalfNormal(scale=1.0)
    observe y : Trial <- Normal(loc=mu, scale=sigma)
    return mu

export normal_with_scale
"""
rows = pd.DataFrame({"y": [-0.8, 0.1, 0.5, 1.3], "x": [-1.0, 0.0, 0.5, 1.0]})
with TemporaryDirectory() as directory:
    path = Path(directory) / "responses.qvr"
    path.write_text(normal_source, encoding="utf-8")
    scale_fit = fit(
        program=(path, "normal_with_scale"),
        parameters={"sigma": "~ x"},
        response="y",
        data=rows,
        method="svi",
        num_steps=20,
        seed=3,
    )

new_rows = pd.DataFrame({"x": [0.25, 0.75]})
scales = scale_fit.posterior_linpred(
    parameter="sigma", transform=True, new_data=new_rows, num_samples=4
)
assert scales.shape == (1, 4, 2) and (scales > 0).all()
assert scale_fit.posterior_epred(new_data=new_rows, num_samples=4).shape == (1, 4, 2)
```

The next program marginalizes over a categorical latent value for each row.
The formula for `noise` varies across participants.

<!-- python: run -->
```python
import numpy as np
import pandas as pd

from quivers.formulas import fit, formula_to_qvr

program = """object Trial : FinSet 6
object Res : FinSet 3
object Val : Real 1

program around(trial_idx : Int[Fin Trial]) : Trial -> Val
    let res_logits <- sample Normal(loc=0.0, scale=1.0) [over=Res]
    let noise <- sample Beta(concentration1=1.0, concentration0=20.0)
    let res_probs = softmax(res_logits)
    marginalize r : Res <- Categorical(probs=res_probs) [over=Trial, reduction=logsumexp]
        let inside = real(dist <= halfwidth[r])
        let p = noise + (1.0 - 2.0 * noise) * inside
        observe accept : Trial <- Bernoulli(probs=p) [via=trial_idx]
    return noise

export around
"""
rng = np.random.default_rng(0)
data = pd.DataFrame(
    {
        "dist": rng.uniform(0.0, 4.0, 40),
        "accept": rng.uniform(size=40) < 0.5,
        "participant": np.repeat(["a", "b", "c", "d"], 10),
        "trial_idx": np.arange(40),
    }
)
formulas = {"res_logits": "~ 1", "noise": "~ 1 + (1 | participant)"}
print(
    formula_to_qvr(
        program=program,
        parameters=formulas,
        response="accept",
        data=data,
        data2={"halfwidth": np.array([1.0, 2.0, 3.0])},
    )
)
result = fit(
    program=program,
    parameters=formulas,
    response="accept",
    data=data,
    data2={"halfwidth": np.array([1.0, 2.0, 3.0])},
    method="svi",
    num_steps=20,
)
assert result.log_likelihood(num_samples=4)["accept"].shape == (1, 4, 40)
```

A `marginalize` without `over=` draws one value for every row, so the rows'
likelihoods multiply before it is summed out. Such a program has no
likelihood per row, and `loo` says so. A formula that varies over the rows
cannot feed the law of such a value: the program must state the per-row model
itself, with `[over=Trial]` on the block and `[via=...]` on the observation, as
above. `bf(program=..., parameters=..., response=...)` gives a program block in
a joint formula, where it can share group terms such as `(1 | p | g)` with the
other responses.

### Factor and vector responses

A factor response has one scalar code per row, even though its family assigns probabilities
across categories. `ResponseLayout` records the declared category order, including unobserved
pandas categories. `BayesianFit.category_labels` maps codes to the corresponding categories, and
`coefficient_labels` names the fitted non-reference coordinates. For three categories the
predictive draw is still a scalar, with three probabilities defining its law.

`cbind(a, b, c)` instead declares one joint vector event in the authored
component order. The `multinomial` and `dirichlet_multinomial` families model
nonnegative integer count vectors. The `dirichlet`, `dirichlet2`, and
`logistic_normal` families model strictly positive compositions whose rows
sum to one. Component axes remain separate from observation axes, even
when their cardinalities coincide.

```python
import pandas as pd
import torch
from quivers.formulas import families, fit

counts = pd.DataFrame({
    "a": [1, 2, 0, 3], "b": [2, 1, 0, 1], "c": [1, 0, 0, 2],
    "x": [-1.0, 0.0, 1.0, 2.0],
})
result = fit(
    "cbind(a, b, c) ~ x", data=counts,
    family=families["multinomial"].with_reference("b"),
    method="svi", num_steps=3, seed=7,
)
assert result.category_labels == ("a", "b", "c")
assert result.coefficient_labels == ("a", "c")
fresh = pd.DataFrame({"x": [0.2, 0.8], "trials": [5, 7]})
expected = result.posterior_epred(
    new_data=fresh, trials="trials", num_samples=2, seed=8,
)
predicted = result.posterior_predict(
    new_data=fresh, trials="trials", num_samples=2, seed=8,
)
assert expected.shape == predicted.shape == (1, 2, 2, 3)
torch.testing.assert_close(expected.sum(-1), torch.tensor([5., 7.]).to(expected).expand(1, 2, 2))
assert torch.equal(predicted.sum(-1), torch.tensor([5, 7]).expand(1, 2, 2))
```

Training count totals are inferred from each observed row. An explicit
`binomial_trials` value or column must agree with those totals. New-row
expectations and draws require `trials=integer_or_column` when training used
inferred totals; a fitted trial column can otherwise be reused.
`posterior_linpred` needs no trial counts. Zero trials produce the all-zero
event, and exact row totals must not exceed `2**53`.

`Family.with_reference(index_or_label)` selects one zero predictor coordinate;
the default is the first retained component. `dirichlet` uses a softmax mean
and total precision `phi`, whereas `dirichlet2` estimates every concentration
through an exponential predictor and has no reference. `logistic_normal`
uses correlated Normal log ratios against its selected component, with one
`sigma` per non-reference coordinate and an LKJ response correlation. It
requires a reference; `with_reference(None)` fails explicitly. Distributional
scale predictors and shared group effects retain these coordinate widths.

The additive log-ratio Normal has no analytic simplex mean in this interface.
Its `posterior_epred` thus requires explicit `mc_samples`; the method averages
native response samples in bounded chunks, with an isolated random seed.
The softmax of a Normal location is not generally the response expectation.

```python
import pandas as pd
from quivers.formulas import families, fit

compositions = pd.DataFrame({
    "a": [0.2, 0.3, 0.15, 0.4], "b": [0.3, 0.2, 0.25, 0.3],
    "c": [0.5, 0.5, 0.6, 0.3], "x": [-1.0, 0.0, 1.0, 2.0],
})
composition_fit = fit(
    "cbind(a, b, c) ~ x", data=compositions,
    family=families["logistic_normal"].with_reference("c"),
    method="svi", num_steps=3, seed=9,
)
new_rows = pd.DataFrame({"x": [0.2, 0.8]})
log_ratios = composition_fit.posterior_linpred(new_data=new_rows, num_samples=2)
mean_composition = composition_fit.posterior_epred(
    new_data=new_rows, num_samples=2, mc_samples=64, seed=10,
)
assert log_ratios.shape == (1, 2, 2, 2)
assert mean_composition.shape == (1, 2, 2, 3)
```

Vector event scores reduce the component axis once, giving one raw likelihood
value per row for posterior analysis. Likelihood weights multiply that joint
score. References change the predictor coordinate system while predictive
outputs retain the original component order. Native and checked-reference
execution support these kernels; external renderer capability remains a
separate family-specific check.

### COM-Poisson rate and response mean

`com_poisson` uses rate `mu=lambda` and positive dispersion `shape=nu`:
its mass is proportional to `lambda**y / factorial(y)**nu`. The default
location and shape links are log; the scalar shape prior is
`Gamma(0.01, 0.01)`. At `nu=1` this is Poisson, but elsewhere the rate
usually differs from the response mean. `posterior_linpred(transform=True)`
returns the rate; `posterior_epred` computes the normalized response mean.
The generated source passes `log_rate=eta` directly, avoiding an unnecessary
exponential when the rate itself would overflow.

```python
from quivers.formulas import formula_to_qvr

com_source = formula_to_qvr(
    "y ~ x", data=pd.DataFrame({"y": [0, 1, 3], "x": [-1., 0., 1.]}),
    family="com_poisson", fixed_parameters={"shape": 1.5},
)
assert "COMPoisson(log_rate=" in com_source
```

This rate convention matches the pinned brms
[compiled Stan density](https://github.com/cran/brms/blob/b124949c14067aa658b176d26477ccf715881bf9/inst/chunks/fun_com_poisson.stan).
But its released [R distribution helpers](https://github.com/cran/brms/blob/b124949c14067aa658b176d26477ccf715881bf9/R/distributions.R#L1222-L1300)
use a mode-like parameter `m`, with rate `lambda=m**nu`; the released
[prediction helper](https://github.com/cran/brms/blob/b124949c14067aa658b176d26477ccf715881bf9/R/posterior_predict.R#L571)
passes its fitted `mu` to that helper unchanged. QVR uses the compiled
rate law consistently for fitting, expectations, and predictive draws.
Comparisons against those R helpers must first convert
`m=lambda**(1/nu)`; agreement of parameter names would not establish
agreement of response laws.

Native and checked-reference execution support this family. Normalization
and moments use certified bounded sums; inability to certify a result
raises explicitly. Sampling uses a separate exact rejection envelope with
a proposal budget. No CDF, censoring, or truncation capability is implied.

### Count dispersion and a zero atom at a quantile

`discrete_weibull` predicts the survival parameter `q` through a logit
link and uses a positive `shape`, whose distributional link is log.
Its count probabilities are `q**(k**shape) - q**((k+1)**shape)`.
The parameter called `mu` in the formula interface is thus a probability,
not the response mean. `posterior_linpred(transform=True)` returns this
parameter; `posterior_epred` evaluates the response mean's infinite
tail sum. A bounded numerical calculation must certify its omitted tail
or refuse the requested moment.

`negbinomial2` instead predicts a response mean with a log link. Its
positive `sigma` is reciprocal shape, giving variance
`mu + sigma * mu**2`. It is not a response standard deviation. The
frontend reuses `NegativeBinomial(total_count=1/sigma, probs=mu/(mu+1/sigma))`.
The scalar default `Gamma(0.4, 0.3)` is a prior on `sigma` itself,
following the [pinned brms family definition](https://github.com/cran/brms/blob/b124949c14067aa658b176d26477ccf715881bf9/R/family-lists.R).
It does not match the prior induced by the existing `negative_binomial`
family's `disp ~ Gamma(2, 2)`. A distributional `sigma` predictor uses
the log link and priors on its coefficients.

`zero_inflated_asym_laplace` models a continuous quantile with an added
atom at zero. Its `mu` is the `quantile` parameter's quantile of the
continuous component; adding the atom changes the whole response's
quantiles. `sigma` has a log link, while `quantile` and `zi` have
logit links. At zero the observation log score is `log(zi)`; elsewhere
it is `log(1-zi)` plus the asymmetric Laplace log density. Its expected
response is `(1-zi) * (mu + sigma*(1-2*quantile)/(quantile*(1-quantile)))`.
The exact atom remains part of predictive draws and raw pointwise
likelihoods.

All three use the existing `fixed_parameters` and `distributional`
interfaces. For instance, the following source keeps the component's
quantile fixed while regressing its scale and zero probability:

```python
import pandas as pd
from quivers.formulas import formula_to_qvr

quantile_data = pd.DataFrame({
    "response": [0.0, -0.2, 0.4, 0.0],
    "x": [-1.0, 0.0, 1.0, 2.0],
    "z": [0.2, -0.3, 0.1, 0.5],
})
quantile_source = formula_to_qvr(
    "response ~ x",
    data=quantile_data,
    family="zero_inflated_asym_laplace",
    fixed_parameters={"quantile": 0.35},
    distributional={"sigma": "~ z", "zi": "~ x"},
)
```

The [formal kernels](../semantics/programs.md#discrete-weibull-counts)
distinguish the count law, mixed atom/density law, and reciprocal
dispersion map. Their parameters remain runtime values; these family
names add no new program-header syntax.

### Skew, shifted, and extreme-value regressions

A family name determines which response quantity the main predictor
describes. These four parameterizations use different quantities:

| Formula family | Main parameter | Auxiliary links |
| --- | --- | --- |
| `skew_normal` | response mean `mu`, identity link | log for response standard deviation `sigma`; identity for skewness `alpha` |
| `shifted_lognormal` | Normal location of `log(y - ndt)`, identity link | log for log-scale `sigma` and nondecision time `ndt` |
| `frechet` | positive response mean `mu`, log link | `logm1` for `nu`, with inverse `1 + exp(eta)` |
| `gen_extreme_value` | response location `mu`, identity link | log for scale `sigma`; identity for shape `xi` |

In a skew-normal model the formula specifies a response mean and standard deviation. For the
native skew-normal constructor, the compiler computes `delta = alpha / sqrt(1 + alpha**2)`, then
`scale = sigma / sqrt(1 - 2*delta**2/pi)` and `loc = mu - scale*delta*sqrt(2/pi)`. Query
`posterior_epred` to recover the formula's mean parameter `mu`.

For shifted lognormal responses, `ndt` shifts the entire positive
component, and every observation must exceed it. The response expectation
is `ndt + exp(mu + sigma**2/2)`. A main linear predictor or its transformed
value is thus distinct from a response expectation. A fixed
`ndt` must be below every observed response; scalar-prior initialization
also needs to respect that support.

Fréchet regression uses `scale = mu / Gamma(1 - 1/nu)`. The `logm1`
link keeps `nu > 1`, giving a finite response mean. It does not ensure a
finite variance, which requires `nu > 2`. The native Fréchet kernel
separately allows any positive concentration.

GEV's `mu` is location. Its expectation includes a shape-dependent
correction and exists only for `xi < 1`; at `xi=0`, the correction is
`sigma * EulerGamma`. QVR uses a direct shape with an identity link.
The pinned brms release uses a different default shape link and an
additional [scalar-shape transformation](https://github.com/cran/brms/blob/b124949c14067aa658b176d26477ccf715881bf9/inst/chunks/fun_scale_xi.stan)
whose bounds depend on the observed responses, location, and scale.
Matching the conditional density does not establish that same shape prior.

These conversions agree with the released
[likelihood code](https://github.com/cran/brms/blob/b124949c14067aa658b176d26477ccf715881bf9/R/stan-likelihood.R)
and [response-expectation code](https://github.com/cran/brms/blob/b124949c14067aa658b176d26477ccf715881bf9/R/posterior_epred.R)
where their parameter policies coincide.

Scalar `sigma` defaults to `HalfCauchy(2)`, and skewness `alpha` to
`Normal(0, 4)`. The shifted-lognormal scalar `ndt` prior is
`Uniform(0, min(response))`, retaining the observed support. A
regressed `ndt` remains the exponential of its predictor; there is no
hidden rescaling by the smallest response. Initialization must respect
that support, especially for small responses; the fitting API accepts
[named initial values](../api/formulas/fit.md#named-initial-values)
on the latent parameters' natural scales.

The Fréchet scalar `nu` prior is `Gamma(2, 0.1)` conditioned on `nu > 1`
with its interval-mass normalizer. A custom scalar prior is restricted
in the same way; an explicitly restricted prior must have a literal
lower bound at least one. A regressed `nu` requires `logm1`, so the
response-mean conversion cannot silently enter an undefined regime.
GEV's scalar `xi` default is `Normal(0, 0.3)` on its direct real shape.
Predicted means require the finite-moment domain; response sampling
and linear predictors remain distinct operations.

```python
import pandas as pd
from quivers.formulas import formula_to_qvr

response_times = pd.DataFrame({
    "reaction": [0.7, 1.1, 1.5, 0.9],
    "x": [-1.0, 0.0, 1.0, 2.0],
    "z": [0.0, 1.0, -1.0, 0.5],
})
shifted_source = formula_to_qvr(
    "reaction ~ x",
    data=response_times,
    family="shifted_lognormal",
    fixed_parameters={"ndt": 0.1},
    distributional={"sigma": "~ z"},
)
```

The shape, skewness, and time-shift parameters are runtime real values.
They do not introduce static type indices or additional syntax in a
program header. Distributional formulas and fixed parameters use the
same interfaces as for the existing response families.

### Zero-inflated and hurdle counts

A zero-inflated count model adds a structural zero to a count distribution
that can already produce zero. Its `zi` parameter is the probability of the
structural zero, so the total zero probability also includes the component's
zero mass. A hurdle model instead uses `hu` for the entire zero probability
and conditions its count component to be positive. Poisson and
negative-binomial hurdle models use this same `hu` role, including
fixed parameters, prior selection, and distributional predictors.

For `zero_inflated_negbinomial` and `hurdle_negbinomial`, the location
predictor gives the untruncated negative-binomial mean $\mu$. The positive
`shape` parameter gives variance $\mu+\mu^2/\mathrm{shape}$ before inflation
or truncation. Native parameters are `total_count=shape` and
`probs=mu/(mu+shape)`, using PyTorch's negative-binomial probability
convention. The existing `negative_binomial` family calls this same
dispersion auxiliary `disp`.

`zero_inflated_binomial` and `zero_inflated_beta_binomial` use a success
probability as location, with `binomial_trials` giving the trial count.
The beta-binomial additionally uses precision `phi`, giving component
concentrations `mu*phi` and `(1-mu)*phi`. For instance, this model allows a
separate predictor for the structural-zero probability:

```python
import pandas as pd
from quivers.formulas import fit

count_data = pd.DataFrame({
    "successes": [0, 1, 0, 2, 4],
    "trials": [0, 4, 3, 5, 6],
    "x": [-1.0, -0.5, 0.0, 0.5, 1.0],
    "z": [0.2, -0.1, 0.4, 0.0, 0.5],
})
count_fit = fit(
    "successes ~ x", data=count_data,
    family="zero_inflated_beta_binomial", binomial_trials="trials",
    distributional={"zi": "~ z"}, method="svi", num_steps=10, seed=7,
)
new_counts = pd.DataFrame({
    "x": [-0.25, 0.75], "z": [0.1, 0.3], "trials": [0, 8],
})
counts_mean = count_fit.posterior_epred(new_data=new_counts, num_samples=5)
counts_rep = count_fit.posterior_predict(new_data=new_counts, num_samples=5)
assert counts_mean.shape == counts_rep.shape == (1, 5, 2)
assert (counts_mean[..., 0] == 0).all()
assert (counts_rep[..., 0] == 0).all()
```

Zero trials require a zero response and produce a zero prediction.
For the three zero-inflated families, `posterior_epred` multiplies the
component mean by `1-zi`. The hurdle negative-binomial expectation instead
divides its component mean by the component's positive probability before
multiplying by `1-hu`. `posterior_linpred(transform=True)` returns the
component mean or success probability, not this mixture expectation.
At native negative-binomial `probs=0`, the hurdle's positive component uses
the limiting point mass at one; its full response expectation is `1-hu`.

### Response-time families

`exgaussian` models a response as a Normal component plus an independent
Exponential component. The formula predictor gives the response mean `mu`, not
the Normal component's mean: compilation uses `loc = mu - beta`, Normal scale
`sigma`, and Exponential rate `1 / beta`. `inverse_gaussian` likewise predicts
the response mean, with variance `mu**3 / shape`. Both parameterizations follow
[brms's response-distribution definitions](https://paulbuerkner.com/brms/articles/brms_families.html#response-time-models).

```python
import pandas as pd
from quivers.formulas import formula_to_qvr

latency_data = pd.DataFrame({
    "latency": [0.3, 0.8, 1.1, 1.8],
    "condition": [-1.0, -1.0, 1.0, 1.0],
})
latency_source = formula_to_qvr(
    "latency ~ condition", data=latency_data, family="exgaussian",
    distributional={"beta": "~ condition"},
    fixed_parameters={"sigma": 0.2},
)
positive_source = formula_to_qvr(
    "latency ~ condition", data=latency_data, family="inverse_gaussian",
    distributional={"shape": "~ condition"},
)
```

The ExGaussian sampler adds reparameterized Normal and Exponential draws.
The inverse Gaussian sampler has no rejection loop and uses implicit CDF
derivatives for gradients, with common tail-density factors canceled before
evaluation. Independent SciPy densities and CDFs, numerical derivative checks,
Monte Carlo moments and moment gradients, and SVI/HMC/NUTS execution are covered
in `tests/continuous/test_response_time_families.py` and
`tests/test_formula_distributional.py`. External transpilation backends
reject both families with explicit unsupported-family diagnostics.

### Joint reaction times and decisions

The `wiener` family models two measurements jointly: (i) a positive reaction
time and (ii) the boundary reached by a diffusion process. Write
`rt | dec(choice) ~ condition`, or pass `decision="choice"` alongside
`"rt ~ condition"`. Numeric choices must be exactly `0` for the lower boundary
or `1` for the upper boundary; the strings `"lower"` and `"upper"` are also
accepted. Boolean, fractional, missing, and other choice values are rejected.

The location predictor is drift `mu`. The auxiliary parameters are boundary
separation `bs > 0`, nondecision delay `ndt >= 0`, and starting fraction
`0 < bias < 1`; diffusion variance is fixed to one. Their default links are
identity, log, log, and logit, respectively. Each auxiliary can be fixed or
given a distributional formula through the existing formula interface.
Observed times must be finite, positive, and greater than a fixed delay.

This fit includes a decision column and a likelihood weight, then predicts
fresh rows containing only the covariate:

```python
import pandas as pd
import torch
from quivers.formulas import fit

rt_data = pd.DataFrame({
    "rt": [0.3, 0.4, 0.5, 0.6],
    "choice": ["lower", "upper", "lower", "upper"],
    "condition": [-0.2, 0.0, 0.3, 0.8],
    "importance": [0.0, 0.5, 1.0, 2.0],
})
rt_fit = fit(
    "rt | dec(choice) + weights(importance) ~ condition",
    data=rt_data,
    family="wiener",
    fixed_parameters={"bs": 1.2, "ndt": 0.1, "bias": 0.4},
    method="svi",
    num_steps=5,
    seed=11,
)
new_trials = pd.DataFrame({"condition": [-0.3, 0.7]})
signed = rt_fit.posterior_predict(new_data=new_trials, num_samples=3, seed=17)
decoded = rt_fit.posterior_response(new_data=new_trials, num_samples=3, seed=17)
assert signed.shape == decoded.value.shape == (1, 3, 2)
assert decoded.decision_labels == ("lower", "upper")
torch.testing.assert_close(signed, decoded.value * (2 * decoded.decision - 1))
mean_rt = rt_fit.posterior_epred(new_data=new_trials, num_samples=3)
choices = rt_fit.posterior_choice_probs(new_data=new_trials, num_samples=3)
assert mean_rt.shape == (1, 3, 2)
assert choices.shape == (1, 3, 2, 2)
torch.testing.assert_close(choices.sum(-1), torch.ones_like(mean_rt))
```

`posterior_predict` preserves the native signed representation: positive times
indicate the upper boundary and negative times indicate the lower boundary.
`posterior_response` returns a `ResponseDraws` record with positive `value`
times and matching integer `decision` codes from the same joint draw. It
decodes one prediction call; it does not draw the time and choice separately.
`posterior_epred` returns expected positive time, including delay, while
`posterior_choice_probs` returns lower/upper probabilities. The latter is also
available as `posterior_epred(component="decision")`.

`Formula.modifiers` is one immutable `ResponseModifiers` record holding the
checked `weights` and `decision` columns. Matching surface and keyword
declarations agree; conflicting column names fail. The compiler retains
positive times in the formula metadata and emits typed raw-time and Boolean
choice inputs, followed by the visible adaptation
`let rt = formula_response * (2.0 * real(formula_decision) - 1.0)`.
Thus `log_likelihood()` evaluates the joint time-and-choice density, and
`analysis().observed_data` retains the original positive times. Weights scale
that joint likelihood during fitting; raw likelihoods and the conditional
response sampling law remain unweighted.

The default auxiliary priors are `Gamma(1.0, 1.0)` for `bs`,
`LogNormal(-2.0, 0.5)` for `ndt`, and `Beta(1.0, 1.0)` for `bias`.
These are QVR defaults. A learned scalar delay starts at one quarter of the
minimum observed time; a regressed log delay with an intercept receives the
corresponding coefficient center. Explicit `initial_values` override these
centers without changing the prior or adding an offset.

Native Torch execution and the checked reference implement the joint law.
Sampling uses one-sided first-passage proposals with certified density-ratio
comparisons, with explicit term, precision, and proposal budgets; exhaustion
raises an error. There is no discretized diffusion fallback. External
transpilation targets refuse Wiener explicitly. The signed kernel,
choice probabilities, and moment conventions are specified in
[Programs as kernels](../semantics/programs.md#62-joint-reaction-time-and-decision-responses).

### Positive hurdle regressions

Use `hurdle_gamma` or `hurdle_lognormal` for nonnegative responses with a
structural zero process and a positive component. The `hu` parameter gives the
probability of zero. Each component parameter and `hu` can be regressed,
assigned a prior, or fixed on its natural scale:

```python
import pandas as pd
from quivers.formulas import fit

amounts = pd.DataFrame({
    "amount": [0.0, 0.2, 0.7, 0.0],
    "x": [-1.0, 0.0, 1.0, 2.0],
    "z": [0.2, -0.3, 0.0, 0.5],
})
hurdle_fit = fit(
    "amount ~ x",
    data=amounts,
    family="hurdle_gamma",
    distributional={"hu": "~ z"},
    fixed_parameters={"shape": 0.4},
    method="svi",
    num_steps=10,
    seed=19,
)
mean_amounts = hurdle_fit.posterior_epred(num_samples=5)
assert mean_amounts.shape == (1, 5, 4)
```

For Gamma, the main predictor's inverse link gives the positive-component mean
`mu`, and `shape` gives its shape. The complete response mean is `(1-hu)*mu`.
For LogNormal, the main predictor gives the underlying Normal mean `mu`, and
`sigma` gives its standard deviation. Its response mean is
`(1-hu)*exp(mu + sigma**2/2)`. `posterior_epred` includes these component moments
and hurdle weights; `posterior_linpred` reports the selected predictor.

Fixed `hu=0` recovers the positive component, and fixed `hu=1` gives a point
mass at zero. Native sampling draws the structural zero gate exactly, while
likelihood derivatives remain available for fitting observed responses.
External backend emission reports these native families as unsupported.

### Zero-inflated beta regression

Use `zero_inflated_beta` for responses with exact zeros and continuous values
strictly below one. `zi` is the zero-atom probability; `mu` is the mean of the
interior Beta component, and `phi` is its precision. The response expectation is
`(1 - zi) * mu`:

```python
import pandas as pd
from quivers.formulas import fit

proportions = pd.DataFrame({
    "fraction": [0.0, 0.2, 0.7, 0.0],
    "x": [-1.0, 0.0, 1.0, 2.0],
    "z": [0.2, -0.3, 0.0, 0.5],
})
zero_beta_fit = fit(
    "fraction ~ x",
    data=proportions,
    family="zero_inflated_beta",
    distributional={"zi": "~ z"},
    fixed_parameters={"phi": 8.0},
    method="svi",
    num_steps=10,
    seed=13,
)
interior_means = zero_beta_fit.posterior_linpred(transform=True, num_samples=5)
response_means = zero_beta_fit.posterior_epred(num_samples=5)
assert interior_means.shape == response_means.shape == (1, 5, 4)
```

Both `phi` and `zi` can be regressed or fixed, with log and logit links by
default. Fixed `zi=0` gives an ordinary Beta distribution; fixed `zi=1` gives a
point mass at zero. Observations equal to one require the
`zero_one_inflated_beta` family. The emitted QVR reuses that native distribution
with its conditional one-atom probability `coi` fixed at zero, so zero-only
inflation creates no one-atom latent or prior. External backend emission follows
the native family's capability checks and reports unsupported targets.

### Spline proportional hazards

A `cox` regression predicts a positive hazard multiplier, with default
`mu = exp(eta)`. Its baseline is a normalized mixture of M-splines:
`sbhaz` gives positive simplex weights, while the ordinary intercept
controls the overall hazard rate. Increasing the transformed predictor
thus increases risk at each time; it does not increase expected event time.

```python
import pandas as pd
from quivers.formulas import families, fit

followup = pd.DataFrame({
    "time": [0.2, 0.5, 0.8, 1.4, 2.0],
    "exposure": [-1.0, 0.0, 1.0, 0.3, 0.2],
})
survival_fit = fit(
    "time ~ exposure", data=followup,
    family=families["cox"].with_baseline(df=5, degree=3),
    method="svi", num_steps=2, seed=14,
)
fresh_followup = pd.DataFrame({"exposure": [0.2, -0.1]})
rates = survival_fit.posterior_linpred(
    transform=True, new_data=fresh_followup, num_samples=2,
)
times = survival_fit.posterior_predict(
    new_data=fresh_followup, num_samples=2, seed=15,
)
mean_times = survival_fit.posterior_epred(
    new_data=fresh_followup, num_samples=2, mc_samples=64, seed=15,
)
assert rates.shape == times.shape == mean_times.shape == (1, 2, 2)
```

Automatic knots use training event quantiles and the full training follow-up
span; exact events determine interior quantiles, while censored follow-up
and active interval upper endpoints determine the boundary span. Subsets are
selected before this calculation. Fresh predictor rows cannot rebuild knots.
An explicit immutable
`MSplineBasis` can instead be passed to `with_baseline(basis)`. The generated
QVR retains one coefficient table and contracts it with `sbhaz`, independently
of the number of observation rows. `priors={"sbhaz": "Dirichlet(2.0)"}`
changes every concentration; a vector prior gives separate concentrations.
`get_prior` reports the resulting source call.

The baseline integrates to one over the finite knot interval. In the tail, the model continues
at the positive hazard of the last knot. Consequently events beyond the training interval remain
possible and the response law is normalized with finite moments at fixed parameters. The
[hazard guide](continuous-families.md#positive-time-spline-hazards) defines the source types and
the knot selection policy.

Response sampling uses the retained inverse cumulative hazard. No closed
response mean is provided, so `posterior_epred` requires an explicit
`mc_samples` budget and reports a simulation average. The shared collector
uses chunks of at most 64 and restores the caller's random state. These
examples contain exact event times. Recorded censoring events use the common
`cens(status, upper)` response modifier and the same survival law.

A grouping factor can select a separate normalized baseline profile without
adding a varying coefficient to the rate predictor:

```python
import pandas as pd
from quivers.continuous import MSplineBasis
from quivers.formulas import families, fit

followup = pd.DataFrame({
    "y": [0.2, 0.5, 1.0, 1.5], "x": [-1.0, 0.0, 1.0, 0.5],
    "site": ["a", "b", "a", "b"],
})
site_fit = fit(
    "y ~ x", data=followup,
    family=families["cox"].with_baseline(
        MSplineBasis((0.0, 2.0), (), degree=1), by="site",
    ),
    method="svi", num_steps=1, seed=7,
)
fresh_sites = pd.DataFrame({"x": [0.0, 0.5], "site": ["a", "new"]})
site_times = site_fit.posterior_predict(
    new_data=fresh_sites, num_samples=2, seed=13,
    allow_new_levels=True, sample_new_levels="gaussian", re_formula="~0",
)
assert site_times.shape == (1, 2, 2) and (site_times > 0).all()
```

Every site shares the retained basis and has its own `sbhaz` simplex. The
compiler contracts its profile once per group, then gathers profiles through
the checked row-to-group map. `re_formula="~0"` removes varying rate effects
but retains baseline conditioning. The `uncertainty` and `old_levels` policies
use the same donor identity for baseline profiles and ordinary group effects.
For `gaussian`, a new profile follows its Dirichlet prior, while supported
Normal/LKJ rate effects follow their fitted conditional laws; the policy does
not approximate a simplex with a Gaussian. Repeated new identities share one
profile. Direct lens users can retain a structural group with
`formula_from_data(..., groups=("site",))` without introducing a random term.

### Censored extended Beta regression

The `xbeta` family generates a Beta component with mean `mu` and precision
`phi`, extends its unit interval by `kappa` on each side, then censors the
result at zero and one. This mechanism creates both boundary masses from
the same three component parameters. It may be useful when bounded
measurements reach their recording limits.

```python
import pandas as pd
from quivers.formulas import fit

bounded = pd.DataFrame({"y": [0.0, 0.3, 1.0, 0.7], "x": [-1.0, 0.0, 1.0, 2.0]})
bounded_fit = fit(
    "y ~ x", data=bounded, family="xbeta",
    fixed_parameters={"phi": 4.0, "kappa": 0.2},
    method="svi", num_steps=2, seed=9,
)
fresh = pd.DataFrame({"x": [-0.5, 1.5]})
component_means = bounded_fit.posterior_linpred(transform=True, new_data=fresh, num_samples=3)
response_means = bounded_fit.posterior_epred(new_data=fresh, num_samples=3)
responses = bounded_fit.posterior_predict(new_data=fresh, num_samples=3, seed=12)
assert component_means.shape == response_means.shape == responses.shape == (1, 3, 2)
```

`posterior_linpred(transform=True)` returns the underlying Beta mean;
`posterior_epred` integrates the censored response, including both atoms.
It uses bounded deterministic quadrature and raises if its numerical
budget cannot certify the requested moments. Both `phi` and `kappa` can
be fixed or regressed using the common `distributional` interface. Setting
`kappa=0` gives ordinary Beta responses. The default scalar extension prior
is `Gamma(0.01, 0.01)` on the natural scale. Distributional coefficient
priors follow QVR's common coefficient rules; they do not reproduce brms's
default Student-t prior on a log-extension predictor.

### Quantile regression and fixed auxiliary parameters

The location parameter of an asymmetric Laplace model is the selected response quantile. To hold
an auxiliary parameter constant on its natural scale, set it in `fixed_parameters`. The compiler
emits a deterministic binding, so inference allocates no latent coordinate for that parameter.
For instance, `fixed_parameters={"sigma": 0.5}` fixes the residual scale of a Gaussian model.

```python
import pandas as pd
from quivers.formulas import fit, get_prior

quantile_data = pd.DataFrame({
    "y": [-0.5, 0.2, 0.7, 1.2],
    "x": [-1.0, 0.0, 1.0, 2.0],
})
quantile_fit = fit(
    "y ~ x",
    data=quantile_data,
    family="asym_laplace",
    fixed_parameters={"quantile": 0.9},
    method="svi",
    num_steps=10,
)
assert "let quantile = 0.9" in quantile_fit.qvr_source
assert "quantile" not in get_prior(
    "y ~ x", data=quantile_data, family="asym_laplace",
    fixed_parameters={"quantile": 0.9},
)
```

The density is `q * (1-q) / sigma * exp(-rho_q((y-mu)/sigma))`, where
`rho_q(u) = u * (q - I[u < 0])`. Thus the probability below `mu` is `q`.
At `q=0.5`, this equals a Laplace distribution with scale `2 * sigma`;
`sigma` is the check-loss scale, not the response standard deviation.
The native implementation also provides CDF and inverse-CDF evaluation and
reparameterized draws through a difference of two exponential variables.
These parameterizations are checked against
[brms's definition](https://paulbuerkner.com/brms/articles/brms_families.html#quantile-regression)
and an independent SciPy density in `tests/continuous/test_asymmetric_laplace.py`.
External transpilation backends reject this family with an explicit
unsupported-family diagnostic.

Fixed parameters cannot also have distributional formulas or prior overrides.
Quantiles must lie strictly between zero and one, scales must be positive, and
inflation probabilities may include either endpoint. If the quantile is left
unfixed, its default prior is `Beta(2.0, 2.0)`; it may also have a distributional
formula with a logit link.

### Distributional regression and link selection

A **distributional regression** gives a response parameter its own predictor. For
instance, a Gaussian model may let both the mean and the residual scale vary with
observed predictors. `distributional` maps an auxiliary parameter to its formula;
`"~ z"` and `"sigma ~ z"` are equivalent when the parameter is `sigma`.

```python
import pandas as pd
from quivers.formulas import families, formula_to_qvr

frame = pd.DataFrame({
    "y": [0.1, 1.0, -0.5, 0.7],
    "x": [-1.0, 0.0, 1.0, 2.0],
    "z": [0.0, 1.0, -1.0, 0.5],
    "group": ["a", "a", "b", "b"],
})
source = formula_to_qvr(
    "y ~ x + (1 | group)",
    data=frame,
    family=families["gaussian"].with_links(sigma="softplus"),
    distributional={"sigma": "~ z + (1 | group)"},
    priors={"dpar_sigma_intercept": "Normal(0.0, 1.0)"},
)
```

The mean and scale predictors have separate coefficients and group effects. The
scale predictor's names start with `dpar_sigma_`: its intercept is
`dpar_sigma_intercept`, the slope of `z` is `dpar_sigma_beta_z`, and its group
scale is `dpar_sigma_sigma_group_Intercept`. Both predictors share the same
coding of `group`, so each row refers to the same group in both predictors.
The group effects themselves are independent across predictors unless their
blocks carry the same explicit ID, such as `(1 | effects | group)` in both
formulas.

`fit` accepts the same `distributional` mapping and retains the evaluated design
matrices in `BayesianFit.distributional`. Each predictor supports the existing
fixed terms, transforms, and group effects. The compiler evaluates
these design matrices once, then emits one QVR program; optimization does not
reparse formulas. Group coding or row-count conflicts fail before inference.

Unspecified auxiliary parameters retain their scalar priors from the family
registry. A regressed parameter instead receives priors on its coefficients;
for instance, the prior on `dpar_sigma_intercept` describes the scale predictor
before its inverse link. Giving a prior for `sigma` itself at the same time
raises an error. `fixed_prior` and `random_scale_prior` apply to both location
and auxiliary predictors, with the same column autoscaling rules.

[`Family.with_links`](../api/formulas/family.md#quivers.formulas.family.Family.with_links)
returns a family value with selected links, using `mu` for location and auxiliary
parameter names for other predictors. For instance,
`families["bernoulli"].with_links(mu="probit")` chooses probit regression.
The link registry includes `identity`, `logit`, `log`, `softmax`, `inverse`,
`probit`, `probit_approx`, `cloglog`, `cauchit`, `sqrt`, `inverse_square`, `logm1`,
`log1p`, `softplus`, `squareplus`, `softit`, and `tan_half`. Each family
parameter admits exactly the links brms admits for it: the location links of
the brms family lists and the `links_dpars` table for auxiliary parameters
(for instance `log`, `identity`, `softplus`, and `squareplus` for `sigma`).
Any other choice is refused with an error naming the family, the parameter,
and the admissible links, so `families["lognormal"].with_links(mu="log")`
fails while `families["gaussian"].with_links(mu="logit")` is accepted, as in
brms. As a stated extension beyond brms, the real-valued location of
`gaussian`, `student_t`, and `skew_normal` also admits `log1p`, `sqrt`,
`inverse_square`, `logm1`, and `tan_half`, whose inverses are real-valued.
Link names describe the forward link;
the compiler emits its inverse. `sqrt` thus squares the predictor, while
`inverse_square` emits its reciprocal square root. Positive and probability
parameters must still lie in their distribution's support. Categorical models
require softmax. Ordinal link support depends on the construction, as
described in [ordinal families](#ordinal-families-thresholds-and-category-specific-effects).
The default cumulative logit/probit paths retain `OrderedLogistic` and
`OrderedProbit`, respectively.

`squareplus` maps a real predictor to a positive parameter through
`(eta + sqrt(eta**2 + 4)) / 2`. `softit` maps it to a probability
through `softplus(eta) / (1 + softplus(eta))`. These are the
[released brms inverse links](../semantics/programs.md#inverse-links-as-value-maps).
The compiler stages shared intermediate values and uses equivalent
forms that avoid cancellation and overflow in large finite predictors.
Their value and first/second derivative checks include the origin and
tail regimes in `tests/test_formula_link_tails.py`.

```python
from quivers.formulas import families

positive_scale = families["gaussian"].with_links(sigma="squareplus")
softit_bernoulli = families["bernoulli"].with_links(mu="softit")
```

Use `positive_scale` with a distributional scale predictor such as
`distributional={"sigma": "~ z"}`. A scalar scale prior is unchanged
when no scale predictor is given. Link selection changes the
deterministic value map, without introducing a new program-header form.

For binomial, beta-binomial, and their zero-inflated variants,
`binomial_trials` is either one common nonnegative integer or the name of a
data column with one trial count per row:

<!-- python: skip -->
```python
fit(
    "successes ~ condition + (1 | participant)",
    data=df,
    family="binomial",
    binomial_trials="trials",
)
```

Trial counts must satisfy `0 <= n <= 2**53`. This family-specific bound
preserves exact integer representation in native float64 arithmetic; the
language's general `Int` carrier remains signed 64-bit. Boolean, fractional,
nonfinite, negative, and out-of-range values are refused at fitting and prediction.
Zero trials are allowed; their observed and predicted counts must be zero.

Native Binomial, BetaBinomial, NegativeBinomial, Poisson, and the four count-mixture
kernels use float64 parameters, log scores, and moments. Learned heads may
remain float32: promotion retains their autograd connections, and gradients
return in the heads' original dtype. Pass large trial counts as integer
arrays or integer source literals so their original values reach validation;
promoting an already-rounded float32 count preserves its rounded value.
Scores still use floating-point arithmetic. Native arithmetic-count kernels
and their checked reference adapters reject original finite observations
outside `[-2**53, 2**53]` before conversion. This is distinct from a support
violation within that numerical range, which has zero mass when distribution
argument validation is disabled. Categorical and ordinal responses retain
exact category-index comparisons instead of applying this arithmetic ceiling.

The emitted binomial likelihood is `Binomial(trials, sigmoid(eta))`. The negative-binomial family
uses the NB2 form [@cameron1986econometric], with mean $\mu$ and variance
$\mu + \mu^2 / \mathrm{disp}$: `mu = exp(eta)`, `disp > 0`, and the compiler emits
`NegativeBinomial(disp, mu / (mu + disp))`, matching QVR's
`(total_count, probs)` convention.

Formula parameters follow regression conventions. For a Gamma model, the mean `mu` and shape
`shape` give the call `Gamma(shape, shape / mu)`. Beta regression uses the mean `mu` and
precision `phi` [@ferrari2004beta], which give `Beta(mu * phi, (1 - mu) * phi)`. Student-t gives
`nu`, `mu`, and `sigma` to the QVR constructor in `(df, loc, scale)` order.

Zero-inflated [@lambert1992zip] and hurdle Poisson models use `zi` as the probability of a
structural zero and `mu` as the Poisson rate. Exponential and geometric regressions predict
their means and use `1 / mu` for the exponential rate and `1 / (1 + mu)` for geometric success
probability. The Weibull mean `mu` determines the constructor scale through
`scale = mu / Gamma(1 + 1 / shape)`, following the
[brms response parameterizations](https://paulbuerkner.com/brms/articles/brms_families.html).
Lognormal models predict the Normal location of the log response, and von Mises models predict
its circular location.

### Unordered categorical mixed models

Adding one constant to every logit leaves the softmax unchanged, so without a
constraint many coefficient settings give the same probabilities. Fixing category
zero's logit at zero removes that direction, and the other logits compare each category
with the reference. With logits `[0, 0, 0]`, for instance, each category has
probability `1/3`.

The categorical family takes the sorted distinct values of an integer
response as its categories, as brms does. A factor response uses its
declared levels. The compiler indexes the `K` categories from zero and
uses the first label as the default reference. Every fixed-effect
coefficient and random effect is thus a vector of `K - 1` logits.
The compiler prepends the reference logit of zero and applies softmax to
the resulting `K`-vector of each row. This parameterization removes the
unidentified common shift in an unconstrained set of `K` logits.

<!-- python: skip -->
```python
choice_fit = fit(
    "choice ~ surprisal + condition + (1 + surprisal | participant)",
    data=choices,
    family="categorical",
    method="nuts",
)
```

Random effects for each class default to the
[non-centered parameterization](https://mc-stan.org/docs/stan-users-guide/efficiency-tuning.html),
which transforms standard Normal innovations into coefficients.
`reparameterize="centered"` instead draws the coefficients directly under
the same Gaussian covariance model. The retained category labels and
coefficient views agree across these choices.

An external categorical predictor may return either the `K - 1`
non-reference logits with shape `(N, K - 1)` or a full `(N, K)` logit
matrix. In the latter case, `fit` subtracts the reference-category logit
before combining the predictor with formula terms. A binary categorical
predictor may also return shape `(N,)`.

### Mixture regressions

In a mixture each response comes from one of several component distributions, and the
likelihood sums their weighted densities, so fitting need not assign a component to
each observation. `family="mixture"` with `mixture_components=K` is brms's
`mixture(gaussian, nmix = K)`: every component has its own coefficients and scale, the
mixing proportions share one Dirichlet simplex, and the component intercepts are ordered
to remove the relabelled modes [@stephens2000labels].
[`mixture`](../api/formulas/index.md#quivers.formulas.mixture) builds mixtures of other and
of different families, with component formulas, predicted or fixed proportions, and
`pp_mixture`; the [mixture guide](formula-mixtures.md) gives the full correspondence with brms.

<!-- python: skip -->
```python
mixture_fit = fit(
    "reaction_time ~ condition + (1 | participant)",
    data=trials,
    family="mixture",
    mixture_components=3,
    priors={
        "theta": "Dirichlet(concentration=[2.0, 2.0, 2.0])",
        "mixture_intercept_spacing": "HalfNormal(2.0)",
        "sigma1": "HalfNormal(1.0)",
    },
    method="nuts",
)
```

### Ordinal families, thresholds, and category-specific effects

Five formula families model ordered response labels: `cumulative`,
`acat` (adjacent category), `sratio` (stopping ratio), `cratio`
(continuation ratio), and `hurdle_cumulative`. Their static
[`OrdinalSpec`](../api/formulas/family.md#quivers.formulas.family.OrdinalSpec)
selects the probability construction, link, and threshold structure.
The response is an ordered factor or integer codes. brms codes an ordinal
response by the positive integers `1, ..., K` and takes `K` from the largest
response, so a model has `max(y) - 1` thresholds whether or not every
category is observed, and `thres(gr = g)` gives each group
`max(y) - 1` thresholds from the responses of that group. An integer
response whose smallest value is at least one is read this way, and
[`category_labels`](../api/formulas/index.md#quivers.formulas.BayesianFit.category_labels)
reports the labels `1, ..., K`. A response that holds a zero keeps the
codes `0, ..., K-1`, which brms refuses for these families. A refit
(`update`, a cross-validation fold) reads the response as the original fit
did, also on rows where the zero is absent. The hurdle
family reads nonnegative integers: category zero is a separate atom,
leaving `K-1` positive categories and `K-2` cutpoints. A binary hurdle model
thus requires no cutpoints for its positive part. Predicted categories are
positions in `category_labels`, counted from zero, where brms returns the
codes `1, ..., K`: the label of a predicted position `p` is
`category_labels[p]`.

<!-- python: run -->
```python
import numpy as np
import pandas as pd

from quivers.formulas import fit

ratings = pd.DataFrame({
    "rating": np.tile([1, 2, 3, 4], 6),
    "treat": np.tile([0.5, -0.5], 12),
    "clinic": np.tile(["a", "b"], 12),
})
rated = fit(
    "rating ~ treat", data=ratings, family="cumulative",
    method="svi", num_steps=5, seed=1,
)
assert rated.category_labels == (1, 2, 3, 4)
assert len(rated.threshold_labels) == 3

# Clinic a uses the ratings 1 and 3, clinic b the ratings 2 and 4.
grouped = fit(
    "rating | thres(gr = clinic) ~ treat", data=ratings, family="cumulative",
    method="svi", num_steps=5, seed=1,
)
assert grouped.formula.modifiers.threshold_groups.counts == (2, 3)
```

All five support `logit`, `probit`, `probit_approx`, `cloglog`, and
`cauchit`. Cumulative, adjacent-category, and hurdle-cumulative models
also support `softit`; the two sequential families refuse it. Link and
threshold choices are family values, without new QVR header syntax:

```python
from quivers.formulas import families, formula_to_qvr

rating_data = pd.DataFrame({
    "rating": [0, 1, 2, 0, 1, 2], "x": [-1., 0., 1., -.5, .2, .8],
})
adjacent = families["acat"].with_links(mu="probit").with_thresholds("equidistant")
adjacent_source = formula_to_qvr(
    "rating ~ x + cs(1)", data=rating_data, family=adjacent,
    fixed_parameters={"disc": 1.0},
)
assert "Categorical(logits=" in adjacent_source
```

Discrimination `disc` multiplies the threshold-minus-predictor contrast.
It is fixed to one unless explicitly fixed, assigned a prior, or given a
formula such as `distributional={"disc": "~ z"}`. Estimated scalar
`disc` has default `LogNormal(0, 1)`; its distributional link is log.
Every evaluated discrimination must be finite and strictly positive.
Estimating both response scale and thresholds may require additional
identification choices appropriate to the application.

`with_thresholds("flexible")` gives free centered thresholds, ordered
only for cumulative models. QVR's ordered defaults use Normal log
spacings; noncumulative defaults use Normal threshold contrasts.
`"equidistant"` uses one centered spacing, with default `LogNormal(0, 1)`
for cumulative models and `Normal(0, 1)` otherwise. The latter spacing
may be negative. `"sum_to_zero"` explicitly centers the threshold
construction. `get_prior` reports the generated latent names and priors,
which can be overridden through `priors`.

These are QVR identification and prior choices. The released brms
[threshold priors](https://github.com/cran/brms/blob/b124949c14067aa658b176d26477ccf715881bf9/R/priors.R#L734-L741)
and [threshold construction](https://github.com/cran/brms/blob/b124949c14067aa658b176d26477ccf715881bf9/R/stan-response.R#L287-L373)
do not establish the same induced prior: in particular, its default
equidistant spacing prior is flat, and centering a sampled threshold
vector differs from sampling a minimal contrast representation.

`cs(expr)` gives a fixed or group coefficient one value per
transition, including cumulative and hurdle-cumulative models. In
noncumulative models, `cs(1)` gives a transition intercept;
`cs(x)` gives transition-specific slopes, and `cs(s(x))`, `cs(mo(x))`, and
`cs(gp(x))` give one smooth, monotonic effect, or Gaussian process per
transition. Shared correlation
IDs may couple ordinary scalar and transition-valued coefficients,
including across auxiliary predictors. `fixed_effects` and
`random_effects` preserve the final transition axis.
`posterior_linpred` returns `(chain, draw, row, transition)` when such
terms are present; `posterior_epred` returns category probabilities.
`posterior_linpred(transform=True)` refuses because a transition predictor
alone is not a response probability.

For cumulative and hurdle-cumulative `cs` terms, the compiler constructs
ordered *effective cutpoints* on every training row. It bounds each
adjacent spacing using the largest adjacent difference in the fitted
category-specific predictors, then adds a positive slack. Flexible
thresholds use Normal log-slack priors; equidistant thresholds use one
positive spacing slack above the largest bound. The predictor remains
the linear `cs(expr)` effect. The [formal construction](../semantics/programs.md#ordinal-probability-constructions)
states the support inequalities.

QVR uses proper conditional priors on the spacing slack. Released brms uses independent
threshold priors and attaches an
[experimental warning](https://github.com/cran/brms/blob/b124949c14067aa658b176d26477ccf715881bf9/R/brmsterms.R#L1097-L1112)
to cumulative category-specific terms, for which row ordering is unchecked. QVR uses the
cutpoints of each fitted draw for prediction and effect selection. If new covariates or a
selected effect crosses a cutpoint, the error identifies the chain, draw, row, and adjacent
spacing. The maximum used to bound a spacing may be nondifferentiable at a tie.

When a cumulative or hurdle model estimates both thresholds and a proportional intercept, a
fixed `cs(1)` makes the coordinates redundant. The compiler rejects it even with an explicit
coefficient prior. Use the ordinary intercept and thresholds for that profile, or let the term
vary by row using `cs(x)`. Centered and noncentered category-specific group effects have the
same support.

```python
constrained = fit(
    "rating ~ x + cs(x)", data=rating_data, family="cumulative",
    method="svi", num_steps=2, seed=7,
)
threshold_draws = constrained.posterior_thresholds(num_samples=3, seed=7)
assert threshold_draws.shape == (1, 3, 6, 2)
assert (threshold_draws[..., 1:] > threshold_draws[..., :-1]).all()
assert constrained.threshold_labels == ((0, 1), (1, 2))
```

`posterior_thresholds` returns `(chain, draw, row, threshold)` effective
cutpoints. It includes selected varying location/slope effects and
category-specific shifts; the proportional population predictor, fixed
offsets, neural contribution, and discrimination are excluded. Its
`threshold_labels` are adjacent category pairs, excluding the structural
zero boundary of a hurdle model. All four posterior prediction methods
share the new-data and group-selection policies described below.

### Ordinal mixed models and neural predictors

The cumulative model for ordered ratings divides a continuous latent response at ordered
cutpoints, with the probability of rating at most $k$ equal to
$\sigma(c_k - \eta)$ [@mccullagh1980regression]. Moving the predictor changes which
intervals are likely, and changing the spacings changes how widely particular ratings
are used, so group-specific spacings represent differences in scale use. The
cumulative family uses the
[ordinal response coding](#ordinal-families-thresholds-and-category-specific-effects)
described above. Shared cutpoints use cumulative positive spacings, centered
to separate their location
from the formula intercept. `thresholds_by` constructs a complete partially
pooled profile for each group: a centered shape and one varying location.
It reuses an existing ordinary varying intercept for that factor, or adds
one when absent. For a binary cumulative response, location alone gives
the single cutpoint. This is one identified construction, without a duplicate free
location parameter:

<!-- python: skip -->
```python
ordinal_fit = fit(
    "rating ~ condition + (1 | participant) + (1 | item)",
    data=df,
    family="cumulative",
    thresholds_by="participant",
    method="nuts",
)
```

Every participant's effective cutpoints remain ordered on the training
rows. Their centered shape controls spacing, while the one participant
intercept controls location. Flexible and sum-to-zero profiles span all
cutpoint coordinates; equidistant profiles retain their common-spacing
constraint. Flexible and sum-to-zero profiles have one log-slack coordinate
per adjacent gap; equidistant profiles have one per group, with a common
gap above that group's largest category-specific feasibility bound.
Their hierarchical prior uses Normal `(0, 1)` means and HalfNormal `0.5`
scales. Noncentered coordinates transform standard Normal group noise;
centered coordinates draw the log slacks directly from the corresponding
Normal distributions. Both choices retain the centered profile shape and
the same prior on it. Profile centering identifies location; it does not
select inference coordinates. Override the shared hyperpriors through
`priors={"cutpoint_log_spacing_mean": "Normal(0, 0.5)",
"cutpoint_log_spacing_scale": "Gamma(2, 3)"}`. A given scale prior is
conditioned on nonnegative values through the existing `Restrict` measure;
`get_prior` reports that normalized call. Conditional log-slack draws and
standard Normal innovations remain part of the parameterization.

Category-specific group slopes may coexist with these profiles in either
parameterization. A same-factor category-specific intercept would duplicate
the complete profile and is refused. `posterior_thresholds` exposes the
resulting row profiles directly. For instance, this centered equidistant
model estimates one spacing and one location per participant:

```python
import pandas as pd
from quivers.formulas import families, fit

profile_data = pd.DataFrame({
    "rating": [0, 1, 2, 3, 0, 1, 2, 3],
    "x": [-0.6, -0.2, 0.2, 0.6, -0.5, -0.1, 0.3, 0.5],
    "participant": ["a"] * 4 + ["b"] * 4,
})
profile_fit = fit(
    "rating ~ x + (1 | participant)", data=profile_data,
    family=families["cumulative"].with_thresholds("equidistant"),
    thresholds_by="participant", reparameterize="centered",
    method="svi", num_steps=2, seed=7,
)
profiles = profile_fit.posterior_thresholds(num_samples=3, seed=7)
assert profiles.shape == (1, 3, 8, 3)
assert (profiles[..., 1:] > profiles[..., :-1]).all()
```

The generated centered threshold site is `cutpoint_log_spacing_value`;
its noncentered counterpart is `cutpoint_log_spacing_noise`. Correlated
centered group blocks use `group_coefficients_<block>`, while coefficient
inspection retains the same term and component labels. These generated
names can also be used for natural-scale initial values.

A differentiable PyTorch module can add to the linear predictor directly. It is passed
with its input tensor, apart from the dataframe:

<!-- python: skip -->
```python
import torch

parser = torch.nn.Sequential(          # any module returning one value per row
    torch.nn.Linear(64, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
)

joint_fit = fit(
    "rating ~ condition + (1 | participant) + (1 | item)",
    data=df,
    family="cumulative",
    thresholds_by="participant",
    predictor=parser,
    predictor_data=sentence_features,
    method="svi",
    num_steps=4000,
)
```

With `method="svi"`, `num_steps` is the number of stochastic variational inference (SVI) steps. The runtime recomputes
`parser(sentence_features)` on every step and passes the result to the generated
program as the data input `neural_eta`. The SVI optimizer includes the predictor parameters, so gradients
flow through the ordinal likelihood into the parser. A trainable external
predictor is restricted to SVI, and the No-U-Turn Sampler (NUTS) and [HMC](inference-mcmc.md#mcmc-hmc-and-nuts) accept it only after its
parameters have been frozen.

Every [`ParamSource`](../api/continuous/param_source.md) is an
`nn.Module`, so `LinearSource`, `MLPSource`, and `FunctionSource` can be
passed as `predictor` directly. The predictor must return one location
value per response row, with shape `(N,)` or `(N, 1)`, except for the
categorical shapes described above.

A Python module cannot be written into QVR source, so `joint_fit.qvr_source` reads
`neural_eta` as a data input. `formula_to_qvr(..., predictor_name="neural_eta")` emits
the same program without fitting, and the tensor is then passed with the
observations.

### Coefficient priors are autoscaled

A column enters the linear predictor as `beta * column`, so a prior on
the coefficient alone is really a statement about the coefficient's
contribution, and the same nominal prior means something different for every column.
The default fixed-effect prior is thus scaled to each column:
its scale is divided by the column's root-mean-square, which states it
in contribution space so that `Normal(0.0, 5.0)` means the same thing
on a raw predictor and on an orthonormal `poly` column. The
coefficients themselves stay on their own column's scale, so nothing
needs transforming back. The [generated QVR](#inspect-or-dump-the-generated-qvr)
records the selected scales. Before fitting, [prior predictive checks](https://mc-stan.org/docs/stan-users-guide/posterior-predictive-checks.html#prior-predictive-checks)
show whether those scales imply plausible responses [@stanPredictiveChecks].

Column scaling is especially important when a basis has entries far from unit scale. The
unit-norm columns of `poly(x, k)` have entries on the order of $1/\sqrt{N}$. With an unscaled
`Normal(0.0, 5.0)` prior the contribution would thus concentrate near zero. In that case the
fitted noise scale would absorb the response's marginal spread, and the data would do little to
update the coefficient draws.

### Prior overrides

Existing mapping overrides use the latent names shown by `formula_to_qvr`.
Typed `PriorSpec`/`PriorSet` rules instead select retained parameter roles and
authored labels; the [selector workflow](#prior-selectors-and-shared-shrinkage)
explains their scopes, precedence, sampled hierarchies, and bounds. An explicit
prior retains its given scale without default column autoscaling. Prior calls
may reference upstream latents and compose existing measure constructors.
Canonical QVR calls and parsed nested priors retain integer lexemes where an
integer carrier is required; the current simple-call prior adapter still
converts numeric tokens to floats. See
[Fitting and Diagnostics](analysis-fitting-and-diagnostics.md#prior-overrides)
for the existing mapping form.

### Posterior coefficients and predictions

`BayesianFit` reuses the fitted native program for posterior inspection.
`fixed_effects` labels population coefficients by their evaluated design columns;
`random_effects` reads native per-group adjustments, including their scales and
correlations; and `coefficients` combines population coefficients with those
adjustments. Correlated transforms are evaluated once per group before gathering
the adjustments for response rows.

```python
import pandas as pd
import torch
from quivers.formulas import fit

posterior_data = pd.DataFrame({
    "y": [0.1, 0.8, -0.2, 0.4],
    "x": [-1.0, 0.0, 1.0, 2.0],
    "z": [0.2, -0.5, 0.0, 0.7],
    "participant": ["a", "a", "b", "b"],
})
# A short run illustrates the returned array structure.
posterior_fit = fit(
    "y ~ x + (1 + x | participant)", data=posterior_data,
    distributional={"sigma": "~ z"}, method="svi", num_steps=10,
)
fixed = posterior_fit.fixed_effects(num_samples=5, seed=7)
adjustments = posterior_fit.random_effects(num_samples=5, seed=7)
combined = posterior_fit.coefficients(num_samples=5, seed=7)
assert fixed["x"].shape == (1, 5)
assert adjustments["participant"]["x"].shape == (1, 5, 2)
assert posterior_fit.group_levels["participant"] == ("a", "b")

linear = posterior_fit.posterior_linpred(num_samples=5, seed=7)
expected = posterior_fit.posterior_epred(num_samples=5, seed=7)
assert linear.shape == expected.shape == (1, 5, 4)
torch.testing.assert_close(linear, expected)  # Gaussian identity-link mean.
replicated = posterior_fit.posterior_predict(num_samples=5, seed=7)
assert replicated.shape == (1, 5, 4)
assert not torch.equal(replicated, expected)  # Includes response noise.
scale_coefficients = posterior_fit.fixed_effects(parameter="sigma", num_samples=5)
assert "z" in scale_coefficients
```

Arrays retain separate `chain` and `draw` axes. An SVI guide gives one
pseudo-chain; it does not give an MCMC convergence diagnostic. MCMC results
retain their actual chains. `num_samples` caps retained draws per chain, or
selects the number of fresh guide samples; its default keeps every MCMC draw
and draws 100 guide samples. Guide draws are reproducible under `seed` and
preserve the caller's CPU random state.

`posterior_linpred` returns the native linear predictor on the retained training
rows, or on `new_data` when given. `transform=True` instead returns the inverse-link binding. These differ
from `posterior_epred`, which evaluates the native response expectation. For
instance, a binomial transformed predictor is a success probability, while its
expected response multiplies that probability by the actual trial count. An
asymmetric Laplace predictor specifies a quantile, while its expected response
is the distribution's mean. Mixture expectations include component weights, and
inflated-beta expectations include boundary mass.

`parameter=` names the predictor to return, the location `mu` by default. An
auxiliary parameter without a formula, such as `sigma` in `y ~ x`, has no
predictor and is constant over the rows. `posterior_linpred(parameter="sigma")`
then repeats each draw of the parameter for every row, on the parameter's own
scale whatever `transform` is, as brms's `dpar = "sigma"` does. `fitted`
summarizes the same draws.

`posterior_predict` returns a tensor of replicated responses with shape
`(chain, draw, row)`. Each posterior draw gives an independent response
for each requested row, including when rows share all distribution parameters.
It uses the native response sampler, so binomial draws respect each row's trial
count and hurdle draws include the zero atom. Categorical and ordinal draws are
integer codes in `category_labels` order. Likelihood weights affect fitting;
they do not change this response law at a fixed posterior draw. Sampling uses
separate latent and response random streams and preserves the caller's CPU
random state, including when sampling fails.

Ordinal and categorical expected responses are category probabilities with shape
`(chain, draw, row, category)`; `category_labels` gives the category-axis order.
Categorical linear predictors include the reference category's zero logit.
Their coefficient arrays use `K-1` entries in `category_labels[1:]` order, with
an additional level axis for group adjustments. For ordinal models,
`posterior_linpred(transform=True)` fails because probabilities also depend on
thresholds; `posterior_epred` evaluates those probabilities directly.

These helpers use the evaluated design matrices and fitted group coding.
They do not reparse formulas or compile a new program for each draw.
Undefined means, including a Cauchy mean or a Student-t draw without a finite
mean, raise an error. Circular responses require an angular convention and are
also refused by `posterior_epred`.
`posterior_predict` can still sample these families because it does not require
a response expectation.

### Regression variance ratios

`result.bayes_r2()` reports a Bayesian coefficient of determination (R²) for
each retained chain and draw. It compares row variation in expected responses
with unexplained variation. `method="model"` uses each draw's average conditional
response variance; `method="residual"` instead uses the sample variance of actual
minus expected responses. These quantities can differ at the same draw.

```python
import pandas as pd
from quivers.formulas import fit

regression = fit(
    "y ~ x",
    data=pd.DataFrame({"y": [0.2, 0.7, -0.3, 0.5], "x": [-1., 0., 1., 2.]}),
    fixed_parameters={"sigma": 0.7},
    method="svi", num_steps=2, seed=2,
)
model_r2 = regression.bayes_r2(method="model", num_samples=5, seed=7)
residual_r2 = regression.bayes_r2(method="residual", num_samples=5, seed=7)
assert model_r2.shape == residual_r2.shape == (1, 5)
```

The default `method="auto"` uses model variances for Gaussian and Bernoulli
responses without truncation or a residual dependence term such as `ar()`, and
residual variances otherwise. Passing `observed` selects the residual
definition under auto. A joint fit's `bayes_r2` takes the same `method` and
`observed` (a mapping by response) and returns one `R2<resp>` ratio per response,
each read as the single-response fit reads it. Model variances use the native
response law, including row-specific trials, auxiliary predictors, known
standard errors, and any available conditional truncation moments. A Wiener
model uses positive response-time moments, including nondecision delay.
Ordinal models use ordered scores `0..K-1` in `category_labels` order;
unordered categories require an explicitly chosen metric through the
[pure diagnostic](../api/diagnostics/regression.md).

All ordinary prediction options apply, including `new_data`, selected varying
effects, new-group policies, and draw counts. The model definition needs no
response columns in new data. The residual definition evaluates the retained
response transform on those rows, or accepts a tensor through `observed` in
that transformed measurement scale. Recorded censoring bounds do not give
actual training responses; provide their actual values explicitly. Likelihood
weights affect the fitted posterior but do not reweight either diagnostic's
row variances. Constant predictions with positive unexplained variance give
zero; zero total variation gives NaN. Each vector event coordinate receives its
own ratio. Training calculations reuse the compiled model and each requested
posterior draw once.

### Raw likelihoods and retained analysis

`result.log_likelihood(num_samples=100, seed=7)` returns a mapping from
response names to raw conditional log densities with shape `(chain, draw, row)`.
These scores exclude priors and likelihood weights, including for rows with
zero fitting weight. One multivariate event is one score unit; its event
coordinates are reduced together. An observation whose latent is summed out
exactly is scored through the [units](../semantics/programs.md#271-units-and-row-scores)
its score step declares, and an observation that nothing scores raises a `TypeError`.

`analysis` retains those scores together with the same posterior draws, observed
responses, and recorded sampler statistics. Subsequent summaries, WAIC, and
ArviZ conversion reuse these tensors. A variational guide is sampled once per
`analysis` request, and the requested seed preserves the caller's CPU random
state:

```python
import pandas as pd

from quivers.formulas import fit

result = fit(
    "y ~ x",
    data=pd.DataFrame({"y": [0.2, 0.7, -0.3, 0.5], "x": [-1., 0., 1., 2.]}),
    fixed_parameters={"sigma": 0.7},
    method="svi", num_steps=10, seed=2,
)
analysis = result.analysis(num_samples=32, seed=7)
assert analysis.log_likelihood["y"].shape == (1, 32, 4)
uncertainty = analysis.summary(probs=(0.1, 0.5, 0.9))
assert uncertainty["intercept"].convergence is None
criterion = analysis.waic(var_name="y")
assert criterion.num_samples == 32
```

The single variational pseudo-chain gives uncertainty summaries, with no
MCMC convergence diagnostic. An MCMC fit retains its recorded chains and attaches
convergence summaries. `analysis.to_datatree()` and `analysis.loo(var_name="y")`
use the optional `diagnostics` extra. PSIS-LOO results expose `elpd`, `elpd_i`,
and `pareto_k`; inspect unstable importance weights before interpreting predictive
comparisons. Variational LOO uses relative efficiency one, which does not correct
variational approximation error. The
[shared analysis API](../api/diagnostics/posterior.md) specifies the empirical
WAIC convention and observation-unit requirements.

### Predictions on new rows

Pass `new_data` to `posterior_linpred`, `posterior_epred`, or
`posterior_predict` to change the prediction rows while retaining the fitted
coefficients and group effects. The frame gives predictors used by
the retained location and auxiliary terms. It does not need the response or
likelihood-weight column:

```python
future_participants = pd.DataFrame({
    "x": [-0.5, 1.5, 0.2],
    "z": [0.1, -0.3, 0.4],
    "participant": ["b", "a", "b"],
})
future_linear = posterior_fit.posterior_linpred(
    new_data=future_participants, num_samples=5, seed=7,
)
future_mean = posterior_fit.posterior_epred(
    new_data=future_participants, num_samples=5, seed=7,
)
future_response = posterior_fit.posterior_predict(
    new_data=future_participants, num_samples=5, seed=7,
)
assert future_linear.shape == future_mean.shape == future_response.shape == (1, 5, 3)
torch.testing.assert_close(future_linear, future_mean)

# A weighted count fit also predicts without responses or likelihood weights.
future_counts = pd.DataFrame({"x": [-0.5, 0.5], "hours": [1.0, 2.0]})
assert weighted_fit.posterior_epred(new_data=future_counts, num_samples=5).shape == (1, 5, 2)
```

The result preserves input row order, with separate chain and draw axes.
The row count may change. Fitted transforms, including centering, scaling,
and orthogonal polynomial bases, retain their training state; categorical
predictors retain their contrasts and column order. Known categorical and
group levels may appear in any order, repeat, or be absent from the new
frame. An unseen ordinary categorical predictor level raises
`ValueError`. New group identities require an explicit policy, described below.
The fitted latent layout and coefficient priors remain fixed.

Include columns used by offsets and exposures, and by auxiliary formulas.
Exposures remain strictly positive. A binomial, beta-binomial, or
zero-inflated trial-count fit with per-row trials needs its column of
nonnegative integer trial counts on the new rows; a fixed trial count is
reused. Zero trials imply a zero count. Missing predictors, nonfinite
evaluated values, incompatible design widths, and missing categorical
values are refused before posterior draws are taken. Missing group
identities follow the explicit new-group policy below. Prediction frames
must be nonempty and have unique column names. Response and likelihood-weight values, if present,
do not determine the predicted response law.

#### Selecting effects and predicting for new groups

`posterior_linpred`, `posterior_epred`, `posterior_predict`, and
`posterior_thresholds` accept `re_formula`. Its default
`None` retains every fitted varying effect; `"~0"` sets their contributions
to zero. A one-sided formula, such as `"~(0 + x | participant)"`, selects
fitted slopes. Unknown selectors raise an error. Excluding an effect sets
it to zero; it does not integrate over its posterior. Group-specific
thresholds remain conditioned on their fitted or sampled group values.
A column needed only by an excluded effect is unnecessary; a grouping
column still used by thresholds or another retained term remains required.

For a retained group contribution, unseen or missing grouping identities
are refused by default. With `allow_new_levels=True`, `sample_new_levels` selects an
unconditioned law, with explicit support-conditioned alternatives below:

| Policy | Effect for one new identity |
| --- | --- |
| `"uncertainty"` | At each posterior draw, select one fitted donor uniformly and copy its joint group-effect vector. |
| `"old_levels"` | Select one fitted donor index for all chains and draws; use that donor's changing posterior vector at each draw. |
| `"gaussian"` | At each draw, sample from the fitted zero-mean Normal/LKJ group law using that draw's scales and correlations. |

Donors are shared across slopes and auxiliary predictors belonging to the
same group identity, retaining their fitted dependence. The donor pool is
all fitted levels, even when prediction uses only a subset. Repeated new
IDs share their sampled effects within a draw; repeated missing values
identify one new group per grouping factor. A literal string `"NA"` is an
ordinary identity, distinct from a missing value.

Constrained cumulative category-specific predictions require an explicit
`"feasible_uncertainty"` or `"feasible_gaussian"` policy for new group
effects or profiles. These condition the joint new-group proposal on
ordered effective cutpoints for all requested rows. Donor proposals copy
actual full profiles and effects together; Gaussian proposals draw the
fitted group law, including its hierarchical log-slack base law for a new
threshold profile. Known profiles remain fixed at their posterior values.
The routine tries at most 1,024 joint proposals per draw, then raises a
located support error. It retains every posterior draw: it does not drop
crossing draws, recompute thresholds, or silently change an unconditioned
policy into a conditional one.

```python
unseen_participants = pd.DataFrame({
    "x": [-0.5, 0.8, 0.2], "z": [0.1, -0.2, 0.4],
    "participant": ["new", "new", "another"],
})
slope_only = posterior_fit.posterior_linpred(
    new_data=future_participants, re_formula="~(0 + x | participant)",
    num_samples=5, seed=7,
)
assert slope_only.shape == (1, 5, 3)
new_group_means = posterior_fit.posterior_epred(
    new_data=unseen_participants, allow_new_levels=True,
    sample_new_levels="gaussian", num_samples=5, seed=7,
)
population_means = posterior_fit.posterior_epred(
    new_data=unseen_participants, re_formula="~0", num_samples=5, seed=7,
)
assert new_group_means.shape == population_means.shape == (1, 5, 3)
```

Group-effect and response noise use separate random streams, and each
request restores the caller's CPU RNG state. These policies follow the
released brms [new-level preparation contract](https://github.com/cran/brms/blob/b124949c14067aa658b176d26477ccf715881bf9/R/prepare_predictions.R#L1024-L1122)
for the supported Normal/LKJ group laws. They do not relax the requirement
that ordinary categorical predictor levels use fitted contrasts.

A neural fit additionally requires `predictor_data` for the new rows:
`neural_fit.posterior_epred(new_data=future, predictor_data=new_features)`.
The input must have the required row count and produce finite predictor
values. Evaluation temporarily uses the fitted module's evaluation mode
and restores its prior mode. Passing `predictor_data` without `new_data`,
or for a fit without a neural predictor, raises an error.

The fitted evaluator prepares the new design columns once per request and
compiles one row-specialized native program, then replays it for all draws
into one allocated output tensor. Training observations and the fitted
source remain unchanged. These retained evaluators are live runtime state,
and pickling the prediction plan raises a `TypeError`. To keep a fit across
processes, [`save_fit` and `load_fit`](../api/modeling.md#durable-fitted-artifacts)
store it as a portable artifact and rebuild the evaluators when it is loaded.

## See also

- [Fitting and Diagnostics](analysis-fitting-and-diagnostics.md): the `fit(...)` entry
  point, diagnostics, and initialization tools.
- [The QVR DSL: Overview](dsl-overview.md): the typed DSL the formula
  frontend emits source for.
- [Hierarchical Programs](programs-hierarchical.md): the program
  representation that random-effects formulas compile to.

## Prior selectors and shared shrinkage

`PriorSpec` assigns a prior through formula roles and authored labels. Its
`class_="b"` default selects population slopes; `class_="Intercept"`, `"sd"`,
`"cor"`, or an auxiliary parameter name selects the corresponding role.
`coef`, `group`, `dpar`, and `nlpar` narrow the selection to an expanded design
column, grouping factor, distributional parameter, or nonlinear leaf.
Thus a selector follows the design metadata even when a generated QVR name
contains an escaped column name or a distributional prefix.

`coef` takes the coefficient label that the prior table lists. A term with
several columns, such as a factor `f` with levels `t`, `u`, and `v`, numbers
its columns from one: the label of the first level after the reference is
`f_1`, where brms joins the term and the level into `fu`. brms's label is
not accepted as a `coef` selector. `variables()` and the summaries report
the coefficient under its brms name, `b_fu`.

```python
import pandas as pd
from quivers.formulas import PriorSpec, RegularizedHorseshoe, fit, get_prior

prior_data = pd.DataFrame({
    "y": [0.1, 0.4, -0.2, 0.5],
    "x": [-1.0, 0.0, 1.0, 2.0],
    "z": [0.5, -0.5, 0.2, 0.0],
    "g": ["a", "a", "b", "b"],
})
prior_rules = (
    PriorSpec(distribution="Normal(0, 1)")
    + PriorSpec(distribution="Normal(0.2, 0.3)", coef="x", dpar="mu")
    + PriorSpec(distribution="HalfNormal(0.5)", class_="sd", group="g")
)
effective = get_prior("y ~ x + z + (1 || g)", data=prior_data, priors=prior_rules)
assert effective["beta_x"] == "Normal(loc=0.2, scale=0.3)"
assert effective["sigma_g_Intercept"] == "HalfNormal(scale=0.5)"

shrinkage = PriorSpec(
    distribution=RegularizedHorseshoe(par_ratio=0.5), block="slopes",
    lower=-0.5, upper=0.8,
)
shrunken = fit(
    "y ~ x + z", data=prior_data, priors=shrinkage,
    fixed_parameters={"sigma": 0.7}, method="svi", num_steps=2, seed=18,
)
new_mean = shrunken.posterior_epred(
    new_data=pd.DataFrame({"x": [0.0, 1.0], "z": [0.5, -0.5]}),
    num_samples=2, seed=19,
)
assert new_mean.shape == (1, 2, 2)
```

A strict refinement wins over a broader selector. An exact `site` selector
wins over selectors without a site; legacy dictionaries use this same rule.
Incomparable selectors that overlap, selectors matching no target, and rules
that are entirely shadowed raise an error before fitting. `lower` and `upper`
intersect a prior with the target domain and emit a normalized
restriction. For a sampled hierarchy, this normalizes each conditional
coefficient law at its current scale, preserving the authored hyperprior
marginals. Conditioning the entire joint hierarchy on the bounds would
produce a different prior. Explicit priors retain their given scales; only default
population priors receive design-column autoscaling.

`RegularizedHorseshoe` samples global, local, and slab variables. `R2D2`
instead samples a Beta explained-variance fraction and a Dirichlet allocation
across the selected coordinates. Both retain the named coefficient sites, so
coefficient extraction, prior draws, likelihoods, and prediction use the same
model. To share one hierarchy between population slopes and group scales,
compose two selectors with the same `block` and identical hierarchy settings.
The group-scale kernels remain positive, and existing conditional constraints
remain part of their normalized laws. Shrinkage applies to `b` and `sd`;
correlation and auxiliary targets require an ordinary distribution prior.

A vector coefficient contributes one coordinate per retained free component,
in the formula's component order; a reference component contributes none.
A scalar `R2D2.cons_D2` broadcasts across these coordinates, while a tuple must
match their total count. A one-coordinate allocation is deterministically one.
With `autoscale=True`, eligible location and nonlinear coefficients multiply
their hierarchy scales by a scalar residual `sigma`, when present.
Distributional coefficients do not receive this multiplication.
`RegularizedHorseshoe.par_ratio` uses the training row count and is retained
when prediction changes the number of rows. As with other shrinkage priors,
predictors on comparable scales make a common global scale easier to interpret.

`get_prior` reports the calls emitted for conditional priors and the hyperpriors of their
hierarchy. A reported call may refer to a scale binding declared elsewhere in the program. Store
the authored `PriorSet` in `fit.priors` when you need to reuse the specification. At the lens
boundary, `FormulaData.prior_targets` records the resolved roles, labels, and nominal axes
explicitly.

These hierarchies follow the released brms
[horseshoe and R2D2 definitions](https://github.com/cran/brms/blob/b124949c14067aa658b176d26477ccf715881bf9/R/priors.R),
using existing QVR distribution primitives. They differ from the native
`Horseshoe` marginal kernel, whose global scale is a learnable module parameter
and whose local scales are integrated numerically.

## brms hypothesis strings

[`hypothesis`](../api/formulas/index.md#quivers.formulas.BayesianFit.hypothesis)
reads the strings of brms's `hypothesis()`. A string has the form
`"left (= | < | >) right"`. Each side is an R expression over parameter
names, and each name takes the prefix of the class: with the default
`class_="b"` the name `x` is the population coefficient `b_x`, with
`class_="sd"` and `group="g"` the name `Intercept` is `sd_g__Intercept`, and
`class_=None` reads names as
[`variables`](../api/formulas/fit.md#quivers.formulas._postprocess_methods.SinglePostprocess.variables)
reports them. Several strings are given as a list, or as a mapping from
names to strings. `scope="ranef"` and `scope="coef"` test the per-level
coefficients of `group`, one row per level.

The result is a
[`HypothesisTable`](../api/formulas/index.md#quivers.formulas.HypothesisTable)
with brms's columns. `Estimate` and `Est.Error` are the mean and standard
deviation of the draws of `left - right` (the median and the scaled median
absolute deviation with `robust=True`). The interval runs from the `alpha`
to the `1 - alpha` quantile for a one-sided hypothesis and from `alpha / 2`
to `1 - alpha / 2` for a two-sided one. `Evid.Ratio` is the posterior odds
of a one-sided hypothesis. For a point hypothesis it is the ratio of the
posterior to the prior density at zero, the
[Savage-Dickey density ratio](https://en.wikipedia.org/wiki/Bayes_factor),
computed with R's kernel density estimate as brms computes it. It needs
prior draws (`sample_prior="yes"` or `prior=True`) and is missing without
them. `Post.Prob` is `Evid.Ratio / (1 + Evid.Ratio)`, and `Star` marks a
one-sided probability above `1 - alpha` or a two-sided interval that
excludes zero.

<!-- python: run -->
```python
import numpy as np
import pandas as pd

from quivers.formulas import fit

rows = np.arange(40)
trial = pd.DataFrame({
    "x": np.sin(rows), "z": np.cos(2 * rows),
    "g": np.array(list("abcd"))[rows % 4],
})
trial["y"] = 1.0 + 0.8 * trial["x"] + 0.3 * np.sin(7 * rows)
trial_fit = fit(
    "y ~ x + z + (1 + x | g)", data=trial,
    method="svi", num_steps=5, seed=3, sample_prior="yes",
)
tests = trial_fit.hypothesis(["x > 0", "x - z = 0"], alpha=0.05)
assert list(tests.to_frame().columns) == [
    "Hypothesis", "Estimate", "Est.Error", "CI.Lower", "CI.Upper",
    "Evid.Ratio", "Post.Prob", "Star",
]
assert tests.rows[0].hypothesis == "(x) > 0"

# Group standard deviations, and a function of named variables.
scales = trial_fit.hypothesis("Intercept - x > 0", class_="sd", group="g")
share = trial_fit.hypothesis(
    "sd_g__Intercept^2 / (sd_g__Intercept^2 + sigma^2) = 0", class_=None
)
assert 0.0 < share.rows[0].estimate < 1.0
by_level = trial_fit.hypothesis("Intercept + x > 0", scope="coef", group="g")
assert [row.group for row in by_level.rows] == ["a", "b", "c", "d"]
```

A string without a relation outside parentheses is a contrast expression,
described next.

## Checked hypotheses over fitted coefficients

`BayesianFit.hypothesis` evaluates a QVR expression over jointly retained
coefficients. First, it selects coefficients from the fitted parameter-role
and group layouts. Second, QIEC checks the expression with its nominal event
axes. Third, the existing retained-draw summary reports uncertainty and
strict-region evidence. These steps reuse the fitted model and its authored
labels.

<!-- python: run -->
```python
import pandas as pd
from quivers.formulas import fit
from quivers.diagnostics import PointNullSpec

hypothesis_data = pd.DataFrame({
    "y": [0.1, 0.4, -0.2, 0.5, 0.0, 0.3],
    "x": [-1.0, 0.0, 1.0, 2.0, -0.5, 0.5],
    "z": [0.5, -0.5, 0.2, 0.0, 0.8, -0.2],
    "g": ["a", "a", "b", "b", "c", "c"],
})
hypothesis_fit = fit(
    "y ~ x + z + (1 + x | g)", data=hypothesis_data,
    method="svi", num_steps=2, seed=31,
    sample_prior="yes", num_prior_samples=32,
)
population = hypothesis_fit.hypothesis(
    "x - z", prior=True, num_samples=16, seed=32, name="slope difference"
)
assert population.sample_shape == (1, 16)
assert population.prior_sample_shape == (1, 32)
assert population.above.prior_probability is not None
by_group = hypothesis_fit.hypothesis(
    "x - Intercept", scope="coef", group="g", num_samples=16, seed=32
)
assert by_group.coordinate_labels == (("a", "b", "c"),)
point_comparison = hypothesis_fit.hypothesis(
    "x - z", prior=True, num_samples=16, seed=32,
    point=PointNullSpec(bandwidth="scott"),
)
assert point_comparison.point_evidence.log_bayes_factor_01 is None
```

The default `class_="b"` includes population intercepts. `parameter="sigma"`
selects a distributionally regressed scale, while a named nonlinear leaf
uses that leaf's coefficient design. `class_="sd"` selects group scales and
`class_="cor"` selects full correlation matrices reconstructed from retained
Cholesky factors. Correlation variables use the authored block ID, or the
group label for an ordinary block. `class_=None` instead exposes exact
constrained latent site names, including hierarchy heads.

`scope="ranef"` retains group adjustments and `scope="coef"` adds population
coefficients once. Both require `group` and the b class. Group extraction
shares one vectorized reconstruction with `random_effects` and `coefficients`;
it uses the emitted slices, scales, and correlations without replaying the
model for each draw. Component-valued coefficients retain their free
component order and labels; a reference component is absent. Category-specific
ordinal effects use adjacent category pairs. Group axes remain distinct from
component axes even when their lengths coincide.

Expressions use QVR arithmetic and functions, such as `exp(x)` or `pow(x, 2.0)`.
For an expanded coefficient label that is not an identifier, use
`ContrastExpression(expression="a - x", bindings={"a": original_label})`
from `quivers.diagnostics`. Indices and reductions act on event axes;
chain and draw axes remain protected. Unknown variables, ambiguous selectors,
incompatible event axes, and nonfinite results fail explicitly.

With `prior=True`, the contrast reuses retained samples or requests one new joint stream through
`prior_view`. The joint stream preserves hierarchical dependence among the parameters. The
result gives posterior region odds and a distinct prior-corrected encompassing-prior Bayes
factor. The
[shared contrast contract](../api/diagnostics/hypothesis.md#region-odds-and-bayes-factors)
describes their interpretation and finite-sample limits. Equality counts record ties, and
variational draws retain their provenance.

To estimate the marginal densities at the null, pass `point=PointNullSpec(...)` with
`prior=True`. `point_evidence` records the density ratio and bandwidth separately from region
odds and equality counts. For a point-null Bayes factor, explicitly declare a proper continuous
prior and a compatible null prior as defined by the
[density interface](../api/diagnostics/density.md#density-ratios-and-their-assumptions). Each
group or component coordinate yields its own marginal comparison.
