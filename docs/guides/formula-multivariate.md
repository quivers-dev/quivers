# Multivariate formula models

A multivariate formula assigns predictors and a family to each response and combines them in one
probabilistic program. Group effects can be shared between responses. Gaussian or Student
responses can also have correlated residuals. The interface follows brms [@burkner2017brms],
using Python functions for formula operations written in R. [`fit`](../api/formulas/fit.md)
compiles the joint formula to one QVR program and uses the same inference, prediction,
refitting, and artifact paths as a single-response fit.

## Building a joint formula

Define one response with [`bf`](../api/formulas/index.md#quivers.formulas.bf). After the main
formula, give any distributional formulas as positional arguments such as `"sigma ~ z"`.
Keywords then select the family or set fixed parameters, trial counts, and thresholds. Combine
responses with `+` or use `mvbind(y1, y2)` on the left to give both responses the same right
side. Add [`set_rescor`](../api/formulas/index.md#quivers.formulas.set_rescor) to choose whether
to model residual correlation.

| brms | QVR |
| --- | --- |
| `bf(mvbind(y1, y2) ~ x + (1 \| p \| g))` | `bf("mvbind(y1, y2) ~ x + (1 \| p \| g)")` |
| `bf(y1 ~ x, sigma ~ z) + bf(k ~ x, family = bernoulli())` | `bf("y1 ~ x", "sigma ~ z") + bf("k ~ x", family="bernoulli")` |
| `mvbf(f1, f2, rescor = FALSE)` | `mvbf(f1, f2, rescor=False)` |
| `+ set_rescor(TRUE)` | `+ set_rescor(True)` |
| `set_prior("normal(0, 1)", class = "b", resp = "y1")` | `PriorSpec(distribution="Normal(0, 1)", class_="b", response="y1")` |
| `posterior_epred(fit, resp = "y1")` | `fitted.posterior_epred(resp="y1")` |

A response is named by its left-side variable with every character
other than a letter or digit removed, so `y_1 ~ x` names the response
`y1`. Parameter names follow brms: `b_<resp>_<coef>` for population
coefficients, `b_<dpar>_<resp>_<coef>` for distributional coefficients,
`<dpar>_<resp>` for unregressed auxiliary parameters,
`sd_<group>__<resp>_<coef>`, `cor_<group>__<term>__<term>`, and
`rescor__<a>__<b>`. A raw `"mvbind(...) ~ ..."` string passed to `fit` is
refused with a pointer to `bf`, so a joint model is always an explicit
[`MultivariateFormula`](../api/formulas/index.md#quivers.formulas.MultivariateFormula).
Response-level keywords such as `family` or `weights` given to `fit`
for a joint formula are refused, because they belong to one response.

<!-- python: run -->
```python
import numpy as np
import pandas as pd

from quivers.formulas import PriorSpec, bf, fit, get_prior, set_rescor

rows = np.arange(24)
data = pd.DataFrame(
    {
        "x": np.sin(rows),
        "z": np.cos(rows),
        "g": np.array(["a", "b", "c"])[rows % 3],
    }
)
data["tarsus"] = 0.5 * data["x"] + 0.1 * np.sin(3 * rows)
data["back"] = -0.3 * data["x"] + 0.1 * np.cos(5 * rows)
data["k"] = (data["z"] > 0).astype(int)

spec = (
    bf("tarsus ~ x + (1 | p | g)", "sigma ~ z")
    + bf("back ~ x + (1 | p | g)")
    + bf("k ~ x + (1 | p | g)", family="bernoulli")
    + set_rescor(False)
)
priors = PriorSpec(distribution="Normal(0, 1)", class_="b", response="back")
assert get_prior(spec, data=data, priors=priors)["response_back__beta_x"] == (
    "Normal(loc=0, scale=1)"
)
fitted = fit(spec, data=data, priors=priors, method="svi", num_steps=50, seed=1)
assert fitted.response_names == ("tarsus", "back", "k")
assert {"b_tarsus_x", "b_sigma_tarsus_z", "sd_g__k_Intercept"} <= set(
    fitted.variables(num_samples=4)
)
assert "cor_g__tarsus_Intercept__back_Intercept" in fitted.variables(num_samples=4)
```

## Shared group effects

To correlate group intercepts across responses, repeat an identifier such as `p` in
`(1 | p | g)`. The compiler then places their coefficients in one Gaussian block with one
[LKJ correlation matrix](https://en.wikipedia.org/wiki/Lewandowski-Kurowicka-Joe_distribution),
as in brms [@lewandowski2009lkj]. The model above has one coordinate per response intercept, for
three coordinates in total. Terms without a shared identifier keep separate blocks. The usual
centered and noncentered coordinates of `BayesianFit` still apply.

## Residual correlation

With `set_rescor(True)`, the responses of each row form one vector event.
Each response keeps its own location predictor and scale `sigma_<resp>`,
and one residual correlation matrix joins them through the Cholesky factor
of a multivariate Normal or a multivariate Student law. brms allows this
only when every response uses the same Gaussian or Student family, and so
does QVR. A heterogeneous family set, a censored or truncated response,
and responses with different `subset()` rows are refused with a located
error. Student responses share one degree of freedom `nu`, as in brms. A
response may carry a conditional ARMA term beside the residual correlation,
while a covariance term over rows (`cov = TRUE`, `cosy`, `unstr`, `sar`,
`fcor`) is refused there, as in brms (see
[residual correlations across responses](formula-dependence.md#residual-correlations-across-responses)).
When `set_rescor` is absent, the brms default applies: residual
correlation is estimated exactly when every response uses one common
Gaussian or Student family and no response is an `mi()` response.

<!-- python: run -->
```python
import numpy as np
import pandas as pd

from quivers.formulas import bf, fit, set_rescor

rows = np.arange(24)
data = pd.DataFrame({"x": np.sin(rows), "z": np.cos(rows)})
data["g"] = np.array(["a", "b", "c"])[rows % 3]
data["tarsus"] = 0.5 * data["x"] + 0.1 * np.sin(3 * rows)
data["back"] = -0.3 * data["x"] + 0.1 * np.cos(5 * rows)
data["k"] = (data["z"] > 0).astype(int)

correlated = fit(
    bf("mvbind(tarsus, back) ~ x") + set_rescor(True),
    data=data,
    method="svi",
    num_steps=50,
    seed=2,
)
draws = correlated.posterior_predict(num_samples=8, seed=3)
assert draws["tarsus"].shape == draws["back"].shape == (1, 8, 24)
scores = correlated.log_likelihood(num_samples=8)
assert set(scores) == {"tarsus__back"}
assert scores["tarsus__back"].shape == (1, 8, 24)
assert correlated.variables(num_samples=8)["rescor__tarsus__back"].shape == (1, 8)
```

## Prediction and post-processing

Select responses using the `resp` argument of
[`MultivariateFit`](../api/formulas/index.md#quivers.formulas.MultivariateFit). Pass one label,
a list of labels, or `None` for all responses. `posterior_linpred`, `posterior_epred`, and
`posterior_predict` return one tensor per selected label with the corresponding `BayesianFit`
shape. For `new_data`, each response binds the rows through its fitted transforms, contrasts,
trials, and response roles. The joint program compiles once per request. The options
`re_formula`, `allow_new_levels`, and `sample_new_levels` work as in the single-response fit. A
fresh level of a shared factor draws the entire coefficient block, preserving its fitted
correlation across responses. With residual correlation, prediction draws one vector per row
before selecting responses.

`log_likelihood` follows the units of brms `log_lik`. Under residual
correlation a row's vector event is one unit, and a strict subset of
responses is scored by the exact marginal of that event. Without residual
correlation, one selected response gives its own pointwise scores and
several selected responses are summed per row. The result has one entry,
keyed by the selected labels joined with `"__"`. `analysis`,
`refit_callback`, `PosteriorAnalysis.reloo`, and `cross_validate` reuse
these units. `fixed_effects`, `random_effects`, and `coefficients` take
`resp=` and return the structure of the corresponding `BayesianFit` methods.
`variables` returns draws under brms names, and `hypothesis` evaluates a
contrast over those names. A response with a
[residual dependence term](formula-dependence.md) is read as in a single
fit: the prediction methods and `log_likelihood` take `incl_autocor`, `unstr`
predicts new rows, and `bayes_r2` takes `method` and `observed`.

<!-- python: run -->
```python
import numpy as np
import pandas as pd

from quivers.formulas import bf, fit, set_rescor

rows = np.arange(24)
data = pd.DataFrame({"x": np.sin(rows), "z": np.cos(rows)})
data["g"] = np.array(["a", "b", "c"])[rows % 3]
data["tarsus"] = 0.5 * data["x"] + 0.1 * np.sin(3 * rows)
data["back"] = -0.3 * data["x"] + 0.1 * np.cos(5 * rows)
data["k"] = (data["z"] > 0).astype(int)

fitted = fit(
    bf("tarsus ~ x + (1 | p | g)", "sigma ~ z")
    + bf("back ~ x + (1 | p | g)")
    + bf("k ~ x + (1 | p | g)", family="bernoulli")
    + set_rescor(False),
    data=data,
    method="svi",
    num_steps=50,
    seed=1,
)
fresh = pd.DataFrame({"x": [0.2, -0.4], "z": [0.1, 0.3], "g": ["a", "new"]})
means = fitted.posterior_epred(
    resp=["tarsus", "k"],
    new_data=fresh,
    allow_new_levels=True,
    sample_new_levels="gaussian",
    num_samples=8,
    seed=4,
)
assert set(means) == {"tarsus", "k"}
assert means["k"].shape == (1, 8, 2)
summary = fitted.hypothesis("b_tarsus_x - b_back_x", num_samples=8)
assert summary.estimate.shape == ()
refit = fitted.update(num_steps=20)
assert refit.response_names == fitted.response_names
```

`update`, `refit_callback`, and the artifact functions
[`save_fit` and `load_fit`](../api/modeling.md) accept a joint fit. A
restored fit rebuilds every response design with the same preparation and
checks the regenerated QVR source and bindings against the saved ones. It
runs no inference.

## Differences from brms

QVR keeps brms's model, names, and prediction units, with these
differences.

- brms centers population design columns before sampling and reports the
  intercept after transforming it back. QVR samples uncentered coefficients
  by default, so `b_<resp>_Intercept` is the sampled intercept and its prior
  applies to the uncentered intercept. `bf(..., center=True)` and
  `fit(..., default_priors="brms")` sample the centered intercept as brms
  does and report `b_<resp>_Intercept` on the original scale.
- Default priors are the QVR formula defaults (for instance a
  `Normal(0, 5)` intercept), not the Student defaults that brms scales by the data.
  The residual correlation matrix receives `LKJCholesky(1)` as in brms.
- Joint prediction binds every response's predictors, because the joint
  program evaluates all responses in each replay.
- Neural predictors are refused, as are differing likelihood weight
  columns under residual correlation.
- A `mi()` response fits and predicts in a joint model. [Missing data and
  measurement error](formula-missing-data.md) states the model and its
  limits.
