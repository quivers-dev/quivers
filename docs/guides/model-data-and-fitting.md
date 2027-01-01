# Bind data and fit a QVR model

The Quivers Indexed Effect Core (QIEC) determines a model's external names and their
types. When you bind a model from Python, that contract determines which finite
dimensions can be inferred from the data and whether the bindings are valid.
It also separates observations from covariates, which determines what you must
pass when predicting.

## Declare external values when useful

An external symbol can remain implicit when its uses determine its type. A
typed runtime parameter fixes that type explicitly, including a tensor's dimensions.
The compiler checks every use against the declaration.

These are ordinary parameters of the program, written in its header. They are
not steps that execute. This uses the same distinction as a `define`
computation: static parameters in `[...]` determine types and structure, and
values in `(...)` inhabit those types. The
[language reference](../reference/qvr/index.md#parameter-telescopes) explains how
the convention applies to programs, computations, constructors, effects, and handlers.

<!-- compile: qiec -->
```qvr
object Row : FinSet _
object Out : Real 1

program regression(x : Real[Fin Row], y : Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = b * x
    observe y : Row <- Normal(loc=mu, scale=1.0)
    return b

export regression
```

`Row` is the finite index space of observation rows. Its underscore asks binding
to determine its cardinality; the number of observations in `y` and the length
of `x` must agree. `Out` and the prior specify the model independently of that
cardinality.

Binding sizes exactly the open objects the bound program reaches, through its
own parameters and body, whether its module declares them or a module it
imports does. A datum sizes objects only through a parameter of the bound
program, so a datum that shares a name with another program's parameter does
not size that program's objects, and an open object of an imported module the
program never uses is not asked for. An open object the program reaches that
no datum sizes is refused by name.

The parameter annotation on `y` gives its type, while `observe y` gives its role. An
observation is thus identified by the program itself. No Python list of observed
names is required.

A reusable program can bind its row object in a static telescope instead of
using a module-level object, as in
`program regression[Row : FinSet](x : Real[Fin Row], y : Real[Fin Row]) : Row -> Out`.
The dependency of both tensor types on `Row` states that their lengths must
agree. Inference of an omitted extent uses the given values as evidence;
it does not turn the extent into a latent variable or a runtime array.

Declare a count read at run time in the runtime header, as in `(count : Nat)`,
and pass its value in the data mapping. Binding checks that the value is a
nonnegative integer and records that requirement in the contract. Declare a
static extent such as `[n : Nat]` in the static telescope, where it can
specialize the program.

## Inspect and bind

Use the QVR block above as `source`, or read the same model from a file:

```python
from quivers.modeling import Model

model = Model(source)
print(model.schema.describe())
```

The schema reports `x` as data and `y` as an observation, both at
`Real[Fin Row]`. It retains the checked type objects in `schema.types`;
`describe()` renders them for display.

`Model` selects the first exported program by default. Helper programs, such as
a scan's step, need no separate selection. Use `entry="name"` to select another
program; several programs without an export require an explicit choice.

```python
import torch

bound = model.bind({
    "x": torch.tensor([1.0, 2.0, 3.0]),
    "y": torch.tensor([0.5, 1.0, 1.5]),
})
print(bound.schema.describe())
```

The bound schema has extent three. Binding another dataset produces an independent
compiled instance. Missing inputs, extra names, incompatible shapes, and wrong
element dtypes raise errors before fitting. Integer arrays are not silently
converted into real arrays, and tensors retain their autograd connections.

A real-valued domain that the program reads needs an explicit one-run `input`.
Observation rows belong to the QVR plates; an input with several rows would mean
several independent executions of the entire model and is refused here.

## Weight observation likelihoods

Add `[weights=w]` to an observation to give its rows power-likelihood weights.
Declare `w : Real[Fin Row]` in the runtime header when one weight belongs
to each row, and include `"w"` with `x` and `y` in the data passed to
`Model.bind`. A declared scalar `w : Real` or a literal such as `[weights=0.5]`
uses the same power for every row. The
[language reference](../reference/qvr/probabilistic-programs.md#observation-weights)
gives a complete weighted regression.

Weights must be finite and nonnegative, and tensor weights must match the
observation batch shape. Event components of one multivariate response share
one weight. A zero-weight row contributes zero score and zero likelihood
parameter gradient, even if its raw log density is negative infinity. Weights
are applied before row or group reductions; subsampling selects the matching
weights and applies its sampling correction once. Priors keep their original
scores, and weights are not normalized automatically.

These weights change the fitting target. At fixed parameters, the response
sampler and predictive distribution retain their original behavior. A fitted
posterior can change, so its posterior predictive results can change as well.
Keep weights with the other checked inputs when rebinding; declaring a weight
input alone performs no scoring.

## Choose reusable fitting components

The default `MCMCMethod()` runs four seeded NUTS chains, with 500 warmup
transitions and 1000 retained draws per chain. A configured driver exposes the
existing kernels, budgets, callbacks, and checkpoints:

```python
from quivers.inference import MCMC, NUTSKernel
from quivers.modeling import MCMCMethod

method = MCMCMethod(sampler=MCMC(
    NUTSKernel(), num_warmup=500, num_samples=1000, num_chains=4, seed=7,
))
fit = bound.infer(method)
print(fit.summary())
predictive = fit.predict(num_samples=100)
```

Prediction releases `y` and retains `x`. `fit.samples` preserves separate chain
and draw axes. These methods reuse the package's existing samplers, predictive
execution, and convergence estimators.

For variational inference, choose a step budget and optionally give a guide
factory, objective, optimizer factory, or callback:

```python
from quivers.modeling import VariationalMethod

variational = bound.infer(VariationalMethod(num_steps=1000, seed=7))
posterior_draws = variational.draws(num_samples=100)
predictive = variational.predict(num_samples=100)
losses = variational.losses
```

The default guide is built from a trace, including a scan's individual sites.
Variational draws have one pseudo-chain; they give no MCMC convergence
evidence. `summary()` thus requires an MCMC result.
For formula-generated fits, the [posterior workflow](analysis-data-and-formulas.md#posterior-coefficients-and-predictions)
describes labeled coefficients, retained group levels, linear predictors, and
expected responses on the fitted training rows.


`model.fit(data, method=method)` combines binding and inference. Keep the bound
instance when several methods should use the same initialized model. A method's
`run(bound)` can also return its own result type: messages, optimization bounds,
and certificates need not be converted into posterior draws.

`SMCMethod` runs the likelihood-tempered sampler and returns a `ModelFit` whose
posterior holds the final particles as draws and the run's `SMCResult`:

<!-- python: skip -->
```python
from quivers.inference import SMC
from quivers.inference.mcmc import MetropolisKernel, RandomWalkProposal
from quivers.modeling import SMCMethod

fit = bound.infer(SMCMethod(sampler=SMC(
    MetropolisKernel(RandomWalkProposal(0.5)),
    num_particles=256, num_mcmc_steps=2, num_pilot_steps=0, seed=7,
)))
particles = fit.posterior.result
print(particles.log_evidence)
print(particles.temperatures, particles.ess, particles.acceptance)
```

The result retains particles and the sampler's normalizing-constant estimate,
temperature ladder, weight ESS, acceptance, and evaluation count. These are
SMC diagnostics; the particles give no recorded-chain convergence
diagnostics. A data-evidence interpretation requires the declared prior and
likelihood to define that comparison. Observation weights define likelihood
powers, so their normalizing constant need not be an ordinary data probability.
The driver's checks for normalized priors, exact likelihoods, and typed score
roles apply through this adapter as well. See the
[SMC API](../api/inference/mcmc.md#quivers.inference.smc.SMC).

An existing fit can run the same driver with `fit.evidence(sampler)`. This method
reuses its retained checked program and data, including externally bound prior
parameters. It neither recompiles the source nor draws from the fitted posterior
or variational guide; the SMC prior and likelihood define the target.

Scanned observations use their checked sequence shape in `bound.data`; fitting
adds the one-run axis expected by the tensor executor through a view. Custom
tensor methods and guide factories can obtain these values with
`bound.tensor_data()`. `bound.trace` also accepts a scanned latent's address,
such as `s@2`, to condition one position without marking it as an external input.

### Predict at new inputs

Pass a new covariate binding to predict on different rows. Responses may be
omitted, since prediction generates them:

```python
new_data = {"x": torch.tensor([0.5, 1.5])}
predicted = fit.predict(new_data, num_samples=100, seed=11)
assert predicted["y"].shape == (100, 2)
```

The row extent is inferred again from the new covariates. The model keeps its
fitted parameters and checks that the names and shapes of its latent variables
are compatible with the posterior. A regression with one global slope can thus
predict on a different number of rows. A model with one latent variable per row
needs a refit when that latent layout changes. Prediction does not mutate the
original binding, and an explicit seed preserves the caller's random state.

This operation accepts values in the model's checked representation. It does
not reconstruct dataframe contrasts or assign meanings to unseen participant
labels; those operations require the corresponding retained data encoding.
Formula fits retain that encoding: use
`formula_fit.posterior_predict(new_data=frame)` for a `BayesianFit`, with
fitted transforms and known group levels. The
[formula prediction guide](analysis-data-and-formulas.md#predictions-on-new-rows)
also covers linear predictors, expected responses, selected varying effects,
and explicit donor or Gaussian policies for new grouping identities.

### Extract pointwise log likelihoods

`log_likelihood` returns the response density at each posterior draw, retaining
the observation rows. A new binding must include the responses to score:

```python
pointwise = fit.log_likelihood(num_samples=100)
new_pointwise = fit.log_likelihood({
    "x": torch.tensor([0.5, 1.5]),
    "y": torch.tensor([0.25, 0.75]),
}, num_samples=100)
assert new_pointwise["y"].shape[-1] == 2
```

MCMC output has chain and draw axes followed by the response's observation
axes; variational output has one pseudo-chain. These are raw, unweighted
likelihood terms, without the prior or posterior normalization, including when
the fitting target uses `[weights=w]`. For an unweighted observation, summing
the observation axes recovers that response's contribution to the joint
density. To reconstruct a weighted contribution, apply the checked weights to
the raw terms with the zero-weight convention before summing. Event coordinates
of one multivariate response are reduced together, while independent response
rows remain separate.

An observation inside a `marginalize` block has a log likelihood per row when
no two rows share one value of the summed-out latent, as in a block grouped by
the rows with an identity index map. When rows share a value, the method raises
[`UnfactoredObservationError`](../api/effects/units.md#quivers.effects.units.UnfactoredObservationError),
whose message reports the rows and the program that gives each row its own
value. That program is another model, so the choice is the modeler's.

A response under `marginalize` is a site like any other response. Prediction
draws an unbound marginalized response from its collapsed law: the class of
each unit given the responses already bound, then the rows. Posterior
expectations of such a response are the exact class-weighted means.

`unit_log_likelihood` returns the log likelihood of each
[unit](../semantics/programs.md#271-units-and-row-scores) instead: one per group
of a grouped block, one per row of an ordinary observation, and one for a block
whose rows all share one value. Each result is a
[`UnitLogLikelihood`](../api/inference/units.md#quivers.inference.units.UnitLogLikelihood)
with the unit of every row:

```python
units = fit.unit_log_likelihood(num_samples=100)["y"]
assert units.log_likelihood.shape[-1] == 3
assert units.row_units["y"].tolist() == [0, 1, 2]
```

### Reuse posterior analysis

`fit.analysis(num_samples=100, seed=7)` builds a `PosteriorAnalysis` from the
original binding. It retains constrained draws, raw pointwise likelihoods,
responses, and any recorded sampler statistics. Formula fits expose the same
method.

The `summary()`, `waic(var_name="y")`, `to_datatree(coords=..., dims=...)`,
and `loo(var_name="y")` methods reuse these tensors without replaying the model.
For a program with several responses, select `var_name` to identify the
observation units to analyze. Use `units="factors"` for a grouped block so that
`loo` and `waic` leave out one group at a time.

Variational analysis draws from the guide once and reports uncertainty without
MCMC convergence diagnostics. Recorded MCMC chains retain their diagnostics.
See the [executable workflow](analysis-data-and-formulas.md#raw-likelihoods-and-retained-analysis)
and [API contracts](../api/diagnostics/posterior.md). The retained tensor mappings
use identity semantics: callers own their storage and should avoid mutating it
while reusing an analysis.

### Dependent extents with a fixed offset

A checked input shape can state an exact relation such as
`Real[Fin nat_add(n, 1)]`. Binding a vector of length four then
fixes the static extent `n` at three. Multiple checked shapes may give
coupled affine equations; binding solves them together and refuses
conflicting or nonintegral evidence. An underdetermined relation requires
further data or explicit static arguments. These relations concern
shapes, without introducing runtime count parameters or new axes. The
[index reference](../reference/qvr/types-and-indexed-families.md#natural-number-extent-arithmetic)
gives an executable typed computation and the distinction from runtime
`Nat` values.

## Infer only dimensions determined by data

A given tensor's checked shape provides exact extent evidence. If `x` and `y`
share `Row`, they must fix it at the same length. A shared scalar parameter of a
plated family does not determine the plate's size.

A directly read external gather index can provide a lower bound. For an inferred
finite space, binding chooses the smallest zero-based space containing all its
indices: its cardinality is `max(index) + 1`. Gaps remain positions in the space;
this operation does not recode participant labels. An explicit cardinality or a
full table's shape can retain participants absent from the observations.

For the [LDA model](../examples/lda.md), replace `Doc` and `Token` cardinalities
with underscores. The words and token maps determine `Token`; gathering document
topic weights through `doc_idx` determines the smallest document space. Keep
`Topic` explicit: the observed words do not identify the intended number of topics.
Pass scalar hyperparameters with the other runtime inputs, as in
`model.bind({**observations, "alpha": 0.5, "beta": 0.1})`.
Their annotations belong in the runtime telescope, as in
`program lda(alpha : Real, beta : Real, ...) : Word -> Word`.
Object and morphism parameters belong in the static telescope instead.
The Python `parameters=` mapping holds static arguments, such as a known
extent; runtime scalar values belong in `data`. Rebinding for prediction must
retain these scalar inputs along with the other covariates.
Explicit type actuals use the same mapping, as in
`model.bind(data, parameters={"A": "Real"})` for an `[A : Type]` binder;
the specialized input types are then checked against `data`. Static type
or effect arguments can accompany finite extents inferred from tensor shapes.

An empty index array cannot identify the size of its target space. A transformed
index, such as `group_idx + 1`, does not establish the raw index's target extent.
When the available evidence does not determine a size, binding requests an
explicit cardinality. It never fits a different number of latent groups by
silently selecting a fallback size.

## Execution limits

`qvr check` checks the symbolic QIEC program before data are available; binding
then specializes its dimensions and runs the tensor compiler's checks. A
`CheckedProgram` retains its checked schema and can be passed to a custom method,
but the tensor fitting components refuse it.

Formula fits retain factor coding and support checked new-group prediction
policies. Portable fitted artifacts and the wider regression interface still
require additional contracts, listed in the
[capability audit](../developer/model-interface-roadmap.md).
