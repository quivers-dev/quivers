# Inference Foundations

Let $z$ be the latent values, $y$ the observations, and $x$ the known inputs. The prior
and likelihood determine the joint density. The posterior
$p(z \mid x, y) \propto p(y, z \mid x)$ assigns relative probability to candidate
values of $z$ given the data. Inference uses repeated evaluations of the joint to
approximate it. [Variational inference](inference-svi.md) fits a distribution, while
[MCMC](inference-mcmc.md) produces a sequence of draws.

For QVR models, [checked model fitting](../tutorials/qvr/00-model-interface.md)
packages the common binding, guide, optimizer, and training-loop setup. It derives
external input types and observation roles from the program. This guide opens
those components to explain their behavior and customization.

## Architecture

For a first model, list its named sample sites, decide which are observed, and choose
an inference driver. The `quivers.inference` subpackage has six layers. Each can be
used on its own, and all are exported from
[`quivers.inference`](../api/index.md#inference-package):

```mermaid
flowchart TB
    L6["Drivers<br/><small>SVI · MCMC · Predictive</small>"]
    L5["Hybrid algorithms<br/><small>AutoDAIS · WarmupThenHMC</small>"]
    L4["Posterior approximations<br/><small>Auto*Guide · HMC · NUTS</small>"]
    L3["Objectives × estimators<br/><small>ELBO · IWAE · Rényi × Reparam · StL · DReG · Score</small>"]
    L2["Transforms<br/><small>affine coupling · MAF · IAF · NSF · BN · LU</small>"]
    L1["LatentRegistry<br/><small>support · dimensions · plates · parents</small>"]
    L6 -->|"orchestrate"| L5 -->|"combine"| L4 -->|"optimize with"| L3 -->|"parameterize through"| L2 -->|"read structure from"| L1
    class L6,L5 qv-output
    class L4,L3 qv-checked
    class L2,L1 qv-foundation
```

The variational objectives include the evidence lower bound (ELBO), the importance
weighted autoencoder bound (IWAE) [@burda2016iwae], and the variational Rényi bound
[@li2016renyi]. The estimators include reparameterized and score-function gradients,
sticking the landing (StL) [@roeder2017sticking], and doubly reparameterized gradients
(DReG) [@tucker2019dreg].

A guide can also use [normalizing flows](https://en.wikipedia.org/wiki/Flow-based_generative_model).
The transforms include affine couplings [@dinh2017realnvp], masked and inverse
autoregressive flows (MAF, IAF) [@papamakarios2017maf; @kingma2016iaf], neural spline
flows (NSF) [@durkan2019splines], batch normalization (BN) [@dinh2017realnvp], and
invertible linear maps in LU form [@kingma2018glow]. `AutoDAIS` implements
differentiable annealed importance sampling [@geffner2021uha; @zhang2021dais].

Every guide and MCMC kernel reads one `LatentRegistry`, the list of a model's latent
sites with their supports, sizes, plates, and parents. It is built from a run of the
model, `LatentRegistry.from_trace(model, trace(model, x, observations))`, as MCMC always
does and a guide does when constructed with `x=`, or from the program's steps with
`LatentRegistry.from_model(model, observed_names)`. It converts between a dict of site
values and one unconstrained vector, and maps each site with the
[bijector](https://mc-stan.org/docs/reference-manual/transforms.html) that
[`torch.distributions.constraint_registry.biject_to`](https://docs.pytorch.org/docs/stable/distributions.html#torch.distributions.constraint_registry.biject_to)
gives for its support.

## The variational pipeline

An optimizer or a Hamiltonian sampler works on a single unconstrained vector.
To represent variables with different supports, such as a positive scale and a
real-valued mean, the registry associates each site with a *bijector*, an invertible
differentiable map from unconstrained coordinates to the site's support.

A density in unconstrained coordinates includes the log absolute determinant of
this map's Jacobian. The
[Jacobian correction](https://mc-stan.org/docs/stan-users-guide/reparameterization.html#changes-of-variables)
assigns the same probability to corresponding regions in the two coordinate
systems [@stanReparameterization]. [Flows](continuous-spaces.md#normalizing-flows)
and [constrained guides](inference-svi.md#autonormalguide) use the same correction.

```mermaid
flowchart TB
    M["Model<br/><small>MonadicProgram</small>"] -->|"execute once"| T["Trace<br/><small>record sample sites</small>"]
    T -->|"clamp observed sites"| C["Conditioned model"]
    C -->|"inspect latent sites"| LR["LatentRegistry"]
    LR -->|"choose family"| G["Guide<br/><small>Auto*Guide subclass</small>"]
    G -->|"estimate bound"| O["Objective + estimator<br/><small>ELBO · IWAE · Rényi · VR-IWAE</small>"]
    O -->|"differentiate"| S["SVI<br/><small>stochastic optimization</small>"]
    S -->|"fitted posterior"| P["Predictive draws"]
    class M qv-input
    class T,C,LR,G,O qv-checked
    class S,P qv-output
```

## Trace and sample sites

A *trace* is the record of [one run](../reference/qvr/probabilistic-programs.md#running-and-scoring)
of a program, and a *sample site* is a named point where the run draws or scores a
value [@wingate2011lightweight]. For a model with a latent `mu` and an observed `y`, a
trace records a value of `mu`, the given `y`, and the log density of each, and the log
joint density is the sum of the sites' log densities, as in Pyro's [effect handlers](effects.md#algebraic-effects-handlers)
[@pyroEffects]. A deterministic `let` is recorded with log density zero, since it makes
no random choice. Each site is a
[`SampleSite`](../api/inference/trace.md#quivers.inference.trace.SampleSite):

<!-- python: skip -->
```python
from quivers.inference import trace, Trace, SampleSite

model = ...  # MonadicProgram

# Execute model with tracing
tr = trace(model, x)

# Access sites
sites = tr.sites  # dict[site_name -> SampleSite]

for name, site in sites.items():
    print(f"{name}: {site.log_prob}")
```

A `SampleSite` records:

- `name`: the site's name;
- `morphism`: the distribution it was drawn from, or `None` for a `let` or a score;
- `value`: the drawn, observed, or computed value;
- `log_prob`: the density the site adds to the run's score, shape `(batch,)`, zero for a
  `let` and for a site fixed by an intervention;
- `is_observed`: whether the site was fixed to an observed value;
- `is_deterministic`: whether the site is a `let`, a score, or a site fixed by an
  intervention;
- `units`: for a score that factors over
  [units](../semantics/programs.md#271-units-and-row-scores), such as a `marginalize` block,
  its [`SiteUnits`](../api/effects/units.md#quivers.effects.units.SiteUnits) in each run,
  and empty for any other site.

## Input rows are independent runs

Each row of an input runs the whole program independently under its own draws and
plates. An input with `B` rows thus has `B` runs along the leading *batch axis*.
The rows observed inside a run come from its data and plates. A program whose
observations form a plate can thus have a single input row, such as
`torch.zeros(1, 1)`.

[`MonadicProgram.log_joint`](../api/continuous/programs.md#quivers.continuous.programs.MonadicProgram.log_joint)
returns one log joint per run, with shape `(B,)`. Their sum is the joint score of
all runs. A trace records the same per-run densities at each site, and its
`log_joint` agrees. Inputs to `log_joint`, a trace, or a handler may provide one
value per run on the leading axis or one value shared by every run.

A datum's shape decides which it is. A datum of numbers, given as a tensor or as
nested arrays of numbers, is one value per run when it has one axis more than its
type and that axis has the batch's length, and is shared otherwise. A datum that
fills a parameter of a plated draw may also omit the plate axis its type leads
with, and is read so only when its shape does not fit the full type. A record,
variant, product, family or sum has no tensor form and so no run axis: a datum of
them is the one value every run shares. An element of such a type may itself be
written as an array, so where both readings fit its nested arrays it is read at
the type of each, and refused, naming both, if it inhabits both. An array of one
value per run is read as the value it holds in a call of one run, and refused in
a call of several.

A `let` or `score` step evaluates a single run's values. A factor, reduction,
index, or collection expression thus sees the binding's own axes. A
[grouped `marginalize`](programs-hierarchical.md#grouped-marginalization-fibred-discrete-latents)
scores one run at a time. Its observations can have a batch axis of length one,
while passing data for several runs raises `ValueError`.

The drivers that target one run's latents refuse an input of more than one row and say
to pass one. They are [MCMC](inference-mcmc.md#mcmc-hmc-and-nuts), the
[Laplace approximation](https://en.wikipedia.org/wiki/Laplace%27s_approximation)
[@tierney1986laplace], annealed importance sampling, and `lift_to_bayesian_program`,
which places a prior on every parameter of a deterministic model [@mackay1992bayesian],
applied to a program with a plate. The variational objectives sum their terms over
runs. Each run draws its own latents from the guide, so the loss for `B` runs is a
`B`-sample estimate of `B` copies of the objective of one run, and its optimum is the
posterior of one run.

The runs of a call are made at once. The program runs a single time over
positions mapped along the batch axis, in the sense of
[`torch.func.vmap`](https://docs.pytorch.org/docs/stable/generated/torch.func.vmap.html).
Each position reads its own row of the input and its own entry of every value
given one per run, and every draw is independent across the positions. A handler
on the stack is installed on each run as it would be on a run made alone. Thus a
trace of `B` runs records each run's own values and densities, and a check that
refuses a value refuses the run that gave it, with
[`RefusedRunError`](../api/inference/forward.md#quivers._positions.RefusedRunError).

[`forward_runs`](../api/inference/forward.md#quivers.inference.forward.forward_runs)
runs a program forward `repeats` times over an input of `B` rows, which makes
`repeats * B` independent runs. It returns
[`ForwardRuns`](../api/inference/forward.md#quivers.inference.forward.ForwardRuns),
which holds the output, every sample site's and `let` binding's value, and the log
density of each given site's value, each with the run axis leading. Values may be
given one per run (latents for a population of particles, say) or shared (a
design or a datum). Unlike a trace, the runs draw without scoring their draws, so
a simulation costs what its draws cost. A sample shape passed to
[`MonadicProgram.rsample`](../api/continuous/programs.md#quivers.continuous.programs.MonadicProgram.rsample),
the population simulations of
[simulation-based inference](../api/inference/simulation.md), and
[`prior_draws`](../api/inference/prior.md) all run this way.

The latents of a program are the sites a run reaches.
[`LatentRegistry.from_trace`](../api/inference/guide.md#quivers.inference.registry.LatentRegistry.from_trace)
reads them from a trace at the caller's input and data, including every position of a
scanned program cell. MCMC builds its registry that way, and a guide does when it is
constructed with `x=` (and `observations=`). `LatentRegistry.from_model` reads a
program's own steps and refuses a program that scans or that calls a program that
draws.

## Latent site shapes

A *draw* is one value of a latent site on its constrained support, with shape
[`LatentSite.constrained_shape`](../api/inference/guide.md#quivers.inference.registry.LatentSite.constrained_shape):
`()` for a scalar site, `(d,)` for a `d`-dimensional site, `(d, d)` for a Cholesky
factor of a correlation matrix, and `(|A|, ...)` for a site plated over `A`. Within one
run, a site outside any plate leads with a batch axis of length one,
`(1, *constrained_shape)`, and a plated site holds its plate's rows,
`constrained_shape`. Across `B > 1` runs, a value given or recorded per run leads with
the batch axis, `(B, *constrained_shape)`, for both kinds of site.

| Surface | Site outside any plate | Plated site |
|---|---|---|
| One draw (`constrained_shape`) | `()`, `(d,)` | `(n,)`, `(n, d)` for a plate of size `n` |
| [`MCMCResult.samples`](../api/inference/mcmc.md#quivers.inference.mcmc.MCMCResult) | `(chains, draws, *constrained_shape)` | `(chains, draws, *constrained_shape)` |
| `MCMCResult.r_hat`, `MCMCResult.ess` | `constrained_shape` | `constrained_shape` |
| Trace value, `Guide.rsample`, one run | `(1, *constrained_shape)` | `constrained_shape` |
| Trace value, `B > 1` runs | `(B, *constrained_shape)` | `(B, *constrained_shape)` |
| `Guide.rsample`, `B > 1` runs | `(B, *constrained_shape)` | `constrained_shape`, shared by every run |
| [`PotentialFn`](../api/inference/mcmc.md#quivers.inference.mcmc.PotentialFn) input to `log_joint` | `(1, *constrained_shape)` | `constrained_shape` |
| [`Predictive`](../api/inference/predictive.md) output | `(num_samples, B, *constrained_shape)` | `(num_samples, *constrained_shape)` for one run, else `(num_samples, B, *constrained_shape)` |

[`LatentRegistry.trace_values`](../api/inference/guide.md#quivers.inference.registry.LatentRegistry.trace_values)
turns one draw into the values of `B` runs that share it, by expanding each site
outside any plate across the batch axis. MCMC uses it with one run when it scores a
position, so a custom density reached through `log_joint` sees a leading axis of size
one on every such site.
[`LatentRegistry.trace_row`](../api/inference/guide.md#quivers.inference.registry.LatentRegistry.trace_row)
reads one run back as a draw per site, which is how a guide sample starts an MCMC
chain.

## Conditioning on observations

To *clamp* a site is to use a given value whenever a run reaches it, which makes the
site's likelihood available to inference. Clamping does not replace the prior draws at
other sites with posterior draws, which is the inference algorithm's job. A latent site
is also different from an `nn.Parameter`, which is optimized as a model or guide
parameter unless the model places a prior on it.
[`condition()`](../api/inference/conditioning.md#quivers.inference.conditioning.condition)
clamps sites to given values:

<!-- python: skip -->
```python
from quivers.inference import condition, Conditioned

model = ...  # MonadicProgram

# Observed values (e.g., from an experiment)
observations = {
    "y_1": torch.tensor(1.5),
    "y_2": torch.tensor(-0.3),
}

# Create conditioned model
conditioned = condition(model, observations)

# Trace the conditioned model: observed sites are clamped to the data
tr = conditioned.trace(x)
```

The result is a
[`Conditioned`](../api/inference/conditioning.md#quivers.inference.conditioning.Conditioned)
model that wraps the original and fixes the observed sites.

### Data inputs: covariates and index arrays {#host-data-per-row-covariates-and-index-arrays}

A *data input* is a name that a program reads but no step binds, such as a covariate
or an index array, whose value is given at run time, as with a variable of a Stan
`data` block [@carpenter2017stan]. In the `condition` dict, or the `observations` dict of an
inference call, a key that matches no sample or observe site is a data input, visible
to `let` expressions:

<!-- python: skip -->
```python
import torch
from quivers.dsl import loads
from quivers.inference import condition

model = loads('''
object Subj : FinSet 4
object Resp : FinSet 12

program p : Resp -> Real 1
    let by_subj : Subj <- sample Normal(loc=0.0, scale=1.0)
    let mu = by_subj[subj_idx]
    observe r : Resp <- Normal(loc=mu, scale=1.0)
    return r
export p
''').morphism

subj_idx = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3])
r_obs    = torch.zeros(12)

cond = condition(model, {"subj_idx": subj_idx, "r": r_obs})
tr   = cond.trace(torch.zeros(1, 1))   # one run; its 12 rows come from Resp
```

`r` matches the observed site `r` and is clamped as usual. `subj_idx` matches no site,
so it is a data input, and `let mu = by_subj[subj_idx]` reads the subject effect of
each response row. A data input that is missing raises a `CompileError` that names it.

## Debugging

Tracing a run shows each site's log density:

<!-- python: skip -->
```python
from quivers.inference import trace

tr = trace(model, x)

for name, site in tr.sites.items():
    print(f"{name}: log_prob={site.log_prob.item():.4f}")
```

The [ELBO](inference-svi.md#elbo-evidence-lower-bound) during training shows
divergence or a poor guide fit ([SVI](inference-svi.md#svi-stochastic-variational-inference)).

## Where to next

- [Variational Inference: SVI](inference-svi.md): guides, objectives, gradient
  estimators, the training loop, and predictive sampling.
- [MCMC and Hybrid Samplers](inference-mcmc.md): Hamiltonian Monte Carlo (HMC), the No-U-Turn Sampler (NUTS), hybrid samplers, and
  predictive sampling from chains.
- [Analysis: Fitting and Diagnostics](analysis-fitting-and-diagnostics.md): fitting,
  model comparison, and posterior predictive checks built on these pieces.
