# Simulation-based inference

The estimators in [`quivers.inference.simulation`][quivers.inference.simulation]
fit a posterior without evaluating the density of the data. They need only
that the program can *simulate* it: draw latents $\theta$ from the prior,
then draw every observed site given them. Data are compared through
*summaries* $s(y)$, report bindings of the program named by the caller, and
a distance $\rho$ between summaries. This suits programs whose likelihood is
intractable or expensive while simulation is cheap, and it lets a model
match chosen features of the data rather than all of it.

A [`Simulator`][quivers.inference.simulation.Simulator] runs a whole
population at once. The program runs with one input row per particle and
each particle's latents clamped in that row. A second run clamps each
simulated observation at the layout of its datum and reads the summaries.
Every estimator thus simulates $N$ particles for the cost of two batched
program runs.

## Distances

With $s^{\mathrm{obs}}$ the observed summaries and $s$ a simulated one, the
`distance` option chooses among

| Name | $\rho(s, s^{\mathrm{obs}})$ |
| --- | --- |
| `euclidean` | $\lVert s - s^{\mathrm{obs}}\rVert_2$ |
| `l1` | $\lVert s - s^{\mathrm{obs}}\rVert_1$ |
| `scaled` | $\lVert (s - s^{\mathrm{obs}}) / \hat\sigma\rVert_2$, with $\hat\sigma$ each summary's [median absolute deviation](https://en.wikipedia.org/wiki/Median_absolute_deviation) over the population |
| `mahalanobis` | $\sqrt{(s - s^{\mathrm{obs}})^\top \hat\Sigma^{-1} (s - s^{\mathrm{obs}})}$, with $\hat\Sigma$ the population's covariance |

The `scaled` distance is the default. It keeps a summary measured in large
units from swamping the others, and SMC re-estimates its scale from the live
population each round, as Prangle recommends [@prangle2017adapting].

## Rejection ABC

[`ABCRejection`][quivers.inference.simulation.ABCRejection] draws
$\theta_1, \ldots, \theta_N$ from the prior, simulates $y_i$ at each, and
keeps the $K$ draws with the smallest $\rho_i = \rho(s(y_i), s^{\mathrm{obs}})$
[@pritchard1999population]. The kept draws are a sample from the
[approximate Bayesian computation](https://en.wikipedia.org/wiki/Approximate_Bayesian_computation)
(ABC) posterior

$$
\pi_\epsilon(\theta \mid y^{\mathrm{obs}}) \propto \pi(\theta)\,
\Pr\!\big(\rho(s(y), s^{\mathrm{obs}}) \le \epsilon \mid \theta\big),
$$

with $\epsilon$ the $K$-th smallest distance. As $\epsilon \to 0$ with a
sufficient summary, $\pi_\epsilon$ tends to the exact posterior.

## SMC-ABC

[`ABCSMC`][quivers.inference.simulation.ABCSMC] is the adaptive sampler of
Del Moral, Doucet and Jasra [@delmoral2012adaptive], a
[sequential Monte Carlo](https://en.wikipedia.org/wiki/Particle_filter) sampler, like [`SMC`][quivers.inference.smc.SMC], over the sequence
$\pi_{\epsilon_0}, \pi_{\epsilon_1}, \ldots$ with shrinking tolerances and
one simulation per particle. Starting from $N$ prior draws, each round:

1. sets $\epsilon_r$ to the `alpha` quantile of the live particles'
   distances, or to the target `epsilon` once that quantile falls below it;
2. reweights by $w_i \propto w_i\,\mathbb 1[\rho_i \le \epsilon_r]$, and
   resamples systematically when the
   [effective sample size](https://en.wikipedia.org/wiki/Effective_sample_size)
   $1/\sum_i w_i^2$ falls below $N/2$;
3. moves each live particle by one Metropolis step of a Gaussian random walk
   in the unconstrained coordinates, with covariance twice the particles'
   weighted covariance [@beaumont2009adaptive]. A move to $\theta'$ with
   simulated distance $\rho'$ is accepted with probability
   $\mathbb 1[\rho' \le \epsilon_r]\min\{1, \pi(\theta')/\pi(\theta)\}$,
   where $\pi$ is the prior density with its change-of-variables Jacobian,
   which leaves $\pi_{\epsilon_r}$ invariant.

The sampler stops when the move's acceptance rate falls below
`min_acceptance`, because further rounds would then mostly copy particles.
It also stops when the tolerance reaches `epsilon` or the round budget
runs out. The result, [`ABCDraws`][quivers.inference.simulation.ABCDraws],
holds the final population resampled to equal weights, with the tolerance,
acceptance rate and effective sample size of every round.

## Synthetic likelihood

[`SyntheticLikelihood`][quivers.inference.simulation.SyntheticLikelihood]
replaces the likelihood with a Gaussian fitted to simulated summaries
[@wood2010statistical]. At $\theta$ it simulates $M$ summaries
$s_1, \ldots, s_M$ and evaluates

$$
\hat\ell(\theta) = \log \mathcal N\!\big(s^{\mathrm{obs}};\, \hat\mu(\theta), \hat\Sigma(\theta)\big),
\qquad
\hat\mu = \tfrac1M \textstyle\sum_j s_j,\quad
\hat\Sigma = \tfrac{1}{M-1} \textstyle\sum_j (s_j - \hat\mu)(s_j - \hat\mu)^\top,
$$

through
[`synthetic_log_likelihood`][quivers.inference.simulation.synthetic_log_likelihood],
which is $-\infty$ where $\hat\Sigma$ is singular. When the summaries are
Gaussian, $\hat\ell$ is the exact likelihood of the summaries up to the
estimation error of $\hat\mu$ and $\hat\Sigma$. The posterior
$\pi(\theta)\exp\hat\ell(\theta)$ is sampled by pseudo-marginal random-walk
Metropolis [@price2018bayesian]: the estimate at the current state is kept
until a proposal is accepted, as the pseudo-marginal argument requires.
Every chain's $M$ simulations run in one batch. During warmup the
proposal's scale is adapted by a Robbins-Monro step towards an acceptance
rate of `target_acceptance`, and its covariance is learned once from the
chains' history [@haario2001adaptive]. The result is an
[`MCMCResult`][quivers.inference.mcmc.driver.MCMCResult], so the usual
convergence diagnostics apply, and each draw's $\hat\ell$ is kept as the
sample statistic `synthetic_log_likelihood`.

## Refusals

| Code | Condition |
| --- | --- |
| `sbi-no-summary` | no summary is named |
| `sbi-duplicate-summary` | a summary is named twice |
| `sbi-unknown-summary` | a summary is not a report binding of the program |
| `sbi-no-observation` | no datum is an observed site, so there is nothing to simulate |
| `sbi-simulation-layout` | a simulated observation does not hold as many values as its datum |
| `sbi-degenerate-summary` | a summary has no spread over the population, so `scaled` or `mahalanobis` cannot weigh it |
| `sbi-too-few-simulations` | the synthetic likelihood has no more simulations than summary values |
| `sbi-empty-population` | no particle lies within a round's tolerance |
| `sbi-collapsed-population` | the live particles' covariance is singular |
| `sbi-no-start` | the synthetic likelihood is not finite at a chain's starting draw |

## Example

<!-- python: run -->
```python
import torch
from quivers.inference.simulation import ABCSMC
from quivers.modeling import Model, SimulationMethod

source = """object Row : FinSet _
object Out : Real 1
program normal(y : Real[Fin Row]) : Row -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Normal(loc=mu, scale=1.0)
    report ybar = mean(y)
    return y
export normal
"""
y = torch.tensor([0.9, 1.4, 0.2, 1.1, 0.7, 1.9, 0.4, 1.2, 0.8, 1.6])
fitted = Model(source).fit(
    {"y": y},
    method=SimulationMethod(
        estimator=ABCSMC(summaries=("ybar",), particles=500, min_acceptance=0.05, seed=1)
    ),
)
draws = fitted.posterior
assert draws.samples["mu"].shape == (1, 500)
assert abs(float(draws.samples["mu"].mean()) - float(y.sum()) / 11) < 0.15
```

In an experiment the methods are `infer abc(...)`, `infer abc_smc(...)`
and `infer synthetic_likelihood(...)`. Each takes `summary`, a string of
report names separated by commas, such as `summary = "ybar, spread"`, and
the estimator's own settings.

Cost: rejection ABC runs $N$ simulations in batches of `batch`; SMC-ABC
runs $N$ per round; the synthetic likelihood runs $CM$ per iteration for
$C$ chains. A batch of simulations is two program runs at $N$ rows.

::: quivers.inference.simulation
