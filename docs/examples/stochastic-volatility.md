# Stochastic Volatility

## Overview

In the stochastic-volatility model of Kim, Shephard, and Chib, the return
at time $t$ is Normal with zero mean and standard deviation $\exp(h_t / 2)$
[@kim1998volatility]. The log volatility $h_t$ follows a stationary
first-order autoregression around $\mu$. From its stationary initial draw
`h0`, [`scan`](../guides/dsl-declarations.md#scan-temporal-recurrence)
generates the path $h_{-1}, h_0, \ldots, h_{T-1}$ one step at a time.

The latent variables are that path and the three parameters of its dynamics.
The joint-density checks compare both execution paths with a hand-written
density. The recovery section reports a parameter-recovery attempt that did
not meet its checks.

## QVR source

```qvr
# Stochastic Volatility
#
# The canonical log-volatility model of Kim, Shephard, and Chib. Returns
# are mean-zero Normal with scale exp(h_t / 2), and the log-volatility
# h_t is a stationary AR(1) process around mu. The trajectory starts at
# h_0, drawn from the chain's stationary distribution, and every later
# h_t is drawn given the one before it, so the program infers one
# coupled latent trajectory.
#
# Generative structure:
#
#   mu       ~ Normal(0, 10)                          log-vol mean
#   phi      ~ Uniform(-1, 1)                         AR(1) coefficient
#   sigma_h  ~ HalfCauchy(2.5)                        log-vol noise
#   h_0      ~ Normal(mu, sigma_h / sqrt(1 - phi^2))  stationary start
#   h_t      ~ Normal(mu + phi * (h_{t-1} - mu), sigma_h)
#   r_t      ~ Normal(0, exp(h_t / 2))                observed return
#
# scan(sv_step, init=h0) runs the step at every position of the input
# sequence (one entry per return; the entries themselves are unused),
# starting from h_0. The step draws h at every position, one site h
# stacked over the positions, and observes the return r there.
#
# Reference: [Kim, Shephard, and Chib 1998](https://doi.org/10.1111/1467-937X.00050).

object Val : Real 1

program sv_step(u_t, h_prev) : Val * Val -> Val
    let h_mean = mu + phi * (h_prev - mu)
    let h <- sample Normal(loc=h_mean, scale=sigma_h)
    let scale = exp(0.5 * h)
    observe r <- Normal(loc=0.0, scale=scale)
    return h

define run_all = scan(sv_step, init=h0)

program stochastic_volatility : Val -> Val
    let mu <- sample Normal(loc=0.0, scale=10.0)
    let phi <- sample Uniform(low=-1.0, high=1.0)
    let sigma_h <- sample HalfCauchy(scale=2.5)
    let stationary_scale = sigma_h / sqrt(1.0 - phi * phi)
    let h0 <- sample Normal(loc=mu, scale=stationary_scale)
    let h_last <- apply run_all [mu, phi, sigma_h, h0]
    return h_last

export stochastic_volatility
```

## Understanding the model

The program scores

$$
\begin{aligned}
h_{-1} &\sim \mathcal{N}\bigl(\mu, \sigma_h / \sqrt{1 - \phi^2}\bigr), \\
h_t &\sim \mathcal{N}\bigl(\mu + \phi (h_{t-1} - \mu), \sigma_h\bigr), & t &= 0, \ldots, T - 1, \\
r_t &\sim \mathcal{N}\bigl(0, \exp(h_t / 2)\bigr),
\end{aligned}
$$

with $h_{-1}$ the start, the site `h0`, and $h_t$ entry $t$ of the stacked site `h`, under priors $\mu \sim \mathcal{N}(0, 10)$, $\phi \sim \mathrm{Uniform}(-1, 1)$, and $\sigma_h \sim \mathrm{HalfCauchy}(2.5)$. A volatile stretch has large returns even though their expected value is zero: raising $h_t$ widens the return distribution at $t$ without moving its center, and $\phi$ near one makes such stretches persist. The start is drawn from the autoregression's stationary distribution, whose standard deviation is $\sigma_h / \sqrt{1 - \phi^2}$, so the series has no transient at its beginning [@kim1998volatility].

Each input row is one run: a series of $T$ positions whose entries the cell ignores (the entries `u_t` are unused, but the sequence length determines the number of steps), with the returns observed at the stacked site `r` and the log-volatilities drawn at the stacked site `h`, each of shape `(runs, T, 1)`. The checked module that [`Program.run`][quivers.program.Program.run] replays addresses the log-volatility at position $t$ as `h@t`.

## Walkthrough

- `program sv_step(u_t, h_prev)` is one position. It forms the autoregressive mean from `mu`, `phi`, and the previous state, draws `h` around it at scale `sigma_h`, and observes the return `r` at scale `exp(0.5 * h)`. The cell reads `mu`, `phi`, and `sigma_h` as input labels, which the apply step binds to the scanning program's sites of the same names, so every position shares them.
- `define run_all = scan(sv_step, init=h0)` starts the chain at the input label `h0`, which the apply step binds to the program's draw `h0`, rather than at zero.
- `program stochastic_volatility` draws the three parameters, then `h0` from the stationary distribution, then the path. `sqrt(1.0 - phi * phi)` is real because the `Uniform(-1, 1)` prior keeps $|\phi| < 1$.
- The program runs on the PyTorch runtime and the [reference evaluator](../developer/qiec.md#reference-evaluator). Backend coverage is recorded in the [support matrix](../transpile-support.md).

## Try it

### The log joint against a hand-written recursion

For a twelve-position series, we fix one traced value for every
latent and compute the log joint in a float64 loop. The compiled
runtime and the reference machine must agree with that loop within
relative 1e-5 and 1e-9, respectively. If the loop starts the path
at zero, its score must differ by more than relative 1e-3. This
check depends on the stationary draw `h0` reaching the first
transition.

```python
import math

import torch
import torch.distributions as D

from quivers.dsl import load
from quivers.inference import trace

SOURCE = "docs/examples/source/stochastic_volatility.qvr"


def oracle(values, r, start_from_zero=False):
    """Kim, Shephard, and Chib's joint density, by a loop over positions."""
    mu, phi, sigma, h0 = (values[name] for name in ("mu", "phi", "sigma_h", "h0"))
    total = (
        D.Normal(0.0, 10.0).log_prob(mu)
        + D.Uniform(-1.0, 1.0).log_prob(phi)
        + D.HalfCauchy(2.5).log_prob(sigma)
        + D.Normal(mu, sigma / torch.sqrt(1.0 - phi**2)).log_prob(h0)
    )
    previous = torch.zeros_like(h0) if start_from_zero else h0
    for t in range(r.shape[0]):
        h = values["h"][t]
        total = total + D.Normal(mu + phi * (previous - mu), sigma).log_prob(h)
        total = total + D.Normal(0.0, torch.exp(0.5 * h)).log_prob(r[t])
        previous = h
    return total


program = load(SOURCE)
steps = 12
generator = torch.Generator().manual_seed(0)
r = torch.randn(1, steps, 1, generator=generator)
torch.manual_seed(1)
recorded = trace(
    program.morphism,
    torch.zeros(1, steps, 1),
    observations={"r": r},
)
values = {name: recorded.sites[name].value.reshape(()).double() for name in ("mu", "phi", "sigma_h", "h0")}
values["h"] = recorded.sites["h"].value.reshape(steps).double()
expected = float(oracle(values, r.reshape(steps).double()))
wrong = float(oracle(values, r.reshape(steps).double(), start_from_zero=True))
got = float(recorded.log_joint)
print(f"compiled runtime {got:.6f}, oracle {expected:.6f}, oracle started from zero {wrong:.6f}")
assert math.isclose(got, expected, rel_tol=1e-5)
assert not math.isclose(got, wrong, rel_tol=1e-3)

fixed = {
    "mu": torch.tensor(-0.5, dtype=torch.float64),
    "phi": torch.tensor(0.85, dtype=torch.float64),
    "sigma_h": torch.tensor(0.3, dtype=torch.float64),
    "h0": torch.tensor(-0.2, dtype=torch.float64),
    "h": 0.5 * torch.randn(steps, generator=generator, dtype=torch.float64),
}
returns = torch.randn(steps, generator=generator, dtype=torch.float64)
sites = {name: float(fixed[name]) for name in ("mu", "phi", "sigma_h", "h0")}
for t in range(steps):
    sites[f"h@{t}"] = (float(fixed["h"][t]),)
run = program.run(
    "stochastic_volatility",
    data={"val": tuple((0.0,) for _ in range(steps)), "r": tuple((float(v),) for v in returns)},
    sites=sites,
    seed=0,
)
expected = float(oracle(fixed, returns))
print(f"reference machine {run.log_joint:.9f}, oracle {expected:.9f}")
assert math.isclose(run.log_joint, expected, rel_tol=1e-9)
```

### Recovery: what was tried, and what is not demonstrated

The recovery check simulated $T = 100$ returns from known parameters ($\mu = -1$, $\phi = 0.9$, $\sigma_h = 0.4$) and fitted the program by [SVI](../guides/inference-svi.md) (stochastic variational inference) with a full-rank Gaussian guide over the unconstrained latents ([`AutoMultivariateNormalGuide`](../api/inference/guide.md#quivers.inference.guides.AutoMultivariateNormalGuide), 2000 Adam steps at learning rate 0.01, 400 posterior draws). The tolerances were: $|\mathrm{E}[\mu] - \mu| < 1.0$, $|\mathrm{E}[\phi] - \phi| < 0.2$, $\mathrm{E}[\sigma_h] / \sigma_h \in [0.4, 2.5]$, and a correlation above 0.6 between the posterior-mean volatility path and the true one. The fit recovers $\mu$ (posterior mean $-1.14$) but not the dynamics: it estimates $\phi$ at $0.23$ and $\sigma_h$ at $1.47$, $3.7$ times the truth, so two of the four checks fail. The path correlation was printed as $0.6$ to one decimal place. That rounded value does not establish whether the strict correlation threshold was met. A [mean-field](../guides/inference-svi.md) guide did worse, estimating $\phi$ at 0.12, though this difference alone does not identify the cause of the error. Neither fit demonstrates parameter recovery.

A Gaussian approximation in unconstrained coordinates may poorly represent the curved posterior over the dynamics and the path. A short series also gives limited information about persistence. Comparing with a converged [NUTS](../guides/inference-mcmc.md) (No-U-Turn Sampler) fit on the same data would help distinguish approximation error from weak identification. Repeating the experiment with a longer series would assess the effect of additional data.

## Categorical perspective

A [probability kernel](https://en.wikipedia.org/wiki/Markov_kernel) assigns a probability distribution to each input. Such kernels compose by integration in the [Kleisli category](https://ncatlab.org/nlab/show/Kleisli+category) of the [Giry monad](https://ncatlab.org/nlab/show/Giry+monad) [@giry1982categorical]. The state transition is a probability [kernel](https://en.wikipedia.org/wiki/Markov_kernel) from the previous log variance to the next. The observation kernel maps that log variance to a distribution over returns. `scan(sv_step, init=h0)` repeats the transition and scores the returns, starting from the stationary distribution of the log variance. The cell's declared input is $\mathrm{Val}\times\mathrm{Val}$ because it receives both a sequence entry and the previous state. The joint density is taken with respect to Lebesgue measure on the parameters and the state path.

Observing data weights this sampling distribution by a likelihood. The resulting measure need not have total mass one, so the scored program uses weighted-measure semantics [@staton2017commutative].
