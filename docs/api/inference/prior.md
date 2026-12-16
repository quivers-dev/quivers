# Prior sampling

Use `prior_draws` to sample independently from the joint of the retained conditional priors. The
draws use the named laws and data dependencies that fitting uses, including normalized
measure-valued laws. The dependency projection leaves out downstream responses and their
likelihood evaluations.

```python
import torch
from quivers.dsl import loads
from quivers.inference import prior_draws

program = loads("""object R : Real 1
program model : R -> R
    let scale <- sample LogNormal(loc=0.0, scale=0.3)
    let b <- sample Normal(loc=0.0, scale=scale)
    observe y <- Normal(loc=b, scale=1.0)
    return b
export model
""").morphism
draws = prior_draws(program, torch.zeros(1, 1), num_samples=8, seed=12)
assert draws.samples["b"].shape == (1, 8)
```

The draws are one forward run mapped over `num_samples` positions, so each site takes all of
its draws from the seeded stream at once, in site order. The same seed and the same
`num_samples` reproduce the draws exactly; a run of more draws is not an extension of a run of
fewer.

The singleton leading axis of `PriorDraws` preserves the common output layout;
it is not a Markov chain. Prior views reuse predictive, likelihood, and summary
methods and do not report MCMC convergence statistics for independent samples.

An authored `score` is a global potential. Independent forward sampling cannot
normalize an arbitrary potential, so the ancestral method refuses it. Pass a
configured `MCMC` driver to `prior_draws(..., method=driver)` to perform
factor-conditioned prior-only inference; the returned `MCMCResult` then has
genuine chain provenance and the driver's own budgets.

::: quivers.inference.prior
