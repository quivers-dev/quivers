# Observation scoring

When a run only needs the prior contributions and authored score potentials, use
`observation_scoring(False)`. It skips declared observation likelihoods and compiler-generated
marginal likelihood factors, including density calculations for any inactive response law.
Latent priors and their support constraints retain their scores.

The policy changes scoring only. Recorded values, raw pointwise likelihood
accessors, and the response-generating distribution retain their usual meaning.
Handlers compose by scope, with the innermost policy taking precedence, and
leaving a scope restores the enclosing policy even after an exception.

::: quivers.effects.observation_scoring
