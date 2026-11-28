# MCMC

[Markov chain Monte Carlo](https://en.wikipedia.org/wiki/Markov_chain_Monte_Carlo) (MCMC) draws a
correlated sequence whose stationary distribution is the posterior.
[Hamiltonian Monte Carlo](../../guides/inference-mcmc.md#mcmc-hmc-and-nuts) (HMC) proposes moves by
simulating momentum with gradients, and the No-U-Turn Sampler (NUTS) adapts the length of each
trajectory [@neal2011mcmc; @hoffman2014nuts]. The module gives the
[`HMC`](#quivers.inference.mcmc.HMCKernel) and [`NUTS`](#quivers.inference.mcmc.NUTSKernel)
kernels, the [`MCMC`](#quivers.inference.mcmc.MCMC) runner, and the
[`MCMCResult`](#quivers.inference.mcmc.MCMCResult) summary. Warmup tunes the step size and mass
matrix before draws are kept, and [windowed warmup](../../guides/inference-mcmc.md#windowed-warmup)
follows Stan's schedule. The target acceptance rate comes from an asymptotic analysis of
high-dimensional product targets [@beskos2013optimal]. Several chains reveal regions one chain
missed, and the
[effective sample size](../../tutorials/python/09-debugging.md#nuts-diagnostics-that-point-at-root-causes)
measures the precision of posterior summaries [@vehtari2021rhat].

The runner targets a `MonadicProgram`. Models that declare every latent
as a `sample` site need no conversion. For models with `nn.Parameter`s
or intermediate latent sites, the
[`bayesian_lift_parameters`](lifts.md#quivers.inference.lifts.bayesian_lift_parameters)
function returns a 3-tuple `(MonadicProgram, torch.Tensor, dict[str, torch.Tensor])`,
whose first element is the program to pass to the runner.

[`PotentialFn`](#quivers.inference.mcmc.PotentialFn) is the log density the kernels walk. It is
evaluated at one position or, through `log_density_batch` and `value_and_grad_batch`, at
[many positions in one pass](../../guides/inference-mcmc.md#densities-at-many-positions).

`quivers.inference` re-exports the kernels, the runner, and its result.
`quivers.inference.mcmc` also exports the warmup adaptation primitives
and the type aliases that parameterize the kernels and the runner.

::: quivers.inference.mcmc

## Parallel chains

A compiled program holds compilation-local family catalogs and prepared
evaluation plans, and a kernel holds the adaptation state of the chain it
runs, so neither is sent to another process. Instead,
[`parallel_chains`][quivers.inference.mcmc.parallel.parallel_chains] starts
worker processes by the `spawn` method and gives each a picklable recipe, a
[`ChainWorker`][quivers.inference.mcmc.parallel.ChainWorker], which rebuilds
the program and data as the parent built them and runs its share of the
chains with [`run_chains`][quivers.inference.mcmc.parallel.run_chains]. Chain
`c` draws from the stream the driver derives from the run seed and `c`, with
fresh kernel adaptation, so a chain's record does not depend on the process
it ran in. The parent checks each worker's model fingerprint and run seed and
assembles the records with the driver's own result assembly, so the result
equals the serial run with the same seed, draw for draw. A run with a
checkpoint, a callback, or no explicit seed is refused. Formula fits take
brms's `cores`, and [`MCMCMethod`][quivers.modeling.methods.MCMCMethod] takes
`cores` for a model built from QVR source.

::: quivers.inference.mcmc.parallel

## Sequential Monte Carlo

[Tempered sequential Monte Carlo](../../guides/inference-mcmc.md#tempered-sequential-monte-carlo)
moves a population from the prior to the posterior, rejuvenating it with
any of the kernels above, and estimates the evidence
[@delmoral2006sequential]. Typed score roles determine the temperature
path: prior potentials remain in the prior term, while observations and
likelihood scores are tempered. `SMC.run` initializes through the shared
ancestral prior projection and refuses unknown prior-potential normalizers.
Its log normalizing constant is ordinary model evidence only when the
sampling and prior factors have that interpretation. Both `SMC.run` and
`TemperedPotential` refuse opaque `MonadicProgram.log_joint` overrides,
which expose no prior/likelihood roles. Factor callbacks inside typed `Score`
steps retain those roles. This restriction does not change ordinary
`PotentialFn` scoring of overridden joints.

::: quivers.inference.smc

## Sequential particles for paths

[`sequence_particle_filter`](#quivers.inference.sequence_particles.sequence_particle_filter)
extends a fixed population through a fixed number of path positions.
At a path prefix $a_{1:t-1}$, the target supplies a positive potential
$\psi_t(a_{1:t})$ and a successor state for each structurally
eligible action. The batched callbacks evaluate each path prefix
independently of the other particles and its position in the
population. The target and proposal have the same eligible
actions. Every eligible prefix extends to a complete path. Proposal
logits may depend on all observations. The positive lookahead
twists $C_t$ have $C_0=C_T=1$, with the terminal equality checked
before drawing that stage.

The algorithm proposes an action under $q_t$ and forms the weight

$$
w_t=\frac{\psi_t C_t}{q_t C_{t-1}}.
$$

The product of the stage mean weights $\widehat Z_t$ estimates
the unnormalized mass of prefixes weighted by $C_t$. For a path
test $f$, let $U_t(f)$ be
$\widehat Z_t$ times the weighted population average of $f$. The
conditional mean of each resampled offspring count is the
population size times its parent's normalized weight. The next
proposal expectation cancels $q_t$ in $w_t$. Thus the conditional
expectation of $U_t(f)$ after extending the population is
$U_{t-1}$ applied to the sum of $f$ over each parent's extensions,
weighted by $\psi_t C_t/C_{t-1}$. Starting from the single empty
prefix gives

$$
\mathbb E[U_T(f)] = \sum_a f(a) \prod_t \psi_t(a_{1:t})
$$

in exact arithmetic. Taking $f=1$ verifies the mass estimate.
A ratio of estimated masses and $\log\widehat Z_T$ can each be
biased at finite population size.
[Lin and Eisner (2018), §4](https://www.cs.jhu.edu/~jason/papers/lin%2Beisner.naacl18.pdf)
and [Douc, Cappé, and Moulines (2005), §2.1](https://arxiv.org/abs/cs/0507025).

For a smooth target on fixed support, choose
$f(a)=\nabla_\theta\sum_t\log\psi_t(a_{1:t})$ to estimate the
unnormalized mass derivative. A fixed path event can multiply this
test function by its indicator. The score surrogate uses detached
importance weights and the live target score along each selected
history. Proposal and twist values determine draws and corrections
and have no gradient through this estimator. The derivative concerns
the unnormalized mass. Returned log normalizers and normalized
importance weights are detached.

For $T$ stages, $N$ particles, $K$ action positions and state width
$D$, the declared candidate count is $TNK$. Each candidate-state
batch has $NKD$ scalars, and the two ordered genealogy tables use
$O(TN)$ integers. The algorithm draws one action per particle per
stage and performs $T-1$ multinomial resampling calls over $N$ parents.
The arithmetic of callback evaluation, its saved differentiation
tensors, and the sampling backend's implementation contribute
additional work. The binary64 implementation refuses loss of positive
proposal or particle support through underflow and refuses unrepresentable
stage scores. The [path-dependent example](../../examples/path-dependent-particle-smoothing.md)
uses ordinary checked QVR target and proposal computations.

::: quivers.inference.sequence_particles.SequenceParticleResult

::: quivers.inference.sequence_particles.sequence_particle_filter

## Variational warmup

`WarmupThenHMC` fits a guide with stochastic variational inference (SVI) and starts the chains from it.

::: quivers.inference.warmup
