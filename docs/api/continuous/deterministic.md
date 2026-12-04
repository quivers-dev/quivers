# Deterministic Morphisms

A [deterministic kernel](https://en.wikipedia.org/wiki/Dirac_measure) maps each input to a
point mass at the function's output. A [probabilistic program](../../tutorials/python/03-probabilistic-programs.md#building-a-monadicprogram)
can thus apply softmax in a [let step](../../guides/programs.md#let-steps). Its output
inherits randomness from its input. Other kernels compute a monotone spline's cumulative
sums or reconstruct a covariance from a correlation Cholesky factor and scales.

[`LearnedFunction`][quivers.continuous.deterministic.LearnedFunction] is the
learned case: a [parameter source](param_source.md) applied to the input's
coordinates, followed by an output nonlinearity. It is what a
`morphism f : X -> Y [role=function]` declaration compiles to, and a program's
`let z = f(a, b)` calls its
[`apply_values`][quivers.continuous.deterministic.LearnedFunction.apply_values]
with one value per domain factor. Its weights are ordinary module parameters,
fit as point estimates, unless it is constructed with `latent=<name>`: its
weights are then read from the sites
[`network_weight_sites`][quivers.continuous.deterministic.network_weight_sites]
names, passed to each evaluation, as a `[weights=latent]` declaration draws
them.

[`SequenceFunction`][quivers.continuous.deterministic.SequenceFunction] is the
learned case over whole sequences, what a `[role=function]` declaration with
`param_source=self_attention` or `param_source=positions(N)` compiles to. Its
input keeps a position axis before the coordinate axis, shape
`(..., T, d)`, and its network reads every position at once: a
[`SelfAttentionSource`][quivers.continuous.param_source.SelfAttentionSource]
mixes the positions, and a
[`PositionSource`][quivers.continuous.param_source.PositionSource] adds a
learned vector to each. A program's `let h = attn(u)` passes it one sequence.

::: quivers.continuous.deterministic
