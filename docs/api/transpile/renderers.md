# Renderers

A [renderer](../../semantics/transpile-architecture.md#5-renderert-ir-panprotoschema) translates
the IR's draws, observations, and density terms to the conventions of its backend. To
[check the translation](../../semantics/transpile-correctness/index.md#2-correctness-criterion),
fix the data and the latent values and compare the resulting log densities.

Stan places integer and Boolean deterministic bindings, together with dependent
bindings, inside its `model` block because transformed parameters must be continuous.
Returning such a value replays its pure dependencies in `generated quantities`;
unrelated continuous bindings remain transformed parameters. Top-level data,
parameter, and output shapes require data-only sizes; the renderer reports a shape
depending on a model-local binding before emitting source.

::: quivers.transpile.renderers
