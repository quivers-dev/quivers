# Continuous Programs

The steps of a `MonadicProgram` bind names as they draw, observe, or compute values.
A [later step can read the earlier bindings](../../tutorials/python/03-probabilistic-programs.md#building-a-monadicprogram)
[@moggi1991notions; @giry1982categorical]. You can assemble the steps directly in Python
([building programs in Python](../../guides/programs.md#building-programs-in-python)).

During a run, the [execution trace](../../guides/inference-foundations.md#trace-and-sample-sites)
records latent draws and observation scores for inference. The return statement selects
which values the caller receives.

The `Observe.weights` field selects a finite nonnegative power of the observed
likelihood, with a scalar or one value per observation batch position. It
changes the score while retaining the raw response distribution for sampling
and pointwise likelihood extraction. The
[observation-weight reference](../../reference/qvr/probabilistic-programs.md#observation-weights)
explains validation, zero weights, and the reduction order.

::: quivers.continuous.programs
