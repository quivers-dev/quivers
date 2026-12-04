# Trace

Call `trace(program, x, observations)` to install a `TraceHandler` and execute the program. The
resulting [execution trace](../../guides/inference-foundations.md#trace-and-sample-sites)
records the value and log density of every random choice in
[that run](../../tutorials/python/05-variational-inference.md#tracing-the-model)
[@wingate2011lightweight]. The sum of the site log densities gives the log joint used to weight,
optimize, or accept proposed latent values.

::: quivers.inference.trace

## Exports of the package {#package-level-exports}

`quivers.inference` also re-exports the variational guides of
`quivers.inference.guides` and the kernels and runner of
`quivers.inference.mcmc`, so that `from quivers.inference import
AutoNormalGuide, NUTSKernel` works. Each class is documented in full under
[Guides](guide.md) or [MCMC](mcmc.md).

::: quivers.inference
    options:
      show_root_heading: false
      show_docstring_description: false
      show_docstring_parameters: false
      show_docstring_attributes: false
      show_docstring_examples: false
      show_docstring_raises: false
      show_docstring_returns: false
      show_source: false
      show_bases: false
      filters: ["!.*"]
      members:
        - Guide
        - GuideDraw
        - AutoNormalGuide
        - AutoMultivariateNormalGuide
        - AutoLowRankMultivariateNormalGuide
        - AutoDeltaGuide
        - AutoLaplaceApproximation
        - AutoNormalizingFlow
        - AutoIAFGuide
        - AutoNeuralSplineGuide
        - AutoMixtureGuide
        - AutoGuideList
        - AutoStructured
        - AutoNormal
        - AutoMultivariateNormal
        - AutoLowRankMVN
        - AutoDelta
        - AutoLaplace
        - AutoIAFNormal
        - MCMCKernel
        - HMCKernel
        - NUTSKernel
        - MCMC
        - MCMCResult
