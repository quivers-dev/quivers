# Variational Guides

A [variational guide](https://pyro.ai/examples/svi_part_i.html#Guide) specifies a family of
distributions over the model's unobserved sites [@pyroSVI; @blei2017variational; @hoffman2013svi].
[Fitting the guide](../../tutorials/python/05-variational-inference.md#building-a-model) adjusts
the family's parameters to approximate the posterior. An
[independent Normal guide](../../guides/inference-svi.md#guides-variational-families) represents
marginal locations and scales. The covariance and flow guides can also represent dependence, and
`AmortizedGuide` applies [declared encoders](../../guides/inference-svi.md#amortizedguide) to
the data. The implementations in `quivers.inference.guides` share the `Guide` interface and
`LatentRegistry`. Their classes are `AutoNormalGuide`, `AutoDeltaGuide`,
`AutoMultivariateNormalGuide`, `AutoLowRankMultivariateNormalGuide`, `AutoLaplaceApproximation`,
`AutoNormalizingFlow`, `AutoIAFGuide`, `AutoNeuralSplineGuide`, `AutoMixtureGuide`,
`AutoGuideList`, `AutoStructured`, and `AmortizedGuide`.

`quivers.inference` re-exports every guide, and `quivers.inference.guides`
adds the short names that Pyro uses (`AutoNormal`, `AutoMultivariateNormal`,
`AutoLowRankMVN`, `AutoDelta`, `AutoLaplace`, `AutoIAFNormal`), each bound
to the guide class it names, and the type aliases that configure
`AutoStructured`.

The Laplace approximation uses a quadratic expansion around a mode
[@mackay2003information; @tierney1986laplace]. The autoregressive flow
implementations use masked networks [@germain2015made].
The invertible linear transform follows the construction used in Glow
[@kingma2018glow].

::: quivers.inference.guides

## Latent registry

Every guide and MCMC kernel reads the model's latent sites through a
`LatentRegistry`.

::: quivers.inference.registry

## Flow transforms

The learnable bijections that `AutoNormalizingFlow` and its subclasses
stack. A custom flow subclasses `TransformModule`.

::: quivers.inference.transforms

## Annealed importance sampling

::: quivers.inference.dais
