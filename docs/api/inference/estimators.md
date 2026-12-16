# Estimators

A [gradient estimator](../../guides/inference-svi.md#objectives-and-gradient-estimators)
approximates the derivative of an objective containing an expectation [@hoffman2013svi]. By
default, `Reparameterized` differentiates through a transform of fixed noise
[@kingma2014autoencoding]. `StickingTheLanding` modifies this
[reparameterized estimator](https://en.wikipedia.org/wiki/Reparameterization_trick) to reduce
variance near convergence [@roeder2017sticking]. For `IWAEBound` at large $K$,
`DoublyReparameterized` implements DReG [@tucker2019dreg]. When draws are nondifferentiable,
`ScoreFunction` holds them fixed and uses the score function (REINFORCE) [@ranganath2014bbvi].
`ChiVI` accepts either `Reparameterized` or `ScoreFunction` and estimates the gradient of the
exponentiated CUBO through `GradientEstimator.moment_surrogate` [@dieng2017chi].

::: quivers.inference.estimators

::: quivers.inference.reporting.ReportsDiagnostics
