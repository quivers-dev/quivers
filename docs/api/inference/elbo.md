# Objectives

The default [variational objective](../../guides/inference-svi.md#elbo-evidence-lower-bound) is
the [evidence lower bound](https://en.wikipedia.org/wiki/Evidence_lower_bound) (ELBO). It
subtracts the expected log density of the guide $q$ from the expected log joint density. The gap
between the bound and the log evidence is $\mathrm{KL}(q \,\|\, p)$, with $p$ the posterior
[@blei2017variational; @hoffman2013svi; @pyroSVI]. The module also defines `IWAEBound`
[@burda2016iwae], `RenyiBound` [@li2016renyi], `VRIWAEBound` [@daudel2023vriwae], `ChiVI`
[@dieng2017chi], `RWS` [@bornschein2015rws], and `DReGsBound` [@tucker2019dreg]. Each objective
pairs with a gradient [estimator](estimators.md).

::: quivers.inference.objectives
