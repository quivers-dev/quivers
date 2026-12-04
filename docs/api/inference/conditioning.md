# Conditioning

`condition` attaches observations at named sites of a `MonadicProgram` and returns a
`Conditioned` model. Both tracing and log joint evaluation interpret those values as
[observations](../../guides/inference-foundations.md#conditioning-on-observations). A forward
run samples the remaining sites from their conditional priors and
[records the scores](../../tutorials/python/05-variational-inference.md#tracing-the-model). An
inference algorithm can use these scores to fit an approximation, reweight draws, or build a
chain targeting the posterior [@gelman2013bayesian].

::: quivers.inference.conditioning
