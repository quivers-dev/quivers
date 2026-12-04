# Handlers

[Conditioning](../../guides/inference-foundations.md#conditioning-on-observations) fixes the
value of a site and adds the score of that value. Intervention (`do`) replaces the site's
generating mechanism and changes the density terms in the model. Replay reads values from
[an earlier trace](../../tutorials/python/05-variational-inference.md#tracing-the-model), and
scaling multiplies score terms. In
[minibatch SVI](../../guides/inference-svi.md#minibatches-subsampled-plates),
[`subsample`](#quivers.effects.subsample.subsample) selects a plate's rows and rescales the
scores for them. The module also defines blocking and lifting handlers.

::: quivers.effects.clamp

::: quivers.effects.do

::: quivers.effects.scale

::: quivers.effects.mask

::: quivers.effects.subsample

::: quivers.effects.block

::: quivers.effects.replay

::: quivers.effects.lift

