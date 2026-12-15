# Kalman Steps

The tensor steps of the [Kalman filter](https://doi.org/10.1115/1.3662552) and the
[Rauch-Tung-Striebel smoother](https://doi.org/10.2514/3.3166) on batched Gaussian messages: the
covariance and square-root predictions and updates, tempered and missing observations, and the
backward smoothing step. The [Gaussian message](../../reference/qvr/linear-algebra.md#gaussian-messages)
builtins and the compiled [marginalized chains](../../reference/qvr/probabilistic-programs.md#gaussian-messages)
both run these functions.

::: quivers.continuous.kalman
