# Tensor Distribution Backend

The [reference machine](../../developer/qiec.md#reference-evaluator) can use
[`TensorBackend`](#quivers.continuous.tensor_backend.TensorBackend) to sample and score
[runtime distributions](../qiec/distributions.md) with PyTorch. A `Distribution` term
uses the same family implementation as in the compiled runtime, so the density has
the same calculation and retains its gradient.

::: quivers.continuous.tensor_backend
