# Continuous Spaces

A [continuous space](../../guides/continuous-spaces.md#continuousspace-hierarchy)
specifies which values a variable can take and the shape of one such value. For
instance, a positive scalar can represent a standard deviation and a simplex
contains nonnegative vectors with unit sum. The module also represents real and complex
Euclidean, matrix, sphere, ball, and product spaces, with matrix subclasses for Cholesky
factors, covariance and correlation matrices, orthogonal and Stiefel matrices,
and triangular and diagonal matrices. Repeated observations add
[batch dimensions](https://pyro.ai/examples/tensor_shapes.html#Distributions-shapes:-batch_shape-and-event_shape)
around the value shape [@pyroTensorShapes].

::: quivers.continuous.spaces
