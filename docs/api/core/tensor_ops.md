# Tensor Operations

For independent probabilities $p_i$, noisy-OR computes
$1 - \prod_i (1 - p_i)$ [@pearl1988probabilistic]. For instance, probabilities
0.2 and 0.3 yield 0.44, since both events can occur. The tensor operations here
contract and reduce along chosen axes with noisy-OR, reduce with noisy-AND,
or lift functions componentwise. `noisy_or_contract` gives composition under
the default `Algebra`, which pairs the product t-norm with noisy-OR.

::: quivers.core.tensor_ops
