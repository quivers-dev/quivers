# Chain shapes

To locate a
[tensor shape error](../../tutorials/python/09-debugging.md#inspecting-a-compiled-program) in a
long chain, compare the input dimensions of each step with the output dimensions of the
preceding step. [`ChainShape`](../../guides/analysis-fitting-and-diagnostics.md#chainshape)
records these dimensions alongside the source location, algebra, and depth of each step in the
stochastic chain.

::: quivers.analysis.chain_shape
