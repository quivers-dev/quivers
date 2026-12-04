# Typed holes

A checked module retains the locations of its typed holes. Every export path rejects the module
until the holes are filled. The [semantics of typed holes](../../semantics/typed-holes.md)
describes when checking and evaluation can proceed.

::: quivers.qiec.holes
