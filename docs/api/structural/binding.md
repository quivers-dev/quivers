# Binding operations

[De Bruijn indices](https://en.wikipedia.org/wiki/De_Bruijn_index) share one index space across
the sorts of a binding signature. Two alpha-equivalent terms are therefore structurally equal.
The generated operations weaken, rename, substitute, instantiate, and compute free variables.
They also convert between named and indexed terms, print terms with fresh names, and give a hash
and order consistent with [alpha-equivalence](https://ncatlab.org/nlab/show/alpha-equivalence).
In the generic fold, the algebra receives a bound argument as a
[`Scoped`][quivers.structural.binding.Scoped] value ([generated
operations](../../semantics/structural.md#121-generated-operations)).

::: quivers.structural.binding
