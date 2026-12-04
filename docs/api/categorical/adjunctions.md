# Adjunctions

A function from a set of generators into a [monoid](https://en.wikipedia.org/wiki/Monoid)
determines a unique monoid homomorphism from the [free monoid](../../guides/core.md#freemonoid).
This is an instance of the correspondence of maps defined by an
[adjunction](https://ncatlab.org/nlab/show/adjunction) between two
[functors](https://ncatlab.org/nlab/show/functor) [@maclane1998categories]. `Adjunction` exposes
the [unit and counit](../../guides/categorical.md#adjunctions) and checks the triangle
identities. The adjunction gives an equivalence when both are isomorphisms.

::: quivers.categorical.adjunctions
