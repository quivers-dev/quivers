# Comonads

A [comonad](https://ncatlab.org/nlab/show/comonad) has a counit that extracts a value from
context and a comultiplication that duplicates that context so a computation can extend over it.
These operations are dual to those of a [monad](https://ncatlab.org/nlab/show/monad)
[@maclane1998categories]. The corresponding [counit laws](../../guides/monadic.md#comonads)
relate extraction to duplication. The module defines the `Comonad` interface, the co-Kleisli
category, and `CofreeComonad` for the environment product $A \times S$.

::: quivers.monadic.comonads
