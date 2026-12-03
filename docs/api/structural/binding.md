# Binding operations

Terms of a binding signature are stored with [de Bruijn indices](https://en.wikipedia.org/wiki/De_Bruijn_index)
in one index space shared by every sort, so [alpha-equivalence](https://ncatlab.org/nlab/show/alpha-equivalence)
is structural equality. This module defines the operations every signature gets: weakening and
renaming, substitution and instantiation, free variables, alpha-equality, a hash and an order that
agree with it, conversion to and from named terms, printing with fresh names, and a generic fold
whose algebra receives each bound argument as a [`Scoped`][quivers.structural.binding.Scoped] value
([Tree and graph autoencoders §1.2.1](../../semantics/structural.md#121-generated-operations)).

::: quivers.structural.binding
