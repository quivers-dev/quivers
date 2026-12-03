# Typeclass Theories

Each `TypeclassTheory` declares the sorts, operations, and laws one
[type class](https://en.wikipedia.org/wiki/Type_class) introduces
([type class hierarchy](../../guides/effects.md#typeclass-hierarchy)), and the classes it extends
[@moggi1991notions; @wadler1992essence]. The class's panproto theory is the
[colimit](https://ncatlab.org/nlab/show/colimit), computed by the [theory engine](../gat/engine.md),
of a diagram with one node per class of its extension closure and one
[theory inclusion](../../semantics/theories.md#the-category-of-presentations) per extension edge, so a
shared ancestor is shared because the inclusions relate it, and the composition's provenance names
the class that declared each law. The laws are stated first-order over a universe of combinators.
The theories are `ThCombinators`, `ThFunctor`, `ThApplicative`, `ThMonad`, `ThAlternative`,
`ThMonadPlus`, `ThMonadTrans`, `ThFoldable`, and `ThTraversable`, and their
[denotations](../../semantics/effects.md#2-typeclass-denotations) are given in the semantics.

::: quivers.monadic.theories
    options:
      filters:
        - "!^_"
        - "!^[A-Z][A-Z0-9_]*$"

The theory constants are documented on the
[monadic overview](typeclasses.md#package-constants).
