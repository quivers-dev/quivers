# Typeclass Theories

A `TypeclassTheory` specifies the sorts, operations, laws, and immediate parents of a
[type class](https://en.wikipedia.org/wiki/Type_class) in the
[hierarchy](../../guides/effects.md#typeclass-hierarchy)
[@moggi1991notions; @wadler1992essence]. The [theory engine](../gat/engine.md) computes its
panproto theory as the [colimit](https://ncatlab.org/nlab/show/colimit) of the extension
diagram. Each edge is a
[theory inclusion](../../semantics/theories.md#the-category-of-presentations), and a shared
class contributes only once. The provenance identifies the class that introduced each
first-order law over combinators. The theories are `ThCombinators`, `ThFunctor`,
`ThApplicative`, `ThMonad`, `ThAlternative`, `ThMonadPlus`, `ThMonadTrans`, `ThFoldable`, and
`ThTraversable`. The semantics gives their
[denotations](../../semantics/effects.md#2-typeclass-denotations).

::: quivers.monadic.theories
    options:
      filters:
        - "!^_"
        - "!^[A-Z][A-Z0-9_]*$"

The theory constants are documented on the
[monadic overview](typeclasses.md#package-constants).
