# Typeclass Hierarchy

A [functor](https://ncatlab.org/nlab/show/functor) instance must make two maps agree with the
map of their composite. An applicative combines computations whose structure is fixed before
their results are known [@mcbride2008applicative], and monadic bind can choose the next
computation using a previous result. These laws and operations are represented by the abstract
[type classes](https://en.wikipedia.org/wiki/Type_class) `Functor`, `Applicative`, `Monad`,
`Alternative`, `MonadPlus`, `Foldable`, `Traversable`, and `MonadTrans` in the
[computation hierarchy](../../guides/effects.md#typeclass-hierarchy)
[@moggi1991notions; @wadler1992essence].

::: quivers.monadic.typeclasses

## Package constants

The typeclass theories of `quivers.monadic`, each a `TypeclassTheory`.

::: quivers.monadic
    options:
      members:
        - UNIVERSE
        - ThCombinators
        - ThFunctor
        - ThApplicative
        - ThMonad
        - ThAlternative
        - ThMonadPlus
        - ThMonadTrans
        - ThFoldable
        - ThTraversable
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
