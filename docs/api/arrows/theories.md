# Arrow Theories

In the [arrow hierarchy](../../guides/effects.md#typeclass-hierarchy), a `TypeclassTheory`
states the operations and laws introduced by one class. This includes `ThCategory_`, `ThArrow`,
`ThArrowChoice`, `ThArrowApply`, `ThArrowLoop`, `ThArrowZero`, and `ThArrowPlus`, with the pair
and sum combinators from `ThProducts` and `ThSums` [@hughes2000arrows]. The full theory of a
class is the [colimit](https://ncatlab.org/nlab/show/colimit) of its extension diagram, as for
the other [typeclass theories](../monadic/theories.md). One of the inherited requirements, for
instance, is that composing with an identity leaves an arrow unchanged.

::: quivers.arrows.theories
    options:
      filters:
        - "!^_"
        - "!^[A-Z][A-Z0-9_]*$"

The theory constants are documented on the
[arrows overview](typeclasses.md#package-constants).
