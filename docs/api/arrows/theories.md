# Arrow Theories

Each `TypeclassTheory` declares the operations and laws one arrow class introduces
([type class hierarchy](../../guides/effects.md#typeclass-hierarchy)): `ThCategory_`, `ThArrow`,
`ThArrowChoice`, `ThArrowApply`, `ThArrowLoop`, `ThArrowZero`, and `ThArrowPlus`, with the pair and
sum combinators of `ThProducts` and `ThSums` that the laws mention [@hughes2000arrows]. As for the
[typeclass theories](../monadic/theories.md), a class's theory is the
[colimit](https://ncatlab.org/nlab/show/colimit) of its extension diagram. The identity law, for
instance, requires composition with an identity to leave an arrow unchanged.

::: quivers.arrows.theories
    options:
      filters:
        - "!^_"
        - "!^[A-Z][A-Z0-9_]*$"

The theory constants are documented on the
[arrows overview](typeclasses.md#package-constants).
