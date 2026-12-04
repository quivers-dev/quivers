# Arrow Typeclass Hierarchy

[Arrows](https://en.wikipedia.org/wiki/Arrow_(computer_science)) compose computations with
matching input and output interfaces [@hughes2000arrows].
[Sequential composition](../../guides/effects.md#typeclass-hierarchy) passes the result from one
arrow to the next, and `first` leaves the second component of a pair unchanged while it acts on
the first. The hierarchy starts with `Category_` and `Arrow`. It also includes `ArrowChoice` for
branching, `ArrowLoop` for feedback, and the interfaces `ArrowApply`, `ArrowZero`, and
`ArrowPlus`. The [bridges](../monadic/bridges.md) give the correspondence with
[monads](https://ncatlab.org/nlab/show/monad).

::: quivers.arrows.typeclasses

## Package constants

The arrow typeclass theories of `quivers.arrows`, each a `TypeclassTheory`.

::: quivers.arrows
    options:
      members:
        - ThCategory_
        - ThProducts
        - ThSums
        - ThArrow
        - ThArrowChoice
        - ThArrowApply
        - ThArrowLoop
        - ThArrowZero
        - ThArrowPlus
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
