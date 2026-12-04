# Categories

The [syntactic categories](https://en.wikipedia.org/wiki/Syntactic_category)
of a [categorial grammar](https://en.wikipedia.org/wiki/Categorial_grammar) include
noun phrases and functions from noun phrases to sentences
[@lambek1958mathematics; @moortgat1997categorial]. The atomic, unit, and modal categories
are defined here alongside the
[slash and product types](../../semantics/schemas.md#3-residuated-type-formers) that
govern how constituents combine.

`CategorySystem.from_generators()` starts from a set of atoms and enumerates the
types the constructors build up to a specified depth. CCG, Lambek, multimodal
type-logical, and custom rule systems use the resulting finite inventories.

::: quivers.stochastic.categories
    options:
      filters: ["!^_", "!^[A-Z][A-Z_]+$"]

## Constructor names

::: quivers.stochastic
    options:
      members:
        - BUILTIN_CONSTRUCTOR_NAMES
      show_root_heading: false
      show_root_toc_entry: false
