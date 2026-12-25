# Objects

An object fixes [what a tensor axis ranges over](../../getting-started/concepts.md#1-an-object-names-the-possible-values).
An axis of three users and an axis of three items have equal extents, but each
indexes a different set. [Products and coproducts](../../guides/core.md#productset-and-coproductset)
form tuples and tagged alternatives from these objects [@maclane1998categories].
`FreeResiduated` builds categorial (Lambek) types from atoms with `/`, `\`, and
`*` up to a fixed depth [@lambek1958mathematics].

The collection of all finite words over an alphabet is a
[free monoid](https://en.wikipedia.org/wiki/Free_monoid). A `StringSet` ranges over
that collection, and its `bounded` method checks the cardinality of a length
restriction before returning a `FreeMonoid`. Continuous supports use space types. A `ValueSet`
is the set of the values of a declared type with unboundedly many values, such as a type of
proofs: a program may take or return its values, but it has no cardinality and indexes no axis.

::: quivers.core.objects
    options:
      filters:
        - "!^_"
        - "!^Unit$"

## Package constants

The constants and type aliases of `quivers.core`: the terminal object,
the numerical margin, the algebra and homomorphism singletons, the
homomorphism registry, and the transformation alias.

::: quivers.core
    options:
      members:
        - Unit
        - EPS
        - PRODUCT_FUZZY
        - BOOLEAN
        - LUKASIEWICZ
        - GODEL
        - TROPICAL
        - MAX_PLUS
        - LOG_PROB
        - REAL
        - PROBABILITY
        - COUNTING
        - MARKOV
        - REICHENBACH
        - BOOLEAN_DUAL
        - DUAL_LUKASIEWICZ
        - DUAL_GODEL
        - MARKOV_TO_PRODUCT_FUZZY
        - LOG_PROB_MAP
        - MAX_PLUS_MAP
        - PRODUCT_FUZZY_TO_GODEL
        - PROBABILITY_CLAMP
        - COUNTING_FROM_REAL
        - PROBABILITY_TO_REAL
        - COUNTING_TO_REAL
        - CARRIER_MAP_REGISTRY
        - TransValue
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
