# Transformations

A [transformation](../../guides/transformations.md#first-class-transformations)
changes the algebra in which a morphism's entries are interpreted. A `CarrierMap`
acts on each entry by itself, as a logarithm does. A `MorphismTransformation`
can depend on the other entries in a row, as softmax and L1 row normalization do.
`compose_trans` sequences either kind, and `Morphism.change_base` applies the sequence.

A map that preserves $\otimes$, $\oplus$, and their units commutes with composition.
Applying such a map is a [change of base](https://ncatlab.org/nlab/show/change+of+enriching+category)
[@kelly1982basic].

[SupportMap][quivers.core.SupportMap] is an
[algebra homomorphism](../../guides/transformations.md#support-maps) from
its declared nonnegative source carriers to Boolean values. It uses strict
positivity, validates carrier membership, and preserves the two combining
operations and their identities.

::: quivers.core.algebra_morphisms
    options:
      filters:
        - "!^_"
        - "!^[A-Z][A-Z0-9_]*$"

::: quivers.core.morphism_transformations

::: quivers.core.trans
    options:
      filters:
        - "!^_"
        - "!^TransValue$"

The carrier map singletons, their registry, and the `TransValue`
alias are documented on the [core overview](objects.md#package-constants).
