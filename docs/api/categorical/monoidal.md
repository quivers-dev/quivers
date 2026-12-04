# Monoidal Structures

The cartesian product pairs values and the [coproduct](https://ncatlab.org/nlab/show/coproduct)
selects a tagged alternative. Each is a
[monoidal structure](https://ncatlab.org/nlab/show/monoidal+category) for putting objects and
morphisms side by side [@maclane1998categories].
[Associators regroup the resulting objects and braidings exchange their order](../../guides/categorical.md#monoidal-structures).
An `Algebra` fixes how the weights combine in a weighted relation. The `MonoidalStructure`
instances are `CartesianProductMonoidal` and `CoproductMonoidal`. In weighted relations, the
cartesian product gives a symmetric monoidal product. A categorical product would have to meet
the projection universal property.

::: quivers.categorical.monoidal
    options:
      filters:
        - "!^_"
        - "!^[A-Z][A-Z0-9_]*$"

The `EMPTY` singleton is documented on the
[categorical overview](functors.md#package-constants).
