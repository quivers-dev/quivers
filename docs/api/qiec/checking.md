# Checking

When a [constructor match refines an index](../../tutorials/qvr/09-indexed-data.md#2-fold-without-a-shape-check),
later operations in that branch can use the resulting equality. The checker for
[Quivers Indexed Effect Core](index.md) (QIEC) validates the module and infers the types and effects
of its terms, including those in [indexed case analysis](../../reference/qvr/types-and-indexed-families.md#indexed-case-analysis).
An accepted computation can run once its providers implement the requested operations.

::: quivers.qiec.checking
