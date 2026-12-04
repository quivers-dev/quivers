# Evidence

[Matching a constructor](../../reference/qvr/types-and-indexed-families.md#indexed-case-analysis)
may fix an [index](../../tutorials/qvr/09-indexed-data.md#2-fold-without-a-shape-check).
The checker records the resulting equality as evidence. Later type conversions can use
it for as long as the refinement is in scope.

::: quivers.qiec.evidence
