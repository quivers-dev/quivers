# Kinds

A kind classifies the static argument expected at a binder. A
[telescope](../../reference/qvr/types-and-indexed-families.md#kinds-and-binders) orders such binders
so that a later declaration can refer to an earlier one [@debruijn1991telescopic]. In a
[length-indexed vector](../../tutorials/qvr/09-indexed-data.md#2-fold-without-a-shape-check), for
instance, the element type and length are static arguments. The elements themselves are values.

::: quivers.qiec.kinds
