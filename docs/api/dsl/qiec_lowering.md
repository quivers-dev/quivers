# QIEC lowering

`lower_qvr_to_qiec` turns a parsed module into the
[Quivers Indexed Effect Core](../../guides/dsl-overview.md#one-checked-core) (QIEC) shared by
checking, execution, and transpilation. The lowering assigns
[explicit core operations](../../semantics/adequacy.md#2-direct-correspondences) to source
expressions before checking the resulting term. If a construct cannot be represented, the
diagnostic names it.

::: quivers.dsl.qiec_lowering
