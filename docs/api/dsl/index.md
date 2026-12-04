# `quivers.dsl`

`load` and `loads` [compile](../../guides/dsl-overview.md#compilation-pipeline) QVR source into
a `Program`. To inspect a parsed module, start with `parse` and the node classes in
[`quivers.dsl.ast_nodes`](ast_nodes.md). The resulting AST is the input to `Compiler` and
`module_to_source`. QIEC lowering elaborates and checks the module in the
[Quivers Indexed Effect Core](../qiec/index.md). The package re-exports the public names from
these modules.

::: quivers.dsl
