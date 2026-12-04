# AST Nodes

Each QVR AST node is a didactic `Model`. A declaration node exposes its name, arguments, and
expressions so tools can inspect or transform a parsed module. During
[elaboration](../../guides/dsl-overview.md#compilation-pipeline), the compiler resolves the
names and rewrites implicit operations into their explicit
[core forms](../../semantics/adequacy.md#2-direct-correspondences).

::: quivers.dsl.ast_nodes
