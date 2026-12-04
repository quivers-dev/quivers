# `quivers.analysis`

Inspect a compiled QVR program by comparing the shapes at successive steps or locating the scope
where a binding was introduced. Chain shapes, plate graphs, and scope paths expose mismatched
axes, shared parameters, and declarations outside the scope of a use. The training tools pair
initialization recipes with
[saturation diagnostics](../../guides/analysis-fitting-and-diagnostics.md#algebra-guided-training-tooling).
The [REPL](../../guides/repl-and-lsp.md#program-exploration) also uses the plate and scope
modules.

::: quivers.analysis
