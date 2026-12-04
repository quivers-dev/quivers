# `quivers.dsl.emit`

`module_to_source` gives an AST `Module` a
[fixed layout as QVR source](../../guides/analysis-fitting-and-diagnostics.md#module-to-source-quiversdslemit).
Compile the printed text with `quivers.dsl.loads` to check the round trip. The resulting program
agrees with the one compiled from the original AST, which makes the printed form useful for
[inspecting generated programs](../../guides/analysis-data-and-formulas.md#inspect-or-dump-the-generated-qvr).
See [transpilation](../transpile/index.md) for translation into another probabilistic language.

::: quivers.dsl.emit
