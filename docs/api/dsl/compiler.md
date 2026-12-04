# Compiler

`Compiler` takes a parsed QVR module through the
[compilation pipeline](../../guides/dsl-overview.md#compilation-pipeline). It resolves names and
checks that domains agree with codomains before it
[builds the runtime morphisms](../../semantics/adequacy.md#2-direct-correspondences). The
resulting `Program` carries the checked [Quivers Indexed Effect Core](../qiec/index.md) (QIEC)
module and can be run directly or passed to an inference procedure. A rejection raises
`CompileError`.

For interactive inspection, `compile_env(defer_unresolved=True)` compiles declarations
whose dependencies have known finite sizes and retains the remaining declarations
with their authored types. `deferred_statements` lists this dependency closure in
source order. The compiler preserves the complete checked QIEC module; unresolved
sizes do not hide errors in independent declarations. Ordinary compilation still
requires evidence for each inferred size.

::: quivers.dsl.compiler
