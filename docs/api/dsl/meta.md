# Meta phase

The compiler evaluates meta declarations and static assertions while it checks a module. It also
expands splices and deriving clauses, which can introduce declarations whose syntax was
generated from checked families or quotations. The
[meta-phase reference](../../reference/qvr/meta-and-deriving.md) describes the surface forms,
and the [semantics](../../semantics/meta.md) defines this reflection and evaluation.

::: quivers.dsl.meta

::: quivers.dsl.meta.reflect

::: quivers.dsl.meta.rule_sets

::: quivers.dsl.meta.universe

::: quivers.dsl.meta.library
