# Patterns

Pattern matching for QIEC values: each authored pattern is resolved against the type it is
checked against, the clauses are checked for exhaustiveness and redundancy, and the clause matrix
is compiled to a decision tree that lowers to the one-level core `case`. The
[types reference](../../reference/qvr/types-and-indexed-families.md) describes the surface.

::: quivers.dsl.patterns
    options:
      members: false

::: quivers.dsl.patterns.resolution

::: quivers.dsl.patterns.coverage

::: quivers.dsl.patterns.decision

::: quivers.dsl.patterns.structures

::: quivers.dsl.patterns.statics

::: quivers.dsl.patterns.unification

::: quivers.dsl.patterns.elaboration
