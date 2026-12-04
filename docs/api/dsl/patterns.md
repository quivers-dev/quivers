# Patterns

The checker resolves each authored pattern against the type of the value being matched. It tests
the resulting clauses for exhaustiveness and redundancy, then compiles the clause matrix to a
decision tree that lowers to one-level core `case` expressions. The
[types reference](../../reference/qvr/types-and-indexed-families.md) lists the surface pattern
forms.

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
