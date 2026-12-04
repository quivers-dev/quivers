# Theories

The compiler elaborates theory, view, and model declarations through the panproto engine in
[`quivers.gat`](../gat/engine.md). It records the result in a
[`TheoryLayer`][quivers.dsl.theories.TheoryLayer] accessible as `Program.theory_layer`. For the
authoring forms, see the [theories reference](../../reference/qvr/theories.md). The
[semantics](../../semantics/theories.md) defines the constructions and their guarantees.

::: quivers.dsl.theories
