# Program Theory

`extract_program_schema` walks a compiled environment to record its
[operations and equations](../../semantics/program-theory.md#3-what-a-schema-records) in a
panproto `Schema`. `QVR_PROGRAM_PROTOCOL` specifies the protocol for
[representing programs as schemas](../../guides/dsl-overview.md#programs-as-panproto-schemas).
To show that a schema rewrite preserves a distribution, we also need the probabilistic meanings
of the operations and the assumptions of the rewrite.

::: quivers.dsl.program_theory
