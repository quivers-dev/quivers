# Modules

A module loader finds source by module path and presents its interface to importers. Name
resolution uses those interfaces and module identities to construct the flat program that the
compiler checks. The available declarations appear in the
[modules reference](../../reference/qvr/modules.md), and the
[semantics](../../semantics/modules.md) gives the resolution rules.

::: quivers.dsl.modules

::: quivers.dsl.modules.interpret
    options:
      members:
        - interpret
