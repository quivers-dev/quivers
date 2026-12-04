# Notation

The notation layer enforests mixfix syntax and expands it hygienically using sets of scopes. It
also elaborates quotations and prints their source forms. Compare the
[scoped declarations](../../reference/qvr/notation.md) with their
[semantic rules](../../semantics/notation.md).

::: quivers.dsl.notation

::: quivers.dsl.notation.enforest
    options:
      members:
        - enforest

::: quivers.lsp.notation

Module scoping enters through
[`scope_module_notation`][quivers.dsl.notation.scope_module_notation] for a whole module, and
through [`scope_statement`][quivers.dsl.notation.scope_statement] and
[`scope_test`][quivers.dsl.notation.scope_test] for one statement or test of a module or
functor body, given the notations active where it stands.
