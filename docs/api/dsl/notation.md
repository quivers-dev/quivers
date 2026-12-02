# Notation

Scoped notation, mixfix enforestation, hygienic expansion by sets of scopes, quotation
elaboration, and printing. The [notation reference](../../reference/qvr/notation.md) describes the
surface, and [the semantics](../../semantics/notation.md) states the rules.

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
