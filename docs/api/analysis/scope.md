# Scope inspection

When two sites share a name, their [environments](../../semantics/setting.md#5-environments) can
still distinguish them. The functions here resolve
[scope paths](../../guides/repl-and-lsp.md#scope-paths) of the form `name::name::...` in a
compiled module. The REPL commands `:info`, `:type`, `:doc`, `:browse`, and `:where` accept
these paths as binding names.

::: quivers.analysis.scope
