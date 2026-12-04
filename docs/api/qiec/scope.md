# Scopes

The [reference machine](../../developer/qiec.md#reference-evaluator) stores a frame's locals in a
persistent [`Scope`](#quivers.qiec.scope.Scope). A new binding shares trie nodes with the old
scope, so a pending frame can keep its environment without copying it. Binding and lookup walk
one trie path and scan only entries with the same full hash. With well-distributed hashes, that
path grows logarithmically in the number of locals.

::: quivers.qiec.scope
