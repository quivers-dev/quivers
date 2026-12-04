# Tries

A [trie](https://en.wikipedia.org/wiki/Trie) represents a relation on variables
$v_1, \dots, v_k$ by nested dictionaries, beginning with keys for the values of
$v_1$. [Generic Join](joins.md) binds one variable at a time. At each step,
[`intersect`][quivers.stochastic.tries.intersect] probes the tries containing
that variable under the current bindings, iterating through the smallest set
of permitted values and checking membership in the others.

Rule-body [joins](joins.md), the [indexed chart](indexed.md), and the
[agenda](agenda.md) use the same step. Its cost is bounded by the AGM bound
of the query for each variable.

::: quivers.stochastic.tries
