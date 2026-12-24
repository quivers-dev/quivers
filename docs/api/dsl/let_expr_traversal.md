# Let-expression traversal

Substituting for an outer `x` must leave an unrelated `x` under an inner lambda alone. The
traversal identifies the free names of a
[let-expression](../../reference/qvr/types-and-indexed-families.md#pure-expressions) and tracks
binders when it substitutes, thereby avoiding [variable capture](../qiec/substitution.md).

A binder-free node of a downstream IR takes part in the same operations by implementing
`SelfTraversingExpression`: it lists its expression children and rebuilds itself over rewritten
ones, and canonical traversal keeps control of scope and capture avoidance. The renderer's affine
map lists its weight, bias and sources. A checked QIEC value left in a let expression lists a
variable for each local it reads free, so a substitution may rename those reads but not replace
them by another expression. `substitute_let_expr` can also use a separate replacement in direct
index positions, so a target's index origin does not require another substitution implementation.

`map_let_expr` also accepts a `descend` predicate for target-specific traversal boundaries. A
renderer can keep an indexed array opaque while rewriting its subscripts, then use the shared
reconstruction for every other constructor. This separates array-layout policy from AST coverage;
it does not replace the binder-aware substitution used for variable renaming.

::: quivers.dsl.let_expr_traversal
