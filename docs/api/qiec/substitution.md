# Substitution

Substitution replaces a variable with a term while keeping the replacement's free names free.
[Telescope instantiation](../../reference/qvr/types-and-indexed-families.md#kinds-and-binders)
applies this rule in order through
[dependent parameters](../../tutorials/qvr/09-indexed-data.md#2-fold-without-a-shape-check),
so substituting one index can affect the types of the arguments that follow.

::: quivers.qiec.substitution
