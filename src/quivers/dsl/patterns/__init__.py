"""Pattern matching for QIEC values: resolution, coverage, and compilation.

A ``case`` or destructuring ``let`` is elaborated in four steps, none of
which changes the QIEC core:

1. [`resolution`][quivers.dsl.patterns.resolution] resolves each authored
   pattern against the type it is checked against, so a constructor name
   is read in the family the type selects and a bare name becomes either a
   nullary constructor or a variable;
2. [`coverage`][quivers.dsl.patterns.coverage] checks exhaustiveness and
   redundancy with guard trees, as in Lower Your Guards, reporting a
   witness for every missing case;
3. [`decision`][quivers.dsl.patterns.decision] compiles the clause matrix
   to a decision tree, as in Maranget's compilation of pattern matching,
   testing each value at most once on every path;
4. the elaborator lowers the tree to the existing one-level core ``case``
   and ``if``, sharing branch bodies through generated selector families
   when the tree would otherwise copy them.

The matching structure of a type (its alternatives, which of them a static
index rules out, and the types of their fields) comes from
[`structures`][quivers.dsl.patterns.structures], which other features
extend through its provider registry.
"""
