# Parser

`parse` and `parse_file` turn QVR source that follows the
[grammar](../../guides/dsl-overview.md#grammar) into AST nodes. Malformed syntax raises
`ParseError` before any tensors are created.
[Later checks](../../semantics/adequacy.md#2-direct-correspondences) reject syntactically valid
trees with unresolved names, mismatched types, or unsupported effects.

::: quivers.dsl.parser
