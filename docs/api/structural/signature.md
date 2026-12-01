# Signatures

A [signature](../../reference/qvr/object-languages.md#syntax-declarations) is a many-sorted
second-order binding signature: constructors over sorts, each argument with its own binding arity,
and, for graph signatures, vertex and edge kinds [@fiore1999abstract]. An
[expression tree](../../tutorials/qvr/12-structural-autoencoders.md#2-construct-typed-host-data) might
have a constant constructor and an application constructor with two children. These objects carry
the `syntax` declarations of the DSL at run time.

Variables are [de Bruijn indices](https://en.wikipedia.org/wiki/De_Bruijn_index): a
`BoundVar(i)` term carries an integer index into one index space shared by every sort, and a
constructor argument that binds variables pushes a
`ContextEntry(var_sort=sort, embedding=tensor, type_term=term)` per variable onto an implicit
context Γ tracked by the encoder and decoder runtime. A bound variable may carry an annotation, an
earlier labeled argument of the same constructor, stored alongside its embedding in Γ.

Terms are immutable values with structural equality. Two terms are
equal exactly when their operators agree and their arguments agree
position by position, recursively through nested subterms, data
leaves, annotations, and de Bruijn indices. Hashing agrees with
equality, so terms work as dictionary keys and set members. Data
leaves compare by type as well as value: `make_term("C", 1)`,
`make_term("C", 1.0)`, and `make_term("C", True)` are three distinct
terms. A reconstruction check such as `decoded == original` thus
holds only when the decoder recovered every part of the term.
Arguments outside the `TermArg` union are rejected when the term is
constructed.

::: quivers.structural.signature
    options:
      filters: ["!^_", "!^(DataLeaf|TermArg|SortKind|EMPTY_CONTEXT)$"]

## Type aliases and constants

::: quivers.structural
    options:
      members:
        - DataLeaf
        - TermArg
        - SortKind
        - EMPTY_CONTEXT
      show_root_heading: false
      show_root_toc_entry: false
