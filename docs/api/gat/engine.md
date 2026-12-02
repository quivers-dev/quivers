# Theory Engine

`quivers.gat` is the one place quivers calls panproto's engine for
[generalized algebraic theories](https://ncatlab.org/nlab/show/generalized+algebraic+theory)
[@cartmell1986generalised]. It composes theories by
[colimit](https://ncatlab.org/nlab/show/colimit) over a declared diagram, checks that a proposed
[theory morphism](../../semantics/theories.md#the-category-of-presentations) (a view) is one and reports
every domain equation as a proof obligation, rewrites terms by a theory's directed equations, and
works with finite models: it checks their equations, takes the
[reduct](https://ncatlab.org/nlab/show/reduct) of a model along a morphism, and builds the free
extension (the reduct's left adjoint) and, for theories whose operations are all unary, the reduct's
right adjoint.

Composition never identifies symbols by coincidence of names. In the default
`"explicit_identity"` mode two symbols are one only when the diagram's morphisms relate them, and two
unrelated symbols with one name are refused with both sources. The `"amalgamate"` mode also
identifies same-name symbols.

::: quivers.gat
    options:
      members: false

::: quivers.gat.engine
    options:
      filters:
        - "!^_"
