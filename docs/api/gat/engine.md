# Theory Engine

Quivers calls panproto's engine for
[generalized algebraic theories](https://ncatlab.org/nlab/show/generalized+algebraic+theory)
through `quivers.gat` [@cartmell1986generalised]. To compose theories, the engine takes a
[colimit](https://ncatlab.org/nlab/show/colimit) over their declared diagram. To check a view as
a [theory morphism](../../semantics/theories.md#the-category-of-presentations), it reports each
domain equation as a proof obligation. It also rewrites terms by directed equations and verifies
finite models. Along a theory morphism it computes a model's
[reduct](https://ncatlab.org/nlab/show/reduct) and its free extension. When all operations are
unary, it can also compute the reduct's right adjoint.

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
