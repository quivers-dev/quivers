# Encoders

For each node in a term, an
[encoder](../../guides/structural-compression-signatures-and-encoders.md#encoder-blocks)
combines vectors for the children into a vector for the parent. `Encoder` implements this
[catamorphism](https://en.wikipedia.org/wiki/Catamorphism) $T_\Sigma \to \mathrm{Vec}_D$ from
the [initial algebra](https://ncatlab.org/nlab/show/initial+algebra+of+an+endofunctor)
[@lambek1968fixpoint] as a `torch.nn.Module`, as in tree-structured neural encoders
[@tai2015treelstm]. The framework recurses over the term. Each constructor's function comes from
the analyst or from a generated two-layer MLP with inputs shaped by that constructor's
arguments. These functions determine which distinctions of the
[input](../../tutorials/qvr/12-structural-autoencoders.md#2-construct-typed-host-data) the
output vector retains.

For binders, the framework threads a typed context Γ of
[de Bruijn indices](https://en.wikipedia.org/wiki/De_Bruijn_index) through
the recursion. It compresses each binder's annotations in the outer
context, creates variable embeddings with `var_init_fns`, and recurses
over the scoped arguments in the extended context.

`forward_graph` encodes graph signatures as a message-passing network
[@battaglia2018relational]. It applies an initial embedder for each vertex kind, a fixed number of
rounds of message passing with functions indexed by edge and vertex kind, and a readout that
reduces the final vertex embeddings to one vector for the graph.

::: quivers.structural.encoder
    options:
      filters: ["!^_", "!^(BOUND_VAR_OP|PerOpMode)$"]

## Type aliases and constants

::: quivers.structural
    options:
      members:
        - BOUND_VAR_OP
        - PerOpMode
      show_root_heading: false
      show_root_toc_entry: false
