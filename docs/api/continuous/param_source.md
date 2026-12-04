# Parameter Sources

A `ParamSource` computes a [conditional family](../../tutorials/python/03-probabilistic-programs.md#conditional-distribution-families)'s
parameters from an input. The source can be a table or a network and can, for instance,
map a real input to the location and positive scale of a Normal
([core families](../../guides/continuous-families.md#hand-written-core-families)).
For a morphism declared `~ Family` on a continuous domain, this parameter map specifies
how the input affects the [Markov kernel](https://en.wikipedia.org/wiki/Markov_kernel).
Sampling then uses the computed parameters.

`LinearSource` contains one `nn.Linear`. `MLPSource` is a multilayer
perceptron with configurable widths and activation, and
`AttentionSource` applies self-attention across a sequence and pools it to one parameter vector. `LookupSource` and
`EmbeddingSource` handle discrete domains. `IdentitySource`,
`FunctionSource`, and `ComposeSource` implement pass-through, a fixed
callable, and source composition, respectively.

Families call the `make_param_source` factory, and
`param_source_from_option` parses the DSL's `[param_source=<kind>]`
morphism option. The default for a continuous domain is `LinearSource`,
so a kernel is linear unless another source is requested. A `SetObject`
domain uses `LookupSource` regardless of the requested kind. The
[Variational Autoencoder](../../examples/vae.md) example selects the
MLP source explicitly for its encoder and decoder and relies on it for
their nonlinearity.

The hidden widths come either from the option's arguments or from
`hidden_dim`, one width per hidden layer:

```qvr
object X : Real 3
object Y : Real 2

morphism f1 : X -> Y [param_source=mlp] ~ Normal                      # (64, 64)
morphism f2 : X -> Y [param_source=mlp(64, 32)] ~ Normal              # (64, 32)
morphism f3 : X -> Y [param_source=mlp, hidden_dim=[64, 32]] ~ Normal # (64, 32)
morphism f4 : X -> Y [param_source=mlp, hidden_dim=64] ~ Normal       # (64,)
```

Set a hidden width only for a source with hidden layers. The checker rejects
that option on other sources and rejects `param_source` for families with
their own parameterization, including `Horseshoe`, `GaussianProcess`,
`Independent`, and `Transformed`.

A [learned function](deterministic.md) builds its network through
[`function_source`][quivers.continuous.param_source.function_source], which
admits the `linear`, `mlp`, and `identity` kinds and threads the declared
hidden-layer activation into an `MLPSource`. It also admits two networks
over whole sequences, which a
[`SequenceFunction`][quivers.continuous.deterministic.SequenceFunction] holds:
[`SelfAttentionSource`][quivers.continuous.param_source.SelfAttentionSource],
multi-head scaled dot-product self-attention over the position axis,
causally masked or not [@vaswani2017attention], and
[`PositionSource`][quivers.continuous.param_source.PositionSource], a learned
table of position vectors added to a sequence's rows. Unlike
`AttentionSource`, which pools the sequence it attends over into one
parameter vector, both map a sequence of rows to a sequence of rows.

::: quivers.continuous.param_source
