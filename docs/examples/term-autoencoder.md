# Term Autoencoder

## Overview

The `syntax` declaration fixes the multi-sorted algebra of simply
typed lambda terms. The
[`Encoder`](../api/structural/encoder.md#quivers.structural.encoder.Encoder)
folds a term into a fixed-width code, the
[`Decoder`](../api/structural/decoder.md#quivers.structural.decoder.Decoder)
corecursively expands a code into a term, and the loss head assigns a
reconstruction negative log likelihood.

The encoder declares one explicit `op` rule and uses compiler-scaffolded
defaults for the others. The encoder and decoder each set `dim`, and
the binder passes a [de Bruijn](https://en.wikipedia.org/wiki/De_Bruijn_index)
type annotation through the recursion. The option `[on=...]` attaches
the loss to a named site, and each `#!` comment describes the declaration
that follows.

## QVR source

```qvr
--8<-- "docs/examples/source/term_autoencoder.qvr"
```

## Understanding the model

For `App(function, argument)`, the encoder folds the function and
argument subtrees first, then combines their vectors at the parent.
The decoder chooses a node kind and predicts child terms given its
code. The result is a distribution over reconstructions.

[Reconstruction negative log likelihood](../tutorials/qvr/12-structural-autoencoders.md#3-invoke-the-checked-loss) rewards assigning high probability
to the original tree. It can train without sampling the correct tree on every
iteration. Binder scope is an additional structural constraint: a [de Bruijn index](../tutorials/qvr/12-structural-autoencoders.md#2-construct-typed-host-data) `0` refers to the nearest enclosing binder, so changing a variable's
printed name does not change which binder it denotes.

## Walkthrough

### The syntax

`Term` and `Type` are recursive sorts. The `STLC` signature gives each a
24-dimensional representation, which both `Enc` and `Dec` use. The
`Name` sort lists the four tokens that can occur at leaves. The `Lam`
binder introduces a term variable with a type annotation. The encoder and
decoder carry that annotation in the de Bruijn context.

### The encoder

The `App` rule adds the embeddings of the function and its argument, then
applies `relu`. The compiler generates a two-layer MLP for each remaining
operator. When the encoder enters the body of a `Lam`, `var_init` puts
the embedding of the type annotation into the variable context.

### The decoder

`body |-> recursive` uses the generated decoder. For the current sort, it
scores constructors, binders, and bound variables, then splits the parent
vector into child vectors down to the `depth` bound. The
[decoders and losses guide](../guides/structural-compression-decoders-and-losses.md)
describes how to write a rule for any of those choices.

### The loss

A `loss` declaration registers a weighted scalar head in the module's [`LossRegistry`](../api/structural/losses.md#quivers.structural.losses.LossRegistry). The body is compiled as a let-expression closure over an environment: `Enc` and `Dec` resolve to the compiled module's own artifacts, while `term` is provided by the caller at evaluation time. The `on=decoder(Dec)` option attaches the entry to a named site, so a training driver may evaluate it selectively via [`evaluate_on`](../api/structural/losses.md#quivers.structural.losses.LossRegistry.evaluate_on). `weight=1.0` sets the multiplier applied by [`evaluate`](../api/structural/losses.md#quivers.structural.losses.LossRegistry.evaluate).

The checked `reconstruct` entry calls `Enc` and `Dec.nll`, each backed
by a PyTorch module. `program.run("reconstruct", term)` checks those calls
and returns the same loss tensor as `losses.evaluate({"term": term})`, with
autograd edges to both modules. Their learned tensors are available through
`program.parameters()` and `program.state_dict()`. Target support is listed
in the [transpilation support matrix](../transpile-support.md).

## Try it

### Compile, encode, decode

Compile the module with [`quivers.dsl.load`](../api/dsl/parser.md), build a term with [`make_term`](../api/structural/signature.md#quivers.structural.signature.make_term) and [`bound_var`](../api/structural/signature.md#quivers.structural.signature.bound_var), and run it through the round trip.

```python
import torch
from quivers.dsl import load
from quivers.structural import bound_var, make_term

torch.manual_seed(0)
prog = load("docs/examples/source/term_autoencoder.qvr")
enc = prog.encoders["Enc"]
dec = prog.decoders["Dec"]

# \x : base. plus x
term = make_term(
    "Lam",
    make_term("Base", "base"),
    make_term("App", make_term("Const", "plus"), bound_var(0)),
)
code = enc(term)
print("code shape:", tuple(code.shape))     # (24,)

recon = dec(code)
print("reconstruction root op:", recon.op)
```

### Score and train the round trip

The block checks agreement between the registry and the checked loss, then
fits the encoder and decoder to six terms. One term has nested binders
whose body refers to the outer variable at de Bruijn index 1. After fitting,
each training term must receive probability above 0.99 given its own code,
and 20 independent draws must reproduce its full tree. The block also reports
reconstruction for two held-out terms.

```python
import torch
from quivers.dsl import load
from quivers.structural import bound_var, make_term

torch.manual_seed(0)
prog = load("docs/examples/source/term_autoencoder.qvr")
enc = prog.encoders["Enc"]
dec = prog.decoders["Dec"]

const = lambda name: make_term("Const", name)
app = lambda fun, arg: make_term("App", fun, arg)
lam = lambda body: make_term("Lam", make_term("Base", "base"), body)

train = {
    "plus": const("plus"),
    "f x": app(const("f"), const("x")),
    "\\v. v": lam(bound_var(0)),
    "\\v. plus v": lam(app(const("plus"), bound_var(0))),
    "\\v. f (plus v)": lam(app(const("f"), app(const("plus"), bound_var(0)))),
    "\\v. \\w. plus v": lam(lam(app(const("plus"), bound_var(1)))),
}
held_out = {
    "\\v. f v": lam(app(const("f"), bound_var(0))),
    "f (plus x)": app(const("f"), app(const("plus"), const("x"))),
}


def loss_of(term):
    return prog.losses.evaluate({"term": term})


# The data-leaf embedding tables allocate parameters on first lookup,
# so every term is scored once before the optimizer collects them.
for term in [*train.values(), *held_out.values()]:
    checked = prog.run("reconstruct", term)
    torch.testing.assert_close(checked.value, loss_of(term))
    assert checked.result.runtime == "core+structural"

params = list(enc.parameters()) + list(dec.parameters())
opt = torch.optim.Adam(params, lr=1e-2)
for _ in range(300):
    opt.zero_grad()
    loss = sum(loss_of(term) for term in train.values())
    loss.backward()
    opt.step()


def recovered(term, n_draws=20):
    """How many independent decodes of the term's code reproduce it."""
    code = enc(term)
    return sum(dec(code).to_tuple() == term.to_tuple() for _ in range(n_draws))


with torch.no_grad():
    for name, term in train.items():
        p_self = float(torch.exp(-loss_of(term)))
        hits = recovered(term)
        print(f"train     {name:18} p(term | code) = {p_self:.3f}, exact decodes {hits}/20")
        assert p_self > 0.99 and hits == 20, name
    for name, term in held_out.items():
        p_self = float(torch.exp(-loss_of(term)))
        print(f"held out  {name:18} p(term | code) = {p_self:.3f}, exact decodes {recovered(term)}/20")
```

The six training terms are reconstructed exactly, binders and de Bruijn indices included. The held-out terms are not: six training terms teach the decoder to reproduce those trees, not to generalize to new combinations of their parts, and a reconstruction objective on so few terms gives no pressure to do so. Generalization would need a larger and more varied training set.

## Categorical perspective

An encoder recursively replaces each constructor by its vector operation. For an ordinary signature $\Sigma$, this is the [fold](https://ncatlab.org/nlab/show/catamorphism) from the initial term algebra $T_\Sigma$ to the chosen vector algebra $\mathrm{Vec}_D$, and it satisfies the corresponding algebra-homomorphism equations [@meijer1991functional]. With binders, the recursion also carries the typed variable context described in [structural semantics](../semantics/structural.md).

The decoder unfolds a vector by choosing a constructor and producing child vectors. Recursing with the depth bound yields a [kernel](https://en.wikipedia.org/wiki/Markov_kernel) $\mathrm{Vec}_D\to\mathcal{G}(T_\Sigma)$ on the supported terms, where $\mathcal{G}$ denotes probability measures. Composing encoding and decoding gives a stochastic map $T_\Sigma\to\mathcal{G}(T_\Sigma)$. The reconstruction loss is the negative log probability of the observed term under that map, not a metric distance between functions.

## See also

- [Structural Compression: Signatures and Encoders](../guides/structural-compression-signatures-and-encoders.md)
- [Structural Compression: Decoders and Losses](../guides/structural-compression-decoders-and-losses.md)
- [Structural Compression semantics](../semantics/structural.md)
- API reference: [Signatures](../api/structural/signature.md), [Encoders](../api/structural/encoder.md), [Decoders](../api/structural/decoder.md), [Loss Registry](../api/structural/losses.md)
