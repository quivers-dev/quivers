# Term Autoencoder

## Overview

An autoencoder that compresses a phrase to a fixed-width vector can be trained
to recover the children that went into that vector. Socher et al. apply the
same encoder and decoder at each node of a binary phrase tree, training the
reconstruction objective jointly with a classifier that predicts a
distribution over sentiment labels [@socher2011recursive].

We reproduce their local vector reconstruction objective on a fixed binary
tree, using one-dimensional embeddings and fixed weights so the loss can be
checked by hand. We then apply the same idea to term syntax. This second task
asks whether a decoder can recover an ordered application and the variable
bound by a lambda from the term's code.

## QVR source

The first module evaluates a fixed tree with the derivation fold in the
Grammar package. [Computing over a derivation](https://quivers.dev/packages/?package=at%3A%2F%2Fdid%3Aplc%3Af5ikyd5ukm7tugfwrqb5mbpq%2Fdev.quivers.package.package%2Fgrammar&version=0.2.0&module=grammar.derivation#qvr-doc-computing-over-a-derivation)

```toml
--8<-- "docs/examples/source/term_autoencoder/qvr.toml"
```

```qvr
--8<-- "docs/examples/source/term_autoencoder/term_autoencoder/reconstruction.qvr"
```

The second module declares a term encoder, a decoder, and a checked
reconstruction loss. Its decoder scores discrete trees.

```qvr
--8<-- "docs/examples/source/term_autoencoder/term_autoencoder.qvr"
```

## Understanding the model

### Reconstruct vectors at a fixed bracketing

Given child vectors $c_1$ and $c_2$, the original equations (2)–(4) compute
a parent $p$, project it back into two child vectors, and add half the squared
distance between the original and reconstructed pair. We set the biases to
zero and use the row $(1, 0.5)$ to compute the parent and the column
$(0.75, 0.25)^\mathsf{T}$ to decode it.

In $((x,y),z)$, we first reconstruct $x$ and $y$ from their parent $p_{xy}$.
Then we reconstruct $p_{xy}$ and $z$ from the root. The loss is the sum of
the two local errors. This instantiates the supplied-tree calculation in
§2.2. Learning the weights, choosing a bracketing, and predicting a
sentiment distribution are further operations in the paper.

### Reconstruct an application and its bound variable

To reconstruct $\lambda x.\, f\,x$, the second decoder needs to recover
the binder, the application, and the fact that the argument refers to the
binder. The [binder's variable context](../tutorials/qvr/12-structural-autoencoders.md#2-construct-typed-host-data)
records this last choice as de Bruijn index 0. The loss is the negative log
probability of the observed term, including its constructor and variable
choices.

The example's application encoder uses the sum of its two child vectors.
It thus maps the two input trees `App(f,x)` and `App(x,f)` to the same code.
A decoder using that code assigns one probability distribution over the two
trees, so it cannot reconstruct both with high probability. The ordered
projection in the vector calculation gives the children different weights.

## Walkthrough

[`fold` in `grammar.derivation`](https://quivers.dev/packages/?package=at%3A%2F%2Fdid%3Aplc%3Af5ikyd5ukm7tugfwrqb5mbpq%2Fdev.quivers.package.package%2Fgrammar&version=0.2.0&module=grammar.derivation#qvr-doc-computing-over-a-derivation)
takes functions for leaves and branches. The branch function receives the
child results in proof order.

<!-- compile: false, because this excerpt depends on the other declarations in grammar.derivation -->
```qvr
export define fold[A : Type, B : Type](tree : Tree[A], tip : Occurrence[A] -> B !{}, branch : A * D.List[Int] * D.List[B] -> B !{}) : B !{} =
    fold_at[A, B](tree, D.Nil, tip, branch)
```

Our leaf function returns the supplied embedding with zero error. At a branch
with two children, `pair` computes the next embedding and adds the new error to
those already computed below it. The fold also accepts derivation trees from
other grammars. A caller chooses how to embed the leaf labels before using
the same pair calculation.

For the term decoder, `decoder Dec` instead predicts a constructor, variable,
or binder at each position, then recurses on its children up to the depth
bound. The checked `reconstruct` entry and
[loss registry](../api/structural/losses.md#quivers.structural.losses.LossRegistry)
provide two ways to evaluate the same objective.

## Try it

From the Quivers checkout, fetch the declared Grammar release before running
the Python blocks. See the [package guide](../reference/qvr/packages.md) for
installation and lockfiles.

```sh
(cd docs/examples/source/term_autoencoder && qvr lock && qvr fetch)
```

First, compare the QVR loss on a given tree with the sum of two independently
computed reconstruction errors.

<!-- python: run -->
```python
from math import isclose, tanh

from quivers.dsl import load

program = load("docs/examples/source/term_autoencoder/term_autoencoder/reconstruction.qvr")
x, y, z = 0.2, 0.6, -0.3


def reconstruct(a, b):
    parent = tanh(a + 0.5 * b)
    distance = 0.5 * ((a - 0.75 * parent) ** 2 + (b - 0.25 * parent) ** 2)
    return parent, distance


first, inner_error = reconstruct(x, y)
_, outer_error = reconstruct(first, z)
actual = program.run("reconstruction_error", data={"datum": [x, y, z]})
assert isclose(float(actual.value), inner_error + outer_error, abs_tol=1e-7)
```

Then check the code collision for the two application trees and train the typed
decoder for a few steps on the term with a binder.

<!-- python: run -->
```python
import torch

from quivers.dsl import load
from quivers.structural import bound_var, make_term

torch.manual_seed(0)
program = load("docs/examples/source/term_autoencoder/term_autoencoder.qvr")
encoder = program.encoders["Enc"]
f, x = make_term("Const", "f"), make_term("Const", "x")
torch.testing.assert_close(
    encoder(make_term("App", f, x)),
    encoder(make_term("App", x, f)),
)

term = make_term(
    "Lam",
    make_term("Base", "base"),
    make_term("App", f, bound_var(0)),
)
initial = program.run("reconstruct", term).value
torch.testing.assert_close(initial, program.losses.evaluate({"term": term}))

optimizer = torch.optim.Adam(program.parameters(), lr=0.01)
for _ in range(8):
    optimizer.zero_grad()
    program.losses.evaluate({"term": term}).backward()
    optimizer.step()

final = program.run("reconstruct", term).value
assert final.item() < initial.item()
```

The last inequality checks that the decoder assigns more probability to this
term after training. The application collision identifies a separate limit of
the encoder, which changing the decoder's weights cannot remove.

## See also

- [Tree autoencoders tutorial](../tutorials/qvr/12-structural-autoencoders.md)
- [Signatures and encoders](../guides/structural-compression-signatures-and-encoders.md)
- [Decoders and losses](../guides/structural-compression-decoders-and-losses.md)
