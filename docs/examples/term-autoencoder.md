# Term Autoencoder

## Overview

A recursive [autoencoder](https://en.wikipedia.org/wiki/Autoencoder)
represents a phrase by a vector of fixed width that it computes from the
vectors of the phrase's two children, and it is trained so that the
children can be reconstructed from that vector.
[Socher, Pennington, Huang, Ng & Manning (2011)](https://aclanthology.org/D11-1014/)
apply one such autoencoder at every node of a
binary tree over a sentence, and they train its reconstruction objective
jointly with a classifier that predicts a distribution over sentiment
labels from each node's vector.

We reproduce the reconstruction objective for a tree that is given in
advance, i.e. equations (2) to (4) of their §2.2, at one-dimensional
vectors and fixed weights, so that the error can be checked by hand. We
then turn to a second model, which is not from the paper, wherein the
object to be reconstructed is a typed lambda term and the decoder scores
discrete choices. We first state both objectives, then describe the QVR
that computes each, and finally check the first against a direct
calculation and train the second for a few steps.

## QVR source

The manifest declares the dependency on the
[`grammars/grammar`](https://github.com/quivers-dev/grammars) package, whose
[derivation trees](https://github.com/quivers-dev/grammar/blob/main/grammar/derivation.qvr.md#computing-over-a-derivation)
the first module folds over.

```toml
--8<-- "docs/examples/source/term_autoencoder/qvr.toml"
```

The module `term_autoencoder.reconstruction` computes the summed
reconstruction error of a fixed tree over three vectors.

```qvr
--8<-- "docs/examples/source/term_autoencoder/term_autoencoder/reconstruction.qvr"
```

The root module declares a syntax of typed lambda terms, an encoder, a
decoder, and a reconstruction loss.

```qvr
--8<-- "docs/examples/source/term_autoencoder/term_autoencoder.qvr"
```

## Understanding the model

### Reconstruct vectors at a fixed bracketing

Let \(c_1\) and \(c_2\) be the \(n\)-dimensional vectors of two
children. The autoencoder computes a parent vector \(p\) from their
concatenation, reconstructs the children from \(p\), and measures the
squared distance between the children and their reconstructions.

\[
\begin{aligned}
p &= f\bigl(W^{(1)} [c_1; c_2] + b^{(1)}\bigr) \\
[c_1'; c_2'] &= W^{(2)} p + b^{(2)} \\
E_{\mathrm{rec}}([c_1; c_2]) &= \tfrac{1}{2} \bigl\lVert [c_1; c_2] - [c_1'; c_2'] \bigr\rVert^2
\end{aligned}
\]

These are equations (2), (3), and (4) of the paper, where \(f\) is an
elementwise nonlinearity such as \(\tanh\). Given a binary tree, the
same three steps apply at each nonterminal node, with the parent vector
of a lower node serving as a child vector of the node above it, and the
error of the tree is the sum of the errors at its nonterminal nodes.

The module instantiates these equations at \(n = 1\), \(f = \tanh\),
\(W^{(1)} = (1, \tfrac{1}{2})\), \(W^{(2)} = (\tfrac{3}{4},
\tfrac{1}{4})^\top\), and zero biases.

\[
p = \tanh\bigl(c_1 + \tfrac{1}{2} c_2\bigr)
\qquad
E_{\mathrm{rec}} = \tfrac{1}{2} \Bigl[\bigl(c_1 - \tfrac{3}{4} p\bigr)^2 + \bigl(c_2 - \tfrac{1}{4} p\bigr)^2\Bigr]
\]

For the bracketing \(((x, y), z)\), the tree has two nonterminal nodes.
With \(p_{xy}\) the parent of \(x\) and \(y\), its error is
\(E_{\mathrm{rec}}([x; y]) + E_{\mathrm{rec}}([p_{xy}; z])\).

### Reconstruct an application and its bound variable

The second model replaces the vectors at the leaves by the syntax of a
term. An encoder maps a term \(t\) to a code vector
\(\mathrm{Enc}(t)\), and a decoder defines a distribution over terms
given a code. The loss is the negative log probability of the term
under the decoder at the term's own code.

\[
\mathcal{L}(t) = -\log p_{\mathrm{Dec}}\bigl(t \mid \mathrm{Enc}(t)\bigr)
\]

The decoder grows a term from the root. At each position it scores the
constructors of the required sort and, where a variable is in scope, a
reference to that variable, and the log probability of an observed term
is the sum of the log probabilities of the choices that build it. To
reconstruct \(\lambda x.\, f\, x\), the decoder must thus recover the
binder, the application under it, the constant \(f\), and the fact that
the argument is the variable that the binder introduced, which the term
represents as
[de Bruijn index](https://en.wikipedia.org/wiki/De_Bruijn_index) 0.

The two models differ in whether the encoder distinguishes the order of
the children. In the vector model, \(W^{(1)}\) weights the two children
differently. In the term model, the encoder's rule for an application
is symmetric in the function and the argument, so the terms \(f\,x\) and
\(x\,f\) receive the same code. Since the decoder assigns one
distribution to each code, it cannot assign both terms a probability
above one half.

## Walkthrough

### Folding the vector model over a tree

The record `Encoded` pairs the vector of a subtree with the error
accumulated below it, and `pair` implements the three equations for two
such records, adding the local error to the errors of the two children.
`reconstruct_tree` applies `pair` at every branch of a derivation tree
by means of the `fold` of `grammar.derivation`, which takes one function
for leaves and one for branches.

<!-- compile: false, because this excerpt depends on the other declarations in grammar.derivation -->
```qvr
export define fold[A : Type, B : Type](tree : Tree[A], tip : Occurrence[A] -> B !{}, branch : A * D.List[Int] * D.List[B] -> B !{}) : B !{} =
    fold_at[A, B](tree, D.Nil, tip, branch)
```

The leaf function `tip` returns the vector stored at a leaf with zero
error. The branch function receives the results for the children in the
order of the proof, and `branch` calls `pair` when there are exactly two
and returns `D.None` otherwise. Since the fold is generic in the label
type of the tree, the same calculation applies to a derivation tree from
any grammar whose leaves have been mapped to vectors.

`tree_error` builds the tree \(((x, y), z)\) from three leaves, and the
program `reconstruction_error` reads the three vectors from its input.
The module searches over no bracketings.

### Declaring the term model

The `syntax` block declares the sorts and constructors of the terms.
`Term` and `Type` are sorts with a vector of width 24 each, and `Name`
is a data sort with a closed vocabulary. The constructor `Lam` takes a
type annotation and a body in which a variable of sort `Term` is bound.

`encoder Enc` folds a term into a code from the leaves upward. Its rule
for `App` is `relu(fun + arg)`, which is the symmetric rule discussed
above, and every other constructor keeps a learned default. The
`var_init` clause gives a bound variable the vector of its type
annotation. `decoder Dec` expands a code back into a term down to depth
six, and `loss reconstruct` states \(\mathcal{L}\).

The declarations yield two ways to evaluate the loss from Python:
[`Program.run`](../api/program.md#quivers.program.Program.run) with the
entry `reconstruct`, and the program's
[`LossRegistry`](../api/structural/losses.md#quivers.structural.losses.LossRegistry).
The [tree autoencoders tutorial](../tutorials/qvr/12-structural-autoencoders.md#2-construct-typed-host-data)
describes how a term with a binder is built as a host value.

## Try it

From the repository root, fetch the `grammars/grammar` package before running the
Python blocks. The [package guide](../reference/qvr/packages.md)
describes installation and lockfiles.

```sh
(cd docs/examples/source/term_autoencoder && qvr lock && qvr fetch)
```

The first block runs `reconstruction_error` on three vectors and
compares its value with the sum of the two local errors, computed
directly from the instantiated equations.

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

At \((x, y, z) = (0.2, 0.6, -0.3)\), the two local errors are \(0.1281\)
and \(0.0982\), and the program returns their sum, \(0.2263\).

The second block checks the collision of the two application terms,
builds \(\lambda x.\, f\, x\) with
[`make_term`](../api/structural/signature.md#quivers.structural.signature.make_term)
and
[`bound_var`](../api/structural/signature.md#quivers.structural.signature.bound_var),
and takes eight Adam steps on its reconstruction loss.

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
    make_term("App", f, bound_var("Term", 0)),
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

The encoder returns the same code for `App(f, x)` and `App(x, f)`. The
entry and the loss registry return the same loss for the term with a
binder, and that loss is lower after the eight steps than before them.

## Discussion

The reconstruction error of Socher et al. is a fold over a tree, and
the program computes it with the fold that the `grammars/grammar` package
provides for derivation trees of any formalism. The reproduction stops
at the objective for a given tree. It omits the learning of the weights
and word vectors, the greedy search over bracketings that minimizes the
summed error (their §2.3), the weighting of each child's error by the
number of words below it, the normalization of parent vectors to unit
length, and the semi-supervised objective that predicts label
distributions (their §2.4).

The term model carries the idea of reconstruction over to typed syntax,
though with a likelihood over discrete choices in place of a squared
distance. The collision of `App(f, x)` with `App(x, f)` shows a limit
that training the decoder cannot remove: an encoder whose rule for a
constructor is symmetric in two children cannot support a decoder that
recovers their order. The eight training steps show that the loss is
differentiable through the encoder and the decoder, not that the model
has learned to reconstruct terms.

## See also

- [Tree autoencoders tutorial](../tutorials/qvr/12-structural-autoencoders.md)
- [Signatures and encoders](../guides/structural-compression-signatures-and-encoders.md)
- [Decoders and losses](../guides/structural-compression-decoders-and-losses.md)
