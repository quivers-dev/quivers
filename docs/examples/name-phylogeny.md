# Name phylogeny

## Overview

The model observes name types $w_1,\ldots,w_n$ and the token count
$n_1,\ldots,n_n$ of each type. A directed tree rooted at a distinguished
source $\diamond$ gives each name one parent. A child of the source
arises as a new name. For any other child, a string transduction relates
its spelling to its parent.

## QVR source

The `mutation` relation declares the edits over the alphabet `{a, n}`.
For each ordered pair of names, `likelihood` binds the names to the
relation's input and output tapes and queries their conditional log
probability. It adds the count factors and sums over rooted trees.

<!-- compile: qiec -->
```qvr
--8<-- "docs/examples/qiec/name-phylogeny.qvr"
```

## Understanding the model

We use the edge-factored approximation in §5.2 of
[Andrews, Eisner, and Dredze (2012)](https://aclanthology.org/D12-1032/).
In this approximation, $n_x/(n_y+1)$ is the expected number of tokens of $x$
before the first token of $y$ in a uniformly random token ordering. The
product of edge weight expectations replaces the expectation of the joint
product over token orders. With source probability $p_0$ and conditional
mutation probability $p_\theta$, the edge weights are

$$
\delta(y\mid\diamond)=\alpha p_0(w_y),
\qquad
\delta(y\mid x)=\mu\frac{n_x}{n_y+1}p_\theta(w_y\mid w_x).
$$

The root language draws a geometric length and then independent uniform
symbols. The transducer deletes each input symbol with probability $d$.
A retained symbol stays unchanged with probability $\sigma(\theta)$ and
flips to the other symbol of the binary alphabet otherwise. These three
possibilities sum to one at each input position, so the transducer is a
normalized conditional distribution for every fixed input. Its fixed-word
queries sum all deletion alignments.

## Walkthrough

Enumerate root-connected trees to check the log partition and each edge
marginal. Fit the shared edit weight and compare its derivative against
the same enumeration.

## Try it

Run this from the repository root.

<!-- python: run -->
```python
from itertools import combinations, permutations, product
from math import log

import torch

from quivers.dsl import load
from quivers.qiec import dumps, loads
from quivers.qiec.entries import invoke_entry

names = ("ana", "ann", "an")
counts = (7, 4, 2)
deletion, continuation = 0.23, 0.6
alpha, mu = 1.0, 0.2
nodes = range(1, len(names) + 1)
pairs = tuple(permutations(nodes, 2))
parents = tuple(names[x - 1] for x, _ in pairs)
children = tuple(names[y - 1] for _, y in pairs)

wire = dumps(load("docs/examples/qiec/name-phylogeny.qvr").qiec)
module = loads(wire)
assert dumps(module) == wire

theta = torch.nn.Parameter(torch.tensor(-1.0, dtype=torch.float64))
root_arcs = theta.new_tensor([
    log(alpha * (1 - continuation)) + len(w) * log(continuation / 2) for w in names
])
count_factors = theta.new_tensor([
    log(mu * counts[x - 1] / (counts[y - 1] + 1)) for x, y in pairs
])
mask = ~torch.eye(len(names) + 1, dtype=torch.bool)
mask[:, 0] = False


def tree():
    return invoke_entry(
        module, "likelihood",
        (parents, children, deletion, theta.sigmoid(), root_arcs, count_factors, mask),
    ).value


def enumerate_trees():
    fidelity = theta.sigmoid()
    edge = {}
    for y in nodes:
        target = names[y - 1]
        edge[0, y] = theta.new_tensor(
            alpha * (1 - continuation) * (continuation / 2) ** len(target)
        )
    for x, y in permutations(nodes, 2):
        source, target = names[x - 1], names[y - 1]
        if len(source) < len(target):
            edge[x, y] = theta.new_zeros(())
            continue
        alignments = []
        for kept in combinations(range(len(source)), len(target)):
            matches = sum(source[i] == c for i, c in zip(kept, target, strict=True))
            alignments.append(
                fidelity**matches * (1 - fidelity)**(len(target) - matches)
            )
        alignment_mass = sum(alignments, theta.new_zeros(()))
        edge[x, y] = (
            mu * counts[x - 1] / (counts[y - 1] + 1)
            * deletion**(len(source) - len(target))
            * (1 - deletion)**len(target) * alignment_mass
        )

    total = theta.new_zeros(())
    marginals = theta.new_zeros((len(names) + 1, len(names) + 1))
    possible_parents = [tuple(x for x in range(len(names) + 1) if x != y) for y in nodes]
    for choices in product(*possible_parents):
        parent = dict(zip(nodes, choices, strict=True))
        for start in nodes:
            seen = set()
            cursor = start
            while cursor and cursor not in seen:
                seen.add(cursor)
                cursor = parent[cursor]
            if cursor:
                break
        else:
            edges = [(parent[y], y) for y in nodes]
            mass = torch.stack(tuple(edge[e] for e in edges)).prod()
            total = total + mass
            for x, y in edges:
                marginals[x, y] += mass.detach()

    return total.log(), marginals / total.detach()


def check_enumeration():
    actual, scores = tree()
    expected, edge_probabilities = enumerate_trees()
    torch.testing.assert_close(actual, expected)
    (marginals,) = torch.autograd.grad(actual, scores, retain_graph=True)
    torch.testing.assert_close(marginals, edge_probabilities)
    (actual_sensitivity,) = torch.autograd.grad(actual, theta)
    (expected_sensitivity,) = torch.autograd.grad(expected, theta)
    torch.testing.assert_close(actual_sensitivity, expected_sensitivity)
    return actual.detach()


before = check_enumeration()
optimizer = torch.optim.SGD([theta], lr=0.5)
for _ in range(12):
    optimizer.zero_grad()
    total, _ = tree()
    (-total).backward()
    optimizer.step()
after = check_enumeration()
assert after > before
```

The checked QVR computation fills the score matrix and sums the product
of edge weights over root-connected trees. The root has index zero and
may have several children. A matrix entry has its parent on the first
axis and its child on the second. The derivative with respect to
one edge log weight is that edge's posterior probability. The example
checks the partition, every edge marginal, and the derivative of the
shared mutation parameter by independent enumeration before and after
training. The corpus factor in the approximate likelihood is constant in
$\theta$ for fixed $\alpha$ and $\mu$, so optimizing the log partition
fits the transducer under this approximation.

Each conditional query reads the current mutation weights and uses
distinct types for the parent and child words.
[Relation queries over text](../reference/qvr/generated-computations.md#relation-queries-over-text),
[checked directed-tree query](../api/core/spanning.md#checked-directed-tree-query)
