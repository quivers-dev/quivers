# Latent morphs and phonology

## Overview

Several surface words may contain the same underlying morph. Here a stem
or suffix can take either of two underlying segments, each with prior
probability $1/2$. A three-tape relation first concatenates the stem and
suffix, then a phonological transducer generates the surface form. The
model follows the generative structure of
[Cotterell, Peng, and Eisner (2015)](https://aclanthology.org/Q15-1031/).

## QVR source

The two graphs share the `{a, b}` alphabet and the relations for the
prior on morphs, concatenation, and spelling.

<!-- compile: qiec -->
```qvr
--8<-- "docs/examples/qiec/latent-morph-phonology.qvr"
```

## Understanding the model

Let $x,y$ be the underlying segments of a word and let $f(z\mid x)$
copy its input with probability $1-\eta$ and flip it with probability
$\eta$. The transducer copies the first segment noisily. For the
second segment, it first chooses the stem with probability $p$ or the
suffix with probability $1-p$, then applies the same noise. Thus

$$
P(Z_1=z_1,Z_2=z_2\mid X=x,Y=y)=f(z_1\mid x)
\big[(1-p)f(z_2\mid y)+p f(z_2\mid x)\big].
$$

The transducer sums over the two choices. When the segments agree,
the second segment has the original copy and flip probabilities. When
they differ, the surface agrees with the stem with probability
$q=\eta+(1-2\eta)p$. The remaining probability is $1-q$. Both
weights read the same trainable parameter $q$.

## Walkthrough

Fit the tree using its exact partition and compare the suffix posterior and training gradient with all sixteen lexicons. Add one more observed word to make a cycle, and compare the resulting beliefs with the same enumeration.

## Try it

<!-- python: run -->
```python
from itertools import product
from pathlib import Path

import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ParameterId,
    PrunedStringBPConfig,
    PrunedStringGraphRequest,
    PrunedStringGraphRuntimeProvider,
    RelationWeightComplement,
    RuntimeConfiguration,
    TreeStringGraphRequest,
    TreeStringGraphRuntimeProvider,
    run_named,
)

lexicon = ("stem_a", "stem_b", "suffix_a", "suffix_b")
training = (
    ("stem_a", "suffix_a", (0, 0)),
    ("stem_b", "suffix_a", (1, 0)),
    ("stem_b", "suffix_b", (1, 1)),
)
loopy_data = (*training, ("stem_a", "suffix_b", (0, 1)))
one_segment = ((0,), (1,))
two_segments = tuple(product(range(2), repeat=2))


def word_support(graph):
    supports = []
    for name, _, _, observed in graph.variables:
        if observed is not None:
            words = (observed,)
        elif name in lexicon:
            words = one_segment
        else:
            words = two_segments
        supports.append((name, words))
    return tuple(supports)


def belief_source(export, request):
    name = request.handler_name
    candidates = len(request.candidate_words)
    rows = sum(len(scope) for _, scope in request.graph.factors)
    result = (
        "(String * String * Int * Real * Bool * "
        f"LogWeight[Fin {candidates}] * Bool * LogWeight[Fin {rows}, Fin 3])"
    )
    instance = f"{export}_solver"
    return f"""
instance {instance} : Compute[Unit, {result}]
handler {name} for Compute[Unit, {result}] : {result} -> {result} [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

define {export} : {result} !{{}} =
    handle {instance} with {name} in
        let report <- perform {instance}.apply(unit)
        return report
"""


source = Path("docs/examples/qiec/latent-morph-phonology.qvr").read_text()
compiler = Compiler(parse(source), module_name="latent_morph")
forest = compiler.string_graph_specs["forest"]
cycle = compiler.string_graph_specs["cycle"]
limits = dict(max_states=4096, max_work=32768)


def belief_request(graph):
    return PrunedStringGraphRequest(
        graph=graph,
        config=PrunedStringBPConfig(
            supports=word_support(graph), beam=4, max_sweeps=80, max_entries=192,
            damping=0.2, tolerance=1e-9, **limits,
        ),
        variable="suffix_a",
    )


forest_belief = belief_request(forest)
cycle_belief = belief_request(cycle)
source += belief_source("forest_belief", forest_belief)
source += belief_source("cycle_belief", cycle_belief)
module = Compiler(parse(source), module_name="latent_morph").qiec_module
assert module is not None

noise = 0.1
q = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))


def owner(name):
    return ParameterId.derive(module.module, "relation_weights", name)


weights = {
    owner("match_stem"): q,
    owner("match_suffix"): RelationWeightComplement(owner=owner("match_stem")),
    owner("copy"): q.new_tensor(1 - noise),
    owner("flip"): q.new_tensor(noise),
    owner("uniform"): q.new_tensor(0.5),
    owner("one"): q.new_ones(()),
}


def exact_runtime(score, **query):
    request = TreeStringGraphRequest(graph=forest, variable="suffix_a", **limits, **query)
    provider = TreeStringGraphRuntimeProvider.for_score(score, request, weights)
    return RuntimeConfiguration(providers=(provider,))


def approximate(export, request):
    provider = PrunedStringGraphRuntimeProvider(request, weights)
    runtime = RuntimeConfiguration(providers=(provider,))
    return run_named(module, export, runtime=runtime).value


def enumerate_lexicons(data, stem_match):
    probability = (stem_match - noise) / (1 - 2 * noise)
    masses = []
    selected = [[], []]
    for assignment in product(range(2), repeat=len(lexicon)):
        morph = dict(zip(lexicon, assignment, strict=True))
        mass = probability.new_tensor(0.5 ** len(lexicon))
        for stem, suffix, surface in data:
            x, y = morph[stem], morph[suffix]
            first = 1 - noise if x == surface[0] else noise
            from_suffix = 1 - noise if y == surface[1] else noise
            from_stem = 1 - noise if x == surface[1] else noise
            mass = mass * first * ((1 - probability) * from_suffix + probability * from_stem)
        masses.append(mass)
        selected[morph["suffix_a"]].append(mass)
    total = torch.stack(masses).sum()
    posterior = torch.stack([torch.stack(group).sum() / total for group in selected])
    return total.log(), posterior


runtime = exact_runtime("partition")
suffix_runtimes = [exact_runtime("suffix", word=word) for word in one_segment]
reference_q = torch.nn.Parameter(q.detach().clone())
optimizer = torch.optim.SGD([q], lr=0.08)
reference_optimizer = torch.optim.SGD([reference_q], lr=0.08)
before = run_named(module, "log_evidence", runtime=runtime).value.detach()
for _ in range(12):
    optimizer.zero_grad()
    reference_optimizer.zero_grad()
    actual = run_named(module, "log_evidence", runtime=runtime).value
    expected, posterior = enumerate_lexicons(training, reference_q)
    actual_posterior = torch.stack([
        run_named(module, "suffix", runtime=item).value.exp() for item in suffix_runtimes
    ])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_posterior, posterior)
    (-actual).backward()
    (-expected).backward()
    torch.testing.assert_close(q.grad, reference_q.grad)
    optimizer.step()
    reference_optimizer.step()
    torch.testing.assert_close(q, reference_q)
    assert noise < q.item() < 1 - noise
assert run_named(module, "log_evidence", runtime=runtime).value > before

with torch.no_grad():
    tree_report = approximate("forest_belief", forest_belief)
    short = approximate("cycle_belief", cycle_belief.with_(
        config=cycle_belief.config.with_(max_sweeps=1),
    ))
    fitted = approximate("cycle_belief", cycle_belief)
    _, tree_truth = enumerate_lexicons(training, q)
    _, cycle_truth = enumerate_lexicons(loopy_data, q)
    torch.testing.assert_close(tree_report[5].exp(), tree_truth)
    marginal_error = (fitted[5].exp() - cycle_truth).abs().max().item()
assert tree_report[0] == "converged" and not tree_report[4].item()
assert short[0] == "limit" and short[3].item() > 1e-9
assert fitted[0] == "converged" and fitted[3].item() <= 1e-9
assert 0 < marginal_error < 0.01
```

Three observations connect the four latent morphemes in a tree. The
exact tree request retains message scale for the evidence. Its partition,
suffix marginal, and training gradient agree with enumeration over all
sixteen lexicons. The finite-support request uses the same tree graph,
and its suffix marginal also agrees with enumeration. The code optimizes
$q$ directly and checks that the updates stay inside $(\eta, 1-\eta)$.

Adding the fourth observation closes a cycle through both stems and
suffixes. The graph uses the factors from the same relation declarations.
The one-sweep run stops at its iteration limit. With a longer budget, the
convergence criterion is the largest total variation across an undamped
message update. Enumeration gives a separate reference for the suffix
marginal error on this instance.
