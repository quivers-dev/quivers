# A noisy deletion channel

## Overview

The source and deletion channel share one parameter $p$. Over a one-symbol
alphabet, the source emits the symbol again with probability $p$ and stops
with probability $1-p$. The channel deletes each source symbol with
probability $p$ and otherwise keeps it. Thus the source terminates almost
surely for $0\leq p<1$.

## QVR source

The `geometric` relation defines the length prior. The `deletion` relation
generates a `conditional_log_prob` query that scores an observed word given
a source word. Joining the two relations keeps the source string available
for posterior queries.

<!-- compile: qiec -->
```qvr
--8<-- "docs/examples/qiec/noisy-deletion-channel.qvr"
```

## Understanding the model

We observe a word of length $m$ and infer the source length $n$. For
$n\geq m$, the weight of the paired words is

$$
P(N=n,Y=m) = (1-p)p^n \binom{n}{m}(1-p)^m p^{n-m}.
$$

The binomial factor counts the distinct choices of which source
positions the channel keeps. A single-tape join retains the source
word through composition, and conditioning fixes the channel's
output. The resulting unary relation sums the compatible alignments
at every source word.

## Walkthrough

The calculation checks the probability of observing two symbols given a
source of length three against the binomial law. The geometric sum checks
the evidence after integrating over the source length.

## Try it

Run this from the repository root.

<!-- python: run -->
```python
from pathlib import Path

import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    FixedRelationRuntimeProvider,
    FixedTransformedRelationRequest,
    ParameterId,
    RelationWeightComplement,
    RuntimeConfiguration,
    run_named,
    run_program,
)
from quivers.qiec.entries import invoke_entry

source = Path("docs/examples/qiec/noisy-deletion-channel.qvr").read_text()

compiler = Compiler(parse(source), module_name="noisy-deletion")
module = compiler.qiec_module
assert module is not None
p = torch.nn.Parameter(torch.tensor(0.25, dtype=torch.float64))
conditional = invoke_entry(module, "conditional_length", ("aaa", "aa", p)).value.exp()
expected_conditional = 3 * p * (1 - p)**2
torch.testing.assert_close(conditional, expected_conditional)
torch.testing.assert_close(
    torch.autograd.grad(conditional, p)[0], torch.autograd.grad(expected_conditional, p)[0],
)

owner = ParameterId.derive(module.module, "relation_weights", "repeat_or_delete")
weights = {
    owner: p,
    ParameterId.derive(module.module, "relation_weights", "stop_or_keep"):
        RelationWeightComplement(owner=owner),
    ParameterId.derive(module.module, "relation_weights", "unit_weight"): p.new_ones(()),
}
providers = []
for score, relation, words in (
    ("evidence", "observed", ((0, 0),)),
    ("mass", "joint", ((0, 0, 0), (0, 0))),
):
    request = FixedTransformedRelationRequest(
        relation=compiler.transformed_relation_specs[relation],
        words=words, max_states=64, max_work=128, max_closure_size=4,
    )
    providers.append(FixedRelationRuntimeProvider.for_score(score, request, weights))
runtime = RuntimeConfiguration(providers=tuple(providers))

observation = run_program(
    module, "score_observation", data={}, sites={}, providers=runtime.providers,
)
torch.testing.assert_close(observation.log_joint, observation.value)
log_evidence = observation.log_joint
posterior_at_three = run_named(module, "posterior_length", runtime=runtime).value
(sensitivity,) = torch.autograd.grad(posterior_at_three, p)
(score_gradient,) = torch.autograd.grad(log_evidence, p)

assert torch.isclose(log_evidence.exp(), p.new_tensor(0.032))
torch.testing.assert_close(score_gradient, p.new_tensor(5.6))
assert torch.isfinite(sensitivity)
```

Projecting onto the observed tape exposes
loops for deleted source symbols. The star calculation sums arbitrarily
many deletions before, between, and after the observed symbols. The
evidence is

$$
P(Y=m) = \frac{(1-p)\bigl(p(1-p)\bigr)^m}{(1-p^2)^{m+1}},
$$

When the evidence is positive, $N-m$ under the posterior has a negative binomial distribution
with $m+1$ successes and success probability $1-p^2$. The code uses a
three-state product topology and a query sized by the observed length.
The source length is unbounded, and the source and channel
contributions both reach the derivative of the checked joint with respect
to the original parameter. The runtime recomputes the complement from
that same leaf after an optimizer update.
