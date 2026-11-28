# Path-dependent particle smoothing

Two marked arcs can emit the same symbols and end in the same
transducer state while leaving different recurrent states. A later
arc can then have a different score on each history. A particle
represents one of those histories, retaining the original action
indices when it copies an ancestor.
[Lin, Zhu, Gormley, and Eisner (2019), §§2–3](https://aclanthology.org/N19-1024/).

Here the input has two symbols. Each stage has two possible actions.
The actions at the first stage both emit 0. An action at the second
stage emits its own index. An authored recurrent computation gives
the next state and target log potential. A second computation uses
the remaining input to choose a positive lookahead twist.
[Lin and Eisner (2018), §§3–4](https://www.cs.jhu.edu/~jason/papers/lin%2Beisner.naacl18.pdf).

## Try it

The target and lookahead run as checked QVR computations. The
particle engine applies the proposal correction and resamples
between stages. The last weighted population estimates
the probability of each output. It also gives a target gradient
estimate for the **unnormalized mass** of the paths ending in 1.

<!-- python: run -->
```python
import math

import torch

from quivers.dsl import Compiler, parse
from quivers.inference import sequence_particle_filter
from quivers.qiec import dumps, loads, run_named

source = """
define target(previous : Real, symbol : Real, action : Real, theta : Real) : Real * LogWeight !{} =
    let state = tanh(0.4 * previous + theta * (1.0 + action) + 0.1 * symbol)
    return (state, weight((1.0 + action) * previous + 0.25 * state))

define lookahead(state : Real, following : Real, phi : Real) : Real !{} =
    return phi * tanh(state * following)
"""
module = loads(dumps(Compiler(parse(source)).qiec_module))
theta = torch.nn.Parameter(torch.tensor(0.3, dtype=torch.float64))
phi = torch.nn.Parameter(theta.new_tensor(0.5))
symbols = (0.0, 2.0)
population = 8


def evaluate(name, arguments):
    return run_named(module, name, arguments, fuel=128, record_trace=False).value


def advance(step, current_states):
    values = [
        evaluate("target", (row[0], symbols[step], float(action), theta))
        for row in current_states
        for action in range(2)
    ]
    states, scores = zip(*values, strict=True)
    return torch.stack(states).reshape(population, 2, 1), torch.stack(scores).reshape(
        population, 2
    )


def propose(step, successors, log_target):
    if step == len(symbols) - 1:
        return log_target, torch.zeros_like(log_target)
    twist = torch.stack([
        evaluate("lookahead", (state, symbols[step + 1], phi))
        for state in successors.flatten()
    ]).reshape_as(log_target)
    return log_target + twist, twist


result = sequence_particle_filter(
    theta.new_zeros(1),
    advance,
    propose,
    steps=len(symbols),
    particles=population,
    actions=2,
    max_candidates=32,
    max_state_elements=16,
    generator=torch.Generator().manual_seed(7),
)
assert result.candidate_count == 32
event = result.paths[:, 1] == 1
probability_of_01 = result.log_probabilities[event].exp().sum()
assert 0 < probability_of_01 < 1


def enumerate_score(path):
    h = derivative = log_weight = score_derivative = 0.0
    for symbol, action in zip(symbols, path, strict=True):
        following = math.tanh(0.4 * h + theta.item() * (1 + action) + 0.1 * symbol)
        d_following = (1 - following**2) * (0.4 * derivative + 1 + action)
        log_weight += (1 + action) * h + 0.25 * following
        score_derivative += (1 + action) * derivative + 0.25 * d_following
        h, derivative = following, d_following
    return log_weight, score_derivative


assert enumerate_score((0, 1))[0] != enumerate_score((1, 1))[0]
expected_gradient = 0.0
for path, score, log_probability in zip(
    result.paths.tolist(), result.target_log_scores, result.log_probabilities, strict=True
):
    expected_score, derivative = enumerate_score(path)
    assert math.isclose(score.item(), expected_score, abs_tol=2e-14)
    if path[-1] == 1:
        expected_gradient += math.exp(
            result.log_normalizer.item() + log_probability.item()
        ) * derivative

gradient, proposal_gradient = torch.autograd.grad(
    result.score_surrogate(event), (theta, phi), allow_unused=True
)
assert math.isclose(gradient.item(), expected_gradient, rel_tol=2e-14)
assert proposal_gradient is None
```

Both histories $(0,1)$ and $(1,1)$ emit the word 01. Their
different scores follow from the recurrent state at the second
position. The oracle checks the score and its derivative along
each sampled history. The conditional probability above is a
finite-population estimate. The unnormalized gradient estimator
has a separate expectation identity under the sampling law.

See the [sequential path particle API](../api/inference/mcmc.md#sequential-particles-for-paths)
for the support conditions, estimator identities, and cost bounds.
