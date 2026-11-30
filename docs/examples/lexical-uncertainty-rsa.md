# Lexical-Uncertainty RSA

## Overview

Suppose a speaker says *Some of the students passed*. A listener may infer
that some but not all passed, even when *some* is compatible with every
student passing. This Rational Speech Acts (RSA) model compares *some*
with *all* while allowing the speaker to reason with different meanings
for *some*. At $\alpha=1$, the listener assigns
probability 0.7041 to the world in which some but not all students passed.

## QVR source

`lexical_listener` averages the speaker's probabilities across lexica
for each world, then multiplies by the world prior and normalizes.
[View the complete QVR source](https://github.com/quivers-dev/quivers/blob/main/docs/examples/qiec/lexical-uncertainty-rsa.qvr).

<!-- compile: qiec -->
```qvr
--8<-- "docs/examples/qiec/lexical-uncertainty-rsa.qvr"
```

## Understanding the model

The two worlds have equal prior probability. In world 0 all students
passed, and in world 1 some but not all passed. The three equiprobable
lexica license *some* in both worlds, only in world 1, or only in world 0.
In every lexicon, *all* is true in world 0 and the null utterance is true
in both worlds.

Given a lexicon $L$ and an utterance $u$, the literal listener $L_0$ weights
each world by its prior and the truth weight assigned by $L$. The program
uses a weight of $1$ for true entries and $10^{-6}$ for false entries, so
the pragmatic speaker can take the log of every literal-listener
probability. Given $w$ and $L$, that speaker chooses among *some*, *all*,
and the null utterance with probability proportional to
$\exp(\alpha [\log L_0(w\mid u,L)-c(u)])$. The costs $c(u)$ are $1$, $1$,
and $5$, respectively.

The pragmatic listener conditions on hearing *some*. The unnormalized
mass for each world is

$$
m_w = P(w) \sum_L P(L) S_1(\text{some}\mid w,L),
$$

where $S_1$ is the pragmatic speaker. Dividing $m_w$ by $m_0+m_1$ gives
the probability that the listener assigns to world $w$.

## Walkthrough

### Compute the speaker for each lexicon

`lexical_speakers` uses `traverse` to call `pragmatic_speaker` with each
candidate meaning for *some*. Within each call, the speaker normalizes
over the three utterances separately for each world. The resulting table
keeps the probability of *some* in each of the six lexicon–world pairs.

### Score an observed exchange

The exported program draws `raw_alpha` from a standard Normal and sets
$\alpha=\exp(\texttt{raw\_alpha})$. The `Answered` case of `interpret`
scores the observed world under the pragmatic listener, and the
`marginalize` block scores whether the speaker said *some* by summing over
the six lexicon–world pairs. When the utterance was *some*, the product of
these two likelihood terms is $m_w$ for the chosen world.

## Try it

Run this from the repository root. Replay `raw_alpha = 0` so the speaker
has $\alpha=1$, then check the returned probabilities and the log joint
against the six pair masses computed directly in probability space.

<!-- python: run -->
```python
from math import exp, fsum, isclose, log, pi
from pathlib import Path

from quivers.dsl import Compiler, parse
from quivers.qiec import run_program

source = Path("docs/examples/qiec/lexical-uncertainty-rsa.qvr").read_text()
module = Compiler(parse(source)).qiec_module
run = run_program(
    module,
    "lexical_uncertainty_rsa",
    data={"listener_choice": 0.0, "heard_some": [True]},
    sites={"raw_alpha": 0.0},
)

epsilon = 1e-6
true_mass = 1.0 / (1.0 + epsilon)
false_mass = epsilon / (1.0 + epsilon)
all_literal = (true_mass, false_mass)
some_literal = ((0.5, 0.5), (false_mass, true_mass), (true_mass, false_mass))
# At alpha = 1, divide all speaker weights by exp(-1).
null_weight = 0.5 * exp(-4.0)
world_masses = tuple(
    fsum(row[w] / (row[w] + all_literal[w] + null_weight) for row in some_literal)
    / 6.0
    for w in range(2)
)
expected_posterior = tuple(mass / fsum(world_masses) for mass in world_masses)
expected_log_joint = log(world_masses[0]) - 0.5 * log(2.0 * pi)

for actual, expected in zip(run.value, expected_posterior, strict=True):
    assert isclose(float(actual), expected, abs_tol=1e-12)
assert isclose(float(run.log_joint), expected_log_joint, abs_tol=1e-12)
print(f"all: {float(run.value[0]):.4f}, some but not all: {float(run.value[1]):.4f}")
```
