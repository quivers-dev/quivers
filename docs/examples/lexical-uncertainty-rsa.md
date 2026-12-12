# Lexical-Uncertainty RSA

## Overview

Hearing *Some of the students passed* may lead a listener to infer that
at least one student failed. In the lexical-uncertainty version of
Rational Speech Acts (RSA), the listener considers how a speaker’s
choice between *some* and its alternatives depends on which lexicon
the speaker assumes. Here the speaker knows the exam outcome, and
the inference stops at the first pragmatic listener, $L_1$. This is
the specificity-implicature case in [Bergen, Levy, and Goodman (2016),
§4.4, equations (34)–(37) and Figure 5](https://doi.org/10.3765/sp.9.20).

At $\alpha=1$, the QVR listener assigns probability 0.7041 to the
outcome in which some students passed and at least one failed. We
derive the probability for the specified lexica and then use it to
score one illustrative exchange.

## QVR source

`lexical_listener` averages the speaker's probabilities across lexica
for each world, then multiplies by the world prior and normalizes.
[View the complete QVR source](https://github.com/quivers-dev/quivers/blob/main/docs/examples/qiec/lexical-uncertainty-rsa.qvr).

<!-- compile: qiec -->
```qvr
--8<-- "docs/examples/qiec/lexical-uncertainty-rsa.qvr"
```

## Understanding the model

The two worlds in Figure 5 are equally probable in the prior. World 0
is the outcome in which all students passed. World 1 is the outcome
in which some passed and at least one failed. Across the three equally
probable lexica, *some* is true in both worlds, in world 1 alone, or in
world 0 alone. The truth conditions of *all* and the null utterance
are fixed across lexica, with *all* true in world 0 and the null
utterance true in both.

Given a lexicon $L$ and an utterance $u$, the literal listener $L_0$ weights
each world by its prior and the truth weight that $L$ assigns to $u$ in
that world. The program uses $10^{-6}$ for false entries so that the
speaker can take the logarithm of the literal-listener probabilities.
The paper discusses this smoothing option in §4.3 and uses the null
utterance in Figure 5. The implementation uses both. See [Bergen, Levy,
and Goodman (2016), §4.3](https://doi.org/10.3765/sp.9.20).

Given $w$ and $L$, the speaker $S_1$ chooses among *some*, *all*, and the
null utterance with probability proportional to
$\exp(\alpha [\log L_0(w\mid u,L)-c(u)])$. These utterances have costs
$1$, $1$, and $5$, respectively, as in Figure 5. The program writes
$\alpha$ for the paper’s inverse-temperature parameter $\lambda$.

The pragmatic listener considers these lexicon-specific speaker
distributions when it conditions on *some*. The unnormalized mass
for world $w$ is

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

To score the illustrative exchange, the program draws `raw_alpha`
from a standard Normal and sets $\alpha=\exp(\texttt{raw\_alpha})$.
The `Answered` case of `interpret` scores the observed world conditional
on hearing *some*. The `marginalize` block sums over the six pairs of
lexica and worlds to score the utterance itself. Multiplying those two
likelihood terms gives $m_w$ for the observed world when the utterance
is *some*. The prior on $\alpha$ and this observation model are part
of the QVR example.

## Try it

Run this from the repository root. Replay `raw_alpha = 0` so the speaker
has $\alpha=1$, then check the returned probabilities and the log joint
against the six pair masses computed directly in probability space.

<!-- python: run -->
```python
from math import exp, fsum, isclose, log, pi

from quivers.dsl import load

program = load("docs/examples/qiec/lexical-uncertainty-rsa.qvr")
run = program.run(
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
