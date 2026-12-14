# Lexical-Uncertainty RSA

## Overview

A listener who hears *Some of the students passed* tends to infer that
at least one student failed, though the sentence is true when all of them
passed. [Bergen, Levy & Goodman (2016)](https://doi.org/10.3765/sp.9.20)
term this inference a *specificity implicature*
and derive it in two versions of the
[Rational Speech Acts](https://www.problang.org/chapters/01-introduction.html)
(RSA) framework: (i) a baseline model, in which speaker and listener
share one lexicon; and (ii) a lexical-uncertainty model, in which the
listener is uncertain about which refinement of each utterance's literal
meaning the speaker assumes.

We reproduce the second derivation in the form that Bergen, Levy &
Goodman give in their §4.4, equations (34) to (37), with the parameter
values of their Figure 5. In this form the speaker knows the world, and
the recursion stops at the first pragmatic listener \(L_1\). We first
state the model, then show which QVR definition computes each of its
equations, and finally check the listener's posterior and the log joint
of one scored exchange against a direct calculation.

## QVR source

`lexical_listener` averages the speaker's probabilities of *some* across
lexica for each world, then multiplies by the world prior and normalizes.
[View the complete QVR source](https://github.com/quivers-dev/quivers/blob/main/docs/examples/qiec/lexical-uncertainty-rsa.qvr).

<!-- compile: qiec -->
```qvr
--8<-- "docs/examples/qiec/lexical-uncertainty-rsa.qvr"
```

## Understanding the model

There are two worlds: \(w_\forall\), in which all of the students
passed, and \(w_{\exists\neg\forall}\), in which some but not all of
them passed. The speaker chooses among three utterances: *some*, *all*,
and a null utterance \(u_\varnothing\) that is true in both worlds. A
lexicon \(\mathcal{L}\) assigns each utterance \(u\) a truth value
\(\mathcal{L}(u, w)\) in each world \(w\).

The set of lexica \(\Lambda\) comes from the base semantics, in which
*some* is true in both worlds and *all* is true in \(w_\forall\) alone,
by taking each non-contradictory refinement of each meaning. *All* has
one refinement, and *some* has three: \(\{w_\forall,
w_{\exists\neg\forall}\}\), \(\{w_{\exists\neg\forall}\}\), and
\(\{w_\forall\}\). This yields three lexica, which differ only in the
meaning of *some*.

Given a lexicon, a literal listener \(L_0\) conditions the world prior
on the truth of the utterance, and a speaker \(S_1\) chooses an
utterance by a [softmax](https://en.wikipedia.org/wiki/Softmax_function)
of its utility. The pragmatic listener \(L_1\) then averages the
speaker's behavior over the lexica.

\[
\begin{aligned}
L_0(w \mid u, \mathcal{L}) &\propto \mathcal{L}(u, w)\, P(w) \\
U_1(u \mid w, \mathcal{L}) &= \log L_0(w \mid u, \mathcal{L}) - c(u) \\
S_1(u \mid w, \mathcal{L}) &\propto \exp\bigl(\alpha\, U_1(u \mid w, \mathcal{L})\bigr) \\
L_1(w \mid u) &\propto P(w) \sum_{\mathcal{L} \in \Lambda} P(\mathcal{L})\, S_1(u \mid w, \mathcal{L})
\end{aligned}
\]

These are equations (34) to (37) of the paper, with \(\alpha\) for the
rationality parameter that the paper writes \(\lambda\). The parameter
values are those of Figure 5: \(P(w_\forall) =
P(w_{\exists\neg\forall}) = 1/2\), \(P(\mathcal{L}) = 1/3\) for each
lexicon, \(c(\textit{some}) = c(\textit{all}) = 1\), \(c(u_\varnothing)
= 5\), and \(\alpha = 1\).

The utility \(U_1\) is undefined when \(L_0\) assigns the speaker's
world probability zero. Bergen, Levy & Goodman (§4.3) list four ways of
keeping it defined and adopt the null utterance. The program includes
the null utterance and also uses the second of the four, which sets
\(\mathcal{L}(u, w) = 10^{-6}\) where \(u\) is false in \(w\), because
the [reference evaluator](../developer/qiec.md#reference-evaluator)
rejects the logarithm of zero. At \(\alpha = 1\) this moves
\(L_1(w_\forall \mid \textit{some})\) from \(0.295874\) to \(0.295864\).

For the utterance *some*, the unnormalized mass that \(L_1\) assigns to
a world is

\[
m_w = P(w) \sum_{\mathcal{L} \in \Lambda} P(\mathcal{L})\, S_1(\textit{some} \mid w, \mathcal{L}),
\]

which is also the joint probability \(P(w, u = \textit{some})\) under
the generative model that \(L_1\) inverts. Dividing \(m_w\) by
\(m_{w_\forall} + m_{w_{\exists\neg\forall}}\) gives \(L_1(w \mid
\textit{some})\).

## Walkthrough

The program indexes \(w_\forall\) as world 0 and
\(w_{\exists\neg\forall}\) as world 1, the utterances *some*, *all*, and
\(u_\varnothing\) as 0, 1, and 2, and the three lexica in the order
given above.

### Compute the speaker for each lexicon

Each equation of the model corresponds to one definition.

| Equation | Definition | Computation |
| --- | --- | --- |
| (34) | `literal_listener` | multiplies a meaning by the world prior with `map` and normalizes by a `fold` |
| (35) | `utterance_utility` | takes \(\alpha(\log L_0 - c)\) for one world and utterance |
| (36) | `speaker_at_world` | normalizes the three scaled utilities with `logsumexp_over` |
| (37) | `lexical_listener` | averages the probabilities of *some* over lexica, weights by the prior, and normalizes |

`pragmatic_speaker` uses `traverse` twice: once over the three meanings
of a lexicon, to call `literal_listener` on each, and once over the two
worlds, to call `speaker_at_world` on each. `lexical_speakers` in turn
traverses the three meanings of *some* to call `pragmatic_speaker`. Each
\(S_1\) thus reasons about an \(L_0\) with one fixed lexicon, and the
resulting table holds \(S_1(\textit{some} \mid w, \mathcal{L})\) for
each of the six pairs of a lexicon and a world. The lexica are combined
only in `lexical_listener`, as (37) requires.

### Score an observed exchange

The program `lexical_uncertainty_rsa` goes beyond the paper in placing a
prior on \(\alpha\) and conditioning on one exchange. It draws
`raw_alpha` from a standard Normal and sets \(\alpha =
\exp(\texttt{raw\_alpha})\), so that the Figure 5 value \(\alpha = 1\)
is the prior median. The exchange contributes two observations.

First, `listener_choice` records the world that the listener chose on
hearing *some*. The indexed family `Interpretation` distinguishes an
answered exchange from one to be predicted, and `interpret` matches on
it: at `Chose(world)` it scores the world under \(L_1(\cdot \mid
\textit{some})\), and at `Unanswered` it samples a world from the same
distribution.

Second, `heard_some` records whether the speaker said *some*. The
`marginalize` block sums over the six pairs of a lexicon and a world
under \(P(\mathcal{L})\,P(w)\), with the pair's \(S_1(\textit{some}
\mid w, \mathcal{L})\) as the Bernoulli probability.

When the speaker said *some*, the second term is \(m_{w_\forall} +
m_{w_{\exists\neg\forall}}\) and the first is \(m_w\) divided by that
sum. Their product is thus \(m_w\) for the chosen world.

## Try it

Run this from the repository root. [`load`](../api/dsl/index.md#quivers.dsl.load)
compiles the source, and [`Program.run`](../api/program.md#quivers.program.Program.run)
replays `raw_alpha = 0`, so that \(\alpha = 1\). The block recomputes
the six values of \(S_1(\textit{some} \mid w, \mathcal{L})\) in
probability space and compares the returned posterior and the log joint
against them.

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

The listener assigns \(w_{\exists\neg\forall}\) probability \(0.7041\)
and \(w_\forall\) probability \(0.2959\). The log joint is \(\log
m_{w_\forall}\) plus the log density of the standard Normal at zero,
since the replayed exchange has the listener choose \(w_\forall\).

## Discussion

The listener's preference for \(w_{\exists\neg\forall}\) is the
specificity implicature that Bergen, Levy & Goodman derive at \(L_1\),
and it arises here from the same three lexica, prior, and costs. The
check is against our own calculation of (34) to (37), since the paper
reports the Figure 5 distributions graphically.

Two parts of the paper's treatment fall outside the program. First, the
recursion in equations (38) to (40) continues to higher-order speakers
and listeners, which strengthen the preference, whereas the program
stops at \(L_1\). Second, the program fixes the three lexica by hand,
whereas the paper derives them by an enrichment procedure that applies
to any base lexicon.
