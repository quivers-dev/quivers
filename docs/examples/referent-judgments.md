# Referent choice and pronoun judgments

## Overview

In *The doctor reproached the patient who never takes her medicine. She
...*, the pronoun can refer to the doctor or to the patient.
[Kehler & Rohde (2019)](https://doi.org/10.1016/j.pragma.2018.04.006)
test the proposal of
[Kehler, Kertz, Rohde & Elman (2008)](https://doi.org/10.1093/jos/ffm018)
that comprehenders resolve such a pronoun by
[Bayes' rule](https://en.wikipedia.org/wiki/Bayes%27_theorem): they
combine their expectation about which referent will be mentioned next
with the probability that a speaker would use a pronoun for each
referent. In a passage completion experiment, a relative clause that
already explains the event of the main clause, as in the example,
lowered the rate at which participants mentioned the object next,
relative to a control clause such as *who came in at 3pm*. It lowered
the rate at which they took a pronoun to refer to the object as well,
though it did not reliably affect how often they produced a pronoun for
either referent.

We reproduce the model comparison in §3.4 of the paper for its two
aggregate conditions: from the predictions of the paper's Expectancy and
Mirror Models in its Table 4, we recompute the predictions of its
Bayesian Model. The source file also contains a second model, which is
not from the paper, wherein a truth-value judgment depends on two latent
choices that share a stored referent. We use it to show how QVR handlers
marginalize over readings. We first state both models, then describe the
QVR that computes each, and finally run the tests and check the
judgment model's likelihood and gradients.

## QVR source

The function `object_after_pronoun` computes the Bayesian Model's
prediction for two referents, and the two tests below it check that
prediction against Table 4. The judgment model consists of `sentence`,
which makes the two choices; the two handlers that interpret its
effects; and the program `judgment`, which observes one response.
[View the complete QVR source](https://github.com/quivers-dev/quivers/blob/main/docs/examples/source/referent_judgments.qvr).

<!-- compile: qiec -->
```qvr
--8<-- "docs/examples/source/referent_judgments.qvr"
```

## Understanding the model

### Conditioning on a pronoun

The Bayesian Model relates three quantities, in the paper's terms: the
*interpretation bias* \(P(\text{referent} \mid \text{pronoun})\), the
*production bias* \(P(\text{pronoun} \mid \text{referent})\), and the
*next-mention bias* \(P(\text{referent})\). Equation (3) of the paper
states the relation.

\[
P(\text{referent} \mid \text{pronoun}) =
\frac{P(\text{pronoun} \mid \text{referent})\, P(\text{referent})}
{\sum_{\text{referent}'} P(\text{pronoun} \mid \text{referent}')\, P(\text{referent}')}
\]

With the subject and the object as the two candidate referents, let
\(p_o\) be the next-mention bias toward the object, and let \(q_o\) and
\(q_s\) be the production biases for the object and the subject. The
interpretation bias toward the object is then

\[
\frac{p_o\, q_o}{p_o\, q_o + (1 - p_o)\, q_s}.
\]

The paper compares this prediction with those of two other models. The
Expectancy Model predicts that the interpretation bias equals the
next-mention bias \(p_o\). The Mirror Model predicts that it equals the
normalized production bias \(m_o = q_o / (q_o + q_s)\). Since the
Bayesian prediction depends on \(q_o\) and \(q_s\) only through their
ratio, it can be computed from those two predictions by substituting
\(m_o\) for \(q_o\) and \(1 - m_o\) for \(q_s\).

The table below gives the rates of reference to the object from Table 4
of the paper, along with our recomputation of the Bayesian prediction
from the Expectancy and Mirror columns. ExplanationRC is the condition
in which the relative clause explains the event, and NoExplanationRC is
the control.

| Condition | Expectancy \(p_o\) | Mirror \(m_o\) | Recomputed Bayesian | Published Bayesian | Observed |
| --- | ---: | ---: | ---: | ---: | ---: |
| ExplanationRC | 0.385 | 0.321 | 0.2284 | 0.229 | 0.215 |
| NoExplanationRC | 0.542 | 0.334 | 0.3724 | 0.373 | 0.410 |

The recomputed predictions agree with the published ones to within
\(0.001\), which is the precision of the rounded inputs. In both
conditions \(m_o\) is below one half, since participants produced
pronouns for the subject at a higher rate than for the object, and so
conditioning on a pronoun lowers the probability of the object. In the
control condition this reverses the preference: the next-mention bias
favors the object, and the predicted and observed interpretation biases
favor the subject.

### A judgment after two choices

The second model concerns a different kind of observation, a judgment
of whether a sentence is true. A sentence introduces referent \(a\) or
referent \(b\), and a later pronoun refers either to the introduced
referent or to a fixed alternative \(c\). Let \(p =
\operatorname{sigmoid}(\theta)\) be the probability that the sentence
introduces \(a\), and let \(\lambda = \operatorname{sigmoid}(\phi)\) be
the probability that the pronoun refers to the introduced referent.

Given the introduced referent \(x\) and the referent \(z\) of the
pronoun, a participant judges the sentence true with probability \(m(x,
z)\). The four values are illustrative: \(m(a, a) = 0.9\), \(m(a, c) =
0.2\), \(m(b, b) = 0.6\), and \(m(b, c) = 0.3\). For \(x \in \{a, b\}\),
write \(A_x = \lambda\, m(x, x) + (1 - \lambda)\, m(x, c)\). The
probability of a positive judgment marginalizes over both choices.

\[
Z = p\, A_a + (1 - p)\, A_b
\]

The derivative of the log likelihood of a positive judgment with respect
to each logit is a posterior probability minus a prior probability.

\[
\frac{\partial \log Z}{\partial \theta}
= \frac{p\, A_a}{Z} - p
= \Pr(x = a \mid \text{true}) - p
\]

The derivative with respect to \(\phi\) is likewise the posterior
probability that the pronoun refers to the introduced referent, minus
\(\lambda\). For a negative judgment, the same identities hold with
\(m\) replaced by \(1 - m\).

## Walkthrough

### The Bayesian prediction

`object_after_pronoun` takes \(p_o\), \(q_o\), and \(q_s\) and returns
the interpretation bias toward the object. The first test passes the
Expectancy and Mirror values of each condition and expects the
recomputed predictions above, their agreement with the published
predictions to within \(0.001\), and a posterior below the prior. The
second test expects that equal production biases return the prior and
that halving both production biases leaves the prediction unchanged.

### Choices and a stored referent

The judgment model declares two
[effects](../reference/qvr/effects-and-handlers.md). `Choice` has one
operation, `select_reading`, which returns a Boolean, and `Referent` has
the operations `read` and `write` of a store that holds a Boolean. The
instances `lexical` and `pronoun` are two separate uses of `Choice`, and
`referent` is the store.

`sentence` performs four operations in order: it selects the introduced
referent, writes it to the store, selects whether the pronoun refers to
the stored referent, and reads the store. It then returns \(m(x, z)\)
for the pair that it reached.

Two handlers interpret these operations. The clause for `select_reading`
in `weighted` has
[grade `omega`](../reference/qvr/effects-and-handlers.md#resumption-grades):
it resumes the rest of the computation once with `true` and once with
`false`, and it returns the average of the two answers, weighted by its
`probability` parameter. The handler thus computes an expectation over
one choice. The clauses of `thread` each resume once, with `read`
passing the current value of the
[handler parameter](../reference/qvr/effects-and-handlers.md#handler-parameters)
and `write` replacing it.

`truth_probability` installs `weighted` for `lexical` at \(p\), then
`weighted` for `pronoun` at \(\lambda\), then `thread` for `referent`.
Since the store's handler is innermost, each resumption of a choice
continues with its own store, and the `read` on a given branch returns
the referent written on that branch. The result is \(Z\). The program
`judgment` observes `truth` as a Bernoulli variable with that
probability.

On the reference evaluator, one run makes one lexical request, two
writes, two pronoun requests, and four reads before it scores the
judgment.
[Discharging the handlers](../reference/qvr/effects-and-handlers.md#discharged-handlers)
removes those requests and keeps the address of the one score. Among the
[backends](../transpile-support.md), the Pyro target evaluates the
source computation and exposes one observed site, `truth`, and the Stan
target emits the discharged calculation of \(Z\) followed by the
Bernoulli observation.

The experiment `replay_judgments` fixes the odds of the two choices at
\(1/2\) and \(3\), so that \(p = 1/3\) and \(\lambda = 3/4\), and sweeps
the observed judgment over `true` and `false`. At these values \(Z =
71/120\). The gradient of the log likelihood with respect to \((\theta,
\phi)\) is \((16/213,\ 39/284)\) for a positive judgment and
\((-16/147,\ -39/196)\) for a negative one.

## Try it

From the repository root, run the two tests and then the experiment.

```bash
qvr test docs/examples/source/referent_judgments.qvr
qvr experiment run docs/examples/source/referent_judgments.qvr:replay_judgments
```

Both tests pass. The experiment returns \(71/120\) at both points of the
sweep, with a log joint of \(\log(71/120)\) for `truth = true` and
\(\log(49/120)\) for `truth = false`.

The Python block checks the judgment model at a second pair of logits.
It enumerates the four readings to compute the likelihood and the two
posterior probabilities in the gradient identities, then compares them
with the log joint that
[`run_program`](../api/qiec/program_runtime.md#quivers.qiec.program_runtime.run_program)
returns and with its gradient. It runs the module both as written and
after
[`discharge_module`](../api/qiec/discharge.md#quivers.qiec.discharge.discharge_module),
and compares the address of the score in the two traces.

<!-- python: run -->
```python
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import load
from quivers.qiec.builtins import SCORE_ADD
from quivers.qiec.discharge import discharge_module
from quivers.qiec.program_runtime import run_program

module = load("docs/examples/source/referent_judgments.qvr").qiec
assert module is not None
compiled = discharge_module(module)
assert compiled.obstacle("truth_probability") is None
response_prob = torch.tensor([[0.9, 0.2], [0.6, 0.3]], dtype=torch.float64)

for answer in (False, True):
    logits = torch.tensor([0.4, -0.6], dtype=torch.float64, requires_grad=True)
    p, resolution = logits.detach().sigmoid().unbind()
    referents = torch.stack((p, 1 - p))
    pronouns = torch.stack((resolution, 1 - resolution))
    joint = referents[:, None] * pronouns[None, :] * (
        response_prob if answer else 1 - response_prob
    )
    evidence = joint.sum()
    expected_gradient = torch.stack(
        (joint[0, :].sum() / evidence - p, joint[:, 0].sum() / evidence - resolution)
    )
    score_addresses = []
    for evaluator_module in (module, compiled.module):
        run = run_program(
            evaluator_module,
            "judgment",
            data={"lexical_logit": logits[0], "pronoun_logit": logits[1], "truth": answer},
            sites={},
            distributions=TensorBackend(),
        )
        (gradient,) = torch.autograd.grad(run.log_joint, logits)
        torch.testing.assert_close(run.log_joint.detach(), evidence.log())
        torch.testing.assert_close(gradient, expected_gradient)
        addresses = tuple(
            event.detail["address"]
            for event in run.result.trace
            if event.event == "operation.requested"
            and event.detail["operation"] == str(SCORE_ADD)
        )
        assert len(addresses) == 1
        score_addresses.append(addresses)
    assert score_addresses[0] == score_addresses[1]
```

For both judgments, the log joint equals the log of the enumerated
likelihood, the gradient equals the difference between posterior and
prior for each choice, and the source and discharged modules record one
score at the same address.

## Discussion

Two rounded numbers per condition suffice to recover the Bayesian
predictions that Kehler & Rohde report, which makes concrete their
observation that the Bayesian Model combines the quantities that the
Mirror and Expectancy Models each use alone. The recomputation covers
the two aggregate rows of Table 4. It does not cover the correlations
over participants and items in the last row of that table, which require
the trial-level data, nor the regression analyses that establish the
effects of the relative clause.

The judgment model is related to the paper only in that it treats
interpretation as a latent choice with a prior. Its response
probabilities are invented, and it has not been fit to judgments. It
shows that a state handler scoped inside two weighted choices yields the
exact marginal likelihood over readings, and that the likelihood and its
gradient are the same before and after the handlers are discharged.
