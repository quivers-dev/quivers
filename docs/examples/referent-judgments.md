# Referent choice and pronoun judgments

## Overview

When a relative clause already suggests an explanation for an event,
participants in a passage-completion task mention the direct object
less often. Kehler and Rohde found that this shift also appeared in
the interpretation of a subsequent pronoun. Their account predicts
that the listener combines the next-mention prior with the probability
that a speaker would choose a pronoun for each referent. See [Kehler and
Rohde (2019), equation (3) and Table 4](https://doi.org/10.1016/j.pragma.2018.04.006).

First, we reconstruct the two aggregate predictions in Table 4 from the
reported rounded inputs and compare them with the prior alone. We then
use a separate judgment model to show how QVR stores a referent and
marginalizes over possible readings. The four response probabilities in
that model are illustrative.

## QVR source

The function `object_after_pronoun` computes the interpretation
probability for two referents. In the judgment model, `sentence` chooses
and stores a referent, then retrieves it when evaluating a pronoun reading.
The weighted handler resumes both alternatives at each choice. The
exported `judgment` program observes one Bernoulli response at the
resulting probability.
[Complete QVR source](https://github.com/quivers-dev/quivers/blob/main/docs/examples/source/referent_judgments.qvr).

<!-- compile: qiec -->
```qvr
--8<-- "docs/examples/source/referent_judgments.qvr"
```

## Understanding the model

### Conditioning on a pronoun

Let $p_o$ be the prior probability that the direct object is mentioned
next, and let $q_o$ and $q_s$ be the likelihoods of a pronoun given
that the intended referent is the object or the subject, respectively.
Conditioning on a pronoun with positive probability gives the object probability

$$
\frac{p_o q_o}{p_o q_o + (1-p_o)q_s}.
$$

This formula depends on the ratio of the two form likelihoods. We take
$p_o$ from the Expectancy column in Table 4 and use the Mirror column as
$q_o/(q_o+q_s)$. Thus, if the table gives a Mirror prediction of $m$, we
can pass $m$ and $1-m$ to the function. The reconstruction uses the two
aggregate rows and their rounded estimates. See [Kehler and Rohde (2019),
§3.4, Table 4](https://doi.org/10.1016/j.pragma.2018.04.006).

| Relative clause | Object prior | Normalized object form likelihood | Recomputed posterior | Published prediction | Observed object interpretation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Suggests an explanation | 0.385 | 0.321 | 0.2284 | 0.229 | 0.215 |
| Identifies the object without suggesting an explanation | 0.542 | 0.334 | 0.3724 | 0.373 | 0.410 |

With equal form likelihoods, the posterior equals the prior. In both
rows the subject has a higher pronoun likelihood than the object, so
conditioning reduces the object probability. In the second row this
shift reverses the preference in the next-mention prior.

### A judgment after two choices

The judgment program represents a different observation, namely a
positive or negative response to a sentence. The sentence introduces
referent $a$ or $b$, and a later pronoun can refer to that individual
or to a fixed alternative $c$. A state handler scoped inside the two
choices keeps the introduced referent available along each branch.

Let $p=\operatorname{sigmoid}(\theta)$ be the prior probability of
introducing $a$ and $\lambda=\operatorname{sigmoid}(\phi)$ the prior
probability of resolving to the stored referent. The observation model
uses the illustrative conditional probabilities $m(a,a)=0.9$,
$m(a,c)=0.2$, $m(b,b)=0.6$, and $m(b,c)=0.3$ for a positive judgment. For $x\in\{a,b\}$,
write $A_x=\lambda\,m(x,x)+(1-\lambda)\,m(x,c)$. Then the probability
of a positive judgment is $Z=pA_a+(1-p)A_b$.

For a positive judgment, the lexical gradient is

$$
\frac{\partial\log Z}{\partial\theta}
= \frac{p A_a}{Z}-p
= \Pr(x=a\mid \mathrm{true})-p.
$$

For the pronoun logit, the corresponding derivative is the posterior
probability of the stored reading minus $\lambda$. For a negative
judgment the same identities hold with $m$ replaced by $1-m$. In either
case the identities follow by differentiating the Bernoulli prior masses
before summing the four products.

## Walkthrough

The reference machine makes one lexical request, two pronoun requests,
two writes and four reads before it scores the judgment. The four reads
have lexical and pronoun resumption paths $(0,0)$, $(0,1)$, $(1,0)$
and $(1,1)$. Discharge removes the handled requests and preserves the
address of the single outer score. The ordinary Pyro target executes
the source helper and exposes one observed site, `truth`. Stan emits
the discharged probability calculation and the Bernoulli observation.

At $p=1/3$ and $\lambda=3/4$, the returned probability is $71/120$ for
either observed judgment. The gradients of the observation's log
likelihood with respect to the lexical and pronoun logits are
$(16/213,39/284)$ for a positive judgment and
$(-16/147,-39/196)$ for a negative judgment.

## Try it

From the repository root, check the predictions obtained from the
rounded table entries, then run the two illustrative judgments.

```bash
qvr test docs/examples/source/referent_judgments.qvr
qvr experiment run docs/examples/source/referent_judgments.qvr:replay_judgments
```

The experiment converts fixed lexical and pronoun odds to logits. Both
points return $71/120$ and share the cached logits. The log joint is
$\log(71/120)$ for `truth = true` and $\log(49/120)$ for `truth = false`.

The Python check enumerates the four readings to compute the likelihood
and the two posterior probabilities used in the gradients. It also
compares the observation score address before and after discharging
the handlers.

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
