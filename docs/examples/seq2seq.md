# Sequence-to-Sequence Transformer

## Overview

A sequence-to-sequence model scores target tokens conditional on the source
sequence [@sutskever2014sequence]. The encoder attends over the full source
window, and a causal mask limits the decoder to target positions up to its own
[@vaswani2017attention]. Cross-attention lets each target position read the
encoder's outputs before the readout scores its token.

The example uses one layer of each kind with five source and four target
positions. Attention is written with
[`factor` comprehensions](../reference/qvr/types-and-indexed-families.md#pure-expressions)
over those position objects. Every weight has a Normal prior declared at a
[sample site](../guides/inference-foundations.md#trace-and-sample-sites).
The checks fix drawn weights and compare joint densities from the two execution
paths with a hand-written Transformer. They also check decoder causality.

## QVR source

```qvr
# Sequence-to-Sequence Transformer over Fixed Windows
#
# An encoder-decoder with attention, after Vaswani et al., over a source
# window of SrcPos positions and a target window of TgtPos positions.
# The encoder attends across the whole source; the decoder attends to
# the target positions up to its own under a causal mask, then attends
# across the encoder's output; a readout tied to the token embedding
# scores the target token at every target position. Every weight is a
# sample site with a Normal prior, so the model is Bayesian over them.
#
# Generative structure (one head of width 4 per attention, scores
# scaled by 1 / sqrt(4) = 0.5):
#
#   X = E[source] + P_src                        encoder input
#   H = X + Attn(X, X)                           encoder self-attention
#   Y = E[previous] + P_tgt                      decoder input
#   G = Y + CausalAttn(Y, Y)                     decoder self-attention
#   O = G + Attn(G, H)                           cross-attention
#   target[p] ~ Categorical(logits = O[p] E^T)   tied readout
#
# The tokens arrive as data: `source` holds the source tokens,
# `previous` the target tokens shifted right by one behind a start
# token, and `target` is observed. A causal mask entry is 1 exactly when
# j <= i, from the integer clamp min(1, max(0, i - j + 1)).
#
# Reference: [Vaswani et al. 2017](https://papers.nips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html).

object Token : FinSet 6
object SrcPos : FinSet 5
object TgtPos : FinSet 4
object Emb : FinSet 4

program seq2seq : TgtPos -> Int
    let E : Token <- sample Normal(loc=0.0, scale=1.0) [over=Emb, iid_over=Token]
    let P_src : SrcPos <- sample Normal(loc=0.0, scale=1.0) [over=Emb, iid_over=SrcPos]
    let P_tgt : TgtPos <- sample Normal(loc=0.0, scale=1.0) [over=Emb, iid_over=TgtPos]
    let Wq_enc : Emb <- sample Normal(loc=0.0, scale=0.5) [over=Emb, iid_over=Emb]
    let Wk_enc : Emb <- sample Normal(loc=0.0, scale=0.5) [over=Emb, iid_over=Emb]
    let Wv_enc : Emb <- sample Normal(loc=0.0, scale=0.5) [over=Emb, iid_over=Emb]
    let Wq_dec : Emb <- sample Normal(loc=0.0, scale=0.5) [over=Emb, iid_over=Emb]
    let Wk_dec : Emb <- sample Normal(loc=0.0, scale=0.5) [over=Emb, iid_over=Emb]
    let Wv_dec : Emb <- sample Normal(loc=0.0, scale=0.5) [over=Emb, iid_over=Emb]
    let Wq_cross : Emb <- sample Normal(loc=0.0, scale=0.5) [over=Emb, iid_over=Emb]
    let Wk_cross : Emb <- sample Normal(loc=0.0, scale=0.5) [over=Emb, iid_over=Emb]
    let Wv_cross : Emb <- sample Normal(loc=0.0, scale=0.5) [over=Emb, iid_over=Emb]

    let X = factor p : SrcPos, k : Emb in E[int(source[p]), k] + P_src[p, k]
    let Q_enc = factor p : SrcPos, d : Emb in sum(factor k : Emb in X[p, k] * Wq_enc[k, d])
    let K_enc = factor p : SrcPos, d : Emb in sum(factor k : Emb in X[p, k] * Wk_enc[k, d])
    let V_enc = factor p : SrcPos, d : Emb in sum(factor k : Emb in X[p, k] * Wv_enc[k, d])
    let S_enc = factor i : SrcPos, j : SrcPos in 0.5 * sum(factor d : Emb in Q_enc[i, d] * K_enc[j, d])
    let A_enc = softmax(S_enc)
    let H = factor i : SrcPos, d : Emb in X[i, d] + sum(factor j : SrcPos in A_enc[i, j] * V_enc[j, d])

    let Y = factor p : TgtPos, k : Emb in E[int(previous[p]), k] + P_tgt[p, k]
    let Q_dec = factor p : TgtPos, d : Emb in sum(factor k : Emb in Y[p, k] * Wq_dec[k, d])
    let K_dec = factor p : TgtPos, d : Emb in sum(factor k : Emb in Y[p, k] * Wk_dec[k, d])
    let V_dec = factor p : TgtPos, d : Emb in sum(factor k : Emb in Y[p, k] * Wv_dec[k, d])
    let mask = factor i : TgtPos, j : TgtPos in real(min(1, max(0, i - j + 1)))
    let S_dec = factor i : TgtPos, j : TgtPos in 0.5 * sum(factor d : Emb in Q_dec[i, d] * K_dec[j, d]) - 1000000.0 * (1.0 - mask[i, j])
    let A_dec = softmax(S_dec)
    let G = factor i : TgtPos, d : Emb in Y[i, d] + sum(factor j : TgtPos in A_dec[i, j] * V_dec[j, d])

    let Q_cross = factor p : TgtPos, d : Emb in sum(factor k : Emb in G[p, k] * Wq_cross[k, d])
    let K_cross = factor p : SrcPos, d : Emb in sum(factor k : Emb in H[p, k] * Wk_cross[k, d])
    let V_cross = factor p : SrcPos, d : Emb in sum(factor k : Emb in H[p, k] * Wv_cross[k, d])
    let S_cross = factor i : TgtPos, j : SrcPos in 0.5 * sum(factor d : Emb in Q_cross[i, d] * K_cross[j, d])
    let A_cross = softmax(S_cross)
    let O = factor i : TgtPos, d : Emb in G[i, d] + sum(factor j : SrcPos in A_cross[i, j] * V_cross[j, d])

    let logits = factor p : TgtPos, t : Token in sum(factor d : Emb in O[p, d] * E[t, d])
    observe target : TgtPos <- Categorical(logits=logits)
    return int(target)

export seq2seq
```

## Understanding the model

With $E$ the token embedding, $P_{\mathrm{src}}$ and $P_{\mathrm{tgt}}$ learned position vectors, and $\mathrm{Attn}(Q, K, V) = \mathrm{softmax}(Q K^\top / 2) V$ for one head of width 4, the program computes

$$
\begin{aligned}
X &= E[\mathrm{source}] + P_{\mathrm{src}}, & H &= X + \mathrm{Attn}(X W^q_{e}, X W^k_{e}, X W^v_{e}), \\
Y &= E[\mathrm{previous}] + P_{\mathrm{tgt}}, & G &= Y + \mathrm{Attn}_{\le}(Y W^q_{d}, Y W^k_{d}, Y W^v_{d}), \\
O &= G + \mathrm{Attn}(G W^q_{c}, H W^k_{c}, H W^v_{c}), & \mathrm{target}_p &\sim \mathrm{Categorical}(\mathrm{logits} = O_p E^\top),
\end{aligned}
$$

where $\mathrm{Attn}_{\le}$ lets target position $i$ attend only to positions $j \le i$. The decoder reads `previous`, the target shifted right by one behind a start token, so the token it scores at position $p$ is never among the inputs it can attend to: the log probability of the target factors over positions given the source and the target's prefix. The readout reuses the embedding $E$, a tied output layer. The causal mask subtracts $10^6$ from the scores of the positions after $i$, whose softmax weight is then exactly zero in floating point.

Every weight carries a prior, `Normal(0, 1)` for the embeddings and positions and `Normal(0, 0.5)` for the nine projections, so the program's log joint is the priors plus the target's log likelihood, and the data are one (source, target) pair per run. A corpus of pairs would need a [plate](https://en.wikipedia.org/wiki/Plate_notation) over pairs so that the pairs share one draw of the weights. This source scores a single pair.

## Walkthrough

- `object Token : FinSet 6`, `object SrcPos : FinSet 5`, `object TgtPos : FinSet 4`, and `object Emb : FinSet 4` are the vocabulary, the two windows, and the embedding width. Because the windows are declared objects, every table is a comprehension over them.
- The twelve `sample` steps draw the embedding, the two position tables, and the query, key, and value projections of the three attention layers.
- `int(source[p])` reads the token at source position `p` from the data and indexes the embedding with it. `previous` and `target` are data in the same way.
- `softmax` acts along the last axis, so `softmax(S_enc)` normalizes each query position's scores over the key positions.
- `mask` is 1 exactly when `j <= i`, from the integer clamp `min(1, max(0, i - j + 1))`.
- `observe target : TgtPos <- Categorical(logits=logits)` scores the target token at every target position. Each entry of `target` is an element of `Fin 6`, a token, and `return int(target)` gives the tokens' positions, integers, so the program's codomain is `Int`.
- The [support matrix](../transpile-support.md) records backend coverage for the attention and observation operations.

## Try it

The independent calculation uses float64 scales in the Normal priors and compares per-position log probabilities for the causality test. Python-float scales can be converted to float32 before promotion: in this calculation that changed the prior density by about 3e-8 per weight matrix and the reference comparison by a relative 1.3e-9. Summing the log probabilities over positions would hide which prefix positions changed.

### The log joint against a hand-written Transformer

We check three fixed draws of the weights, each with a separately drawn
source and target. A float64 calculation with torch matrix products and
explicit softmax gives the reference log joint. The compiled runtime
must agree within relative 1e-5 and the
[reference machine](../developer/qiec.md#reference-evaluator)
within 1e-9 when it receives the same site values.

For each draw, three alternative calculations must differ by more than
relative 1e-3. One drops the decoder's causal mask and another drops
cross-attention. The third computes the cross-attention queries from
decoder input `Y`, bypassing its state `G`.

```python
import math

import torch
import torch.distributions as D

from quivers.dsl import load
from quivers.inference import trace

SOURCE = "docs/examples/source/seq2seq.qvr"
TOKENS, SRC, TGT, EMB = 6, 5, 4, 4
WEIGHTS = (
    "E", "P_src", "P_tgt",
    "Wq_enc", "Wk_enc", "Wv_enc",
    "Wq_dec", "Wk_dec", "Wv_dec",
    "Wq_cross", "Wk_cross", "Wv_cross",
)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    scores = 0.5 * q @ k.T
    if causal:
        allowed = torch.tril(torch.ones(scores.shape, dtype=torch.bool))
        scores = scores.masked_fill(~allowed, -math.inf)
    weights = torch.exp(scores - scores.max(dim=-1, keepdim=True).values)
    return (weights / weights.sum(dim=-1, keepdim=True)) @ v


def per_position(
    w: dict[str, torch.Tensor],
    source: list[int],
    previous: list[int],
    target: list[int],
    variant: str = "",
) -> torch.Tensor:
    """Each target position's log probability, float64."""
    x = w["E"][source] + w["P_src"]
    h = x + attend(x @ w["Wq_enc"], x @ w["Wk_enc"], x @ w["Wv_enc"], causal=False)
    y = w["E"][previous] + w["P_tgt"]
    g = y + attend(y @ w["Wq_dec"], y @ w["Wk_dec"], y @ w["Wv_dec"], causal=variant != "unmasked")
    if variant == "no_cross":
        o = g
    else:
        reader = y if variant == "cross_reads_input" else g
        o = g + attend(reader @ w["Wq_cross"], h @ w["Wk_cross"], h @ w["Wv_cross"], causal=False)
    logits = o @ w["E"].T
    return D.Categorical(logits=logits).log_prob(torch.tensor(target))


def oracle(w: dict[str, torch.Tensor], source: list[int], previous: list[int], target: list[int], variant: str = "") -> float:
    # The scales are float64 tensors: a Python float scale makes a float32
    # one, whose log is off by about 3e-8 per matrix (the first run of this
    # script failed check 2 at rel 1.3e-9 for that reason alone).
    prior = sum(
        float(
            D.Normal(
                torch.tensor(0.0, dtype=torch.float64),
                torch.tensor(1.0 if name in ("E", "P_src", "P_tgt") else 0.5, dtype=torch.float64),
            ).log_prob(w[name]).sum()
        )
        for name in WEIGHTS
    )
    return prior + float(per_position(w, source, previous, target, variant).sum())


def host(value: torch.Tensor) -> object:
    return float(value) if value.dim() == 0 else tuple(host(row) for row in value)


def data(source: list[int], previous: list[int], target: list[int]) -> dict[str, torch.Tensor]:
    return {
        "source": torch.tensor(source, dtype=torch.float32),
        "previous": torch.tensor(previous, dtype=torch.float32),
        "target": torch.tensor(target),
    }


program = load(SOURCE)
generator = torch.Generator().manual_seed(0)
for draw in range(3):
    source = torch.randint(1, TOKENS, (SRC,), generator=generator).tolist()
    target = torch.randint(1, TOKENS, (TGT,), generator=generator).tolist()
    previous = [0, *target[:-1]]
    torch.manual_seed(10 + draw)
    recorded = trace(program.morphism, torch.zeros(1, 1), observations=data(source, previous, target))
    w = {name: recorded.sites[name].value.reshape(recorded.sites[name].value.shape[-2:]).double() for name in WEIGHTS}
    expected = oracle(w, source, previous, target)
    got = float(recorded.log_joint)
    run = program.run(
        "seq2seq",
        data={
            "source": tuple(float(t) for t in source),
            "previous": tuple(float(t) for t in previous),
            "target": tuple(target),
        },
        sites={name: host(w[name]) for name in WEIGHTS},
        seed=0,
    )
    wrong = {v: oracle(w, source, previous, target, v) for v in ("unmasked", "no_cross", "cross_reads_input")}
    print(f"draw {draw}: compiled {got:.6f}, reference {run.log_joint:.9f}, oracle {expected:.9f}; "
          + ", ".join(f"{k} {v:.6f}" for k, v in wrong.items()))
    assert math.isclose(got, expected, rel_tol=1e-5)
    assert math.isclose(run.log_joint, expected, rel_tol=1e-9)
    assert all(not math.isclose(got, value, rel_tol=1e-3) for value in wrong.values())
```

### Causality of the decoder

At a fixed draw of the weights, changing the decoder's inputs at positions 2 and 3 must leave the target log probabilities at positions 0 and 1 unchanged to within 1e-6, and must change those at positions 2 and 3. The per-position log probabilities are read from the logits the program records at the site `logits`.

```python
source, target = [1, 3, 2, 5, 4], [4, 5, 2, 3]
previous = [0, *target[:-1]]
changed = [0, 4, 1, 1]
torch.manual_seed(20)
recorded = trace(program.morphism, torch.zeros(1, 1), observations=data(source, previous, target))
sites = {name: recorded.sites[name].value for name in WEIGHTS}
a = trace(program.morphism, torch.zeros(1, 1), observations={**data(source, previous, target), **sites})
b = trace(program.morphism, torch.zeros(1, 1), observations={**data(source, changed, target), **sites})
picked = torch.tensor(target)
lp_a = torch.log_softmax(a.sites["logits"].value.reshape(TGT, TOKENS), -1)[torch.arange(TGT), picked]
lp_b = torch.log_softmax(b.sites["logits"].value.reshape(TGT, TOKENS), -1)[torch.arange(TGT), picked]
print("target log probabilities:", [round(float(v), 6) for v in lp_a])
print("after the change:        ", [round(float(v), 6) for v in lp_b])
assert torch.allclose(lp_a[:2], lp_b[:2], atol=1e-6)
assert not torch.isclose(lp_a[2], lp_b[2], atol=1e-6) and not torch.isclose(lp_a[3], lp_b[3], atol=1e-6)
```

## Categorical perspective

A [probability kernel](https://en.wikipedia.org/wiki/Markov_kernel) assigns a distribution to each input. Composing kernels by integration is composition in the [Kleisli category](https://ncatlab.org/nlab/show/Kleisli+category) of the Giry monad [@giry1982categorical]. Here the weight prior composes with a [kernel](https://en.wikipedia.org/wiki/Markov_kernel) from weights, source tokens, and target prefixes to target tokens. The comprehensions inside this kernel are deterministic maps between finite-dimensional vector spaces indexed by the declared objects. The attention layers differ in which tables they read and in their masks.

The causal mask makes each token distribution depend only on the source and the target prefix, giving an autoregressive product of conditionals. Scoring observed targets weights the prior by that product, so the complete scored program denotes an unnormalized measure [@staton2017commutative]. The output tensor contains the positions of the target tokens in the six-token vocabulary, one integer for each element of the domain `TgtPos`.
