# Forward Sampling

To sample from a deduction conditioned on length $L$, `sample_corpus` enumerates
every length-$L$ sequence over its vocabulary $V$. It evaluates the
[chart weight](../../../semantics/grammar.md#6-chart-denotation) $Z$ in log space,
normalizes the weights with a softmax, and draws from the resulting categorical law
$p(s \mid \text{length} = L, \mathbf{w}) = Z(s; \mathbf{w}) / \sum_{s' \text{ of length } L} Z(s'; \mathbf{w})$.
The distribution is exact. The enumeration has $|V|^L$ terms.

::: quivers.stochastic.deduction.sample
