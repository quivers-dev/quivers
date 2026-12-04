# Chart Semirings

The same chart can count derivations, detect their existence, or score them
by changing its [semiring](../../guides/deduction.md#the-framework)
[@goodman1999semiring]. The Boolean semiring tests existence. The counting
semiring keeps the count, and Viterbi keeps the best weight. The log semiring
computes the
[inside weight](../../tutorials/qvr/11-parsing-and-search.md#2-compare-inside-scores).
There, adding log weights multiplies probabilities and
[log-sum-exp](https://en.wikipedia.org/wiki/LogSumExp) sums them over alternatives.

::: quivers.stochastic.semiring
    options:
      filters: ["!^_", "!^[A-Z][A-Z_]+$"]

## Semiring singletons

::: quivers.stochastic
    options:
      members:
        - LOG_PROB
        - VITERBI
        - BOOLEAN
        - COUNTING
        - TROPICAL
        - GODEL
        - SUM_PRODUCT
        - CHART_SEMIRINGS
      show_root_heading: false
      show_root_toc_entry: false
