# Stochastic Morphisms

A `StochasticMorphism` stores a [Markov kernel](https://en.wikipedia.org/wiki/Markov_kernel)
between finite sets as a [stochastic matrix](https://en.wikipedia.org/wiki/Stochastic_matrix).
The row for an input is a distribution on outputs, with nonnegative entries that sum to one
([FinStoch](../../guides/stochastic.md#the-finstoch-category)) [@fritz2020synthetic].
When two such kernels
[compose](../../tutorials/python/02-stochastic-relations.md#composition-of-markov-kernels),
the intermediate distribution weights the rows of the second kernel. To learn
the rows directly, construct a morphism with `stochastic(domain, codomain)`,
which applies softmax to free parameters.

::: quivers.stochastic.morphisms

## The sum-product semiring {#the-markov-algebra}

`quivers.stochastic` re-exports `MarkovAlgebra` and its singleton `MARKOV`, the `Algebra` under
which stochastic morphisms compose (the sum-product [semiring](https://en.wikipedia.org/wiki/Semiring)), from `quivers.core.algebras`.

::: quivers.stochastic
    options:
      members:
        - MARKOV
      show_root_heading: false
      show_root_toc_entry: false
