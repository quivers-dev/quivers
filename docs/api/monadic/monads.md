# Monads

For lists, the unit makes a singleton and multiplication concatenates nested lists. For
distributions, multiplication averages inner distributions under the outer probabilities. These
are examples of [monadic](https://ncatlab.org/nlab/show/monad) insertion and flattening
[@moggi1991notions; @wadler1992essence], as discussed in
[monads and handlers](../../getting-started/concepts.md#6-monads-and-handlers-describe-how-computations-continue).
Over an `IdempotentSemiring`, `FuzzyPowersetMonad` has identities for unit and multiplication on
finite sets. The [Kleisli category](https://ncatlab.org/nlab/show/Kleisli+category) consists of
relations over the [semiring](https://en.wikipedia.org/wiki/Semiring) [@hofmann2014monoidal] and
composes them by [matrix product](../../guides/monadic.md#fuzzy-powerset-monad).
`KleisliCategory` exposes this composition for a monad.

::: quivers.monadic.monads
