# Algebras

When two weighted relations compose, an `Algebra` [determines how their weights combine](../../getting-started/concepts.md#3-an-algebra-chooses-how-weights-combine).
The product $\otimes$ combines weights along a path, and the reduction $\oplus$ combines
alternative paths. Multiplication followed by summation gives the ordinary matrix product.
Addition followed by minimum gives shortest-path costs.

The built-in operations come from [semirings](https://en.wikipedia.org/wiki/Semiring)
[@goodman1999semiring; @mohri2002semiring], [t-norms and their t-conorms](https://en.wikipedia.org/wiki/T-norm)
[@klement2000triangular], or a product with capped sum. Associativity of composition
requires an associative $\otimes$ that distributes over $\oplus$ [@kelly1982basic].
`Semiring` records the semiring laws, and `IdempotentSemiring` adds idempotence of
$\oplus$. With the default product t-norm and noisy-OR reduction, distributivity fails,
so regrouping a composition can change its value.

::: quivers.core.algebras
    options:
      filters:
        - "!^_"
        - "!^[A-Z][A-Z0-9_]*$"

The algebra singletons, such as `PRODUCT_FUZZY`, are documented on the
[core overview](objects.md#package-constants).
