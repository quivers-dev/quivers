# Typeclass Laws

Use `check_functor_laws` and `check_monad_laws` to test the
[identity and associativity laws](../../guides/monadic.md#monads) on chosen objects
[@moggi1991notions; @wadler1992essence]. The check establishes agreement on the values it tests.
The law itself quantifies over the whole domain of the implementation.

::: quivers.monadic.laws
