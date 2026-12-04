# Monad ↔ Arrow Bridges

`Kleisli` treats functions returning [monadic values](https://ncatlab.org/nlab/show/monad) as
[Kleisli arrows](https://ncatlab.org/nlab/show/Kleisli+category). `ArrowMonad` goes the other
way for an [arrow](https://en.wikipedia.org/wiki/Arrow_(computer_science)) that supports
application [@hughes2000arrows]. With a function arrow it yields the identity monad, and with
`Kleisli(m)` it yields `m`. An unsupported arrow raises `TypeError`. Use `kleisli` and
`arrow_monad` to
[construct the bridges](../../guides/effects.md#bridges-between-the-two-towers). Their laws
depend on the identity and composition laws of the argument
[@moggi1991notions; @wadler1992essence].

::: quivers.monadic.bridges
