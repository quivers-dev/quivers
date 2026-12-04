# Giry Monad

The [Giry monad](https://ncatlab.org/nlab/show/Giry+monad) maps a space to its
probability distributions [@giry1982categorical]. For finite sets, the corresponding
[distribution monad](https://ncatlab.org/nlab/show/distribution+monad) gives the
[Kleisli category](https://ncatlab.org/nlab/show/Kleisli+category) `FinStoch`.
Its objects are finite sets and its arrows are stochastic matrices [@fritz2020synthetic].

`GiryMonad` uses the identity matrix as unit and matrix multiplication as Kleisli
composition ([the Giry monad and FinStoch](../../guides/stochastic.md#the-giry-monad-and-finstoch)).
Scoring with an unnormalized likelihood calls for measure kernels, since the rows
can have total mass other than one.

::: quivers.stochastic.giry
