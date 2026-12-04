# Stdlib Effect Instances

Which [information accompanies a computation](../../guides/effects.md#stdlib-effect-instances)
depends on the instance. `Maybe` can fail, `Alternative_` records alternatives, and `Reader`
reads a shared input. `State` passes an explicit state and `Writer` accumulates an output.
`Continuation` carries the rest of the computation, while `Identity` carries only the result.
Each instance registers with the abstract base classes for its
[monadic sequencing operations](https://en.wikipedia.org/wiki/Monad_(functional_programming))
[@moggi1991notions; @wadler1992essence].

::: quivers.monadic.instances
