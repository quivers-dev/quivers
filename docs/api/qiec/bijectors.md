# Bijectors

A [pushforward](https://en.wikipedia.org/wiki/Pushforward_measure)
`Transformed(base=L, transforms=B)` maps the values of a law through a
bijection or a chain of them. The checker reads what a program may write
from a bijector's `BijectorContract`: its parameters with their
constraints and ranks, the supports of its domain and codomain, and the
rank of the event it maps jointly. A `Bijection[Real](domain, codomain)`
value records the shapes a construction takes and returns.

A Python [`Bijector`][quivers.continuous.bijectors.Bijector] subclass that
declares a contract is registered under the contract's name when its class
is defined. Its constructor's keyword arguments are the contract's
parameters, and its `codomain_shape` is the shape rule the checker applies.
The reference machine holds a construction as a `HostBijector` and runs
the registered implementation in double precision at each plate position.

::: quivers.qiec.bijectors

::: quivers.qiec.host_bijectors
