# Terms

A value can pass directly to another term. A computation must be sequenced to obtain its result
and may [request effects](../../semantics/typing.md#6-computations-and-rows)
[@moggi1991notions]. The [core term classes](../../reference/qvr/computations.md#pure-and-effectful-binding)
distinguish these cases and represent the continuation that receives an operation's answer.

`LogMass(sampleable, origin, batch=())` is the structural total-mass
query, with scalar `LogWeight` result by default. A nonempty `batch`
retains the construction's declared batch axes and returns one log
weight per batch entry. `LogDensity` evaluates the same raw sampleable
value at an outcome. Both terms preserve their source origins through
substitution and serialization; neither introduces a scoring effect.

::: quivers.qiec.terms
