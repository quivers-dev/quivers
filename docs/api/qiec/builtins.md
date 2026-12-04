# Builtins

The prelude declares the [built-in effect interfaces](../../reference/qvr/effects-and-handlers.md#prelude-interfaces)
of the Quivers Indexed Effect Core ([QIEC](index.md)) and defines their reference handlers.
A `Random` request, for instance, fixes the distribution while the
[installed handler](../../tutorials/qvr/10-effects-and-handlers.md#2-write-an-authored-handler)
determines the value that resumes the computation. The other interfaces are `Score`, `State`,
`Abort`, `Choose`, `Weight`, `Compute`, and `Param`.

::: quivers.qiec.builtins
