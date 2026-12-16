# Parameter Parts

A draw step passes its arguments to an inline family either packed into one input tensor, by
[`stack_parameters`][quivers.continuous.parameter_parts.stack_parameters], or as separate
parameters. A morphism that declares
[`PartsDensity`][quivers.continuous.parameter_parts.PartsDensity] is scored at the separate
parameters on the reference machine and in the compiled runtime alike.

::: quivers.continuous.parameter_parts
