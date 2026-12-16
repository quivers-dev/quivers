# Literal Precision

A numeric literal in a program is an exact double-precision number. A run fixes a working
precision, the promotion of its input's floating dtype with those of the values given to it,
and the literals a `let` binding builds take that precision when they meet no floating value
of their own. The reference machine and the compiled runtime set it with
[`literal_precision`][quivers.continuous.literal_precision.literal_precision] while they
compute a binding.

::: quivers.continuous.literal_precision

::: quivers.continuous.literal_precision.literal_precision
