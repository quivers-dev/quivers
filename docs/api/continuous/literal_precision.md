# Literal Precision

A numeric literal in a program is an exact double-precision number. A run fixes a working
precision, the promotion of its input's floating dtype with those of all the values given to
it: observations, values given for draws, and host data. A literal, or an integer read as a
real, takes that precision wherever a `let` binding, a score step or a called computation
builds it. In an operation on arrays it counts towards the dtype of the result as every other
operand does. The reference machine and the compiled runtime set the precision with
[`literal_precision`][quivers.continuous.literal_precision.literal_precision] while they
compute a binding. A literal parameter of a draw or an observation is built at the promotion
of the dtypes of that draw's own input and value.

::: quivers.continuous.literal_precision

::: quivers.continuous.literal_precision.literal_precision
