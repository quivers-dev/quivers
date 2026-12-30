# Literal Precision

A numeric literal in a program is an exact double-precision number. A run fixes a working
precision, the promotion of its input's floating dtype with those of all the values given to
it: observations, values given for draws, and host data, with the tensors inside records and
lists. A Python number
inside a record has no precision of its own, as a literal has none, and is read at the
working precision. The weights of an observation do not count: they multiply
its log density and enter no computation of the program. In arithmetic, a literal beside a
floating value takes the dtype of that value: `0.1 * x` has the dtype of `x`. A literal that
has no such value beside it, as in `0.5 * 0.3`, or that is an argument of a function or an item of a list, takes
the working precision, and so does an integer read as a real. The reference machine and the
compiled runtime set the precision with
[`literal_precision`][quivers.continuous.literal_precision.literal_precision] while they
compute a binding. A literal parameter of a draw or an observation is built at the promotion
of the dtypes of that draw's own input and value.

::: quivers.continuous.literal_precision

::: quivers.continuous.literal_precision.literal_precision
