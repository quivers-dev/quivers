# `quivers.effects`

An [effect handler](../../guides/effects.md#algebraic-effects-handlers) can interpret a draw by
sampling it, conditioning on an observed value, or replaying a value from a trace
[@plotkin2009handlers; @scibior2018functional; @nguyen2023effect]. Another handler may scale or
mask a score. Each handles the `random`, `score`, or `param` instance of a lexically scoped
[Quivers Indexed Effect Core](../qiec/index.md) (QIEC) computation. Changing
[the scope or order of the handlers](../../tutorials/qvr/10-effects-and-handlers.md#2-write-an-authored-handler)
can therefore change which request reaches the next handler.

::: quivers.effects
