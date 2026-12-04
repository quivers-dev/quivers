# Exact numbers

The reference machine's exact
[number domain](../qiec/numbers.md#quivers.qiec.numbers.NumberDomain) represents its reals with
[`RationalTensor`](#quivers.core.exact.RationalTensor). It evaluates operations that
are closed on the rationals exactly. An operation outside that closure raises
[`InexactOperation`](#quivers.core.exact.InexactOperation).

::: quivers.core.exact
