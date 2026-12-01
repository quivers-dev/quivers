# Exact numbers

An exact [number domain](../qiec/numbers.md#quivers.qiec.numbers.NumberDomain) carries the reference
machine's reals as [`RationalTensor`](#quivers.core.exact.RationalTensor) values: tensors of exact
rationals, under which every operation the rationals are closed under is computed exactly and every
other is refused with [`InexactOperation`](#quivers.core.exact.InexactOperation).

::: quivers.core.exact
