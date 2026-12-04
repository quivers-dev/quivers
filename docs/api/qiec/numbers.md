# Numbers

The [reference machine](../../developer/qiec.md#reference-evaluator) represents numbers as tensors.
A [`NumberDomain`](#quivers.qiec.numbers.NumberDomain) fixes the real dtype and device for a run.
[`machine_value`](#quivers.qiec.numbers.machine_value) converts an incoming host value, and
[`host_value`](#quivers.qiec.numbers.host_value) recovers plain Python data at the boundary.

::: quivers.qiec.numbers
