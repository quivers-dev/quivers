# Sequence functions

A `[role=function]` morphism can use `param_source=self_attention` or
`param_source=positions(N)` to act
[on a whole sequence](../../reference/qvr/probabilistic-programs.md#sequence-functions). The
compiler elaborates such a morphism to a core comprehension over the sequence's open extent.
[`SequenceFunction`][quivers.continuous.deterministic.SequenceFunction] is its runtime form.

!!! note "Internal module"
    This module is an implementation detail of the compiler and its
    tooling. Its `__all__` is empty, so none of the names below are
    part of the public API, and they may change without notice.

::: quivers.dsl.sequence_functions
