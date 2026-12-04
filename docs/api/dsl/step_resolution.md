# Step resolution

When a [program step](../../reference/qvr/probabilistic-programs.md#step-reference) needs a
distribution, its source can name a morphism or call a family inline. The resolver identifies
that distribution and its inputs before
[program elaboration](../../semantics/typing.md#8-program-elaboration) builds the step.

!!! note "Internal module"
    This module is an implementation detail of the compiler and its
    tooling. Its `__all__` is empty, so none of the names below are
    part of the public API, and they may change without notice.

::: quivers.dsl.step_resolution
