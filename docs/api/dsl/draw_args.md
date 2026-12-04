# Draw arguments

To [elaborate](../../semantics/typing.md#8-program-elaboration) a draw, the compiler first
matches the names in the `DrawArg` AST to one complete family parameterization. The adapter
reads the
[distribution call's argument expressions](../../reference/qvr/probabilistic-programs.md#fixed-and-conditional-families)
in that order.

!!! note "Internal module"
    This module is an implementation detail of the compiler and its
    tooling. Its `__all__` is empty, so none of the names below are
    part of the public API, and they may change without notice.

::: quivers.dsl.draw_args
