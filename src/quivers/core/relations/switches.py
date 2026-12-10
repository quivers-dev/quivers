"""Internal switches of the relation engine, one per optimization.

Each optimization of the engine can be turned off, so the tests run the
same cases with it on and off and require agreement. The switches are
process-local and scoped with `engine_options`; production code never
changes them. They need no NumPy, so the code that reads them before a
query runs (the checked contract of relation queries, the batching of
traversals) does not load the engine.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel


class CompileOptions(ValueModel):
    """Internal switches of a structural compilation, each compared by the tests.

    Parameters
    ----------
    filter : str
        The composition filter: ``"sequence"`` (default) or ``"match"``.
    lookahead : bool
        Whether composition blocks moves to states that cannot read a
        common next symbol.
    lazy : bool
        Whether a composition is expanded from the observation, or
        materialized before the observation is joined.
    nway : bool
        Whether a chain of compositions is expanded jointly.
    """

    filter: str = "sequence"
    lookahead: bool = True
    lazy: bool = True
    nway: bool = True


class ClosureOptions(ValueModel):
    """How a cyclic component is closed; each choice is compared by the tests.

    Parameters
    ----------
    solver : str
        ``"exact"`` (Floyd-Warshall-Kleene), ``"dense"`` (LU), or
        ``"iterative"``.
    per_component : bool
        Whether each component is closed alone, or the whole plan as one.
    tolerance : float
        The relative tolerance of the iterative solve.
    iterations : int
        The iteration limit of the iterative solve.
    implicit : bool
        Whether the iterative solve is differentiated by an adjoint solve.
    exact_order : int
        The largest component closed by the dense solver; a larger one is
        solved sparsely by iteration with an adjoint derivative.
    """

    solver: str = "exact"
    per_component: bool = True
    tolerance: float = 1e-13
    iterations: int = 100_000
    implicit: bool = True
    exact_order: int = 64


class EngineOptions(ValueModel):
    """Which evaluator serves the generated relation queries, and how.

    Parameters
    ----------
    enabled : bool
        Whether the engine evaluates the queries; off, the fixed-word
        observation graph does.
    wavefront : bool
        Whether a regular lattice is evaluated by anti-diagonal steps
        instead of the general plan.
    closure : ClosureOptions
        How cyclic components are closed.
    compile : CompileOptions
        The structural compilation switches.
    plan_cache : bool
        Whether compiled plans are reused across calls.
    backend : str
        The structural backend: ``"numpy"`` (the reference),
        ``"arcweight"`` (the optional package, required), or ``"auto"``:
        a recipe plan is compiled by ArcWeight when the package is
        installed and by the reference otherwise, and a single machine's
        plan by the reference (its wavefront and limits are defined there).
    fused : bool or None
        Whether a path sum with derivatives is one first-order autograd
        node (`quivers.core.relations.engine.fused`): None applies the
        rule of `use_fused`, False forces the plain differentiable
        evaluation, True forces the fused node.
    kernel : str or None
        Which evaluator computes a recipe plan's path sum and its first
        derivatives: None applies the rule of `RecipeQuery.kernel_for`
        (ArcWeight's plan evaluation when the plan was compiled by
        ArcWeight and the slots are float64 on the CPU), ``"torch"``
        forces the PyTorch evaluator, ``"arcweight"`` requires ArcWeight.
    batch : bool or None
        Whether a batched request is evaluated as one engine call
        (`quivers.core.relations.engine.batch`): None or True, by the
        batch kernels; False, one item at a time through the single-query
        path.
    observed : str or None
        Which of ArcWeight's direct evaluations serves the fully observed
        items of a batch (`quivers.core.relations.engine.batch`): None
        applies the rule of `ObservedKernel.form`, ``"shared"`` one
        expansion of the relation shared by every observation where its
        bound applies, ``"pushed"`` each observation compiled into the
        recipe, ``"plan"`` neither, so each item takes its own plan.
    evaluations : str or None
        How often the caller evaluates the same compiled queries, which
        `ObservedKernel.form` reads for an item beyond the shared form's
        bound: ``"repeated"``, where an item's own plan, compiled once and
        kept, is the cheaper evaluation, or ``"once"``, where compiling
        each observation into the recipe for the call is. None leaves it
        undeclared: an entry point that makes one call, such as
        `BoundModel.trace`, declares ``"once"``, and otherwise the queries
        are read as repeated, as a fit evaluates them at every step and a
        fitted model's quantities at every draw.
    constants : bool
        Whether a leaf of a recipe whose every weight is a constant is
        replaced, in the path sums of the recipe and their derivatives, by
        its trimmed machine, determinized and minimized when it is acyclic
        and the recipe backend is ArcWeight
        (`quivers.core.relations.engine.constants`).
    """

    enabled: bool = True
    wavefront: bool = True
    closure: ClosureOptions = dx.field(
        default=ClosureOptions(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    compile: CompileOptions = dx.field(
        default=CompileOptions(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    plan_cache: bool = True
    backend: str = "auto"
    fused: bool | None = None
    kernel: str | None = None
    batch: bool | None = None
    observed: str | None = None
    evaluations: str | None = None
    constants: bool = True


_CURRENT: ContextVar[EngineOptions] = ContextVar(
    "relation_engine_options", default=EngineOptions()
)


def current_options() -> EngineOptions:
    """The engine options in effect.

    Returns
    -------
    EngineOptions
        The innermost options set by `engine_options`, or the defaults.
    """
    return _CURRENT.get()


@contextmanager
def engine_options(
    **changes: bool | str | ClosureOptions | CompileOptions | None,
) -> Iterator[EngineOptions]:
    """Change engine switches within a block.

    Parameters
    ----------
    **changes : bool or str or ClosureOptions or CompileOptions or None
        Fields of `EngineOptions` to replace.

    Yields
    ------
    EngineOptions
        The options in effect inside the block.

    Raises
    ------
    didactic.ValidationError
        If a change names no field of `EngineOptions` or has the wrong type.
    """
    options = _CURRENT.get().with_(**changes)
    token = _CURRENT.set(options)
    try:
        yield options
    finally:
        _CURRENT.reset(token)


__all__ = [
    "ClosureOptions",
    "CompileOptions",
    "EngineOptions",
    "current_options",
    "engine_options",
]
