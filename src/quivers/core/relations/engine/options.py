"""Internal switches of the relation engine, one per optimization.

Each optimization of the engine can be turned off, so the tests run the
same cases with it on and off and require agreement. The switches are
process-local and scoped with `engine_options`; production code never
changes them.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace

from quivers.core.relations.engine.backend import CompileOptions
from quivers.core.relations.engine.evaluate import ClosureOptions


@dataclass(frozen=True, slots=True)
class EngineOptions:
    """Which evaluator serves the generated relation queries, and how.

    Parameters
    ----------
    enabled : bool
        Whether the engine evaluates the queries; off, the phase 1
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
    """

    enabled: bool = True
    wavefront: bool = True
    closure: ClosureOptions = ClosureOptions()
    compile: CompileOptions = CompileOptions()
    plan_cache: bool = True
    backend: str = "auto"
    fused: bool | None = None
    kernel: str | None = None
    batch: bool | None = None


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
def engine_options(**changes: object) -> Iterator[EngineOptions]:
    """Change engine switches within a block.

    Parameters
    ----------
    **changes : object
        Fields of `EngineOptions` to replace.

    Yields
    ------
    EngineOptions
        The options in effect inside the block.
    """
    options = replace(_CURRENT.get(), **changes)  # type: ignore[arg-type]
    token = _CURRENT.set(options)
    try:
        yield options
    finally:
        _CURRENT.reset(token)


__all__ = ["EngineOptions", "current_options", "engine_options"]


def arcweight_closure(options: EngineOptions) -> tuple[tuple[str, float | int], ...]:
    """The closure settings ArcWeight's evaluators take under the switches.

    Empty when the call left the closure at the engine's defaults, so
    ArcWeight keeps its own; otherwise the call's exact-solve order,
    iteration bound and tolerance, which also key every cached ArcWeight
    evaluator.

    Parameters
    ----------
    options : EngineOptions
        The switches of the call.

    Returns
    -------
    tuple of pairs
        Keyword arguments for ArcWeight's evaluators, as sorted pairs.
    """
    closure, default = options.closure, ClosureOptions()
    settings = (
        ("exact_threshold", closure.exact_order, default.exact_order),
        ("max_iterations", closure.iterations, default.iterations),
        ("tolerance", closure.tolerance, default.tolerance),
    )
    if all(value == fallback for _, value, fallback in settings):
        return ()
    return tuple((name, value) for name, value, _ in settings)
