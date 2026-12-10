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

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.core.relations.engine.arcweight_backend import arcweight_module
from quivers.core.relations.engine.backend import CompileOptions
from quivers.core.relations.engine.evaluate import ClosureOptions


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


def recipe_backend(options: EngineOptions) -> str:
    """The structural backend that compiles a recipe plan under the options.

    Parameters
    ----------
    options : EngineOptions
        The engine switches.

    Returns
    -------
    str
        ``"arcweight"`` or ``"numpy"``: the backend named by the options,
        and for ``"auto"``, ArcWeight when the package is installed.

    Raises
    ------
    ValueError
        If the options name an unknown backend.
    """
    backend = options.backend
    if backend == "auto":
        return "arcweight" if arcweight_module() is not None else "numpy"
    if backend not in ("arcweight", "numpy"):
        raise ValueError(f"unknown structural backend {backend!r}")
    return backend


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


__all__ = ["EngineOptions", "current_options", "engine_options", "recipe_backend"]


def arcweight_closure(options: EngineOptions) -> tuple[tuple[str, float | int], ...]:
    """The closure settings ArcWeight's evaluators take under the switches.

    Always the call's exact-solve order, iteration bound and tolerance, so
    ArcWeight solves a cyclic component to the same bound as the PyTorch
    evaluator (by default 1e-13 relative change within 100,000 sweeps,
    stricter than ArcWeight's own 1e-12 and 10,000, at no measured cost on
    the lexicon normalizer); the settings also key every cached ArcWeight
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
    closure = options.closure
    settings = (
        ("exact_threshold", closure.exact_order),
        ("max_iterations", closure.iterations),
        ("tolerance", closure.tolerance),
    )
    return settings
