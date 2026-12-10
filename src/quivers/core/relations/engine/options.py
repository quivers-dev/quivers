"""How the engine's switches select its backends and closure settings.

The switches themselves, `EngineOptions` and `engine_options`, live in
`quivers.core.relations.switches`, which needs no NumPy.
"""

from __future__ import annotations

from quivers.core.relations.engine.arcweight_backend import arcweight_module
from quivers.core.relations.switches import EngineOptions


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


__all__ = ["arcweight_closure", "recipe_backend"]
