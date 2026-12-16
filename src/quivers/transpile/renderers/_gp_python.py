"""The squared-exponential covariance on the Python targets.

A Gaussian-process covariance argument
([`IRArgKernel`][quivers.transpile.ir.IRArgKernel]) renders on every
Python target as one tensor expression over the input locations
``x``, reshaped to ``(points, features)``:

``amplitude ** 2 * exp(-0.5 * sum((x[:, None, :] - x[None, :, :]) ** 2, -1)
/ length_scale ** 2) + jitter * eye(points)``

The targets differ only in the array library that spells each
operation, which [`ArrayLibrary`][quivers.transpile.renderers._gp_python.ArrayLibrary]
records.
"""

from __future__ import annotations

from collections.abc import Callable

import didactic.api as dx

from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile.ir import IRArg, IRArgKernel
from quivers.transpile.renderers._python_helpers import (
    PyCtx,
    attribute,
    call,
    float_literal,
    number_literal,
    python_binary_op,
    python_paren,
    python_unary_minus,
    shape_tuple,
)

#: The kernels the expression below spells.
RENDERED_KERNELS: frozenset[str] = frozenset({"rbf"})


class ArrayLibrary(dx.Model):
    """The array functions one Python target spells a covariance with.

    Parameters
    ----------
    convert : tuple[str, ...]
        The dotted path of the function that reads the inputs as an
        array of the library.
    convert_extra : tuple[str, ...] | None
        The dotted path of a second positional argument to `convert`
        (a dtype), or ``None``.
    reshape : tuple[str, ...]
        The dotted path of ``reshape(array, shape)``.
    total : tuple[str, ...]
        The dotted path of the sum reduction.
    axis_keyword : str
        The keyword the sum reduction names its axis by.
    exp : tuple[str, ...]
        The dotted path of the exponential.
    eye : tuple[str, ...]
        The dotted path of the identity-matrix constructor.
    """

    convert: tuple[str, ...]
    convert_extra: tuple[str, ...] | None = None
    reshape: tuple[str, ...]
    total: tuple[str, ...]
    axis_keyword: str
    exp: tuple[str, ...]
    eye: tuple[str, ...]


def _locations(
    py: PyCtx,
    library: ArrayLibrary,
    kernel: IRArgKernel,
    render: Callable[[IRArg], str],
    shape: tuple[int, ...],
) -> str:
    """The input locations read as an array of `shape`.

    Parameters
    ----------
    py : PyCtx
        The Python schema context.
    library : ArrayLibrary
        The target's array functions.
    kernel : IRArgKernel
        The covariance argument.
    render : Callable[[IRArg], str]
        The target's argument renderer.
    shape : tuple[int, ...]
        The shape to read the locations as.

    Returns
    -------
    str
        The expression vertex.
    """
    converted = call(
        py,
        attribute(py, library.convert),
        positional=(
            render(kernel.inputs),
            *(
                ()
                if library.convert_extra is None
                else (attribute(py, library.convert_extra),)
            ),
        ),
    )
    return call(
        py,
        attribute(py, library.reshape),
        positional=(converted, shape_tuple(py, shape)),
    )


def _square(py: PyCtx, operand: str) -> str:
    """``(operand) ** 2``.

    Parameters
    ----------
    py : PyCtx
        The Python schema context.
    operand : str
        The expression vertex squared.

    Returns
    -------
    str
        The expression vertex.
    """
    return python_binary_op(py, "**", python_paren(py, operand), number_literal(py, 2))


def rbf_covariance(
    py: PyCtx,
    library: ArrayLibrary,
    kernel: IRArgKernel,
    render: Callable[[IRArg], str],
    backend: str,
) -> str:
    """The covariance expression of a kernel argument.

    Parameters
    ----------
    py : PyCtx
        The Python schema context.
    library : ArrayLibrary
        The target's array functions.
    kernel : IRArgKernel
        The covariance argument.
    render : Callable[[IRArg], str]
        The target's argument renderer, which renders the length
        scale, the amplitude and the inputs.
    backend : str
        The backend key refusals are reported under.

    Returns
    -------
    str
        The expression vertex of the ``points x points`` covariance.

    Raises
    ------
    UnsupportedConstruct
        If the kernel is not one the expression spells.
    """
    if kernel.kernel not in RENDERED_KERNELS:
        raise UnsupportedConstruct(backend, [f"arg:kernel:{kernel.kernel}"])
    points, features = kernel.grid_size, kernel.features
    difference = python_binary_op(
        py,
        "-",
        _locations(py, library, kernel, render, (points, 1, features)),
        _locations(py, library, kernel, render, (1, points, features)),
    )
    squared_distance = call(
        py,
        attribute(py, library.total),
        positional=(_square(py, difference),),
        keyword=(
            (library.axis_keyword, python_unary_minus(py, number_literal(py, 1))),
        ),
    )
    exponent = python_binary_op(
        py,
        "/",
        python_binary_op(
            py, "*", python_unary_minus(py, float_literal(py, 0.5)), squared_distance
        ),
        python_paren(py, _square(py, render(kernel.length_scale))),
    )
    correlation = call(py, attribute(py, library.exp), positional=(exponent,))
    scaled = python_binary_op(
        py, "*", python_paren(py, _square(py, render(kernel.amplitude))), correlation
    )
    jitter = python_binary_op(
        py,
        "*",
        float_literal(py, kernel.jitter),
        call(
            py,
            attribute(py, library.eye),
            positional=(number_literal(py, points),),
        ),
    )
    return python_paren(py, python_binary_op(py, "+", scaled, jitter))


__all__ = ["ArrayLibrary", "RENDERED_KERNELS", "rbf_covariance"]
