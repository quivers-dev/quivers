"""Score and draw laws that read their structure on the host as one recorded call.

A sparse Gaussian field assembles its precision pattern from index data
and factors it with SciPy; a series law groups its batch by the observed
and segment masks with NumPy. A recorded run refuses an operation that
hands tensor data to NumPy, so such a law defers that work to its scoring
and drawing, and those run through [`opaque_call`][quivers._traced.opaque_call]:
the graph holds one call that rebuilds the law from its tensor arguments
and evaluates it afresh on every replay. The law object itself is never
held by the graph, so a replay reads the current parameters.

A sparse matrix argument is split into its pattern, which is structure
held by reference, and its values, which are a replayed tensor.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from quivers._traced import opaque_call
from quivers.continuous.sparse import SparseMatrix, SparsePattern

type LawArgument = Tensor | np.ndarray | SparseMatrix | bool | None
type _FlatArgument = Tensor | np.ndarray | SparsePattern | bool | None

_PATTERN = ".pattern"
_VALUES = ".values"


class HostLaw(Protocol):
    """A law whose scoring and drawing read structure on the host."""

    def _host_log_prob(self, value: Tensor) -> Tensor:
        """Score ``value`` eagerly.

        Parameters
        ----------
        value : torch.Tensor
            Points.

        Returns
        -------
        torch.Tensor
            Log densities.
        """
        ...

    def _host_sample(self, sample_shape: torch.Size) -> Tensor:
        """Draw eagerly.

        Parameters
        ----------
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            Draws.
        """
        ...


type LawFactory = Callable[..., HostLaw]


def _flatten(
    arguments: Mapping[str, LawArgument],
) -> tuple[tuple[str, ...], tuple[_FlatArgument, ...]]:
    """Split sparse matrices into a pattern and a values tensor.

    Parameters
    ----------
    arguments : Mapping[str, LawArgument]
        Constructor arguments by keyword.

    Returns
    -------
    tuple[tuple[str, ...], tuple[_FlatArgument, ...]]
        Names and arguments, a sparse matrix ``m`` under ``name`` appearing
        as ``name.pattern`` and ``name.values``.
    """
    names: list[str] = []
    flat: list[_FlatArgument] = []
    for name, argument in arguments.items():
        if isinstance(argument, SparseMatrix):
            names += [name + _PATTERN, name + _VALUES]
            flat += [argument.pattern, argument.values]
        else:
            names.append(name)
            flat.append(argument)
    return tuple(names), tuple(flat)


def _keywords(
    names: tuple[str, ...], flat: tuple[_FlatArgument, ...]
) -> dict[str, LawArgument]:
    """Join the split sparse matrices back into constructor keywords.

    Parameters
    ----------
    names : tuple[str, ...]
        Names from [`_flatten`][quivers.continuous._host_laws._flatten].
    flat : tuple[_FlatArgument, ...]
        The arguments, tensors as replayed.

    Returns
    -------
    dict[str, LawArgument]
        Constructor keywords.

    Raises
    ------
    TypeError
        If a split sparse matrix lost its pattern or its values tensor.
    """
    keywords: dict[str, LawArgument] = {}
    patterns: dict[str, SparsePattern] = {}
    for name, argument in zip(names, flat, strict=True):
        if name.endswith(_PATTERN):
            if not isinstance(argument, SparsePattern):
                raise TypeError(f"{name} is not a sparse pattern")
            patterns[name.removesuffix(_PATTERN)] = argument
        elif name.endswith(_VALUES):
            base = name.removesuffix(_VALUES)
            if not isinstance(argument, Tensor) or base not in patterns:
                raise TypeError(f"{name} does not follow its sparse pattern")
            keywords[base] = SparseMatrix(pattern=patterns.pop(base), values=argument)
        elif isinstance(argument, SparsePattern):
            raise TypeError(f"{name} is a sparse pattern without values")
        else:
            keywords[name] = argument
    return keywords


def _rebuilt_log_prob(
    factory: LawFactory,
    names: tuple[str, ...],
    value: Tensor,
    *flat: _FlatArgument,
) -> Tensor:
    """Rebuild a law from its arguments and score ``value``.

    Parameters
    ----------
    factory : LawFactory
        The law's class.
    names : tuple[str, ...]
        Argument names.
    value : torch.Tensor
        Points.
    *flat : _FlatArgument
        The arguments.

    Returns
    -------
    torch.Tensor
        Log densities.
    """
    return factory(**_keywords(names, flat))._host_log_prob(value)


def _rebuilt_sample(
    factory: LawFactory,
    names: tuple[str, ...],
    sample_shape: torch.Size,
    *flat: _FlatArgument,
) -> Tensor:
    """Rebuild a law from its arguments and draw from it.

    Parameters
    ----------
    factory : LawFactory
        The law's class.
    names : tuple[str, ...]
        Argument names.
    sample_shape : torch.Size
        Leading sample axes.
    *flat : _FlatArgument
        The arguments.

    Returns
    -------
    torch.Tensor
        Draws.
    """
    return factory(**_keywords(names, flat))._host_sample(sample_shape)


def host_log_prob(
    factory: LawFactory, arguments: Mapping[str, LawArgument], value: Tensor
) -> Tensor:
    """Score through one recorded call that rebuilds the law.

    Parameters
    ----------
    factory : LawFactory
        The law's class.
    arguments : Mapping[str, LawArgument]
        The constructor arguments the law was given.
    value : torch.Tensor
        Points.

    Returns
    -------
    torch.Tensor
        Log densities.
    """
    names, flat = _flatten(arguments)
    return opaque_call(_rebuilt_log_prob, factory, names, value, *flat)


def host_sample(
    factory: LawFactory, arguments: Mapping[str, LawArgument], sample_shape: torch.Size
) -> Tensor:
    """Draw through one recorded call that rebuilds the law.

    Parameters
    ----------
    factory : LawFactory
        The law's class.
    arguments : Mapping[str, LawArgument]
        The constructor arguments the law was given.
    sample_shape : torch.Size
        Leading sample axes.

    Returns
    -------
    torch.Tensor
        Draws.
    """
    names, flat = _flatten(arguments)
    return opaque_call(_rebuilt_sample, factory, names, sample_shape, *flat)


__all__ = ["HostLaw", "LawArgument", "LawFactory", "host_log_prob", "host_sample"]
