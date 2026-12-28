"""A program's input taken apart into its named parameters.

Packing the position of a finite factor beside real coordinates gives it their
floating dtype, so taking the factors apart also recovers the position. A
caller's number becomes an element of a finite domain here, on every runtime of
a program, and one that is no position is refused.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from quivers._positions import demand, depends_on_position
from quivers.continuous._components import component_widths, components_of
from quivers.continuous.spaces import ContinuousSpace
from quivers.core.objects import SetObject
from quivers.qiec.host_values import HostValueError, outside_extent
from quivers.qiec.kinds import NAT
from quivers.qiec.types import IndexLiteral, fin_type, render_static


def split_components(
    x: torch.Tensor,
    space: SetObject | ContinuousSpace,
    names: Sequence[str],
    program: str,
    refusal: Callable[[str, HostValueError], Exception],
) -> tuple[torch.Tensor, ...]:
    """Take a program's input apart into its named parameters.

    Parameters
    ----------
    x : torch.Tensor
        The input, with the factors of a product side by side on its last
        axis. The input of a single factor is its value.
    space : SetObject or ContinuousSpace
        The program's domain.
    names : Sequence[str]
        The parameters, one per factor.
    program : str
        What a refusal calls the program.
    refusal : Callable[[str, HostValueError], Exception]
        The error to raise for a parameter's entry that is no position of its
        finite factor.

    Returns
    -------
    tuple[torch.Tensor, ...]
        Each factor's coordinates, those of a finite factor as integers.

    Raises
    ------
    ValueError
        If the input's width is not the product's, or the parameters are not
        one per factor.
    Exception
        ``refusal``'s error, if a finite factor's coordinate is none of its
        positions.
    """
    factors = components_of(space)
    widths = component_widths(space)
    if len(names) != len(widths) or (len(widths) > 1 and x.shape[-1] != sum(widths)):
        raise ValueError(
            f"{program} expects {len(names)} domain factors "
            f"of widths {widths}, got input shape {tuple(x.shape)}"
        )
    parts = (x,) if len(widths) == 1 else torch.split(x, widths, dim=-1)
    return tuple(
        part
        if isinstance(factor, ContinuousSpace)
        else _positions(part, factor, name, refusal)
        for name, part, factor in zip(names, parts, factors, strict=True)
    )


def check_components(
    x: torch.Tensor,
    space: SetObject | ContinuousSpace,
    names: Sequence[str],
    program: str,
    refusal: Callable[[str, HostValueError], Exception],
) -> None:
    """Refuse an input whose finite factors hold no positions.

    A call checks its whole input with this before its runs are evaluated at
    once, when a refusal can still name the run and the value.

    Parameters
    ----------
    x : torch.Tensor
        The input, as `split_components` takes it.
    space : SetObject or ContinuousSpace
        The program's domain.
    names : Sequence[str]
        The parameters, one per factor.
    program : str
        What a refusal calls the program.
    refusal : Callable[[str, HostValueError], Exception]
        The error to raise for a parameter's entry that is no position of its
        finite factor.

    Raises
    ------
    ValueError
        If the input's width is not the product's, or the parameters are not
        one per factor.
    Exception
        ``refusal``'s error, if a finite factor's coordinate is none of its
        positions.
    """
    if not all(isinstance(factor, ContinuousSpace) for factor in components_of(space)):
        split_components(x, space, names, program, refusal)


def _positions(
    part: torch.Tensor,
    factor: SetObject,
    name: str,
    refusal: Callable[[str, HostValueError], Exception],
) -> torch.Tensor:
    """Read a coordinate as positions in a finite factor.

    Parameters
    ----------
    part : torch.Tensor
        The coordinate, of any real dtype.
    factor : SetObject
        The finite factor.
    name : str
        The parameter it is read for.
    refusal : Callable[[str, HostValueError], Exception]
        The error to raise for a parameter's entry that is no position.

    Returns
    -------
    torch.Tensor
        The positions, as integers.

    Raises
    ------
    Exception
        ``refusal``'s error, if an entry is no integer or no position of the
        factor.
    """
    path, size = f"${name}", int(factor.size)
    positions = part.to(torch.int64) if part.is_floating_point() else part
    if positions is not part:
        integral = positions.to(part.dtype) == part
        demand(
            integral,
            lambda: refusal(
                name,
                HostValueError(
                    path,
                    render_static(fin_type(IndexLiteral(value=size, sort=NAT))),
                    f"{_first_failing(part, integral)} is not an integer",
                ),
            ),
        )
    inside = (positions >= 0) & (positions < size)
    demand(
        inside,
        lambda: refusal(
            name, outside_extent(path, _first_failing(positions, inside), size)
        ),
    )
    return positions


def _first_failing(values: torch.Tensor, valid: torch.Tensor) -> str:
    """The first value that fails a check, as a refusal shows it.

    Parameters
    ----------
    values : torch.Tensor
        The values.
    valid : torch.Tensor
        Whether each passes.

    Returns
    -------
    str
        The value, and the run it is the input of when there are several;
        ``an entry`` when many positions are evaluated at once, whose values
        no host reading sees.
    """
    if depends_on_position(valid):
        return "an entry"
    index = tuple((~valid).nonzero()[0].tolist())
    value = str(values[index].item())
    if index and values.shape[0] > 1:
        return f"{value}, the input of run {index[0]},"
    return value


__all__ = ["check_components", "split_components"]
