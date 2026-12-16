"""Resampling null distributions of an experiment's statistics.

A ``null`` clause names a statistic :math:`T` of the experiment's values
and of an element :math:`g` of a finite group :math:`G` acting on them, and
the group (`quivers.experiments._nulls`). Under the null hypothesis that the
data's distribution is invariant under :math:`G`, the observed statistic
:math:`t = T(e)` at the identity is exchangeable with :math:`T(g)` over
:math:`g \\in G`, which gives an exact test
([Hemerik and Goeman (2018)](https://doi.org/10.1007/s11749-017-0571-1)).

When :math:`|G|` is at most the clause's ``draws``, every element is
enumerated and

.. math::

    p = \\frac{1}{|G|} \\sum_{g \\in G} \\mathbf{1}[T(g) \\ge t],

which counts the identity. Otherwise ``draws`` elements
:math:`g_1, \\dots, g_N` are drawn uniformly, by ``random`` applied to
seeded uniform variates, and

.. math::

    p = \\frac{1 + \\sum_{i=1}^{N} \\mathbf{1}[T(g_i) \\ge t]}{1 + N},

which is valid at every :math:`N`
([Phipson and Smyth (2010)](https://doi.org/10.2202/1544-6115.1585)). A
statistic with several entries gets each entry's p-value and the
max-statistic family-wise p-value of each entry, which compares the entry
with the null distribution of the largest entry
([Westfall and Young (1993)](https://isbnsearch.org/isbn/9780471557616);
[Nichols and Holmes (2002)](https://doi.org/10.1002/hbm.1058)):

.. math::

    p^{\\mathrm{FWE}}_v = \\frac{1}{|G|} \\sum_{g \\in G}
        \\mathbf{1}\\bigl[\\max_w T_w(g) \\ge t_v\\bigr]

(and the Monte Carlo form above). Comparisons tolerate a relative error of
``100`` machine epsilons in :math:`t`, as SciPy's permutation test does, so
an element that ties the observed value in exact arithmetic counts. With
``tail = "less"`` the statistic is negated, so small values are extreme.

Each vectorized pass evaluates the statistic at ``chunk`` elements through
the reference machine; the uniform variates of every draw are generated
before the first pass, so the chunk size does not change the result.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
import math
from typing import cast

import torch

from quivers._positions import map_positions
from quivers.experiments._cluster_t import fused_cluster_null
from quivers.experiments._nulls import INDEX_LOCAL, UNIFORM_LOCAL, PlannedNull
from quivers.experiments.errors import ExperimentError
from quivers.inference.pathfinder import stream
from quivers.qiec.axis_data import AxisDataError, ModuleDeclarations, align_value
from quivers.qiec.entries import HostValue
from quivers.qiec.execution import run_named
from quivers.qiec.host_values import HostValueError, typed_host_value
from quivers.qiec.module import QiecModule, declaration_registry
from quivers.qiec.numbers import NumberDomain, machine_value
from quivers.qiec.serialization import JsonValue
from quivers.qiec.types import TypeExpr

_TIE_EPSILONS = 100.0
"""Machine epsilons of relative tolerance in each comparison with ``t``."""


def _refuse(item: PlannedNull, message: str) -> ExperimentError:
    """Diagnose an invalid null at its authored location.

    Parameters
    ----------
    item : PlannedNull
        The null whose evaluation failed.
    message : str
        The reason for the refusal.

    Returns
    -------
    ExperimentError
        The diagnostic with the source location of the null.
    """
    return ExperimentError(
        "experiment-null",
        f"null {item.source.name}: {message}",
        line=item.source.line,
        column=item.source.col,
    )


class _Reader:
    """The experiment's values, read into machine form once per type.

    Every element of the group is evaluated with the same data; reading it
    once into tensors, aligned to its parameter's axes, leaves each run to
    check a tensor's dtype instead of every entry of nested host sequences.
    A value is read once for each parameter type it is passed at, so the
    null's computations share the reading wherever their types agree.

    Parameters
    ----------
    module : QiecModule
        The checked module holding the null's computations.
    values : Mapping[str, HostValue]
        The experiment's values.
    item : PlannedNull
        The null, for diagnostics.
    """

    def __init__(
        self,
        module: QiecModule,
        values: Mapping[str, HostValue],
        item: PlannedNull,
    ) -> None:
        self._module = module
        self._values = values
        self._item = item
        self._declarations = ModuleDeclarations(module)
        self._registry = declaration_registry(module)
        self._domain = NumberDomain()
        self._read: dict[str, list[tuple[TypeExpr, HostValue]]] = {}

    def _value(self, name: str, type_: TypeExpr) -> HostValue:
        """One value, aligned to a type's axes and read at it.

        Parameters
        ----------
        name : str
            The value's name.
        type_ : TypeExpr
            The parameter type it is passed at.

        Returns
        -------
        HostValue
            The value in machine form.

        Raises
        ------
        ExperimentError
            If the value does not inhabit the type.
        """
        readings = self._read.setdefault(name, [])
        for held_type, held in readings:
            if held_type == type_:
                return held
        try:
            aligned = align_value(
                self._values[name], type_, self._declarations, name=name
            )
            read = typed_host_value(
                self._registry, type_, aligned, f"${name}", self._domain
            )
        except (AxisDataError, HostValueError) as error:
            raise _refuse(
                self._item, f"{name} does not inhabit its type: {error}"
            ) from error
        held = cast(HostValue, machine_value(type_, read, self._domain))
        readings.append((type_, held))
        return held

    def arguments(
        self, entry: str, extra: Mapping[str, HostValue]
    ) -> tuple[HostValue, ...]:
        """A null computation's arguments, in parameter order.

        Parameters
        ----------
        entry : str
            The computation.
        extra : Mapping[str, HostValue]
            The element index or uniform variates, by parameter name,
            passed as given.

        Returns
        -------
        tuple[HostValue, ...]
            The arguments, the experiment's values in machine form.
        """
        computation = next(
            each for each in self._module.computations if each.name == entry
        )
        return tuple(
            extra[parameter.name]
            if parameter.name in extra
            else self._value(parameter.name, parameter.type)
            for parameter in computation.parameters
        )


def _real(value: object) -> torch.Tensor:
    """A statistic's value as a float64 tensor.

    Parameters
    ----------
    value : object
        The reference machine's value.

    Returns
    -------
    torch.Tensor
        The value in float64.
    """
    return torch.as_tensor(value).to(torch.float64)


def _batched(
    module: QiecModule,
    entry: str,
    reader: _Reader,
    name: str,
    positions: torch.Tensor,
    chunk: int,
    item: PlannedNull,
) -> torch.Tensor:
    """The statistic at many element indices or uniform variates.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    entry : str
        The exact or random computation.
    reader : _Reader
        The experiment's values, read into machine form.
    name : str
        The parameter the positions fill.
    positions : torch.Tensor
        One index or one vector of variates per row.
    chunk : int
        Rows per vectorized pass.
    item : PlannedNull
        The null, for diagnostics.

    Returns
    -------
    torch.Tensor
        The statistic at each row, the row axis leading, float64.

    Raises
    ------
    ExperimentError
        If the statistic refuses an element.
    """
    # the data are read before the mapped evaluation, which then passes
    # the same tensors at every position
    reader.arguments(entry, {name: positions[0]})

    def at(position: torch.Tensor, *, execution: QiecModule = module) -> torch.Tensor:
        """The statistic at one position.

        Parameters
        ----------
        position : torch.Tensor
            An element index or a vector of variates.
        execution : QiecModule
            The module used for this evaluation.

        Returns
        -------
        torch.Tensor
            The statistic, float64.
        """
        arguments = reader.arguments(entry, {name: position})
        return _real(run_named(execution, entry, arguments, record_trace=False).value)

    fused = fused_cluster_null(module, entry)
    evaluate = at if fused is None else partial(at, execution=fused)
    parts: list[torch.Tensor] = []
    for start in range(0, int(positions.shape[0]), chunk):
        tile = positions[start : start + chunk]
        evaluated = map_positions(evaluate, tile)
        accepted = bool(evaluated.accepted.all())
        if fused is not None and (
            not accepted or not bool(torch.isfinite(evaluated.values).all())
        ):
            evaluated = map_positions(at, tile)
            accepted = bool(evaluated.accepted.all())
        if not accepted:
            raise _refuse(
                item, "the statistic refuses an element of the group as a value"
            )
        parts.append(evaluated.values)
    return torch.cat(parts, dim=0)


def _exceed(null: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """How many null values reach each observed value, with the tie tolerance.

    Parameters
    ----------
    null : torch.Tensor
        Null values, the draw axis leading, broadcastable against
        ``observed``.
    observed : torch.Tensor
        Observed values.

    Returns
    -------
    torch.Tensor
        The count of draws at or above each observed value, float64.
    """
    tolerance = _TIE_EPSILONS * torch.finfo(torch.float64).eps * observed.abs()
    return (null >= observed - tolerance).sum(dim=0).to(torch.float64)


def run_null(
    module: QiecModule,
    item: PlannedNull,
    values: Mapping[str, HostValue],
) -> dict[str, JsonValue]:
    """Compute one null clause's resampling distribution and p-values.

    Parameters
    ----------
    module : QiecModule
        The checked module holding the null's computations.
    item : PlannedNull
        The null, with its options.
    values : Mapping[str, HostValue]
        The experiment's values at the point: data, fixed and swept
        values, and let bindings.

    Returns
    -------
    dict[str, JsonValue]
        ``observed`` (the statistic at the identity), ``p`` (each entry's
        p-value), ``p_fwe`` (each entry's max-statistic family-wise
        p-value), ``null_max`` (the largest entry at each element, in the
        order enumerated or drawn), ``null`` with ``keep = "all"`` (every
        entry at each element), ``exact`` (whether the group was
        enumerated), ``elements`` (how many elements were evaluated),
        ``size`` (the group's size, or None when it is not finite in
        float64), and ``tail``.

    Raises
    ------
    ExperimentError
        With code ``experiment-null`` if the group's size is not a
        positive number, or the statistic refuses an element.
    """
    options = item.option_values()
    draws = options["draws"]
    seed = options["seed"]
    chunk = options["chunk"]
    tail = options["tail"]
    keep = options["keep"]
    if not (
        isinstance(draws, int)
        and isinstance(seed, int)
        and isinstance(chunk, int)
        and isinstance(tail, str)
        and isinstance(keep, str)
    ):
        raise _refuse(item, "its options are not checked")
    reader = _Reader(module, values, item)
    size = float(
        _real(
            run_named(
                module,
                item.size,
                reader.arguments(item.size, {}),
                record_trace=False,
            ).value
        )
    )
    if not size >= 1:
        raise _refuse(item, f"the group's size is {size}; a group has an identity")
    observed = _real(
        run_named(
            module,
            item.observed,
            reader.arguments(item.observed, {}),
            record_trace=False,
        ).value
    )
    exact = size <= draws
    if exact:
        if size != math.floor(size):
            raise _refuse(item, f"the group's size {size} is not a whole number")
        null = _batched(
            module,
            item.exact,
            reader,
            INDEX_LOCAL,
            torch.arange(int(size), dtype=torch.int64),
            chunk,
            item,
        )
    else:
        uniforms = torch.rand(
            draws, item.dimension, generator=stream(seed, 0), dtype=torch.float64
        )
        null = _batched(
            module, item.random, reader, UNIFORM_LOCAL, uniforms, chunk, item
        )
    sign = 1.0 if tail == "greater" else -1.0
    extreme, signed_null = sign * observed, sign * null
    count = int(signed_null.shape[0])
    maxima = signed_null.reshape(count, -1).amax(dim=1)
    flat = extreme.reshape(-1)
    reach = _exceed(signed_null, extreme)
    reach_max = _exceed(maxima.unsqueeze(1), flat.unsqueeze(0)).reshape(extreme.shape)
    if exact:
        p, p_fwe = reach / count, reach_max / count
    else:
        p, p_fwe = (1.0 + reach) / (1.0 + count), (1.0 + reach_max) / (1.0 + count)
    result: dict[str, JsonValue] = {
        "observed": observed.tolist(),
        "p": p.tolist(),
        "p_fwe": p_fwe.tolist(),
        "null_max": (sign * maxima).tolist(),
        "exact": exact,
        "elements": count,
        "size": size if math.isfinite(size) else None,
        "tail": tail,
    }
    if keep == "all":
        result["null"] = null.tolist()
    return result


__all__ = ["run_null"]
