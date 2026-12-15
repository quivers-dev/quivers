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
import math
from typing import cast

import torch

from quivers._positions import map_positions
from quivers.experiments._nulls import INDEX_LOCAL, UNIFORM_LOCAL, PlannedNull
from quivers.experiments.errors import ExperimentError
from quivers.inference.pathfinder import stream
from quivers.qiec.axis_data import AxisDataError, ModuleDeclarations, align_value
from quivers.qiec.entries import HostValue, aligned_arguments
from quivers.qiec.execution import run_named
from quivers.qiec.host_values import HostValueError, typed_host_value
from quivers.qiec.module import QiecModule, declaration_registry
from quivers.qiec.numbers import NumberDomain, machine_value
from quivers.qiec.serialization import JsonValue

_TIE_EPSILONS = 100.0
"""Machine epsilons of relative tolerance in each comparison with ``t``."""


def _refuse(item: PlannedNull, message: str) -> ExperimentError:
    return ExperimentError(
        "experiment-null",
        f"null {item.source.name}: {message}",
        line=item.source.line,
        column=item.source.col,
    )


def _arguments(
    module: QiecModule,
    entry: str,
    values: Mapping[str, HostValue],
    extra: Mapping[str, HostValue],
) -> tuple[HostValue, ...]:
    """A null computation's arguments, aligned to its parameters.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    entry : str
        The computation.
    values : Mapping[str, HostValue]
        The experiment's values.
    extra : Mapping[str, HostValue]
        The element index or uniform variates, by parameter name.

    Returns
    -------
    tuple[HostValue, ...]
        The arguments in parameter order, aligned to their types.
    """
    computation = next(item for item in module.computations if item.name == entry)
    given = {**values, **extra}
    return aligned_arguments(
        module,
        entry,
        tuple(given[parameter.name] for parameter in computation.parameters),
    )


def _machine_values(
    module: QiecModule,
    entry: str,
    values: Mapping[str, HostValue],
    item: PlannedNull,
) -> dict[str, HostValue]:
    """A computation's fixed arguments, read once into machine form.

    Every element of the group is evaluated with the same data; reading it
    once into tensors, aligned to its parameters' axes, leaves each run to
    check a tensor's dtype instead of every entry of nested host sequences.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    entry : str
        The exact or random computation.
    values : Mapping[str, HostValue]
        The experiment's values.
    item : PlannedNull
        The null, for diagnostics.

    Returns
    -------
    dict[str, HostValue]
        ``values`` with each of the computation's parameters aligned to its
        axes and in machine form, to be passed by position without being
        aligned again.

    Raises
    ------
    ExperimentError
        If a value does not inhabit its parameter's type.
    """
    computation = next(each for each in module.computations if each.name == entry)
    declarations = ModuleDeclarations(module)
    registry = declaration_registry(module)
    domain = NumberDomain()
    held = dict(values)
    for parameter in computation.parameters:
        if parameter.name not in values:
            continue
        try:
            aligned = align_value(
                values[parameter.name],
                parameter.type,
                declarations,
                name=parameter.name,
            )
            read = typed_host_value(
                registry, parameter.type, aligned, f"${parameter.name}", domain
            )
        except (AxisDataError, HostValueError) as error:
            raise _refuse(
                item, f"{parameter.name} does not inhabit its type: {error}"
            ) from error
        held[parameter.name] = cast(
            HostValue, machine_value(parameter.type, read, domain)
        )
    return held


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
    values: Mapping[str, HostValue],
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
    values : Mapping[str, HostValue]
        The experiment's values.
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

    held = _machine_values(module, entry, values, item)
    computation = next(each for each in module.computations if each.name == entry)

    def at(position: torch.Tensor) -> torch.Tensor:
        """The statistic at one position.

        Parameters
        ----------
        position : torch.Tensor
            An element index or a vector of variates.

        Returns
        -------
        torch.Tensor
            The statistic, float64.
        """
        given = {**held, name: position}
        arguments = tuple(given[parameter.name] for parameter in computation.parameters)
        return _real(run_named(module, entry, arguments, record_trace=False).value)

    parts: list[torch.Tensor] = []
    for start in range(0, int(positions.shape[0]), chunk):
        evaluated = map_positions(at, positions[start : start + chunk])
        if not bool(evaluated.accepted.all()):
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
    size = float(
        _real(
            run_named(
                module,
                item.size,
                _arguments(module, item.size, values, {}),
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
            _arguments(module, item.observed, values, {}),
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
            values,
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
            module, item.random, values, UNIFORM_LOCAL, uniforms, chunk, item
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
