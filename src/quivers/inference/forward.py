"""Many independent forward runs of a program, made at once.

`forward_runs` runs a program forward ``repeats`` times over an input
of ``B`` rows: ``repeats * B`` independent runs, each drawing every
site the values given do not fix. The runs are one run mapped over
positions (`quivers._positions.map_runs`), so no Python loop visits a
run or a draw. A program whose run compiles to a plan
(`quivers.effects.forward_plan`) runs as that plan's operations,
recorded once per layout and replayed; any other program runs on the
reference machine, mapped the same way.

The runs draw; they do not score. A value given at a site is checked
against its family's support, as the machine's condition handler
checks it, and the first run of a layout checks its draws, but no run
computes a density it does not need. `quivers.inference.trace` is the
call that records every site's density.
"""

from __future__ import annotations

from collections.abc import Mapping

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.continuous.programs import GivenValue, MonadicProgram
from quivers.effects.forward_plan import forward_runs as planned_runs
from quivers.effects.host_layout import untensored_value
from quivers.effects.interpreter import run_repeated
from quivers.effects.trace_handler import TraceHandler


class ForwardRuns(ValueModel):
    """The values of many independent forward runs of a program.

    Parameters
    ----------
    output : torch.Tensor or dict[str, torch.Tensor]
        The program's return value in every run: the single returned
        variable, or the returned variables by label.
    sites : dict[str, torch.Tensor]
        Every sample site's value in every run, by label.
    bindings : dict[str, torch.Tensor]
        Every let binding's value in every run, by name: the bindings a
        trace records as deterministic sites, ``report`` bindings among
        them.
    log_densities : dict[str, torch.Tensor]
        The log density of each given site's value in every run, by
        label, shape ``(runs,)``: the scores the runs compute to check
        the values given against their families' supports.
    run_axes : dict[str, bool]
        Whether one run's value of each site and let binding leads with a
        run axis of length one, which ``sites`` and ``bindings`` hold
        folded into the leading axis.
    runs : int
        The number of runs, ``repeats * B``.

    Notes
    -----
    Every tensor leads with the run axis of length ``runs``, the runs of
    one call of ``B`` rows consecutive along it, ahead of the value one
    run holds; a value whose one run leads with a run axis of length one
    is held without it, as a trace of ``runs`` rows holds it.
    """

    output: torch.Tensor | dict[str, torch.Tensor] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    sites: dict[str, torch.Tensor] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    bindings: dict[str, torch.Tensor] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    log_densities: dict[str, torch.Tensor] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    run_axes: dict[str, bool] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    runs: int


def forward_runs(
    model: MonadicProgram,
    x: torch.Tensor,
    values: Mapping[str, GivenValue] | None = None,
    *,
    repeats: int = 1,
) -> ForwardRuns:
    """Run a program forward many times at once, every run independent.

    Parameters
    ----------
    model : MonadicProgram
        The program.
    x : torch.Tensor
        The input of one call: ``B`` rows, each one run.
    values : Mapping[str, GivenValue] or None
        Values that fix sites and let bindings, and the host data the
        program reads, by name. Each is given one per run of a call,
        along a leading axis of length ``B``, or once for every run to
        share.
    repeats : int
        The number of calls; the runs are ``repeats * B``.

    Returns
    -------
    ForwardRuns
        The output, the site and binding values, and the given sites' log
        densities of every run.

    Raises
    ------
    ValueError
        If ``repeats`` is not positive, the input has no row axis, or a
        value is refused as `quivers.effects.interpreter.run_program`
        refuses it.
    RefusedRunError
        If a value given for a run lies outside its family's support.
    """
    if isinstance(repeats, bool) or repeats < 1:
        raise ValueError(f"repeats must be a positive integer; got {repeats!r}")
    if x.dim() == 0:
        raise ValueError("forward_runs reads one run per row of the input")
    given = dict(values or {})
    runs = repeats * int(x.shape[0])
    tensors = {
        name: value for name, value in given.items() if isinstance(value, torch.Tensor)
    }
    # A plan lays every value out as a tensor; the machine reads any other.
    planned = (
        planned_runs(model, x, tensors, repeats)
        if untensored_value(model, given) is None
        else "a value given has no tensor form"
    )
    if not isinstance(planned, str):
        output, sites, bindings, densities, carried = planned
        return ForwardRuns(
            output=output,
            sites=sites,
            bindings=bindings,
            log_densities=densities,
            run_axes=carried,
            runs=runs,
        )
    with TraceHandler() as handler:
        output = run_repeated(model, x, repeats, given, by_run=True)
    sites: dict[str, torch.Tensor] = {}
    bindings: dict[str, torch.Tensor] = {}
    densities: dict[str, torch.Tensor] = {}
    for name, site in handler.trace.sites.items():
        if not isinstance(site.value, torch.Tensor):
            continue
        if site.is_deterministic:
            # A let binding contributes no score; a score step does.
            if bool((site.log_prob == 0).all()):
                bindings[name] = site.value
            continue
        sites[name] = site.value
        if site.is_observed and name in given:
            densities[name] = site.log_prob
    carried = handler.run_axes
    return ForwardRuns(
        output=output,
        sites=sites,
        bindings=bindings,
        log_densities=densities,
        run_axes={name: carried[name] for name in (*sites, *bindings)},
        runs=runs,
    )


__all__ = ["ForwardRuns", "forward_runs"]
