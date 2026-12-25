"""Execution trace for monadic programs.

A `Trace` records every sample site visited during program
execution, capturing the morphism, sampled or observed value, and
log-density at each site. This is the foundation for all inference
algorithms: SVI uses traces to compute the ELBO, and conditioning
operates by clamping trace sites to observed data.

The `trace(program, x, observations)` free function is a thin
wrapper on top of the effect-handler machinery: it pushes a
`quivers.effects.trace_handler.TraceHandler` onto the active
handler stack, runs the program forward once by its own ``rsample``
(a compiled program on its kernel encoding, a checked program on its
checked computation), and returns the accumulated `Trace`. Any other handlers active in
the enclosing scope compose with `TraceHandler` in the standard
outer-to-inner order.

The `SampleSite` and `Trace` data types are defined in
`quivers.effects.trace_types` and re-exported here.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from quivers.continuous.programs import GivenValue, MonadicProgram
from quivers.effects.interpreter import _cached_kernel, _split_observations
from quivers.effects.program_module import scanned_sites
from quivers.effects.trace_handler import TraceHandler
from quivers.effects.trace_types import SampleSite, Trace
from quivers.qiec.host_values import host_observations
from quivers.qiec.evaluator import UnusedObservationsError


__all__ = ["SampleSite", "Trace", "trace"]


def trace(
    program: MonadicProgram,
    x: torch.Tensor,
    observations: Mapping[str, GivenValue] | None = None,
) -> Trace:
    """Execute a program and record all sample sites.

    A thin wrapper around the handler-aware interpreter: pushes a
    `quivers.effects.trace_handler.TraceHandler` onto the active
    handler stack, runs the program forward once by its own
    ``rsample``, and returns the
    accumulated `Trace` (with ``output`` and ``log_joint`` filled
    in). Any other handlers already on the stack compose with
    trace in the standard outer-to-inner order.

    Parameters
    ----------
    program : MonadicProgram
        The program to trace.
    x : torch.Tensor
        Program input, shape ``(B, ...)``: ``B`` independent runs of
        the program.
    observations : Mapping[str, GivenValue] or None
        Data and clamped values by name. Tensor values may have a leading
        run axis of length ``B``, or be shared across runs. Checked programs
        can accept typed host data, including a finite structured law as
        an argument and one of its points as a site value.

    Returns
    -------
    Trace
        Complete execution trace with densities and joint on the run
        axis. A tensor site lays its value out on that axis. A finite
        structured site holds its typed value directly and requires one run.
    """
    return _trace_run(program, x, observations, TraceHandler())


def _trace_run(
    program: MonadicProgram,
    x: torch.Tensor,
    observations: Mapping[str, GivenValue] | None,
    handler: TraceHandler,
) -> Trace:
    """Record a forward run with the requested trace-handler configuration.

    Parameters
    ----------
    program
        The probabilistic program.
    x
        Input to the run.
    observations
        The program's data and supplied site values.
    handler
        A fresh trace handler.

    Returns
    -------
    Trace
        The completed trace, with the program's output and total score.
    """
    with handler:
        output = program.rsample(x, torch.Size(), observations)
    return handler.trace.with_(
        output=output, log_joint=handler.total_log_joint(x.device)
    )


def _replay_trace(
    program: MonadicProgram,
    x: torch.Tensor,
    observations: Mapping[str, GivenValue],
    latents: Mapping[str, torch.Tensor],
    *,
    retain_occurrences: bool = True,
) -> Trace:
    """Trace a single source run with stacked or individually addressed values.

    Parameters
    ----------
    program
        The probabilistic program whose sites are replayed.
    x
        Input to one execution.
    observations
        Fixed model data and observations.
    latents
        Supplied latent values, including any individual scan occurrences.
        A retained stacked draw can omit the single run axis.
    retain_occurrences
        Keep each occurrence's law and value for likelihood or prediction.

    Returns
    -------
    Trace
        One stacked trace with a separate occurrence map when requested.

    Raises
    ------
    HostValueError
        If the observations are not a mapping keyed by names.
    ValueError
        If a stacked value is given alongside one of its occurrences or
        if an explicitly addressed occurrence is never reached.
    """
    scanned = scanned_sites(program)
    values: dict[str, GivenValue] = host_observations(observations)
    occurrences = {}
    stacked = {}
    for name, value in latents.items():
        label, separator, position = name.rpartition("@")
        if separator and position.isdigit() and label in scanned:
            if label in latents or label in observations:
                raise ValueError(
                    f"give either a stacked value for {label!r} or its "
                    f"occurrences, such as {name!r}"
                )
            occurrences[name] = value
        elif name in scanned:
            stacked[name] = value
        else:
            values[name] = value
    if stacked:
        _, _, data = _split_observations(program, values)
        kernel = _cached_kernel(program, tuple(sorted(data)))
        for label, value in stacked.items():
            rank = kernel.scan_depths[label] + len(kernel.site_events[label])
            values[label] = value.unsqueeze(0) if value.ndim == rank else value
    handler = TraceHandler(
        occurrence_values=occurrences, retain_occurrences=retain_occurrences
    )
    try:
        return _trace_run(program, x, values, handler)
    except UnusedObservationsError as error:
        if not occurrences:
            raise
        labels = ", ".join(repr(name) for name in error.names)
        raise ValueError(
            f"the trace never reached the supplied sites {labels}"
        ) from error
