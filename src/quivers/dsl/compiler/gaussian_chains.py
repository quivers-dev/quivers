"""The compiled log marginal of a chain whose states carry Gaussian messages.

A chain whose transition family declares
[Gaussian messages][quivers.qiec.chain_messages.GaussianMessages] is a
linear-Gaussian state-space model: at each position the cell's transition
draws the next state from a Gaussian whose location is affine in the
previous state, and each observation of its block is Gaussian with a
location affine in the next state. The checks of
[`gaussian_chain`][quivers.dsl.markov_chains.gaussian_chain] establish the
affinity from the syntax. An affine map ``f(x) = A x + b`` is determined by
its values at zero and at the unit vectors, ``b = f(0)`` and
``A e_i = f(e_i) - f(0)``, so this module reads the coefficients by
evaluating the cell's compiled expressions there: once per run when no
coefficient varies with the position, and at every position otherwise. The
Kalman filter of [`quivers.continuous.kalman`][quivers.continuous.kalman]
then sums the states out.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial

import didactic.api as dx
import torch

from quivers._traced import opaque_call
from quivers.continuous.chain_draws import (
    ChainLawRefused,
    gaussian_draw,
    gaussian_path,
)
from quivers._values import OPAQUE_BY_IDENTITY
from quivers.continuous.kalman import (
    SpreadForm,
    covariance_of,
    filter_fixed,
    predict,
    update,
)

type Env = dict[str, torch.Tensor]
"""The values one run binds, by name."""

type Compiled = Callable[[Env], torch.Tensor]
"""A compiled expression of the cell, read from the values in scope."""


class CompiledGaussianTerm(dx.Model):
    """A draw's compiled location and spread.

    Parameters
    ----------
    location : Compiled
        The location.
    spread : Compiled
        The spread.
    form : SpreadForm
        How the spread determines the covariance.
    """

    location: Callable[[dict[str, torch.Tensor]], torch.Tensor] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    spread: Callable[[dict[str, torch.Tensor]], torch.Tensor] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    form: SpreadForm


class CompiledObservation(dx.Model):
    """One compiled observation of the block.

    Parameters
    ----------
    response : str
        The observed name; the cell's entry when it scores the entry.
    term : CompiledGaussianTerm
        Its location and spread.
    weight : Compiled | None
        Its weight, or ``None``.
    """

    response: str
    term: CompiledGaussianTerm = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    weight: Callable[[dict[str, torch.Tensor]], torch.Tensor] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class GaussianChainProgram(dx.Model):
    """Everything the log marginal of one Gaussian chain reads.

    Parameters
    ----------
    cell : str
        The cell's name, for diagnostics.
    entry : str
        The parameter holding one position's entry.
    previous : str
        The parameter holding the previous state.
    latent : str
        The state the block integrates.
    width : int
        The state's dimension.
    prefix : tuple[tuple[str, Compiled], ...]
        The lets before the block, in order.
    body : tuple[tuple[str, Compiled], ...]
        The lets of the block, in order.
    transition : CompiledGaussianTerm
        The transition.
    observations : tuple[CompiledObservation, ...]
        The block's observations.
    sequence : str
        The binding holding the sequence of entries.
    entry_width : int | None
        The width of a continuous entry, or ``None`` for a discrete one.
    observed : tuple[str, ...]
        The names observed at every position other than the entry.
    labels : Mapping[str, str]
        The cell's input labels, each the binding it reads.
    initial : str | None
        The binding holding the state before the first position, or
        ``None`` for the zero state.
    reverse : bool
        Whether the positions are visited from the last.
    transition_varies : bool
        Whether the transition reads anything that varies by position.
    observation_varies : bool
        Whether an observation's location, spread, or weight reads
        anything that varies by position.
    read_responses : frozenset[str]
        The observed names a let, location, spread, or weight of the cell
        reads, whose sequences the chain cannot draw by its states alone.
    """

    cell: str
    entry: str
    previous: str
    latent: str
    width: int
    prefix: tuple[
        tuple[str, Callable[[dict[str, torch.Tensor]], torch.Tensor]], ...
    ] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    body: tuple[tuple[str, Callable[[dict[str, torch.Tensor]], torch.Tensor]], ...] = (
        dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    )
    transition: CompiledGaussianTerm = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    observations: tuple[CompiledObservation, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    sequence: str
    entry_width: int | None
    observed: tuple[str, ...]
    labels: Mapping[str, str] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    initial: str | None
    reverse: bool
    transition_varies: bool
    observation_varies: bool
    read_responses: frozenset[str] = frozenset()


class _Coefficients(dx.Model):
    """An affine map's matrix and offset, and a spread's covariance."""

    matrix: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    offset: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    covariance: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    weight: torch.Tensor | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


def _vector(value: torch.Tensor) -> torch.Tensor:
    """A value as a flat vector.

    Parameters
    ----------
    value : torch.Tensor
        A number or a vector, in any one-run layout.

    Returns
    -------
    torch.Tensor
        Its entries, ``(n,)``.
    """
    return value.reshape(-1)


def _affine(
    evaluate: Callable[[torch.Tensor], torch.Tensor],
    width: int,
    like: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read an affine map's matrix and offset from its values.

    Parameters
    ----------
    evaluate : Callable[[torch.Tensor], torch.Tensor]
        The map, evaluated at a state ``(width,)``.
    width : int
        The state's dimension.
    like : torch.Tensor
        A tensor of the run's dtype and device.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The matrix ``(k, width)`` and the offset ``(k,)``.
    """
    origin = torch.zeros(width, dtype=like.dtype, device=like.device)
    offset = _vector(evaluate(origin))
    basis = torch.eye(width, dtype=like.dtype, device=like.device)
    columns = [_vector(evaluate(basis[index])) - offset for index in range(width)]
    return torch.stack(columns, dim=-1), offset


def log_marginal(program: GaussianChainProgram, outer: Env) -> torch.Tensor:
    """The chain's log marginal likelihood in one run.

    Parameters
    ----------
    program : GaussianChainProgram
        The compiled chain.
    outer : Env
        The values the scanning program binds in the run.

    Returns
    -------
    torch.Tensor
        ``log p(o_1, ..., o_T)``, of shape ``(1,)``.

    Raises
    ------
    ValueError
        If an observed sequence does not have one value per position.
    quivers.qiec.tensor_kernels.SingularSystem
        If a covariance is not positive definite.
    """
    tensors = {
        name: value for name, value in outer.items() if isinstance(value, torch.Tensor)
    }
    # A recorded run keeps the recursion as one call, so a traced graph
    # replays the loop instead of holding every position's operations.
    return opaque_call(partial(_filtered, program), tensors)


def _filtered(program: GaussianChainProgram, outer: Env) -> torch.Tensor:
    """Run the filter over a run's positions.

    Parameters
    ----------
    program : GaussianChainProgram
        The compiled chain.
    outer : Env
        The tensors the scanning program binds in the run.

    Returns
    -------
    torch.Tensor
        ``log p(o_1, ..., o_T)``, of shape ``(1,)``.

    Raises
    ------
    ValueError
        If an observed sequence does not have one value per position.
    quivers.qiec.tensor_kernels.SingularSystem
        If a covariance is not positive definite.
    """
    run = _run(program, outer, program.observed)
    env, entries, sequences, like = run.env, run.entries, run.sequences, run.like
    length = int(entries.shape[0])
    mean, covariance = _first_message(program, env, like)
    total = torch.zeros((), dtype=mean.dtype, device=mean.device)
    order = range(length - 1, -1, -1) if program.reverse else range(length)
    responses = [
        (
            entries
            if observation.response == program.entry
            else sequences[observation.response]
        ).to(mean.dtype)
        for observation in program.observations
    ]

    def read(position: int) -> tuple[_Coefficients, list[_Coefficients]]:
        here = dict(env)
        here[program.entry] = entries[position]
        for name, values in sequences.items():
            here[name] = values[position]
        return _transition(program, here, like), _observations(program, here, like)

    if length == 0:
        return total.reshape(1)
    # Coefficients that read no position are read once, at the first.
    transition, observations = read(order[0])
    if (
        not program.transition_varies
        and not program.observation_varies
        and all(item.weight is None for item in observations)
    ):
        total = filter_fixed(
            mean,
            covariance,
            transition.matrix,
            transition.offset,
            transition.covariance,
            [
                (values.reshape(length, -1), item.matrix, item.offset, item.covariance)
                for values, item in zip(responses, observations, strict=True)
            ],
            order,
        )
        return total.reshape(1)
    for position in order:
        if program.transition_varies or program.observation_varies:
            varying_transition, varying_observations = read(position)
            if program.transition_varies:
                transition = varying_transition
            if program.observation_varies:
                observations = varying_observations
        mean, covariance = predict(
            mean,
            covariance,
            transition.matrix,
            transition.offset,
            transition.covariance,
        )
        for values, item in zip(responses, observations, strict=True):
            mean, covariance, evidence = update(
                mean,
                covariance,
                _vector(values[position]),
                item.matrix,
                item.offset,
                item.covariance,
                item.weight,
            )
            total = total + evidence
    return total.reshape(1)


class _Run(dx.Model):
    """One run's values as a chain reads them."""

    env: dict[str, torch.Tensor] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    entries: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    sequences: dict[str, torch.Tensor] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    like: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


def _run(program: GaussianChainProgram, outer: Env, observed: Sequence[str]) -> _Run:
    """The cell's view of a run: its labels, entries, and observed sequences.

    Parameters
    ----------
    program : GaussianChainProgram
        The compiled chain.
    outer : Env
        The values the scanning program binds in the run.
    observed : Sequence[str]
        The observed names whose sequences are read.

    Returns
    -------
    _Run
        The environment with the cell's labels bound, the entries, one
        sequence per observed name, and a tensor of the run's dtype.

    Raises
    ------
    ValueError
        If an observed sequence does not have one value per position.
    """
    env: Env = dict(outer)
    for label, name in program.labels.items():
        if name in outer:
            env[label] = outer[name]
    entries = env[program.sequence]
    entries = (
        entries.reshape(-1)
        if program.entry_width is None
        else entries.reshape(-1, program.entry_width)
    )
    length = int(entries.shape[0])
    sequences: dict[str, torch.Tensor] = {}
    for name in observed:
        values = env[name]
        if values.dim() > 0 and int(values.shape[0]) != length:
            values = values.reshape(values.shape[1:])
        if values.dim() == 0 or int(values.shape[0]) != length:
            raise ValueError(
                f"the marginalized chain over {program.cell!r} observes {name!r} "
                f"at each of {length} positions, but its value has shape "
                f"{tuple(env[name].shape)}"
            )
        sequences[name] = values
    like = entries if entries.is_floating_point() else torch.zeros(())
    for value in env.values():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            like = value
            break
    return _Run(env=env, entries=entries, sequences=sequences, like=like)


def _first_message(
    program: GaussianChainProgram, env: Env, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The message before the first position: the point ``init``, or zero.

    Parameters
    ----------
    program : GaussianChainProgram
        The compiled chain.
    env : Env
        The run's values.
    like : torch.Tensor
        A tensor of the run's dtype and device.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The mean and the zero covariance.
    """
    width = program.width
    if program.initial is None:
        mean = torch.zeros(width, dtype=like.dtype, device=like.device)
    else:
        mean = _vector(env[program.initial]).to(like.dtype)
    return mean, torch.zeros(width, width, dtype=mean.dtype, device=mean.device)


def draw_response(
    program: GaussianChainProgram, outer: Env, response: str
) -> torch.Tensor:
    """Draw an observed sequence of the chain given the responses that are bound.

    The states are drawn from their posterior given the entry, when the
    block observes it, and every other observed sequence the run binds, by
    forward filtering and backward sampling
    ([`gaussian_path`][quivers.continuous.chain_draws.gaussian_path]); the
    response is then drawn at each position from its observation given
    the drawn state.

    Parameters
    ----------
    program : GaussianChainProgram
        The compiled chain.
    outer : Env
        The values the scanning program binds in the run.
    response : str
        The observed name to draw.

    Returns
    -------
    torch.Tensor
        ``(T, k)``: one draw per position, in input order.

    Raises
    ------
    ChainLawRefused
        ``scan:marginal:draw:<cell>`` when a value of the cell reads the
        response, so that its sequence is not drawn by the states alone.
    ValueError
        If a bound observed sequence does not have one value per position.
    """
    if response in program.read_responses:
        raise ChainLawRefused(
            f"scan:marginal:draw:{program.cell}",
            f"the cell {program.cell!r} reads {response!r} other than by "
            f"observing it, so its sequence is not a draw given the states; "
            f"give {response!r} as data",
        )
    bound = [name for name in program.observed if name != response and name in outer]
    run = _run(program, outer, bound)
    env, entries, sequences, like = run.env, run.entries, run.sequences, run.like
    length = int(entries.shape[0])
    mean, covariance = _first_message(program, env, like)
    order = list(range(length - 1, -1, -1) if program.reverse else range(length))
    filtered: list[tuple[torch.Tensor, torch.Tensor]] = []
    predicted: list[tuple[torch.Tensor, torch.Tensor]] = []
    transitions: list[torch.Tensor] = []
    readings: list[_Coefficients] = []
    fixed: tuple[_Coefficients, list[_Coefficients]] | None = None
    for position in order:
        if fixed is None:
            here = dict(env)
            here[program.entry] = entries[position]
            for name, values in sequences.items():
                here[name] = values[position]
            coefficients = (
                _transition(program, here, like),
                _observations(program, here, like),
            )
            if not program.transition_varies and not program.observation_varies:
                fixed = coefficients
        else:
            coefficients = fixed
        transition, observations = coefficients
        mean, covariance = predict(
            mean,
            covariance,
            transition.matrix,
            transition.offset,
            transition.covariance,
        )
        predicted.append((mean, covariance))
        transitions.append(transition.matrix)
        drawn: _Coefficients | None = None
        for item, observation in zip(program.observations, observations, strict=True):
            if item.response == response:
                if drawn is None:
                    drawn = observation
                continue
            if item.response == program.entry:
                values = entries[position]
            elif item.response in sequences:
                values = sequences[item.response][position]
            else:
                continue
            mean, covariance, _ = update(
                mean,
                covariance,
                _vector(values).to(mean.dtype),
                observation.matrix,
                observation.offset,
                observation.covariance,
                observation.weight,
            )
        assert drawn is not None
        readings.append(drawn)
        filtered.append((mean, covariance))
    states = gaussian_path(filtered, predicted, transitions)
    draws: list[torch.Tensor] = [torch.empty(0)] * length
    for visit, position in enumerate(order):
        reading = readings[visit]
        location = reading.matrix @ states[visit] + reading.offset
        draws[position] = gaussian_draw(location, reading.covariance)
    return torch.stack(draws)


def refuse_marginal(cell: str, response: str) -> ChainLawRefused:
    """The refusal of a per-row law of a chain's observed sequence.

    Parameters
    ----------
    cell : str
        The chain's cell.
    response : str
        The observed name.

    Returns
    -------
    ChainLawRefused
        ``scan:marginal:law:<cell>``.
    """
    return ChainLawRefused(
        f"scan:marginal:law:{cell}",
        f"the positions of {response!r} share the states of the chain over "
        f"{cell!r}, so its law is not one law per row; draw {response!r} "
        f"from the chain instead",
    )


def _transition(
    program: GaussianChainProgram, here: Env, like: torch.Tensor
) -> _Coefficients:
    """The transition's matrix, offset, and noise covariance at a position.

    Parameters
    ----------
    program : GaussianChainProgram
        The compiled chain.
    here : Env
        The values at the position.
    like : torch.Tensor
        A tensor of the run's dtype and device.

    Returns
    -------
    _Coefficients
        ``F``, ``c``, and ``Q``.
    """

    def at(state: torch.Tensor) -> Env:
        scope = dict(here)
        scope[program.previous] = state
        for name, function in program.prefix:
            scope[name] = function(scope)
        return scope

    matrix, offset = _affine(
        lambda state: program.transition.location(at(state)), program.width, like
    )
    origin = at(torch.zeros(program.width, dtype=like.dtype, device=like.device))
    covariance = covariance_of(
        program.transition.form,
        program.transition.spread(origin).to(like.dtype),
        program.width,
    )
    return _Coefficients(matrix=matrix, offset=offset, covariance=covariance)


def _observations(
    program: GaussianChainProgram, here: Env, like: torch.Tensor
) -> list[_Coefficients]:
    """Each observation's loading, offset, noise covariance, and weight.

    Parameters
    ----------
    program : GaussianChainProgram
        The compiled chain.
    here : Env
        The values at the position.
    like : torch.Tensor
        A tensor of the run's dtype and device.

    Returns
    -------
    list[_Coefficients]
        ``H``, ``d``, ``R``, and the weight, one per observation.
    """
    origin = torch.zeros(program.width, dtype=like.dtype, device=like.device)
    base = dict(here)
    base[program.previous] = origin
    for name, function in program.prefix:
        base[name] = function(base)

    def at(state: torch.Tensor) -> Env:
        scope = dict(base)
        scope[program.latent] = state
        for name, function in program.body:
            scope[name] = function(scope)
        return scope

    found: list[_Coefficients] = []
    zero = at(origin)
    for observation in program.observations:
        matrix, offset = _affine(
            lambda state, term=observation.term: term.location(at(state)),
            program.width,
            like,
        )
        covariance = covariance_of(
            observation.term.form,
            observation.term.spread(zero).to(like.dtype),
            int(offset.shape[0]),
        )
        weight = (
            None
            if observation.weight is None
            else observation.weight(zero).reshape(()).to(like.dtype)
        )
        found.append(
            _Coefficients(
                matrix=matrix, offset=offset, covariance=covariance, weight=weight
            )
        )
    return found


def varies(
    reads: Mapping[str, frozenset[str]],
    names: Sequence[str],
    position: frozenset[str],
) -> bool:
    """Whether any of some compiled values reads a value of the position.

    Parameters
    ----------
    reads : Mapping[str, frozenset[str]]
        What each compiled value reads, lets included.
    names : Sequence[str]
        The values in question.
    position : frozenset[str]
        The names that vary by position: the entry, the observations,
        and every let that reads one.

    Returns
    -------
    bool
        ``True`` when one of the values reads a name in ``position``.
    """
    return any(reads.get(name, frozenset()) & position for name in names)


__all__ = [
    "CompiledGaussianTerm",
    "CompiledObservation",
    "GaussianChainProgram",
    "draw_response",
    "log_marginal",
    "refuse_marginal",
    "varies",
]
