"""The log joint density of the runtime that inference uses, at a recorded run.

A program has two runtimes: the reference machine, which steps its checked
computation, and the tensor program the compiler makes of it. This module binds
the tensor program to the inputs of a recorded run and scores it at the values
the machine drew. The module uses only names that every release it is run under
defines.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from math import prod
from pathlib import Path
from unittest.mock import patch

import torch

from quivers._values import HeldValue
from quivers.continuous.programs import MonadicProgram
from quivers.dsl.ast_nodes import ProgramDecl
from quivers.dsl.program_templates import static_program_parameters
from quivers.effects.checked_program import CheckedProgram
from quivers.modeling.model import BoundModel, Model
from quivers.modeling.source import ProgramSource
from quivers.qiec import builtins
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.distributions import DistributionBackend
from quivers.qiec.effects import EffectRequest
from quivers.qiec.execution import ExecutionTraceEvent
from quivers.qiec.module import QiecModule
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.terms import SiteValue
from quivers.qiec.types import COMPLEX, TypeExpr
from tests.cli.release_values.fixtures import fixture_root
from tests.cli.release_values.law_domains import SUPPORT
from tests.cli.release_values.records import (
    Decoded,
    DrawRecord,
    RunRecord,
    decode,
    encode,
)

LEARNED = ("weight", "bias", "table")
"""The roles of a program's parameters that the tensor program holds as its own."""

COMPILED = "compiled"
CHECKED = "checked"
"""The runtime a density is of: the tensor program, or the checked computation
that a program with no tensor program is run by."""

GENERATED = "the compiler makes the program, and no source declares it"
OUTSIDE_LAW = "its input is outside the domain of a law"
REFUSED = "the runtime refuses it"
CHECKED_ONLY = "it is run by its checked computation"
"""The classes of a run with no density of the tensor program."""


class NoDensity(ValueError):
    """A run with no density of the tensor program, and its class."""


def site_labels(module: QiecModule) -> dict[str, str]:
    """The label of each site of a module, by the key its requests carry.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    dict[str, str]
        The labels.
    """
    labels: dict[str, str] = {}
    seen: set[int] = set()
    waiting: list[HeldValue] = [*module.computations]
    while waiting:
        item = waiting.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, tuple):
            waiting.extend(item)
            continue
        if isinstance(item, EffectRequest):
            for argument in item.arguments:
                if isinstance(argument, SiteValue):
                    labels[item.origin.dynamic_key()[0]] = argument.label
        waiting.extend(
            getattr(item, name) for name in getattr(type(item), "__field_specs__", ())
        )
    return labels


class DrawnSites:
    """An observer of a run that keeps the site of every draw, in order.

    Parameters
    ----------
    labels : Mapping[str, str]
        The label of each site, by the key its requests carry.
    """

    def __init__(self, labels: Mapping[str, str]) -> None:
        self._labels = labels
        self._asked = ""
        self.names: list[str] = []
        self.draws: list[DrawRecord] = []

    @contextmanager
    def capture(self, declared: bool) -> Iterator[None]:
        """Keep the outer draw of each declared sampler for tensor replay.

        The backend sees the auxiliary variates used inside a sampler. The
        compiled program conditions on its return value. Observe the common
        handler boundary in both releases, retaining the backend record for
        repeating the same random choices in the other release.
        """
        if not declared:
            yield
            return
        original = builtins._default_draw
        active = False

        def draw(sampleable: object, backend: DistributionBackend) -> object:
            """Record only the response to the program's request."""
            nonlocal active
            if active or len(self.names) <= len(self.draws):
                return original(sampleable, backend)
            active = True
            try:
                value = original(sampleable, backend)
                self.draws.append(
                    DrawRecord(family=self.names[-1], value=encode(value, {}))
                )
                return value
            finally:
                active = False

        with patch.object(builtins, "_default_draw", draw):
            yield

    def __call__(self, event: ExecutionTraceEvent) -> None:
        """Keep the site of a draw that the run makes itself.

        Parameters
        ----------
        event : ExecutionTraceEvent
            The event.
        """
        if event.event == "operation.requested":
            address = event.detail.get("address")
            self._asked = str(address[0]) if isinstance(address, tuple) else ""
        elif (
            event.event == "operation.handled"
            and event.detail.get("handler") == "__program_draw"
        ):
            self.names.append(self._labels.get(self._asked, ""))


def tensor_input(value: Decoded, type_: TypeExpr) -> Decoded | torch.Tensor:
    """A recorded input as a tensor where it is numbers.

    Parameters
    ----------
    value : Decoded
        The input.
    type_ : TypeExpr
        The type of the parameter it is for.

    Returns
    -------
    Decoded or torch.Tensor
        The tensor, whose reals have double precision, or the input itself.
    """
    if isinstance(value, torch.Tensor | str | dict) or value is None:
        return value
    try:
        made = torch.tensor(value)
    except TypeError, ValueError:
        return value
    shaped = tensor_shape(type_)
    element = type_ if shaped is None else shaped[0]
    if made.is_complex() or element == COMPLEX:
        return made.to(torch.complex128)
    if made.is_floating_point():
        return torch.tensor(value, dtype=torch.float64)
    return made


def execution_input(
    entry: ProgramEntry, given: Mapping[str, Decoded | torch.Tensor]
) -> torch.Tensor | None:
    """The value of a program's domain, as one run of the tensor program.

    Parameters
    ----------
    entry : ProgramEntry
        The program.
    given : Mapping[str, Decoded or torch.Tensor]
        Its inputs.

    Returns
    -------
    torch.Tensor or None
        One row, with the factors of a product domain side by side, or
        ``None`` for a program that reads no value of its domain.

    Raises
    ------
    NoDensity
        If a factor is no tensor.
    """
    factors: list[torch.Tensor] = []
    for parameter in entry.parameters:
        if parameter.role != "domain":
            continue
        value = given[parameter.name]
        if not isinstance(value, torch.Tensor):
            raise NoDensity(
                f"{REFUSED}: its domain value {parameter.name} is no tensor"
            )
        factors.append(value)
    if not factors:
        return None
    if len(factors) == 1:
        (value,) = factors
        return value.unsqueeze(0) if value.ndim else value.reshape(1, 1)
    return torch.cat([value.reshape(1, -1) for value in factors], dim=1)


def static_arguments(model: Model, statics: Mapping[str, str]) -> dict[str, int | str]:
    """The static arguments of a run as a binding takes them.

    Parameters
    ----------
    model : Model
        The program's model.
    statics : Mapping[str, str]
        Each argument as it is written, by its binder.

    Returns
    -------
    dict[str, int | str]
        A number for each size that the program declares and the text of each
        type. A size that the checked program adds for an open object has no
        binder in the source, and follows from the data.
    """
    declaration = next(
        statement
        for statement in model.syntax.statements
        if isinstance(statement, ProgramDecl) and statement.name == model.entry
    )
    bound = {str(item.name) for item in static_program_parameters(declaration)}
    return {
        name: int(text) if text.isdecimal() else text
        for name, text in statics.items()
        if name in bound
    }


TRACES = 32
"""How many seeds a program is traced with to find the sites of a run's draws."""


def reached_sites(
    bound: BoundModel, drawn: Mapping[str, Sequence[torch.Tensor]]
) -> dict[str, torch.Tensor]:
    """Name the draws of a run by the sites the bound program reaches.

    Tracing draws the sites that are not named yet, and the program can refuse
    a value drawn there, or reach other sites with it, where the run's own
    values do neither. So the sites are looked for with one seed after another
    until every draw of the run has one. The seeds are fixed, so a run gives
    one answer each time, and a program that refuses the run's own values
    refuses them under every seed.

    Parameters
    ----------
    bound : BoundModel
        The program at the run's inputs.
    drawn : Mapping[str, Sequence[torch.Tensor]]
        The values the run drew, in order, by the label of their site.

    Returns
    -------
    dict[str, torch.Tensor]
        The value of each site.

    Raises
    ------
    Exception
        What the first seed raised, where every seed raised.
    """
    first: Exception | None = None
    for seed in range(TRACES):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            try:
                return traced_sites(bound, drawn)
            except Exception as error:  # noqa: BLE001 - the first one is raised
                first = first or error
    assert first is not None
    raise first


def traced_sites(
    bound: BoundModel, drawn: Mapping[str, Sequence[torch.Tensor]]
) -> dict[str, torch.Tensor]:
    """Name the draws of a run by the sites the bound program reaches.

    A site inside a call, a fold or a resumption has the path to it before
    its label, and which ones a run reaches can depend on the values it
    draws. So the program is traced with the values named so far, and the
    first site that it still draws itself takes the next values of its label,
    as many as fill it, in the layout of the value it drew. A site that the
    compiler makes for a composed kernel has a label of its own in each
    runtime, so one whose label the run lacks takes the values of the first
    label that no site has.

    Parameters
    ----------
    bound : BoundModel
        The program at the run's inputs.
    drawn : Mapping[str, Sequence[torch.Tensor]]
        The values the run drew, in order, by the label of their site.

    Returns
    -------
    dict[str, torch.Tensor]
        The value of each site.

    Raises
    ------
    NoDensity
        If the values of a site's label do not fill it, or the run has more
        values than the sites take.
    """
    left = {label: list(values) for label, values in drawn.items()}
    given: dict[str, torch.Tensor] = {}
    while True:
        with torch.no_grad():
            sites = bound.trace(given).latent_sites
        name = next((name for name in sites if name not in given), None)
        if name is None:
            break
        shape = sites[name].value.shape
        label = name.rsplit("$", 1)[-1]
        if label not in left:
            taken_by = {str(site).rsplit("$", 1)[-1] for site in sites}
            label = next((label for label in left if label not in taken_by), "")
        values = left.get(label, [])
        taken: list[torch.Tensor] = []
        while values and sum(value.numel() for value in taken) < prod(shape):
            taken.append(values.pop(0))
        if sum(value.numel() for value in taken) != prod(shape):
            raise NoDensity(
                f"{REFUSED}: the run's draws do not fill its site {name} of "
                f"shape {tuple(shape)}"
            )
        given[name] = torch.cat([value.reshape(-1) for value in taken]).reshape(shape)
    if spare := [label for label, values in left.items() if values]:
        raise NoDensity(f"{REFUSED}: it reaches no site for the draws of {spare}")
    return given


def set_learned(
    program: MonadicProgram, values: Sequence[tuple[str, torch.Tensor]]
) -> None:
    """Give the tensor program's own parameters the values of a run.

    Both runtimes list the parameters of a program's kernels, each in an order
    of its own, so a value goes to the first parameter of its shape that has
    none. A pairing of two that share a shape the wrong way round changes the
    density, which the comparison with the reference machine then shows.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    values : Sequence[tuple[str, torch.Tensor]]
        The name and value of each learned parameter of the checked program.

    Raises
    ------
    NoDensity
        If a value or a parameter is left over.
    """
    held = list(program.named_parameters())
    left = list(range(len(held)))

    def put(place: int, value: torch.Tensor) -> None:
        held[place][1].data = value.detach().clone()
        left.remove(place)

    lacking: list[tuple[str, tuple[int, ...]]] = []
    for name, value in values:
        whole = next((at for at in left if held[at][1].shape == value.shape), None)
        if whole is not None:
            put(whole, value)
            continue
        # A row of the checked program's embedding table holds a location
        # and a log scale, which the tensor program keeps apart.
        halves = value.chunk(2, dim=-1)
        first = next(
            (
                at
                for at in left
                if held[at][0].endswith(".centers")
                and held[at][1].shape == halves[0].shape
            ),
            None,
        )
        if first is None:
            lacking.append((name, tuple(value.shape)))
            continue
        for place, half in zip((first, first + 1), halves, strict=True):
            put(place, half)
    if lacking or left:
        spare = [(held[at][0], tuple(held[at][1].shape)) for at in left]
        raise NoDensity(
            f"{REFUSED}: its learned parameters {spare} have no value, and the "
            f"checked program's {lacking} have no place"
        )


def set_stored(program: CheckedProgram, run: RunRecord) -> None:
    """Give a checked computation the parameters that a run read by name.

    Parameters
    ----------
    program : CheckedProgram
        The computation.
    run : RunRecord
        The run.
    """
    for name, weight in run.log_weights.items():
        program.weights[name] = torch.tensor(weight, dtype=torch.float64)
    for name, value in run.tensors.items():
        program.weights[name] = torch.tensor(json.loads(value), dtype=torch.float64)


class CompiledProgram:
    """The tensor programs of one source program, one for each set of inputs.

    Parameters
    ----------
    path : Path
        The program's file.
    entry : ProgramEntry
        Its checked entry.
    """

    def __init__(self, path: Path, entry: ProgramEntry) -> None:
        self._path = path
        self._entry = entry
        self._model: Model | None = None
        self._bound: dict[str, BoundModel] = {}

    def _bind(self, run: RunRecord) -> BoundModel:
        """The program compiled at a run's inputs.

        Parameters
        ----------
        run : RunRecord
            The run.

        Returns
        -------
        BoundModel
            The binding, which the runs with these inputs share.

        Raises
        ------
        NoDensity
            If no source declares the program, or its parameters differ from
            the checked program's.
        """
        key = encode([run.statics, run.inputs, run.log_weights, run.tensors], {})
        if key in self._bound:
            return self._bound[key]
        if self._model is None:
            base = fixture_root(self._path)
            if base is None:
                self._model = Model.from_file(self._path, entry=self._entry.name)
            else:
                source = ProgramSource.of_file(self._path, roots=(base,))
                self._model = Model(source, entry=self._entry.name)
        types = {parameter.name: parameter.type for parameter in self._entry.parameters}
        given = {
            name: tensor_input(decode(value), types[name])
            for name, value in run.inputs.items()
        }
        roles = {parameter.name: parameter.role for parameter in self._entry.parameters}
        learned: list[tuple[str, torch.Tensor]] = []
        for name, value in given.items():
            if roles[name] in LEARNED:
                assert isinstance(value, torch.Tensor)
                learned.append((name, value))
        inside = {"domain", *LEARNED}
        bound = self._model.bind(
            {name: value for name, value in given.items() if roles[name] not in inside},
            parameters=static_arguments(self._model, run.statics),
            input=execution_input(self._entry, given),
        )
        if isinstance(bound.program, MonadicProgram) and bound.program.steps_list_sites:
            set_learned(bound.program, learned)
        elif learned:
            raise NoDensity(f"{REFUSED}: its checked runtime takes no weights here")
        if isinstance(bound.program, CheckedProgram):
            set_stored(bound.program, run)
        self._bound[key] = bound
        return bound

    def density(self, run: RunRecord, names: Sequence[str]) -> tuple[str, str, str]:
        """The log joint density of a run.

        Parameters
        ----------
        run : RunRecord
            The run, with its draws.
        names : Sequence[str]
            The site of each draw.

        Returns
        -------
        tuple[str, str, str]
            The runtime, the density as JSON text, and why the runtime is not
            a tensor program, or empty where it is.

        Raises
        ------
        NoDensity
            If the run has none, with the reason.
        """
        if run.outside and run.constraint != SUPPORT:
            raise NoDensity(OUTSIDE_LAW)
        bound = self._bind(run)
        if len(names) != len(run.draws) or not all(names):
            raise NoDensity(f"{REFUSED}: its {len(run.draws)} draws are of {names}")
        drawn: dict[str, list[torch.Tensor]] = {}
        for name, draw in zip(names, run.draws, strict=True):
            value = decode(draw.value)
            assert isinstance(value, torch.Tensor)
            drawn.setdefault(name, []).append(value)
        given: dict[str, HeldValue] = {}
        if isinstance(bound.program, MonadicProgram) and bound.program.steps_list_sites:
            given.update(bound.tensor_data())
            runtime, reason = COMPILED, ""
        else:
            given.update(bound.data)
            runtime = CHECKED
            reason = f"{CHECKED_ONLY}: {bound.program.no_steps}"
        given.update(reached_sites(bound, drawn))
        with torch.no_grad():
            score = bound.program.log_joint(bound.input, given)
        if score.numel() != 1:
            raise NoDensity(
                f"{REFUSED}: it gives {score.numel()} densities for one run"
            )
        return runtime, encode(score.reshape(()), {}), reason
