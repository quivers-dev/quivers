"""The log joint density of the runtime that inference uses, at a recorded run.

A program has two runtimes: the reference machine, which steps its checked
computation, and the tensor program the compiler makes of it. This module binds
the tensor program to the inputs of a recorded run and scores it at the values
the machine drew. The module uses only names that every release it is run under
defines.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path

import torch

from quivers._values import HeldValue
from quivers.continuous.programs import MonadicProgram
from quivers.effects.program_module import once_sites, scanned_sites
from quivers.modeling.model import BoundModel, Model
from quivers.modeling.source import ProgramSource
from quivers.qiec import builtins
from quivers.qiec.distributions import DistributionBackend
from quivers.qiec.effects import EffectRequest
from quivers.qiec.execution import ExecutionTraceEvent
from quivers.qiec.module import QiecModule
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.terms import SiteValue
from tests.cli.release_values.fixtures import fixture_root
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


def tensor_input(value: Decoded) -> Decoded | torch.Tensor:
    """A recorded input as a tensor where it is numbers.

    Parameters
    ----------
    value : Decoded
        The input.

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
    if made.is_complex():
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


def set_learned(
    program: MonadicProgram, values: Sequence[tuple[str, torch.Tensor]]
) -> None:
    """Give the tensor program's own parameters the values of a run.

    Both runtimes list the parameters of a program's kernels in the order the
    kernels are used, so they are paired by place, and each pair's shape is
    compared.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    values : Sequence[tuple[str, torch.Tensor]]
        The name and value of each learned parameter of the checked program.

    Raises
    ------
    NoDensity
        If the two lists do not match.
    """
    held = list(program.named_parameters())
    # An embedding table packs its locations and log scales in one row.
    # Unpack only a pair on the same atomic site. Older composed modules
    # cannot be conditioned on their hidden intermediate draws.
    unpacked: list[tuple[str, torch.Tensor]] = []
    for name, value in values:
        i = len(unpacked)
        if name.endswith("_param_table") and value.ndim == 2 and i + 1 < len(held):
            prefix = held[i][0].removesuffix(".centers")
            if (
                prefix.removeprefix("_step_") in once_sites(program)
                and held[i][0] == prefix + ".centers"
                and held[i + 1][0] == prefix + ".log_sigma"
                and value.shape[1] == 2 * held[i][1].shape[-1]
            ):
                loc, log_scale = value.chunk(2, dim=-1)
                unpacked.extend(((name, loc), (name, log_scale)))
                continue
        unpacked.append((name, value))
    values = unpacked
    checked = [(name, tuple(value.shape)) for name, value in values]
    own = [(name, tuple(value.shape)) for name, value in held]
    if [shape for _, shape in checked] != [shape for _, shape in own]:
        raise NoDensity(
            f"{REFUSED}: its learned parameters {own} are not the checked "
            f"program's {checked}"
        )
    for (_, parameter), (_, value) in zip(held, values, strict=True):
        parameter.data = value.detach().clone()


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
        key = encode([run.statics, run.inputs], {})
        if key in self._bound:
            return self._bound[key]
        if self._model is None:
            base = fixture_root(self._path)
            if base is None:
                self._model = Model.from_file(self._path, entry=self._entry.name)
            else:
                source = ProgramSource.of_file(self._path, roots=(base,))
                self._model = Model(source, entry=self._entry.name)
        given = {name: tensor_input(decode(v)) for name, v in run.inputs.items()}
        roles = {parameter.name: parameter.role for parameter in self._entry.parameters}
        learned: list[tuple[str, torch.Tensor]] = []
        for name, value in given.items():
            if roles[name] in LEARNED:
                assert isinstance(value, torch.Tensor)
                learned.append((name, value))
        inside = {"domain", *LEARNED}
        bound = self._model.bind(
            {name: value for name, value in given.items() if roles[name] not in inside},
            input=execution_input(self._entry, given),
        )
        if isinstance(bound.program, MonadicProgram) and bound.program.steps_list_sites:
            set_learned(bound.program, learned)
        elif learned:
            raise NoDensity(f"{REFUSED}: its checked runtime takes no weights here")
        self._bound[key] = bound
        return bound

    def density(self, run: RunRecord, names: Sequence[str]) -> tuple[str, str]:
        """The log joint density of a run.

        Parameters
        ----------
        run : RunRecord
            The run, with its draws.
        names : Sequence[str]
            The site of each draw.

        Returns
        -------
        tuple[str, str]
            The runtime, and the density as JSON text.

        Raises
        ------
        NoDensity
            If the run has none, with the reason.
        """
        if run.outside:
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
            repeated, runtime = scanned_sites(bound.program), COMPILED
        else:
            given.update(bound.data)
            repeated, runtime = frozenset[str](), CHECKED
        for name, values in drawn.items():
            if name in repeated:
                given[name] = torch.stack(values).unsqueeze(0)
            elif len(values) == 1:
                (given[name],) = values
            else:
                given.update({f"{name}@{n}": item for n, item in enumerate(values)})
        with torch.no_grad():
            score = bound.program.log_joint(bound.input, given)
        if score.numel() != 1:
            raise NoDensity(
                f"{REFUSED}: it gives {score.numel()} densities for one run"
            )
        return runtime, encode(score.reshape(()), {})
