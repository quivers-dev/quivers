"""Run the programs of a directory's files under the installed release.

As a script it reads one JSON job from its first argument and writes one
`FileRecord` per line. Without recorded runs it synthesizes inputs, draws, and
records both; with them it runs each program on the recorded inputs and draws.
The module uses only names that every release it is run under defines.
"""

from __future__ import annotations

import json
import random
import signal
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import FrameType

import didactic.api as dx
import torch

from quivers.dsl import load, parse
from quivers.dsl.ast_nodes import ProgramDecl
from quivers.dsl.literate.tangle import read_module_text
from quivers.qiec.distributions import (
    DistributionBackend,
    RuntimeDistribution,
    distribution_backend,
)
from quivers.qiec.entries import HostValue, invoke_entry
from quivers.qiec.module import QiecModule
from quivers.qiec.programs import ProgramEntry
from tests.cli.release_values.program_inputs import (
    STYLES,
    InputError,
    program_extents,
    program_inputs,
)
from tests.cli.release_values.records import (
    Decoded,
    DrawRecord,
    FileRecord,
    ProgramRecord,
    RunRecord,
    UnwrittenValue,
    decode,
    encode,
)

SEEDS = (0, 1, 2)
"""The seeds each accepted set of inputs is run with."""

ACCEPTED_STYLES = 2
"""The number of input styles a program is run under."""


class Job(dx.Model):
    """The files one reader process runs.

    Parameters
    ----------
    root
        The directory the files are under.
    files
        The files to read, relative to it, each with the runs to repeat; a
        file without programs is given fresh inputs.
    repeat
        Whether the files carry recorded runs to repeat.
    output
        The file the records are written to.
    seconds
        The time allowed for loading a file, and for one program's runs.
    """

    root: str
    files: tuple[FileRecord, ...]
    repeat: bool
    output: str
    seconds: int


class OutOfTime(BaseException):
    """The time allowed ended.

    It is no `Exception`, so that no handler of the code it interrupts takes
    it for a refusal of the program.
    """


class DrawMismatch(ValueError):
    """A program that asks for other draws than the recorded ones."""


class RecordingBackend:
    """A distribution backend that keeps every value it draws.

    Parameters
    ----------
    inner : DistributionBackend
        What samples and scores.
    constructors : dict[str, str]
        The name of each constructor, by its identity's digest.
    """

    def __init__(
        self, inner: DistributionBackend, constructors: dict[str, str]
    ) -> None:
        self._inner = inner
        self._constructors = constructors
        self.draws: list[DrawRecord] = []

    @property
    def differentiable(self) -> bool:
        """Whether densities and draws keep their gradients."""
        return self._inner.differentiable

    def sample(
        self, distribution: RuntimeDistribution, rng: random.Random
    ) -> torch.Tensor:
        """Draw a value and keep it.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The distribution.
        rng : random.Random
            The host generator.

        Returns
        -------
        torch.Tensor
            The draw.

        Raises
        ------
        UnwrittenValue
            If the draw is no tensor, which no record carries.
        """
        drawn = self._inner.sample(distribution, rng)
        if not isinstance(drawn, torch.Tensor):
            raise UnwrittenValue(f"a draw from {distribution.family} is no tensor")
        self.draws.append(
            DrawRecord(
                family=distribution.family, value=encode(drawn, self._constructors)
            )
        )
        return drawn

    def log_prob[T](
        self, distribution: RuntimeDistribution, value: T, keep_batch: bool
    ) -> torch.Tensor:
        """Evaluate the log density at a value.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The distribution.
        value : T
            The point.
        keep_batch : bool
            Whether to keep one density per batch position.

        Returns
        -------
        torch.Tensor
            The log density.
        """
        return self._inner.log_prob(distribution, value, keep_batch)

    def log_mass(
        self, distribution: RuntimeDistribution, batch_axes: int
    ) -> torch.Tensor:
        """The log of a construction's total mass.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The distribution.
        batch_axes : int
            The leading batch axes kept.

        Returns
        -------
        torch.Tensor
            The log mass.
        """
        return self._inner.log_mass(distribution, batch_axes)


class RepeatingBackend(RecordingBackend):
    """A distribution backend that gives back recorded draws, in order.

    Parameters
    ----------
    inner : DistributionBackend
        What scores.
    draws : Sequence[DrawRecord]
        The draws.
    """

    def __init__(self, inner: DistributionBackend, draws: Sequence[DrawRecord]) -> None:
        super().__init__(inner, {})
        self._given = draws

    def sample(
        self, distribution: RuntimeDistribution, rng: random.Random
    ) -> torch.Tensor:
        """Give back the next recorded draw.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The distribution asked for a draw.
        rng : random.Random
            The host generator, which is not advanced.

        Returns
        -------
        torch.Tensor
            The recorded draw.

        Raises
        ------
        DrawMismatch
            If the program draws more values than were recorded, or draws
            from another family.
        """
        place = len(self.draws)
        if place >= len(self._given):
            raise DrawMismatch(f"it draws more than the {place} recorded values")
        given = self._given[place]
        if given.family != distribution.family:
            raise DrawMismatch(
                f"draw {place} is from {distribution.family} and was from {given.family}"
            )
        self.draws.append(given)
        drawn = decode(given.value)
        assert isinstance(drawn, torch.Tensor)
        return drawn


@contextmanager
def time_limit(seconds: int) -> Iterator[None]:
    """Interrupt the enclosed work after a number of seconds.

    Parameters
    ----------
    seconds : int
        The time allowed.

    Yields
    ------
    None
        Nothing.

    Raises
    ------
    OutOfTime
        If the work takes longer.
    """

    def stop(number: int, frame: FrameType | None) -> None:
        raise OutOfTime(f"it exceeded {seconds} seconds")

    if sys.platform == "emscripten":
        # No SIGALRM in a worker. Interrupt at the first Python line after
        # the deadline, including the return from a blocking extension call.
        monitor = sys.monitoring
        tool = next(i for i in range(6) if monitor.get_tool(i) is None)
        deadline = time.monotonic() + seconds
        expired = False

        def check_time(_code: object, _line: int) -> None:
            nonlocal expired
            if not expired and time.monotonic() >= deadline:
                expired = True
                stop(0, None)

        monitor.use_tool_id(tool, "release comparison")
        try:
            monitor.register_callback(tool, monitor.events.LINE, check_time)
            monitor.set_events(tool, monitor.events.LINE)
            yield
        finally:
            monitor.clear_tool_id(tool)
            monitor.free_tool_id(tool)
        return

    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def failure_text(error: Exception) -> str:
    """An error on one line, as a report shows it.

    Parameters
    ----------
    error : Exception
        The error.

    Returns
    -------
    str
        Its class and message, cut where the message is long.
    """
    return f"{type(error).__name__}: {' '.join(str(error).split())}"[:240]


class ProgramReader:
    """Runs the programs of one checked module.

    Parameters
    ----------
    module : QiecModule
        The module.
    """

    def __init__(self, module: QiecModule) -> None:
        self._module = module
        self._constructors = {
            constructor.id.digest: constructor.name.rsplit(".", 1)[-1]
            for constructor in module.constructors
        }

    def fresh(self, entry: ProgramEntry, seconds: int) -> ProgramRecord:
        """Run a program on synthesized inputs.

        Parameters
        ----------
        entry : ProgramEntry
            The program.
        seconds : int
            The time allowed for all its runs.

        Returns
        -------
        ProgramRecord
            Its runs under the first styles that run, or why none does. A
            program whose time ends is unfinished, whatever ran before.
        """
        accepted: list[RunRecord] = []
        styles, seen, reason = 0, set[str](), "it has no runs"
        try:
            with time_limit(seconds):
                for style in STYLES:
                    inputs = {
                        name: encode(value, {})
                        for name, value in program_inputs(entry, style).items()
                    }
                    if json.dumps(inputs, sort_keys=True) in seen:
                        continue
                    seen.add(json.dumps(inputs, sort_keys=True))
                    lengths = program_extents(entry, style.extent)
                    template = RunRecord(
                        style=f"{style.reals}, {style.integers}, {style.extent}",
                        seed=SEEDS[0],
                        lengths=lengths,
                        inputs=inputs,
                    )
                    runs = [self.run(entry, template, repeat=False)]
                    if runs[0].failure:
                        reason = runs[0].failure
                        continue
                    for seed in SEEDS[1:]:
                        run = template.with_(seed=seed)
                        runs.append(self.run(entry, run, repeat=False))
                    accepted.extend(run for run in runs if not run.failure)
                    styles += 1
                    if styles == ACCEPTED_STYLES:
                        break
        except InputError as error:
            reason = failure_text(error)
        except OutOfTime as error:
            return ProgramRecord(name=entry.name, reason=str(error), unfinished=True)
        if accepted:
            return ProgramRecord(name=entry.name, runs=tuple(accepted))
        return ProgramRecord(name=entry.name, reason=reason)

    def repeated(self, record: ProgramRecord, seconds: int) -> ProgramRecord:
        """Run a program on recorded inputs and draws.

        Parameters
        ----------
        record : ProgramRecord
            The recorded runs.
        seconds : int
            The time allowed for all its runs.

        Returns
        -------
        ProgramRecord
            The same runs with this release's values and densities.
        """
        entry = next(
            (item for item in self._module.entries if item.name == record.name), None
        )
        if entry is None:
            return ProgramRecord(name=record.name, reason="no program has its name")
        runs: list[RunRecord] = []
        try:
            with time_limit(seconds):
                for run in record.runs:
                    runs.append(self.run(entry, run, repeat=True))
        except OutOfTime as error:
            return ProgramRecord(name=record.name, reason=str(error), unfinished=True)
        return ProgramRecord(name=record.name, runs=tuple(runs))

    def run(self, entry: ProgramEntry, run: RunRecord, *, repeat: bool) -> RunRecord:
        """Run a program once.

        Parameters
        ----------
        entry : ProgramEntry
            The program.
        run : RunRecord
            The inputs, the seed, and the draws to repeat.
        repeat : bool
            Whether the draws are repeated or made.

        Returns
        -------
        RunRecord
            The run with its draws, value and density, or with why it gave
            none.

        Raises
        ------
        OutOfTime
            If the time allowed ends during the run.
        """
        installed = distribution_backend()
        backend = (
            RepeatingBackend(installed, run.draws)
            if repeat
            else RecordingBackend(installed, self._constructors)
        )
        open_lengths = {binder.name for binder in entry.telescope}
        try:
            done = invoke_entry(
                self._module,
                entry.name,
                data={name: host_data(decode(v)) for name, v in run.inputs.items()},
                static_arguments=[
                    f"{name}={length}"
                    for name, length in run.lengths.items()
                    if name in open_lengths
                ],
                seed=run.seed,
                distributions=backend,
            )
            if len(backend.draws) < len(run.draws):
                raise DrawMismatch(
                    f"it draws {len(backend.draws)} of the {len(run.draws)} "
                    "recorded values"
                )
            return run.with_(
                draws=tuple(backend.draws),
                value=encode(done.value, self._constructors),
                log_joint=encode(done.log_joint, self._constructors),
            )
        except Exception as error:  # noqa: BLE001 - every refusal is reported
            return run.with_(failure=failure_text(error))


def host_data(value: Decoded) -> HostValue:
    """A decoded input as a run takes it.

    Parameters
    ----------
    value : Decoded
        The input.

    Returns
    -------
    HostValue
        The input with its lists as tuples.
    """
    if isinstance(value, list | tuple):
        return tuple(host_data(item) for item in value)
    if isinstance(value, dict):
        return {name: host_data(item) for name, item in value.items()}
    return value


def read_file(job: Job, file: FileRecord) -> FileRecord:
    """Load a file and run its programs.

    Parameters
    ----------
    job : Job
        The root the file is under and how its programs are run.
    file : FileRecord
        The file, with the runs to repeat.

    Returns
    -------
    FileRecord
        The programs' runs, or why the file did not load.

    """
    try:
        with time_limit(job.seconds):
            path = Path(job.root) / file.path
            module = load(path).qiec
            declared = [
                statement.name
                for statement in parse(read_module_text(path), str(path)).statements
                if isinstance(statement, ProgramDecl)
            ]
        if module is None:
            return FileRecord(path=file.path, reason="it has no checked module")
    except OutOfTime as error:
        return FileRecord(path=file.path, reason=str(error), unfinished=True)
    except Exception as error:  # noqa: BLE001 - every refusal is reported
        return FileRecord(path=file.path, reason=failure_text(error))
    reader = ProgramReader(module)
    if job.repeat:
        programs = [reader.repeated(record, job.seconds) for record in file.programs]
    else:
        programs = [reader.fresh(entry, job.seconds) for entry in module.entries]
        runnable = {entry.name.rsplit(".", 1)[-1] for entry in module.entries}
        programs += [
            ProgramRecord(name=name, reason="it is no entry point of its module")
            for name in declared
            if name not in runnable
        ]
    return FileRecord(path=file.path, programs=tuple(programs))


def main(arguments: Sequence[str]) -> int:
    """Read one job and write its records.

    Parameters
    ----------
    arguments : Sequence[str]
        The path of the job.

    Returns
    -------
    int
        Zero.
    """
    job = Job.model_validate_json(Path(arguments[0]).read_text())
    with Path(job.output).open("a") as output:
        for file in job.files:
            started = time.monotonic()
            record = read_file(job, file)
            taken = round(time.monotonic() - started, 1)
            output.write(record.with_(seconds=taken).model_dump_json() + "\n")
            output.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
