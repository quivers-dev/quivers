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
from math import inf
from pathlib import Path
from types import FrameType

import didactic.api as dx
import torch

from quivers._positions import evaluating
from quivers.dsl import load, parse
from quivers.dsl.ast_nodes import (
    DeductionDecl,
    DiscreteConstructor,
    ObjectDecl,
    ObjectProduct,
    ProgramDecl,
    QiecComputationDecl,
    Statement,
    TypeFromExpr,
    TypeName,
)
from quivers.dsl.literate.tangle import read_module_text
from quivers.qiec.axis_data import ModuleDeclarations
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.content_hash import module_hashes
from quivers.qiec.distributions import (
    DistributionBackend,
    RuntimeDistribution,
    distribution_backend,
)
from quivers.qiec.elimination import nodes
from quivers.qiec.entries import HostValue, invoke_entry
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.module import QiecModule
from quivers.qiec.numbers import PositionDependentControl
from quivers.qiec.program_runtime import sample_program
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.terms import Call, LiteralValue, ParameterName, Perform
from quivers.qiec.types import REAL
from tests.cli.release_values.compiled_densities import (
    GENERATED,
    REFUSED,
    CompiledProgram,
    DrawnSites,
    NoDensity,
    site_labels,
)
from tests.cli.release_values.fixtures import fixture_root
from tests.cli.release_values.law_domains import (
    SUPPORT,
    Laws,
    family_laws,
    numbers,
    outside_domain,
    satisfies,
)
from tests.cli.release_values.program_inputs import (
    LONGEST_SENTENCE,
    STYLES,
    InputError,
    InputStyle,
    program_inputs,
    program_plans,
    program_statics,
    scan_extents,
    takes_sentences_alone,
    type_input,
)
from tests.cli.release_values.records import (
    TOLERANCE,
    Decoded,
    DrawRecord,
    FileRecord,
    ProgramRecord,
    RunRecord,
    UnwrittenValue,
    decode,
    difference,
    encode,
)
from tests.cli.release_values.rounding import rounding_spread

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
    laws
        The constraint on each parameter of each family, by family and
        parameter, that inputs are held to.
    """

    root: str
    files: tuple[FileRecord, ...]
    repeat: bool
    output: str
    seconds: int
    laws: dict[str, dict[str, str]]


class OutOfTime(BaseException):
    """The time allowed ended.

    It is no `Exception`, so that no handler of the code it interrupts takes
    it for a refusal of the program.
    """


class DrawMismatch(ValueError):
    """A program that asks for other draws than the recorded ones."""


def _require_single_position(distribution: RuntimeDistribution) -> None:
    """Match the reference backend before consuming or recording a draw."""
    if evaluating():
        raise PositionDependentControl(
            f"a draw of {distribution.family} under the reference backend"
        )


class RecordingBackend:
    """A distribution backend that keeps every value it draws.

    Parameters
    ----------
    inner : DistributionBackend
        What samples and scores.
    constructors : dict[str, str]
        The name of each constructor, by its identity's digest.
    laws : Laws
        The constraints that the arguments of a distribution are held to.
    """

    def __init__(
        self, inner: DistributionBackend, constructors: dict[str, str], laws: Laws
    ) -> None:
        self._inner = inner
        self._constructors = constructors
        self._laws = laws
        self.draws: list[DrawRecord] = []
        self.outside = ""
        self.constraint = ""

    def _hold(self, distribution: RuntimeDistribution) -> None:
        """Note the first argument that is outside the domain of its law.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The distribution.

        Raises
        ------
        ValueError
            If its family states a constraint that is unknown.
        """
        if not self.outside:
            found = outside_domain(
                distribution.family, distribution.arguments, self._laws
            )
            if found is not None:
                self.outside = f"{distribution.family} {found[0]}"
                self.constraint = found[1]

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
        _require_single_position(distribution)
        self._hold(distribution)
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

        A value outside the family's support is noted as an argument outside
        its domain is: a program observes it, and no law gives it a density.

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
        self._hold(distribution)
        support = self._laws.get(distribution.family, {}).get(SUPPORT, "dependent")
        held = numbers(value)
        if not self.outside and held is not None and not satisfies(support, held):
            self.outside = f"{distribution.family} {SUPPORT}"
            self.constraint = SUPPORT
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
    laws : Laws
        The constraints that the arguments of a distribution are held to.
    """

    def __init__(
        self, inner: DistributionBackend, draws: Sequence[DrawRecord], laws: Laws
    ) -> None:
        super().__init__(inner, {}, laws)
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
        _require_single_position(distribution)
        place = len(self.draws)
        if place >= len(self._given):
            raise DrawMismatch(f"it draws more than the {place} recorded values")
        given = self._given[place]
        if given.family != distribution.family:
            raise DrawMismatch(
                f"draw {place} is from {distribution.family} and was from {given.family}"
            )
        self._hold(distribution)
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
    laws : Laws
        The constraints of the library's families. The families the module
        states itself keep the constraints it gives them.
    path : Path
        The module's file.
    declared : Sequence[str]
        The programs its text declares.
    words : Sequence[str]
        Lexical forms of its deductions, in declaration order.
    """

    def __init__(
        self,
        module: QiecModule,
        laws: Laws,
        path: Path,
        declared: Sequence[str],
        words: Sequence[str] = (),
    ) -> None:
        self._module = module
        self._path = path
        self._declared = frozenset(declared)
        self._words = tuple(dict.fromkeys(words))
        self._labels = site_labels(module)
        self._compiled: dict[str, CompiledProgram] = {}
        stated = {family.name: family for family in module.distribution_families}
        self._laws = {**family_laws(stated), **laws}
        self._constructors = {
            constructor.id.digest: constructor.name.rsplit(".", 1)[-1]
            for constructor in module.constructors
        }

    def _tensor_parameters(self, style: InputStyle) -> dict[str, str]:
        """Fill named Param requests for real tensors with fixed shapes."""
        tensors: dict[str, str] = {}
        for node in nodes(self._module.computations):
            if not isinstance(node, Perform):
                continue
            request = node.request
            if request.effect.name != "Param" or len(request.arguments) != 1:
                continue
            (arg,) = request.arguments
            shape = tensor_shape(request.result_type)
            if (
                isinstance(arg, LiteralValue)
                and isinstance(arg.value, str)
                and shape is not None
                and shape[0] == REAL
                and shape[1]
            ):
                try:
                    held = type_input(request.result_type, style, {})
                except InputError:
                    continue
                tensors[arg.value] = encode(held, {})
        return tensors

    def fresh(
        self,
        entry: ProgramEntry,
        seconds: int,
        singletons: frozenset[str] = frozenset(),
    ) -> ProgramRecord:
        """Run a program on synthesized inputs.

        Parameters
        ----------
        entry : ProgramEntry
            The program.
        seconds : int
            The time allowed for all its runs.
        singletons : frozenset[str]
            Domain inputs declared over one position in the source.

        Returns
        -------
        ProgramRecord
            Its runs under the first styles that run inside the domains of
            its laws, with one run outside for each constraint another style
            broke; or its runs outside where no style runs inside, as for a
            program that writes such an argument, with further seeds for a
            law depending on an earlier draw; or why nothing runs. A
            program whose time ends is unfinished, whatever ran before.
        """
        accepted: list[RunRecord] = []
        outside: list[RunRecord] = []
        aside: dict[str, RunRecord] = {}
        styles, seen, reason = 0, set[str](), "it has no runs"
        limited = (
            f"no sentence of more than {LONGEST_SENTENCE} words was tried"
            if takes_sentences_alone(entry)
            else ""
        )
        declarations = ModuleDeclarations(self._module)
        try:
            with time_limit(seconds):
                fixed = scan_extents(entry, self._module.entries)
                for place, style in enumerate(program_plans(entry)):
                    if fixed:
                        style = style.with_(extents={**style.extents, **fixed})
                    if accepted and place >= len(STYLES):
                        break
                    given = program_inputs(
                        entry,
                        style.with_(words=self._words),
                        declarations,
                        self._module.entries,
                        singletons,
                    )
                    inputs = {name: encode(value, {}) for name, value in given.items()}
                    # A generated scan row can use a size only in its
                    # result. Its input values do not fix that size.
                    statics = program_statics(entry, style)
                    key = json.dumps([inputs, statics], sort_keys=True)
                    if key in seen:
                        continue
                    seen.add(key)
                    template = RunRecord(
                        style=style.described(),
                        seed=SEEDS[0],
                        statics=statics,
                        inputs=inputs,
                    )
                    runs = [self.run(entry, template, repeat=False)]
                    # A missing learned weight defaults to zero. If the
                    # program indexes that scalar, recover the shape from
                    # the checked request and record the whole tensor.
                    if (
                        "gather selects from a scalar" in runs[0].failure
                        and not entry.telescope
                        and all(site.kind == "observe" for site in entry.sites)
                    ):
                        tensors = self._tensor_parameters(style)
                        if tensors:
                            template = template.with_(tensors=tensors)
                            runs = [self.run(entry, template, repeat=False)]
                    if runs[0].failure:
                        reason = runs[0].failure
                        continue
                    for seed in SEEDS[1:]:
                        run = template.with_(seed=seed)
                        runs.append(self.run(entry, run, repeat=False))
                    ran = [run for run in runs if not run.failure]
                    broken = [run for run in ran if run.outside]
                    for run in broken:
                        aside.setdefault(run.constraint, run)
                    if broken:
                        outside = outside or ran
                        continue
                    accepted.extend(ran)
                    styles += 1
                    if styles == ACCEPTED_STYLES:
                        break
                # A default zero log weight gives every unary self-loop
                # mass one. Read learned names from the checked module and
                # exercise lexical, binary and longer spans with a summable
                # cycle when no default invocation produced a value.
                if (
                    not accepted
                    and not outside
                    and "linear deduction goal diverges" in reason
                    and self._words
                    and not entry.sites
                    and [p.name for p in entry.parameters] == ["sentence"]
                ):
                    names = sorted(
                        {
                            node.spelled()
                            for node in nodes(self._module.computations)
                            if isinstance(node, ParameterName)
                        }
                    )
                    if names:
                        weights = {name: -2.0 - i / 8 for i, name in enumerate(names)}
                        for length in (1, 2, 3):
                            sentence = list(self._words[:1]) * length
                            case = RunRecord(
                                style=f"learned log weights, length {length}",
                                seed=0,
                                inputs={"sentence": encode(sentence, {})},
                                log_weights=weights,
                            )
                            result = self.run(entry, case, repeat=False)
                            if result.failure:
                                reason = result.failure
                            else:
                                accepted.append(result)
                # An unconstrained sample can parameterize a later law. If
                # every input style broke a constraint, keep the original
                # draws and seek an equal number of valid controls on the
                # very same inputs. Never consult the candidate to pick seeds.
                if not accepted and outside and any(run.draws for run in outside):
                    first = outside[0]
                    template = RunRecord(
                        style=first.style,
                        seed=first.seed,
                        statics=first.statics,
                        inputs=first.inputs,
                    )
                    valid = sum(not run.outside for run in outside)
                    for seed in range(SEEDS[-1] + 1, 4 * len(SEEDS)):
                        if valid >= len(SEEDS):
                            break
                        control = self.run(
                            entry, template.with_(seed=seed), repeat=False
                        )
                        if not control.failure and not control.outside:
                            outside.append(control)
                            valid += 1
        except InputError as error:
            reason = failure_text(error)
        except OutOfTime as error:
            return ProgramRecord(name=entry.name, reason=str(error), unfinished=True)
        if accepted:
            return ProgramRecord(
                name=entry.name, runs=tuple(accepted), aside=tuple(aside.values())
            )
        if outside:
            return ProgramRecord(name=entry.name, runs=tuple(outside), limited=limited)
        return ProgramRecord(name=entry.name, reason=reason, limited=limited)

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
                for run in (*record.runs, *record.aside):
                    runs.append(self.run(entry, run, repeat=True))
        except OutOfTime as error:
            return ProgramRecord(name=record.name, reason=str(error), unfinished=True)
        inside = len(record.runs)
        return ProgramRecord(
            name=record.name, runs=tuple(runs[:inside]), aside=tuple(runs[inside:])
        )

    def machine(
        self, entry: ProgramEntry, run: RunRecord, *, repeat: bool
    ) -> tuple[RunRecord, DrawnSites]:
        """Run a program once on the reference machine.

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
        tuple[RunRecord, DrawnSites]
            The run with its draws, value and density, or with why it gave
            none, and the sites it drew.

        Raises
        ------
        OutOfTime
            If the time allowed ends during the run.
        """
        installed = distribution_backend()
        backend = (
            RepeatingBackend(installed, run.draws, self._laws)
            if repeat
            else RecordingBackend(installed, self._constructors, self._laws)
        )
        open_names = {binder.name for binder in entry.telescope}
        sites = DrawnSites(self._labels)
        try:
            with sites.capture(bool(self._module.declared_families)):
                data = {name: host_data(decode(v)) for name, v in run.inputs.items()}
                if run.log_weights or run.tensors:
                    done = sample_program(
                        self._module,
                        entry.name,
                        data=data,
                        parameters={
                            **run.log_weights,
                            **{
                                k: torch.tensor(json.loads(v))
                                for k, v in run.tensors.items()
                            },
                        },
                        distributions=backend,
                        observer=sites,
                    )
                else:
                    done = invoke_entry(
                        self._module,
                        entry.name,
                        data=data,
                        # Migration can expose a previously fixed axis.
                        # A partial list is illegal. Let invoke_entry infer
                        # all the extents from the recorded arrays then.
                        static_arguments=[
                            f"{name}={given}"
                            for name, given in run.statics.items()
                            if name in open_names
                        ]
                        if open_names <= run.statics.keys()
                        else [],
                        seed=run.seed,
                        distributions=backend,
                        observer=sites,
                    )
            if len(backend.draws) < len(run.draws):
                raise DrawMismatch(
                    f"it draws {len(backend.draws)} of the {len(run.draws)} "
                    "recorded values"
                )
            ran = run.with_(
                draws=tuple(backend.draws),
                outside=backend.outside,
                constraint=backend.constraint,
                value=encode(done.value, self._constructors),
                log_joint=encode(done.log_joint, self._constructors),
            )
        except Exception as error:  # noqa: BLE001 - every refusal is reported
            return run.with_(failure=failure_text(error)), sites
        if not ran.outside and joint_density(ran) == -inf:
            ran = ran.with_(outside="an observation", constraint=SUPPORT)
        return ran, sites

    def run(self, entry: ProgramEntry, run: RunRecord, *, repeat: bool) -> RunRecord:
        """Run a program once, and score the run in both runtimes.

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
            The run with its draws, value and densities, or with why it gave
            none.

        Raises
        ------
        OutOfTime
            If the time allowed ends during the run.
        """
        ran, sites = self.machine(entry, run, repeat=repeat)
        if ran.failure:
            return ran
        replay = ran.with_(draws=tuple(sites.draws)) if sites.draws else ran
        scored = self.compiled(entry, replay, sites.names).with_(draws=ran.draws)
        return self.rounded(entry, scored)

    def rounded(self, entry: ProgramEntry, run: RunRecord) -> RunRecord:
        """Measure what rounding decides of a density the runtimes differ on.

        Parameters
        ----------
        entry : ProgramEntry
            The program.
        run : RunRecord
            The run, with the density of each runtime.

        Returns
        -------
        RunRecord
            The run, with how far other roundings move the reference
            machine's density where the other runtime's is not within the
            tolerance of it.

        Raises
        ------
        OutOfTime
            If the time allowed ends during a repetition.
        """
        if not run.runtime or not difference(
            run.compiled, run.log_joint, tolerance=TOLERANCE
        ):
            return run

        def again() -> float:
            return joint_density(self.machine(entry, run, repeat=True)[0])

        return run.with_(rounding=rounding_spread(again, joint_density(run)))

    def compiled(
        self, entry: ProgramEntry, run: RunRecord, names: Sequence[str]
    ) -> RunRecord:
        """Score a run in the runtime that inference uses.

        Parameters
        ----------
        entry : ProgramEntry
            The program.
        run : RunRecord
            The run, as the reference machine made it.
        names : Sequence[str]
            The site of each of its draws.

        Returns
        -------
        RunRecord
            The run with that runtime's density, or with why it gives none.

        Raises
        ------
        OutOfTime
            If the time allowed ends during the run.
        """
        if entry.name not in self._declared:
            return run.with_(runtime="", compiled="null", uncompiled=GENERATED)
        program = self._compiled.setdefault(
            entry.name, CompiledProgram(self._path, entry)
        )
        try:
            runtime, density, reason = program.density(run, names)
        except NoDensity as error:
            reason = str(error)
        except Exception as error:  # noqa: BLE001 - every refusal is reported
            reason = f"{REFUSED}: {failure_text(error)}"
        else:
            return run.with_(runtime=runtime, compiled=density, uncompiled=reason)
        return run.with_(runtime="", compiled="null", uncompiled=reason)


def joint_density(run: RunRecord) -> float:
    """The log joint density of a run on the reference machine.

    Parameters
    ----------
    run : RunRecord
        The run.

    Returns
    -------
    float
        The density.
    """
    return float(torch.as_tensor(decode(run.log_joint), dtype=torch.float64))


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


def source_callers(
    module: QiecModule, declared: Sequence[str]
) -> dict[str, tuple[str, ...]]:
    """The programs of a source that reach each other entry of its module.

    Parameters
    ----------
    module : QiecModule
        The module.
    declared : Sequence[str]
        The programs the source declares.

    Returns
    -------
    dict[str, tuple[str, ...]]
        The programs, by the name of an entry that the source does not
        declare and that a call of theirs reaches, directly or through others.
    """
    bodies = {item.id: item for item in module.computations}
    reaching: dict[str, list[str]] = {}
    for entry in module.entries:
        if entry.name not in declared:
            continue
        reached: set[ComputationId] = set()
        waiting = [entry.computation]
        while waiting:
            name = waiting.pop()
            if name in reached or name not in bodies:
                continue
            reached.add(name)
            waiting += [
                node.callee for node in nodes(bodies[name]) if isinstance(node, Call)
            ]
        for other in module.entries:
            if other.name not in declared and other.computation in reached:
                reaching.setdefault(other.name, []).append(entry.name)
    return {name: tuple(callers) for name, callers in reaching.items()}


def singleton_inputs(
    statements: Sequence[Statement], entries: Sequence[ProgramEntry]
) -> dict[str, frozenset[str]]:
    """Recover singleton domains that the old checker lowered to Int.

    Parameters
    ----------
    statements : sequence of Statement
        The declarations in the program's source.
    entries : sequence of ProgramEntry
        Its checked programs and generated scan steps.

    Returns
    -------
    dict[str, frozenset[str]]
        Domain parameters whose only possible value is zero. A generated
        step renames the cell's inputs but keeps their order.
    """
    singletons = {
        name
        for s in statements
        if isinstance(s, ObjectDecl)
        and isinstance(s.init, TypeFromExpr)
        and isinstance(s.init.expr, DiscreteConstructor)
        and s.init.expr.args == ("1",)
        for name in s.names
    }
    domains = {s.name: s.domain for s in statements if isinstance(s, ProgramDecl)}
    result = {}
    for entry in entries:
        domain = domains.get(entry.name.removesuffix(".scan_step"))
        if domain is None:
            continue
        parts = domain.components if isinstance(domain, ObjectProduct) else (domain,)
        params = [p for p in entry.parameters if p.role == "domain"]
        if len(parts) == len(params):
            result[entry.name] = frozenset(
                p.name
                for p, part in zip(params, parts, strict=True)
                if isinstance(part, TypeName) and part.name in singletons
            )
    return result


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
            base = fixture_root(path)
            module = load(path, roots=(base,) if base is not None else None).qiec
            statements = parse(read_module_text(path), str(path)).statements
            declared = [s.name for s in statements if isinstance(s, ProgramDecl)]
            written = set(declared) | {
                s.name for s in statements if isinstance(s, QiecComputationDecl)
            }
        if module is None:
            reason = "its file has no checked module"
            programs = [ProgramRecord(name=name, reason=reason) for name in declared]
            return FileRecord(path=file.path, programs=tuple(programs))
    except OutOfTime as error:
        return FileRecord(path=file.path, reason=str(error), unfinished=True)
    except Exception as error:  # noqa: BLE001 - every refusal is reported
        return FileRecord(path=file.path, reason=failure_text(error))
    generated = {
        item.name
        for item in module.computations
        if item.name.rpartition(":")[2] not in written
    }
    hashes: dict[str, str] = {}
    if generated:
        # A hash failure must not be mistaken for a refused source.
        try:
            with time_limit(job.seconds):
                hashes = {
                    item.name: item.hash
                    for item in module_hashes(module).declarations
                    if item.kind == "computation" and item.name in generated
                }
        except (OutOfTime, Exception) as error:  # noqa: BLE001
            return FileRecord(
                path=file.path,
                reason=f"hashing generated computations: {error}",
                unfinished=True,
            )
    words = [
        word
        for statement in statements
        if isinstance(statement, DeductionDecl)
        for entry in statement.lexicon
        for word in entry.words
    ]
    reader = ProgramReader(module, job.laws, path, declared, words)
    if job.repeat:
        callers = source_callers(module, declared)
        programs = [
            reader.repeated(record, job.seconds).with_(
                within=callers.get(record.name, ())
            )
            for record in file.programs
        ]
    else:
        singletons = singleton_inputs(statements, module.entries)
        programs = [
            reader.fresh(entry, job.seconds, singletons.get(entry.name, frozenset()))
            for entry in module.entries
        ]
        runnable = {entry.name.rsplit(".", 1)[-1] for entry in module.entries}
        programs += [
            ProgramRecord(name=name, reason="it is no entry point of its module")
            for name in declared
            if name not in runnable
        ]
    return FileRecord(path=file.path, programs=tuple(programs), generated=hashes)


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
    # The reference machine uses doubles. Keep literal parameters and
    # implicit tensor construction at the same precision in each reader.
    torch.set_default_dtype(torch.float64)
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
