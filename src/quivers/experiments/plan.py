"""Resolving an experiment declaration into a closed, hashable plan.

An experiment names its entry, data, fixed values, inference method, seed,
sweeps, the holes it fills, and the handlers it installs. Planning resolves
all of these against the checked module graph and computes the experiment's
identity without running anything:

* the graph is loaded with the experiment's ``link`` clauses filling its
  holes, so the linked program is the one that runs;
* a computation entry with ``handle`` clauses runs under those handlers: the
  plan adds the computation that installs them around the entry, outermost
  first, and runs that;
* every ``data``, ``fix``, and ``sweep`` name must be a parameter of the
  entry (or, for a program run, a sample site);
* each point of the sweeps' product is one run, and its *point hash* is the
  digest of the entry's content hash, the pinned data digests, the values
  given by name, the method and every option after defaults, and the seed.
  Names of the experiment, the entry, and the declarations do not enter it,
  so renaming any of them keeps the hash; any change to what the run
  computes changes it.

The experiment's hash is the digest of its points' hashes in sweep order.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Callable, Iterator, Mapping
from functools import partial
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Literal, Protocol, cast

import didactic.api as dx

from quivers.dsl.modules.elaborate import name_writer
from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.dsl import Compiler, check_module_language
from quivers.dsl.qiec_lowering import PlaceholderLowering
from quivers.dsl.ast_nodes import (
    LetExprVar,
    ProgramDecl,
    QiecCallComputation,
    QiecComputationDecl,
    QiecEffectRow,
    QiecHandleComputation,
    QiecHandlerDecl,
    QiecTypeExpr,
    QiecTypeName,
    Statement,
)
from quivers.dsl.ast_nodes.experiments import (
    ContentPin,
    ExperimentData,
    ExperimentDataDependency,
    ExperimentDataFile,
    ExperimentDecl,
    ExperimentHandler,
    ExperimentLink,
    ExperimentValue,
)
from quivers.dsl.ast_nodes.qiec import QiecBinder, QiecRelationDecl
from quivers.dsl.literate.tangle import read_module_text
from quivers.dsl.modules import (
    FlatProgram,
    HoleModule,
    ModuleGraph,
    interpret,
    load_file_graph,
    module_display,
)
from quivers.dsl.parser import parse
from quivers.experiments._dependencies import dependency_content, resolve_dependency
from quivers.experiments._lockfile import (
    RelationTable,
    check_relation_pins,
    resolve_pin,
    write_lock,
)
from quivers.experiments._nulls import NULL_OPTIONS, PlannedNull
from quivers.experiments._preparation import (
    PlannedPreparation,
    check_experiment_scope,
)
from quivers.experiments.data import (
    check_pin,
    checked_data_reader,
    data_reader_key,
    file_digest,
    read_pinned_bytes,
)
from quivers.experiments.errors import ExperimentError
from quivers.experiments.evidence import evidence_estimator, evidence_estimators
from quivers.experiments.methods import (
    ExperimentMethod,
    MethodKind,
    MethodOption,
    OptionValue,
    experiment_method,
    experiment_methods,
)
from quivers.incremental.fits import entry_source_digest, program_source_digest
from quivers.modeling.model import Model, program_lowerings
from quivers.modeling.source import ProgramSource
from quivers.packages.workspace import load_package_file
from quivers.learning.plan import PROVIDER
from quivers.learning.qvr import validate_learning_entry
from quivers.qiec.content_hash import (
    CoreJson,
    ModuleContent,
    content_digest,
    tagged_digest,
)
from quivers.qiec.entries import EntryPoint, entry_point
from quivers.qiec.holes import HoleError, refuse_holes
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.module import QiecModule, instance_names
from quivers.qiec.names import member_name
from quivers.qiec.numbers import number_kind
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.kinds import IndexBinder
from quivers.qiec.axes import product_components
from quivers.qiec.types import RecordType, TypeApplication, TypeExpr, render_static
from quivers.dsl._relation_tables import table_path
from quivers.dsl._relation_expansion import RelationExpansionError

EXPERIMENT_FORMAT = "qvr-experiment/v2"
"""The format of an experiment's hash inputs; part of every hash."""

WRAPPER_MEMBER = "entry"
"""The member name of the computation that installs an experiment's handlers:
experiment ``E`` runs ``E.entry``."""


class PlannedData(dx.Model):
    """A data clause with its source resolved.

    Parameters
    ----------
    name : str
        The parameter or site it gives a value to.
    path : str
        Where the data lives, absolute: the file, or for a package data
        dependency its location (a file or a Lairs dataset directory).
    written : str
        The source as the experiment writes it: the path, or
        ``dependency "NAME"``.
    pin : ContentPin | None
        The resolved content hash.
    line : int
        The clause's line.
    column : int
        The clause's column.
    reader : str
        The data reader its content is decoded with, chosen by the suffix
        of the file the content reads as.
    inline_pin : bool
        Whether the source declares the pin directly.
    reader_identity : str or None
        The typed reader and schema, or None for a JSON-shaped reader.
    dependency : str
        The ``[data]`` entry of the package the clause reads, or empty when
        it reads a file.
    """

    name: str
    path: str
    written: str
    pin: ContentPin | None
    line: int
    column: int
    reader: str
    inline_pin: bool = True
    reader_identity: str | None = None
    dependency: str = ""


class PlannedUpstream(ValueModel):
    """An upstream data clause resolved against the experiment it reads.

    Parameters
    ----------
    name : str
        The parameter, site, or experiment local it gives a value to.
    experiment : str
        The name of the experiment whose result it reads, in the module that
        declares it.
    module : str
        The module declaring that experiment, as `module_display` spells it:
        the reader's own module for an undotted name.
    file : str
        The file declaring that experiment, resolved.
    select : str or None
        The projection of a fit, or None for the value of a run.
    points : tuple[int, ...]
        For each point of the reading experiment, in its sweep order, the
        position of the upstream point it reads among the upstream's points.
    value_type : TypeExpr or None
        The checked type of a run's value, or None for a projection of a
        fit, which is read at the types it fills.
    line : int
        The clause's line.
    column : int
        The clause's column.
    """

    name: str
    experiment: str
    module: str
    file: str
    select: str | None
    points: tuple[int, ...]
    line: int
    column: int
    value_type: TypeExpr | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )


class PlannedReport(dx.Model):
    """A value a fit evaluates at each retained draw and summarizes.

    Parameters
    ----------
    name : str
        The name it is summarized under, beside the sites.
    item : int or None
        The position of the returned item it reads, or None for the value
        of the program's ``report`` step of that name.
    """

    name: str
    item: int | None = None


class PointValue(dx.Model):
    """One value given by name at a point.

    Parameters
    ----------
    name : str
        The parameter or site.
    value : str
        The value as canonical JSON text.
    """

    name: str
    value: str


class PlannedEvidence(dx.Model):
    """One checked ``evidence`` clause.

    Parameters
    ----------
    estimator : str
        The registered estimator.
    options : tuple[PointValue, ...]
        Its options after defaults, sorted by name.
    compare : str | None
        The sweep whose arms are the compared models, or None.
    units : str | None
        The sweep whose arms are the units of a random-effects comparison,
        or None.
    prior : tuple[float, ...]
        The prior over the compared models: probabilities for a fixed
        effects comparison, Dirichlet counts for a random-effects one;
        empty for the uniform default.
    line : int
        The clause's line.
    column : int
        The clause's column.
    """

    estimator: str
    options: tuple[PointValue, ...]
    compare: str | None = None
    units: str | None = None
    prior: tuple[float, ...] = ()
    line: int = 0
    column: int = 0

    def option_values(self) -> dict[str, OptionValue]:
        """The estimator's options as values.

        Returns
        -------
        dict[str, OptionValue]
            Each option's value, by name.
        """
        return {
            item.name: cast(OptionValue, json.loads(item.value))
            for item in self.options
        }


class ExperimentPoint(dx.Model):
    """One run of an experiment: one point of its sweeps' product.

    Parameters
    ----------
    index : tuple[int, ...]
        The position of each sweep's value, in sweep order; empty for an
        experiment without sweeps.
    sweep : tuple[PointValue, ...]
        The swept values at this point.
    hash : str
        The point hash.
    """

    index: tuple[int, ...]
    sweep: tuple[PointValue, ...]
    hash: str

    @property
    def label(self) -> str:
        """The point as ``name=value`` pairs.

        Returns
        -------
        str
            The swept values, or empty for the single point of an
            experiment without sweeps.
        """
        return ", ".join(f"{item.name}={item.value}" for item in self.sweep)


class SourceFile(dx.Model):
    """A source file of the program an experiment runs.

    Parameters
    ----------
    path : str
        The file.
    module : str
        The module it is.
    digest : str
        The BLAKE3 digest of its bytes.
    swhid : str
        Its Software Heritage content identifier, ``swh:1:cnt:<sha1_git>``,
        which names the file in the Software Heritage archive once it is
        archived.
    """

    path: str
    module: str
    digest: str
    swhid: str


class ExperimentPlan(ValueModel):
    """An experiment resolved against its program, ready to run or hash.

    Parameters
    ----------
    name : str
        The experiment's name.
    file : str
        The file declaring it.
    line : int
        Its line.
    program_line : int
        The line of its ``program`` clause.
    root : str
        The module declaring it.
    entry : str
        The entry it runs, a flat-program name (the handler-installing
        computation when the experiment installs handlers).
    program : str
        The entry its ``program`` clause names, a flat-program name.
    entry_kind : Literal["program", "computation"]
        Whether the entry is a program or a computation.
    entry_hash : str
        The content hash of the entry; for a fit, combined with the
        interpretation bindings and the source's statement digest.
    method : str
        The inference method.
    kind : MethodKind
        Whether the method runs the entry or fits it.
    options : tuple[PointValue, ...]
        Every option of the method after defaults, sorted by name.
    seed : int
        The seed.
    data : tuple[PlannedData, ...]
        The data clauses.
    fixed : tuple[PointValue, ...]
        The fixed values.
    points : tuple[ExperimentPoint, ...]
        The runs, in sweep order.
    hash : str
        The experiment's hash.
    sources : tuple[SourceFile, ...]
        The source files of the program.
    links : tuple[ExperimentLink, ...]
        The holes filled.
    handlers : tuple[str, ...]
        The handlers installed, as ``instance with handler``, outermost
        first.
    preparation : tuple[PlannedPreparation, ...]
        The checked computation stages that bind prepared program inputs.
    module : QiecModule
        The checked module the entry runs in.
    model : Model | None
        For a fit, the live model of the program, compared by identity.
    upstreams : tuple[PlannedUpstream, ...]
        The data clauses that read other experiments' results.
    upstream_plans : tuple[ExperimentPlan, ...]
        The plan of the experiment each upstream clause reads, aligned with
        ``upstreams``, compared by identity.
    indexing : tuple[str, ...]
        The sweeps the entry does not take, which only index the points of
        the experiments the upstream clauses read.
    reports : tuple[PlannedReport, ...]
        For a fit, the values evaluated at each retained draw: the
        program's ``report`` values, then its returned values that are not
        its sites or parameters.
    report_entry : str or None
        The entry a fit runs at each draw to read them: the program, or
        its report entry when it has ``report`` steps.
    evidence : tuple[PlannedEvidence, ...]
        The evidence estimators each fit is reported with.
    nulls : tuple[PlannedNull, ...]
        The resampling nulls each point computes, with their options.
    """

    name: str
    file: str
    line: int
    program_line: int
    root: str
    entry: str
    program: str
    entry_kind: Literal["program", "computation"]
    entry_hash: str
    method: str
    kind: MethodKind
    options: tuple[PointValue, ...]
    seed: int
    data: tuple[PlannedData, ...]
    fixed: tuple[PointValue, ...]
    points: tuple[ExperimentPoint, ...]
    hash: str
    sources: tuple[SourceFile, ...]
    links: tuple[ExperimentLink, ...]
    handlers: tuple[str, ...]
    module: QiecModule = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    model: Model | None = dx.field(default=None, opaque=True, extras=OPAQUE_BY_IDENTITY)
    locked: bool = False
    preparation: tuple[PlannedPreparation, ...] = ()
    upstreams: tuple[PlannedUpstream, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    indexing: tuple[str, ...] = ()
    reports: tuple[PlannedReport, ...] = ()
    report_entry: str | None = None
    upstream_plans: tuple[ExperimentPlan, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    evidence: tuple[PlannedEvidence, ...] = ()
    nulls: tuple[PlannedNull, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def option_values(self) -> dict[str, OptionValue]:
        """The method's options as values.

        Returns
        -------
        dict[str, OptionValue]
            Each option's value, by name.
        """
        return {
            item.name: cast(OptionValue, json.loads(item.value))
            for item in self.options
        }


def swhid(data: bytes) -> str:
    """The Software Heritage identifier of a file's content.

    Parameters
    ----------
    data : bytes
        The file's bytes.

    Returns
    -------
    str
        ``swh:1:cnt:`` and the SHA-1 of the git blob of the bytes, the
        intrinsic identifier the archive gives the content.
    """
    header = f"blob {len(data)}\0".encode("ascii")
    return "swh:1:cnt:" + hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


def declared_experiments(path: str | Path) -> tuple[ExperimentDecl, ...]:
    """The experiments a module file declares, read without resolving them.

    Parameters
    ----------
    path : str | Path
        A ``.qvr`` or ``.qvr.md`` file.

    Returns
    -------
    tuple[ExperimentDecl, ...]
        Its experiments, in source order.

    Raises
    ------
    OSError
        If the file cannot be read.
    ParseError
        If it does not parse.
    """
    return parse(read_module_text(path), str(path)).experiments


def _select(
    experiments: tuple[ExperimentDecl, ...], name: str | None, file: str
) -> ExperimentDecl:
    if name is None:
        if len(experiments) == 1:
            return experiments[0]
        names = ", ".join(item.name for item in experiments) or "none"
        raise ExperimentError(
            "experiment-unknown",
            f"name the experiment to run; the module declares {names}",
            file=file,
        )
    for experiment in experiments:
        if experiment.name == name:
            return experiment
    names = ", ".join(item.name for item in experiments) or "none"
    raise ExperimentError(
        "experiment-unknown",
        f"the module declares no experiment {name!r}; it declares {names}",
        file=file,
    )


type _Node = dx.Model | tuple[_Node, ...] | str | int | float | bool | None


def _substitute(node: _Node, mapping: Mapping[str, QiecTypeExpr]) -> _Node:
    """Replace type names bound by a handler's telescope in a syntax tree.

    Parameters
    ----------
    node : _Node
        A type expression or one of its parts.
    mapping : Mapping[str, QiecTypeExpr]
        Each binder's name with the static argument it is applied to.

    Returns
    -------
    _Node
        The node with every ``QiecTypeName`` naming a binder replaced.
    """
    if isinstance(node, QiecTypeName) and node.name in mapping:
        return mapping[node.name]
    if isinstance(node, tuple):
        return tuple(_substitute(item, mapping) for item in node)
    if isinstance(node, dx.Model):
        changes = {
            field: _substitute(getattr(node, field), mapping)
            for field in type(node).__field_specs__
        }
        return node.with_(**changes)
    return node


def _named(statements: tuple[Statement, ...], name: str) -> Statement | None:
    return next(
        (
            statement
            for statement in statements
            if isinstance(statement, ProgramDecl | QiecComputationDecl)
            and statement.name == name
        ),
        None,
    )


def _handler_result(
    installed: ExperimentHandler,
    declaration: QiecHandlerDecl,
    file: str,
) -> QiecTypeExpr:
    binders: tuple[QiecBinder, ...] = declaration.binders
    arguments = installed.handler.static_arguments
    if len(arguments) != len(binders):
        raise ExperimentError(
            "experiment-handler",
            f"handler {installed.handler.name} takes {len(binders)} static "
            f"argument(s) and the experiment gives {len(arguments)}",
            file=file,
            line=installed.line,
            column=installed.col,
        )
    mapping: dict[str, QiecTypeExpr] = {}
    for binder, argument in zip(binders, arguments, strict=True):
        if isinstance(argument, QiecTypeExpr):
            mapping[str(binder.name)] = argument
    return cast(QiecTypeExpr, _substitute(declaration.output_type, mapping))


def _check_extent_clauses(
    experiment: ExperimentDecl, extents: frozenset[str], file: str
) -> None:
    """Refuse a clause giving a static extent anything but a natural number.

    A computation's static extent is a natural number the run reads off
    the data it shapes; an experiment fixes or sweeps one only by a
    natural-number literal, since a data, upstream, or ``let`` clause
    fills a parameter, not an extent.

    Parameters
    ----------
    experiment : ExperimentDecl
        The experiment.
    extents : frozenset[str]
        The names of the computation's index binders.
    file : str
        The file declaring the experiment, for diagnostics.

    Raises
    ------
    ExperimentError
        With code ``experiment-name`` if a data, upstream, or ``let``
        clause binds an extent, or a ``fix`` or ``sweep`` gives one a value
        that is not a natural number.
    """
    if not extents:
        return
    bound = (
        *((item.name, item.line, item.col) for item in experiment.data),
        *((item.binder.name, item.line, item.col) for item in experiment.bindings),
    )
    for item_name, line, column in bound:
        if item_name in extents:
            raise ExperimentError(
                "experiment-name",
                f"{item_name} is a static extent of {experiment.program}; give "
                f"it with fix or sweep, or leave it to the data it shapes",
                file=file,
                line=line,
                column=column,
            )
    literals = (
        *((item.name, (item.value,), item.line, item.col) for item in experiment.fixed),
        *((item.name, item.values, item.line, item.col) for item in experiment.sweeps),
    )
    for item_name, texts, line, column in literals:
        if item_name not in extents:
            continue
        for text in texts:
            value = json.loads(text)
            if type(value) is not int or value < 0:
                raise ExperimentError(
                    "experiment-name",
                    f"{item_name} is a static extent of {experiment.program}, "
                    f"a natural number, and is given {text}",
                    file=file,
                    line=line,
                    column=column,
                )


def _wrapper(
    experiment: ExperimentDecl,
    entry: QiecComputationDecl,
    statements: tuple[Statement, ...],
    file: str,
) -> QiecComputationDecl:
    """The computation that runs an entry under an experiment's handlers.

    Parameters
    ----------
    experiment : ExperimentDecl
        The experiment, with at least one ``handle`` clause.
    entry : QiecComputationDecl
        The entry.
    statements : tuple[Statement, ...]
        The flat program's statements.
    file : str
        The experiment's file.

    Returns
    -------
    QiecComputationDecl
        ``define <name>.entry(params) : T !row`` whose body installs
        each handler (the first clause outermost) around a call of the
        entry. Its row is the entry's, without the handled instances and
        with the rows the handlers' clauses perform; its result is the
        outermost handler's output type.

    Raises
    ------
    ExperimentError
        With code ``experiment-handler`` if a clause names no handler, the
        entry takes static parameters, or a handler's static arguments do
        not match its telescope.
    """
    if entry.binders:
        raise ExperimentError(
            "experiment-handler",
            f"{entry.name} takes static parameters, and an experiment runs a "
            "closed entry; install the handlers around a define with no "
            "static parameters",
            file=file,
            line=experiment.program_line,
        )
    handlers: dict[str, QiecHandlerDecl] = {
        statement.name: statement
        for statement in statements
        if isinstance(statement, QiecHandlerDecl)
    }
    result: QiecTypeExpr = entry.result_type
    handled: set[str] = set()
    introduced = []
    for installed in reversed(experiment.handlers):
        declaration = handlers.get(installed.handler.name)
        if declaration is None:
            raise ExperimentError(
                "experiment-handler",
                f"{installed.handler.name} names no handler",
                file=file,
                line=installed.line,
                column=installed.col,
            )
        result = _handler_result(installed, declaration, file)
        handled.add(installed.instance)
        introduced.extend(declaration.introduced.entries)
    entries = [item for item in entry.effects.entries if item.instance not in handled]
    seen = {item.instance for item in entries}
    for item in introduced:
        if item.instance not in seen:
            entries.append(item)
            seen.add(item.instance)
    body: QiecCallComputation | QiecHandleComputation = QiecCallComputation(
        callee=entry.name,
        arguments=tuple(
            LetExprVar(name=parameter.name, line=experiment.program_line)
            for parameter in entry.parameters
        ),
        line=experiment.program_line,
    )
    for installed in reversed(experiment.handlers):
        body = QiecHandleComputation(
            instance=installed.instance,
            handler=installed.handler,
            body=body,
            line=installed.line,
            col=installed.col,
        )
    name = member_name(experiment.name, WRAPPER_MEMBER)
    if any(getattr(statement, "name", None) == name for statement in statements):
        raise ExperimentError(
            "experiment-handler",
            f"the program declares {name}, the name of the computation that "
            f"installs experiment {experiment.name}'s handlers; rename one",
            file=file,
            line=experiment.line,
            column=experiment.col,
        )
    return QiecComputationDecl(
        name=name,
        parameters=entry.parameters,
        result_type=result,
        effects=QiecEffectRow(
            entries=tuple(entries),
            tail=entry.effects.tail,
            lacks=entry.effects.lacks,
        ),
        body=body,
        line=experiment.line,
        col=experiment.col,
    )


def _options(
    method: ExperimentMethod, experiment: ExperimentDecl, file: str
) -> tuple[PointValue, ...]:
    """Every option of the method after defaults, checked against its declaration.

    Parameters
    ----------
    method : ExperimentMethod
        The method.
    experiment : ExperimentDecl
        The experiment.
    file : str
        The experiment's file.

    Returns
    -------
    tuple[PointValue, ...]
        Each option's value as canonical JSON, sorted by name; an optional
        bound left unset is ``null``.

    Raises
    ------
    ExperimentError
        With code ``experiment-option``, as `checked_options` raises.
    """
    return checked_options(method.name, method.options, experiment.infer.options, file)


def checked_options(
    owner: str,
    declared: tuple[MethodOption, ...],
    given: tuple[ExperimentValue, ...],
    file: str,
) -> tuple[PointValue, ...]:
    """Options written in a clause, checked against their declarations.

    Parameters
    ----------
    owner : str
        What declares the options (a method, an evidence estimator, a
        resampling null), for diagnostics.
    declared : tuple[MethodOption, ...]
        The declared options.
    given : tuple[ExperimentValue, ...]
        The options the clause writes, in source order.
    file : str
        The experiment's file.

    Returns
    -------
    tuple[PointValue, ...]
        Each declared option's value after defaults, as canonical JSON,
        sorted by name; an optional bound left unset is ``null``.

    Raises
    ------
    ExperimentError
        With code ``experiment-option`` for an option that is not declared,
        one given twice, a value of the wrong type, a number outside the
        option's bounds, or a string that is not one of its choices.
    """
    by_name = {option.name: option for option in declared}
    values: dict[str, OptionValue] = {}
    for item in given:
        option = by_name.get(item.name)
        if option is None:
            names = ", ".join(entry.name for entry in declared) or "none"
            raise ExperimentError(
                "experiment-option",
                f"{owner} has no option {item.name!r}; its options are {names}",
                file=file,
                line=item.line,
                column=item.col,
            )
        if item.name in values:
            raise ExperimentError(
                "experiment-option",
                f"option {item.name!r} is given twice",
                file=file,
                line=item.line,
                column=item.col,
            )
        value = json.loads(item.value)
        valid = (
            (option.type == "bool" and isinstance(value, bool))
            or (
                option.type == "int"
                and isinstance(value, int)
                and not isinstance(value, bool)
            )
            or (
                option.type == "float"
                and isinstance(value, int | float)
                and not isinstance(value, bool)
            )
            or (option.type == "string" and isinstance(value, str))
        )
        if not valid:
            raise ExperimentError(
                "experiment-option",
                f"option {item.name!r} of {owner} is a {option.type}, not {item.value}",
                file=file,
                line=item.line,
                column=item.col,
            )
        if isinstance(value, str):
            if option.choices and value not in option.choices:
                raise ExperimentError(
                    "experiment-option",
                    f"option {item.name!r} of {owner} is one of "
                    f"{', '.join(repr(choice) for choice in option.choices)}, "
                    f"not {item.value}",
                    file=file,
                    line=item.line,
                    column=item.col,
                )
        elif not isinstance(value, bool) and not option.admits(value):
            raise ExperimentError(
                "experiment-option",
                f"option {item.name!r} of {owner} is {option.bounds()}, "
                f"not {item.value}",
                file=file,
                line=item.line,
                column=item.col,
            )
        values[item.name] = (
            float(value) if option.type == "float" else cast(OptionValue, value)
        )
    resolved = {
        option.name: values.get(option.name, option.default) for option in declared
    }
    return tuple(
        PointValue(name=name, value=json.dumps(resolved[name]))
        for name in sorted(resolved)
    )


def _seeded(options: tuple[PointValue, ...], seed: int) -> tuple[PointValue, ...]:
    """A null's options with an omitted seed resolved to the experiment's.

    Parameters
    ----------
    options : tuple[PointValue, ...]
        The checked options; ``seed`` is ``null`` when omitted.
    seed : int
        The experiment's seed.

    Returns
    -------
    tuple[PointValue, ...]
        The options, ``seed`` an integer, so writing the experiment's seed
        out does not change the hash.
    """
    return tuple(
        item.with_(value=json.dumps(seed))
        if item.name == "seed" and item.value == "null"
        else item
        for item in options
    )


def _evidence(
    experiment: ExperimentDecl, kind: MethodKind, file: str
) -> tuple[PlannedEvidence, ...]:
    """Check the experiment's ``evidence`` clauses.

    Parameters
    ----------
    experiment : ExperimentDecl
        The experiment.
    kind : MethodKind
        The kind of its inference method.
    file : str
        The experiment's file.

    Returns
    -------
    tuple[PlannedEvidence, ...]
        One plan per clause, in source order.

    Raises
    ------
    ExperimentError
        With code ``experiment-evidence`` if the method does not fit a
        posterior, the estimator is not registered or is named twice, a
        comparison entry is unknown or names no sweep, the compared and
        unit sweeps coincide, units are given without models, or the prior
        has the wrong length or a value that is not positive; with code
        ``experiment-option`` as `checked_options` raises.
    """
    planned: list[PlannedEvidence] = []
    sweeps = {sweep.name: sweep for sweep in experiment.sweeps}
    for clause in experiment.evidence:

        def refuse(
            message: str, line: int = clause.line, column: int = clause.col
        ) -> ExperimentError:
            return ExperimentError(
                "experiment-evidence", message, file=file, line=line, column=column
            )

        if kind != "fit":
            raise refuse(
                "evidence is estimated from a fit of a program's posterior; "
                f"infer {experiment.infer.method} does not fit one"
            )
        estimator = evidence_estimator(clause.estimator)
        if estimator is None:
            names = ", ".join(item.name for item in evidence_estimators())
            raise refuse(
                f"no evidence estimator {clause.estimator!r}; the estimators are {names}"
            )
        if any(item.estimator == clause.estimator for item in planned):
            raise refuse(f"evidence {clause.estimator} is given twice")
        settings: dict[str, str] = {}
        for entry in clause.comparison:
            if entry.name not in ("compare", "units", "prior"):
                raise refuse(
                    f"a comparison takes compare, units, and prior, not {entry.name!r}",
                    entry.line,
                    entry.col,
                )
            if entry.name in settings:
                raise refuse(f"{entry.name} is given twice", entry.line, entry.col)
            settings[entry.name] = entry.value
            if entry.name in ("compare", "units"):
                swept = json.loads(entry.value)
                if not isinstance(swept, str) or swept not in sweeps:
                    raise refuse(
                        f"{entry.name} names a sweep of the experiment, not {entry.value}",
                        entry.line,
                        entry.col,
                    )
        compare = json.loads(settings["compare"]) if "compare" in settings else None
        units = json.loads(settings["units"]) if "units" in settings else None
        if units is not None and compare is None:
            raise refuse("units are compared across models: name them with compare")
        if units is not None and units == compare:
            raise refuse("the compared models and the units are different sweeps")
        prior: tuple[float, ...] = ()
        if "prior" in settings:
            if compare is None:
                raise refuse("a prior is over compared models: name them with compare")
            values = json.loads(settings["prior"])
            arms = len(sweeps[compare].values)
            if (
                not isinstance(values, list)
                or len(values) != arms
                or not all(
                    isinstance(value, int | float)
                    and not isinstance(value, bool)
                    and value > 0
                    for value in values
                )
            ):
                raise refuse(
                    f"the prior is a list of {arms} positive numbers, one per arm "
                    f"of {compare}, not {settings['prior']}"
                )
            prior = tuple(float(value) for value in values)
        planned.append(
            PlannedEvidence(
                estimator=estimator.name,
                options=checked_options(
                    f"evidence {estimator.name}",
                    estimator.options,
                    clause.options,
                    file,
                ),
                compare=compare,
                units=units,
                prior=prior,
                line=clause.line,
                column=clause.col,
            )
        )
    return tuple(planned)


def point_hash(
    *,
    kind: MethodKind,
    entry_hash: str,
    data: tuple[PlannedData, ...],
    values: tuple[PointValue, ...],
    method: str,
    options: tuple[PointValue, ...],
    seed: int,
    upstream: tuple[tuple[str, str, str], ...] = (),
    reports: tuple[str, ...] = (),
    evidence: tuple[PlannedEvidence, ...] = (),
    nulls: tuple[PlannedNull, ...] = (),
) -> str:
    """The hash of one run of an experiment.

    Parameters
    ----------
    kind : MethodKind
        Whether the run runs or fits the entry.
    entry_hash : str
        The entry's content hash.
    data : tuple[PlannedData, ...]
        The data clauses, each with its pin.
    values : tuple[PointValue, ...]
        The fixed and swept values.
    method : str
        The inference method.
    options : tuple[PointValue, ...]
        Its options after defaults.
    seed : int
        The seed.
    upstream : tuple[tuple[str, str, str], ...]
        For each data clause that reads another experiment, the name it
        binds, its projection (empty for a run's value), and the hash of
        the upstream point it reads.
    reports : tuple[str, ...]
        The names of the values a fit evaluates at each draw and
        summarizes, in order.
    evidence : tuple[PlannedEvidence, ...]
        The evidence estimators and their options.
    nulls : tuple[PlannedNull, ...]
        The resampling nulls: each one's name, computations' digest, and
        options other than ``chunk``, which changes how many elements one
        pass evaluates and not the result.

    Returns
    -------
    str
        The digest of the experiment format and every input, each list
        sorted by name, so the order clauses are written in does not
        change it. The upstream points and the reports enter only when
        there are any, so an experiment without them keeps its hash.

    Raises
    ------
    ExperimentError
        With code ``experiment-data-pin`` if a data clause has no pin.
    """
    pins: list[list[str]] = []
    for item in data:
        if item.pin is None:
            raise ExperimentError(
                "experiment-data-pin",
                f"data {item.name} is not pinned",
                line=item.line,
                column=item.column,
            )
        pins.append(
            [
                item.name,
                item.reader,
                item.pin.algorithm,
                item.pin.digest,
            ]
        )
    inputs: dict[str, CoreJson] = {
        "format": EXPERIMENT_FORMAT,
        "kind": kind,
        "entry": entry_hash,
        "data": cast(CoreJson, sorted(pins)),
        "values": cast(CoreJson, sorted([item.name, item.value] for item in values)),
        "method": method,
        "options": cast(CoreJson, [[item.name, item.value] for item in options]),
        "seed": seed,
    }
    if upstream:
        inputs["upstream"] = cast(CoreJson, sorted(list(item) for item in upstream))
    if reports:
        inputs["reports"] = cast(CoreJson, list(reports))
    if evidence:
        inputs["evidence"] = cast(
            CoreJson,
            sorted(
                [item.estimator, [[o.name, o.value] for o in item.options]]
                for item in evidence
            ),
        )
    if nulls:
        inputs["nulls"] = cast(
            CoreJson,
            sorted(
                [
                    item.source.name,
                    item.digest,
                    [[o.name, o.value] for o in item.options if o.name != "chunk"],
                ]
                for item in nulls
            ),
        )
    return tagged_digest("experiment-point", cast(CoreJson, inputs))


def experiment_hash(points: tuple[ExperimentPoint, ...]) -> str:
    """The hash of an experiment: its points' hashes in sweep order.

    Parameters
    ----------
    points : tuple[ExperimentPoint, ...]
        The experiment's points.

    Returns
    -------
    str
        The digest of the point hashes with their indices.
    """
    return tagged_digest(
        "experiment",
        [[list(point.index), point.hash] for point in points],
    )


def _sources(flat: FlatProgram) -> tuple[SourceFile, ...]:
    files: list[SourceFile] = []
    for span in flat.source_map.spans:
        path = Path(span.label)
        if not path.is_file():
            continue
        data = path.read_bytes()
        files.append(
            SourceFile(
                path=str(path),
                module=module_display(span.module),
                digest=content_digest(data),
                swhid=swhid(data),
            )
        )
    return tuple(files)


def lock_experiment(
    path: str | Path,
    name: str | None,
    *,
    update: bool = False,
    roots: tuple[str | Path, ...] | None = None,
) -> Path:
    """Write generated file pins for a single experiment.

    Parameters
    ----------
    path : str | Path
        The module file declaring the experiment.
    name : str | None
        The experiment; the only one the file declares when None.
    update : bool
        Whether changed files replace their entries.
    roots : tuple[str | Path, ...] | None
        The directories module paths are relative to, as for
        `plan_experiment`.

    Returns
    -------
    Path
        The reader's lockfile, which records the data and reference
        clauses of the experiment and the table of every table-backed
        relation its module graph declares. Each experiment it reads through
        an upstream data clause, in its module or another, has its clauses
        recorded in its own module's lockfile in the same way.

    Raises
    ------
    ExperimentError
        If an upstream data clause names no experiment (see
        `upstream_experiment`), or a locked file changed and ``update`` is
        false.
    """
    pending: list[tuple[Path, ExperimentDecl]] = [
        (Path(path), _select(declared_experiments(path), name, str(path)))
    ]
    seen: set[tuple[str, str]] = set()
    written: Path | None = None
    while pending:
        file, declared = pending.pop(0)
        key = (str(file.resolve()), declared.name)
        if key in seen:
            continue
        seen.add(key)
        links = {link.hole: link.module for link in declared.links}
        packaged = load_package_file(file, links=links) if roots is None else None
        graph = (
            packaged
            if packaged is not None
            else load_file_graph(file, roots=roots, links=links)
        )
        relations = relation_tables(str(file), interpret(graph))
        lock = write_lock(file, declared, update=update, relations=relations)
        if written is None:
            written = lock
        # each upstream's pins go to its own module's lockfile
        for clause, upstream in declared.upstream_data():
            target, source = upstream_experiment(
                graph,
                str(file),
                upstream.experiment,
                line=clause.line,
                column=clause.col,
            )
            pending.append((Path(target.file), source))
    assert written is not None
    return written


def _planned_data(
    file: str, experiment: str, item: ExperimentData, *, locked: bool
) -> PlannedData:
    source = item.source
    if isinstance(source, ExperimentDataDependency):
        resolved = resolve_dependency(
            file, item.name, source.name, line=item.line, column=item.col
        )
        path = Path(resolved.location)
        content = Path(resolved.content)
        written = f'dependency "{source.name}"'
        inline_pin = False
    else:
        assert isinstance(source, ExperimentDataFile)
        path = (Path(file).resolve().parent / source.path).resolve()
        content = path
        written = source.path
        inline_pin = source.pin is not None
    reader = checked_data_reader(content)
    try:
        identity = reader.identity() if reader is not None else None
    except (OSError, ValueError) as error:
        raise ExperimentError(
            "experiment-data-read",
            str(error),
            file=file,
            line=item.line,
            column=item.col,
        ) from error
    return PlannedData(
        name=item.name,
        path=str(path),
        written=written,
        pin=resolve_pin(file, experiment, item, locked=locked),
        inline_pin=inline_pin,
        line=item.line,
        column=item.col,
        reader=data_reader_key(content),
        reader_identity=identity,
        dependency=source.name if isinstance(source, ExperimentDataDependency) else "",
    )


def relation_tables(file: str, flat: FlatProgram) -> tuple[RelationTable, ...]:
    """The table-backed relations of a flat program, with their files.

    Parameters
    ----------
    file : str
        The root module's file.
    flat : FlatProgram
        The interpreted module graph.

    Returns
    -------
    tuple[RelationTable, ...]
        Each relation that reads a table, in program order, with the
        module file that declares it and the table's path relative to
        that file's directory.

    Raises
    ------
    ExperimentError
        With code ``experiment-data-read`` if a relative table path cannot
        be anchored because the module was not read from a file.
    """

    tables: list[RelationTable] = []
    for statement in flat.module.statements:
        if not isinstance(statement, QiecRelationDecl) or statement.source is None:
            continue
        location = flat.source_map.locate(statement.line, statement.col)
        declaring = location.file if location is not None else file
        line = location.line if location is not None else statement.line
        try:
            table = table_path(statement, file)
        except RelationExpansionError as error:
            raise ExperimentError(
                "experiment-data-read",
                str(error),
                file=declaring,
                line=line,
                column=statement.col,
            ) from error
        directory = Path(declaring).resolve().parent
        try:
            written = table.resolve().relative_to(directory).as_posix()
        except ValueError:
            written = table.resolve().as_posix()
        tables.append(
            RelationTable(
                module=str(Path(declaring).resolve()),
                name=statement.name.rpartition(":")[2],
                path=written,
                table=str(table.resolve()),
                inline=statement.pin is not None,
                line=line,
                column=statement.col,
            )
        )
    return tuple(tables)


class ExperimentModules(Protocol):
    """Where the checked module an experiment plans with comes from."""

    def checked(
        self,
        flat: FlatProgram,
        path: Path,
        roots: tuple[str | Path, ...] | None,
        name: str | None,
        module_name: str,
        file: str,
    ) -> QiecModule | None:
        """The checked module of an experiment's program.

        Parameters
        ----------
        flat : FlatProgram
            The interpreted program, with the experiment's wrapper.
        path : Path
            The experiment's file.
        roots : tuple[str | Path, ...] or None
            The module search roots.
        name : str or None
            The experiment selected.
        module_name : str
            The module's name.
        file : str
            The file, for diagnostics.

        Returns
        -------
        QiecModule or None
            The checked module, or ``None`` when the program lowers to none.
        """
        ...


class DirectExperimentModules:
    """Checked modules made on each request and kept nowhere."""

    def checked(
        self,
        flat: FlatProgram,
        path: Path,
        roots: tuple[str | Path, ...] | None,
        name: str | None,
        module_name: str,
        file: str,
    ) -> QiecModule | None:
        """Check the experiment's program.

        Parameters
        ----------
        flat : FlatProgram
            The interpreted program, with the experiment's wrapper.
        path : Path
            The experiment's file, which only a keeping provider reads.
        roots : tuple[str | Path, ...] or None
            The module search roots, which only a keeping provider reads.
        name : str or None
            The experiment selected, which only a keeping provider reads.
        module_name : str
            The module's name.
        file : str
            The file, for diagnostics.

        Returns
        -------
        QiecModule or None
            The checked module, or ``None`` when the program lowers to none.
        """
        return Compiler(
            flat.module, module_name=module_name, file_path=file
        ).qiec_module


_EXPERIMENT_MODULES: ContextVar[ExperimentModules] = ContextVar(
    "experiment_modules", default=DirectExperimentModules()
)


@contextmanager
def using_experiment_modules(modules: ExperimentModules) -> Iterator[None]:
    """Read experiments' checked modules from ``modules`` within the block.

    A command that runs inside a project installs modules kept in the
    project's store, so a later plan of the same experiment reads its
    checked module instead of checking the program again.

    Parameters
    ----------
    modules : ExperimentModules
        The provider to use.

    Yields
    ------
    None
        Control, with ``modules`` installed.
    """
    token = _EXPERIMENT_MODULES.set(modules)
    try:
        yield
    finally:
        _EXPERIMENT_MODULES.reset(token)


def _summarizable(type_: TypeExpr) -> bool:
    """Whether a value of a type is numbers a fit can summarize."""
    shape = tensor_shape(type_)
    element = type_ if shape is None else shape[0]
    return number_kind(element) is not None


def _reports(
    module: QiecModule,
    entry: ProgramEntry,
    file: str,
    line: int,
    spell: Callable[[str], str],
) -> tuple[QiecModule, tuple[PlannedReport, ...], str | None]:
    """The values a fit of a program reports, and the entry that reads them.

    A ``report`` step's value is reported under its name. The returned
    value is reported too: each item of a labelled return under its label,
    and each item of an unlabelled return under its name, except an item
    that is a site or a parameter under its own name, which the fit
    already summarizes or reads.

    Parameters
    ----------
    module : QiecModule
        The experiment's checked module.
    entry : ProgramEntry
        The program the fit fits.
    file : str
        The experiment's file, for refusals.
    line : int
        The experiment's line, for refusals.
    spell : Callable[[str], str]
        How a refusal writes a stored name.

    Returns
    -------
    tuple[QiecModule, tuple[PlannedReport, ...], str | None]
        The module, with the program's report entry when it has ``report``
        steps; the reported values; and the entry to run at each draw, or
        None when nothing is reported.

    Raises
    ------
    ExperimentError
        With code ``experiment-report`` if a reported value is not numbers,
        or a return label names a site or a report of another value.
    """
    computations = {item.id: item for item in module.computations}
    result = computations[entry.computation].type.result
    returned: tuple[TypeExpr, ...] = ()
    if len(entry.return_names) == 1:
        returned = (result,)
    elif entry.return_names:
        components = product_components(result)
        if components is None or len(components) != len(entry.return_names):
            raise ExperimentError(
                "experiment-report",
                f"{entry.name} returns {len(entry.return_names)} labelled values "
                "but its result type is not a product of that many",
                file=file,
                line=line,
            )
        returned = components
    companion = next(
        (item for item in module.computations if item.name == f"{entry.name}.reports"),
        None,
    )
    reports: list[PlannedReport] = []
    types: list[TypeExpr] = []
    if companion is not None:
        record = cast(
            RecordType, cast(TypeApplication, companion.type.result).arguments[1]
        )
        for field in record.row.fields:
            reports.append(PlannedReport(name=field.label))
            types.append(field.type)
    sites = {site.name for site in entry.sites}
    parameters = {parameter.name for parameter in entry.parameters}
    reported = {item.name for item in reports}
    labels = entry.return_labels
    for position, name in enumerate(entry.return_names):
        label = name if labels is None else labels[position]
        if label == name and (name in sites or name in parameters):
            continue
        if label in reported:
            if name == label:
                # the returned name is the report of that name
                continue
            raise ExperimentError(
                "experiment-report",
                f"the return label {label} of {entry.name} is also the name of "
                "a report; rename one",
                file=file,
                line=line,
            )
        if label in sites:
            raise ExperimentError(
                "experiment-report",
                f"the return label {label} of {entry.name} names a site of the "
                "program, whose summary it would replace; rename the label",
                file=file,
                line=line,
            )
        reports.append(PlannedReport(name=label, item=position))
        types.append(returned[position])
        reported.add(label)
    for report, type_ in zip(reports, types, strict=True):
        if not _summarizable(type_):
            raise ExperimentError(
                "experiment-report",
                f"{report.name} of {spell(entry.name)} is a "
                f"{render_static(type_, spell)}, and a "
                "fit summarizes numbers; report a number or a tensor of numbers",
                file=file,
                line=line,
            )
    if not reports:
        return module, (), None
    if companion is None:
        return module, tuple(reports), entry.name
    variant = entry.with_(name=companion.name, computation=companion.id)
    return (
        module.with_(entries=(*module.entries, variant)),
        tuple(reports),
        companion.name,
    )


def read_files(plan: ExperimentPlan) -> tuple[tuple[str, PlannedData], ...]:
    """Every data clause an experiment's points read, through the experiments it reads.

    Parameters
    ----------
    plan : ExperimentPlan
        The experiment.

    Returns
    -------
    tuple[tuple[str, PlannedData], ...]
        Its own data clauses, then those of each experiment its upstream
        data clauses read, each file and pin once, in clause order, each
        with the file of the experiment that declares it, which a package
        data dependency is resolved from.
    """
    seen: set[tuple[str, str]] = set()
    files: list[tuple[str, PlannedData]] = []
    pending = [plan]
    while pending:
        current = pending.pop(0)
        for item in current.data:
            key = (item.path, "" if item.pin is None else item.pin.digest)
            if key not in seen:
                seen.add(key)
                files.append((current.file, item))
        pending.extend(current.upstream_plans)
    return tuple(files)


def _run_value_type(plan: ExperimentPlan) -> TypeExpr:
    """The checked type of the value a run experiment's entry returns.

    Parameters
    ----------
    plan : ExperimentPlan
        A run experiment.

    Returns
    -------
    TypeExpr
        The result type of its entry's computation.
    """
    if plan.entry_kind == "program":
        entry = next(item for item in plan.module.entries if item.name == plan.entry)
        computation = next(
            item for item in plan.module.computations if item.id == entry.computation
        )
    else:
        computation = next(
            item for item in plan.module.computations if item.name == plan.entry
        )
    return computation.type.result


def selected_site(select: str) -> str | None:
    """The site a projection of a fit names, or None for every site.

    Parameters
    ----------
    select : str
        ``mean``, ``mean(SITE)``, ``draws(K)``, or ``draws(K, SITE)``.

    Returns
    -------
    str | None
        ``SITE``, or None.
    """
    arguments = select.partition("(")[2].rstrip(")")
    names = [item.strip() for item in arguments.split(",") if item.strip()]
    if select.startswith("mean"):
        return names[0] if names else None
    return names[1] if len(names) > 1 else None


class ExperimentRef(dx.Model):
    """An experiment identified by the module that declares it.

    Two modules may each declare an experiment of one name, so an
    experiment is the pair of its declaring file and its name.

    Parameters
    ----------
    file : str
        The declaring file, resolved.
    name : str
        The experiment's name.
    module : str
        The declaring module, as `module_display` spells it.
    """

    file: str
    name: str
    module: str

    def spelled(self) -> str:
        """The experiment as a cycle across modules names it.

        Returns
        -------
        str
            ``module:experiment``.
        """
        return f"{self.module}:{self.name}"


def upstream_experiment(
    graph: ModuleGraph,
    file: str,
    experiment: str,
    *,
    line: int = 0,
    column: int = 0,
) -> tuple[ExperimentRef, ExperimentDecl]:
    """Resolve the experiment an upstream data clause names.

    An undotted name is an experiment of the reader's module. A dotted
    name ``P.e`` is split at its last dot, and ``P`` is resolved as a
    qualified reference of the reader's file is: the alias of an import
    (``import a.b as P``) or the path of an import without one
    (``import a.b`` makes ``a.b.e`` legal). The experiment is then ``e`` of
    the module that import names, read from that module's own file.

    Parameters
    ----------
    graph : ModuleGraph
        The reader's module graph.
    file : str
        The reader's file.
    experiment : str
        The name the clause writes.
    line : int
        The clause's line, for refusals.
    column : int
        The clause's column, for refusals.

    Returns
    -------
    tuple[ExperimentRef, ExperimentDecl]
        The experiment and its declaration, as the declaring file parses.

    Raises
    ------
    ExperimentError
        With code ``experiment-upstream`` if the prefix names no import of
        the reader, names a hole (whose module a link chooses, and which
        declares no experiments), names a module that is not a file, or the
        module declares no experiment of that name.
    """
    located = {"file": file, "line": line, "column": column}
    prefix = f"experiment {experiment}: "
    if "." not in experiment:
        own = str(Path(file).resolve())
        declared = declared_experiments(file)
        by_name = {item.name: item for item in declared}
        if experiment not in by_name:
            raise ExperimentError(
                "experiment-upstream",
                f"{prefix}the module declares no experiment of that name; it "
                "declares " + (", ".join(sorted(by_name)) or "none"),
                **located,
            )
        return (
            ExperimentRef(file=own, name=experiment, module=module_display(graph.root)),
            by_name[experiment],
        )
    qualifier, _, name = experiment.rpartition(".")
    imports = graph.checked[graph.root].imports
    matches = [
        item.module
        for item in imports
        if (item.record.alias or item.record.path) == qualifier
    ]
    if not matches:
        spelled = sorted({item.record.alias or item.record.path for item in imports})
        raise ExperimentError(
            "experiment-upstream",
            f"{prefix}{qualifier} names no import of the module; it imports "
            + (", ".join(spelled) or "nothing"),
            **located,
        )
    identity = matches[0]
    if isinstance(identity, HoleModule):
        raise ExperimentError(
            "experiment-upstream",
            f"{prefix}{qualifier} is a hole, whose module a link chooses; a "
            "hole declares no experiments",
            **located,
        )
    loaded = graph.loaded.get(identity)
    defining = None if loaded is None else loaded.source.file
    if defining is None:
        raise ExperimentError(
            "experiment-upstream",
            f"{prefix}{qualifier} is {module_display(identity)}, which is not "
            "read from a file, so it declares no experiments",
            **located,
        )
    declared = declared_experiments(defining)
    by_name = {item.name: item for item in declared}
    if name not in by_name:
        raise ExperimentError(
            "experiment-upstream",
            f"{prefix}{module_display(identity)} declares no experiment {name}; "
            "it declares " + (", ".join(sorted(by_name)) or "none"),
            **located,
        )
    return (
        ExperimentRef(
            file=str(Path(defining).resolve()),
            name=name,
            module=module_display(identity),
        ),
        by_name[name],
    )


def _upstreams(
    path: str | Path,
    experiment: ExperimentDecl,
    graph: ModuleGraph,
    *,
    roots: tuple[str | Path, ...] | None,
    locked: bool,
    reading: tuple[ExperimentRef, ...],
    planned: dict[tuple[str, str], ExperimentPlan],
) -> tuple[tuple[PlannedUpstream, ...], tuple[ExperimentPlan, ...]]:
    """Resolve the data clauses of an experiment that read other experiments.

    An upstream experiment is planned exactly as a direct run of it would
    be, at the file that declares it: its point hashes are those of
    ``qvr experiment run FILE:NAME``, its data clauses resolve against its
    own file and package, and its pins are its own module's.

    Parameters
    ----------
    path : str | Path
        The file declaring the experiment.
    experiment : ExperimentDecl
        The experiment.
    graph : ModuleGraph
        The module graph of the experiment's file, whose imports name the
        modules a dotted upstream reads from.
    roots : tuple[str | Path, ...] | None
        The module search roots.
    locked : bool
        Whether the upstream experiments are planned in locked mode.
    reading : tuple[ExperimentRef, ...]
        The experiments whose planning reached this one, outermost first,
        this one last.
    planned : dict[tuple[str, str], ExperimentPlan]
        The experiments planned so far, by declaring file and name.

    Returns
    -------
    tuple[tuple[PlannedUpstream, ...], tuple[ExperimentPlan, ...]]
        Each clause resolved, with the plan of the experiment it reads.

    Raises
    ------
    ExperimentError
        With code ``experiment-upstream`` if a clause names no experiment
        (see `upstream_experiment`), reads an experiment that reads it (a
        cycle, across any number of modules), reads a fit without a
        projection or a run with one, names a site the fit does not have,
        or reads a swept experiment whose sweeps this experiment does not
        repeat.
    """
    file = str(path)
    upstreams: list[PlannedUpstream] = []
    plans: list[ExperimentPlan] = []
    for clause, read in experiment.upstream_data():
        prefix = f"data {clause.name} <- experiment {read.experiment}: "
        located = {"file": file, "line": clause.line, "column": clause.col}
        target, declared = upstream_experiment(
            graph, file, read.experiment, line=clause.line, column=clause.col
        )
        keys = [(item.file, item.name) for item in reading]
        key = (target.file, target.name)
        if key in keys:
            cycle = (*reading[keys.index(key) :], target)
            across = len({item.file for item in cycle}) > 1
            spelled = " -> ".join(
                item.spelled() if across else item.name for item in cycle
            )
            raise ExperimentError(
                "experiment-upstream",
                f"{prefix}the experiments read one another ({spelled}), so none "
                "has a result to read first",
                **located,
            )
        source = planned.get(key)
        if source is None:
            source = _plan(
                target.file if target.file != str(Path(file).resolve()) else path,
                target.name,
                roots=roots,
                locked=locked,
                reading=reading,
                planned=planned,
            )
        value_type: TypeExpr | None = None
        if source.kind == "run":
            if read.select is not None:
                raise ExperimentError(
                    "experiment-upstream",
                    f"{prefix}{read.experiment} is a run, whose value is read as "
                    "it is; select projects a fit",
                    **located,
                )
            value_type = _run_value_type(source)
        elif source.kind == "fit":
            if read.select is None:
                raise ExperimentError(
                    "experiment-upstream",
                    f"{prefix}{read.experiment} is a fit, whose result is a "
                    "posterior; choose what to read with select=mean, "
                    "select=mean(SITE), select=draws(K), or select=draws(K, SITE)",
                    **located,
                )
            site = selected_site(read.select)
            assert source.model is not None
            sites = {item.name for item in source.model.schema.entry.sites} | {
                item.name for item in source.reports
            }
            if site is not None and site not in sites:
                raise ExperimentError(
                    "experiment-upstream",
                    f"{prefix}{source.program} has no site or report {site}; it "
                    "has " + ", ".join(sorted(sites)),
                    **located,
                )
        else:
            raise ExperimentError(
                "experiment-upstream",
                f"{prefix}{read.experiment} is a {source.kind} experiment; a data "
                "clause reads the value of a run or a projection of a fit",
                **located,
            )
        mine = {sweep.name: sweep.values for sweep in experiment.sweeps}
        theirs = declared.sweeps
        for sweep in theirs:
            if mine.get(sweep.name) != sweep.values:
                values = ", ".join(sweep.values)
                raise ExperimentError(
                    "experiment-upstream",
                    f"{prefix}{read.experiment} sweeps {sweep.name} in [{values}], "
                    f"so {experiment.name} reads it point by point only with the "
                    f"same sweep {sweep.name} in [{values}]",
                    **located,
                )
        positions = {point.index: at for at, point in enumerate(source.points)}
        order = [sweep.name for sweep in experiment.sweeps]
        mapping = tuple(
            positions[tuple(index[order.index(sweep.name)] for sweep in theirs)]
            for index in itertools.product(
                *(range(len(sweep.values)) for sweep in experiment.sweeps)
            )
        )
        upstreams.append(
            PlannedUpstream(
                name=clause.name,
                experiment=target.name,
                module=target.module,
                file=target.file,
                select=read.select,
                points=mapping,
                line=clause.line,
                column=clause.col,
                value_type=value_type,
            )
        )
        plans.append(source)
    return tuple(upstreams), tuple(plans)


def read_planned_bytes(
    file: str, item: PlannedData, *, remedy: str | None = None
) -> tuple[str, bytes]:
    """Read a planned data clause's content and check it against its pin.

    Parameters
    ----------
    file : str
        The experiment's file, for refusals.
    item : PlannedData
        The clause.
    remedy : str or None
        How to accept an intentional change of the content.

    Returns
    -------
    tuple[str, bytes]
        The content's BLAKE3 digest and its bytes: a file's bytes, or for a
        package data dependency the content ``qvr.lock`` pins.

    Raises
    ------
    ExperimentError
        With code ``experiment-data-read`` if the content cannot be read,
        or ``experiment-data-pin`` if it differs from its pin or from
        ``qvr.lock``.
    """
    if not item.dependency:
        return read_pinned_bytes(
            Path(item.path),
            item.pin,
            origin=file,
            line=item.line,
            column=item.column,
            remedy=remedy,
        )
    data = dependency_content(
        file, item.name, item.dependency, line=item.line, column=item.column
    )
    digest = file_digest(data)
    check_pin(
        Path(item.path),
        item.pin,
        digest,
        origin=file,
        line=item.line,
        column=item.column,
        remedy=remedy,
    )
    return digest, data


def plan_experiment(
    path: str | Path,
    name: str | None = None,
    *,
    roots: tuple[str | Path, ...] | None = None,
    locked: bool = False,
) -> ExperimentPlan:
    """Resolve one experiment of a module file into a plan.

    Parameters
    ----------
    path : str | Path
        The ``.qvr`` or ``.qvr.md`` file declaring the experiment.
    name : str | None
        The experiment; the only one the file declares when None.
    roots : tuple[str | Path, ...] | None
        The directories module paths are relative to. When None, a module
        of a package is read in its package's build
        (`quivers.packages.workspace.load_package_file`), and any other
        file's imports are found below its own directory.
    locked : bool
        Require inline or generated pins for all declared files.

    Returns
    -------
    ExperimentPlan
        The plan, with every point's hash.

    Raises
    ------
    ExperimentError
        If the experiment does not exist, names no entry, gives a value to
        a name the entry does not have, leaves a computation's parameter
        without one, names an unknown method or option, leaves data
        unpinned in locked mode, installs a handler that does not apply, or runs a program
        with typed holes or unfilled holes.
    ModuleError
        If the module graph does not load or resolve.
    ManifestError
        If the manifest of the file's package is malformed.
    PackageError
        If an import or link of a package module crosses a package boundary
        the rules forbid, or its lockfile does not match the packages.
    ParseError
        If a module does not parse.
    CompileError
        If the program does not compile.
    """
    return _plan(path, name, roots=roots, locked=locked, reading=(), planned={})


def _plan(
    path: str | Path,
    name: str | None,
    *,
    roots: tuple[str | Path, ...] | None,
    locked: bool,
    reading: tuple[ExperimentRef, ...],
    planned: dict[tuple[str, str], ExperimentPlan],
) -> ExperimentPlan:
    """Plan one experiment, planning the experiments it reads first.

    Parameters
    ----------
    path : str | Path
        The file declaring the experiment.
    name : str | None
        The experiment; the only one the file declares when None.
    roots : tuple[str | Path, ...] | None
        The module search roots, as for `plan_experiment`.
    locked : bool
        Require inline or generated pins for all declared files.
    reading : tuple[ExperimentRef, ...]
        The experiments whose planning reached this one through their
        upstream data clauses, outermost first.
    planned : dict[tuple[str, str], ExperimentPlan]
        The experiments planned so far, by declaring file and name.

    Returns
    -------
    ExperimentPlan
        The plan.
    """
    file = str(path)
    declared = _select(declared_experiments(path), name, file)
    links = {link.hole: link.module for link in declared.links}
    packaged = load_package_file(path, links=links) if roots is None else None
    graph = (
        packaged
        if packaged is not None
        else load_file_graph(path, roots=roots, links=links)
    )
    flat = interpret(graph)
    if flat.unfilled:
        raise ExperimentError(
            "experiment-link",
            "the program needs holes no link fills: "
            + ", ".join(".".join(hole.path) for hole in flat.unfilled)
            + "; fill each with a `link <hole> = <module>` clause",
            file=file,
            line=declared.line,
            column=declared.col,
        )
    experiment = _select(flat.module.experiments, declared.name, file)
    statements = flat.module.statements
    target = _named(statements, experiment.program)
    if target is None:
        raise ExperimentError(
            "experiment-entry",
            f"{experiment.program} names no program or computation",
            file=file,
            line=experiment.program_line,
        )
    entry_name = experiment.program
    if experiment.handlers:
        if not isinstance(target, QiecComputationDecl):
            raise ExperimentError(
                "experiment-handler",
                f"{experiment.program} is a program, whose run fixes its "
                "handlers; an experiment installs handlers around a define",
                file=file,
                line=experiment.handlers[0].line,
                column=experiment.handlers[0].col,
            )
        wrapper = _wrapper(experiment, target, statements, file)
        entry_name = wrapper.name
        flat = flat.with_(module=flat.module.with_(statements=(*statements, wrapper)))
    module_name = flat.root_name
    check_module_language(flat, module_name=module_name, file_path=file)
    fitted = experiment_method(experiment.infer.method)
    lowering: PlaceholderLowering | None = None
    if fitted is not None and fitted.kind == "fit":
        # a fit lowers its program once: the plan names the lowering after
        # the file, the fit names the same lowering ``source``
        source = ProgramSource.of_graph(graph, links)
        lowering = program_lowerings().lowering(source, flat)
        checked, gap = lowering.named(module_name)
        module = (
            checked.module if gap is None else checked.module.with_(gap=gap.message)
        )
    else:
        module = _EXPERIMENT_MODULES.get().checked(
            flat, Path(path), roots, name, module_name, file
        )
    if module is None:
        raise ExperimentError(
            "experiment-entry",
            f"{experiment.program} is not an entry of the checked module",
            file=file,
            line=experiment.program_line,
        )
    try:
        refuse_holes(
            module,
            action="an experiment run",
            write=name_writer(flat.module.spellings),
            names=instance_names(module),
        )
    except HoleError as error:
        raise ExperimentError(
            "qiec-hole",
            str(error),
            file=file,
            line=experiment.line,
            column=experiment.col,
        ) from error
    method = experiment_method(experiment.infer.method)
    if method is None:
        names = ", ".join(item.name for item in experiment_methods())
        raise ExperimentError(
            "experiment-method",
            f"no inference method {experiment.infer.method!r}; the methods are {names}",
            file=file,
            line=experiment.infer.line,
            column=experiment.infer.col,
        )
    options = _options(method, experiment, file)
    point: EntryPoint = entry_point(module, entry_name)
    if method.kind == "learn":
        try:
            validate_learning_entry(module, entry_name)
        except ValueError as error:
            raise ExperimentError(
                "experiment-learning",
                str(error),
                file=file,
                line=experiment.infer.line,
                column=experiment.infer.col,
            ) from error
    model: Model | None = None
    if method.kind == "fit":
        if point.kind != "program":
            raise ExperimentError(
                "experiment-method",
                f"{method.name} fits a program's posterior, and "
                f"{experiment.program} is a computation; run it with sample",
                file=file,
                line=experiment.infer.line,
                column=experiment.infer.col,
            )
        model = Model(
            ProgramSource.of_graph(graph, links), entry=entry_name, lowering=lowering
        )
        accepted = {parameter.name for parameter in model.schema.entry.parameters}
        kind_label = "parameter of the program"
    else:
        accepted = {parameter.name for parameter in point.parameters} | set(point.sites)
        kind_label = (
            "parameter or sample site of the program"
            if point.kind == "program"
            else "parameter of the computation"
        )
    # a computation's static extent is read off the data it shapes, or
    # fixed or swept by the experiment when no data shapes it
    extents: frozenset[str] = frozenset()
    if point.kind == "computation":
        computation = next(
            item for item in module.computations if item.name == entry_name
        )
        extents = frozenset(
            binder.name
            for binder in computation.telescope
            if isinstance(binder, IndexBinder)
        )
        if extents:
            accepted = accepted | extents
            kind_label = "parameter or static extent of the computation"
    initial = (
        *((item.name, item.line, item.col) for item in experiment.data),
        *((item.name, item.line, item.col) for item in experiment.fixed),
        *((item.name, item.line, item.col) for item in experiment.sweeps),
    )
    me = ExperimentRef(
        file=str(Path(path).resolve()),
        name=experiment.name,
        module=module_display(graph.root),
    )
    upstreams, upstream_plans = _upstreams(
        path,
        experiment,
        graph,
        roots=roots,
        locked=locked,
        reading=(*reading, me),
        planned=planned,
    )
    scope = check_experiment_scope(
        module,
        flat.module,
        file,
        experiment,
        entry=entry_name,
        upstream_types={
            item.name: item.value_type
            for item in upstreams
            if item.value_type is not None
        },
    )
    module, stages = scope.module, scope.stages
    nulls = tuple(
        item.with_(
            options=tuple(
                ExperimentValue(name=option.name, value=option.value)
                for option in _seeded(
                    checked_options(
                        f"null {item.source.name}",
                        NULL_OPTIONS,
                        item.source.options,
                        file,
                    ),
                    experiment.seed,
                )
            )
        )
        for item in scope.nulls
    )
    preparation_inputs = {name for stage in stages for name in stage.arguments} | {
        name for item in nulls for name in item.arguments
    }
    prepared_fields = {stage.source.binder.name for stage in stages}
    # a sweep the entry does not take may still index the points of an
    # experiment it reads, which sweeps the same name
    read_sweeps = {
        value.name
        for source in upstream_plans
        for point in source.points
        for value in point.sweep
    }
    indexing = tuple(
        sweep.name
        for sweep in experiment.sweeps
        if sweep.name in read_sweeps
        and sweep.name not in accepted
        and sweep.name not in preparation_inputs
    )
    named: dict[str, tuple[int, int]] = {}
    for item_name, line, column in initial:
        if (
            item_name not in accepted
            and item_name not in preparation_inputs
            and item_name not in indexing
        ):
            raise ExperimentError(
                "experiment-name",
                f"{item_name} is not a {kind_label} {experiment.program}; it "
                f"takes {', '.join(sorted(accepted)) or 'nothing'}",
                file=file,
                line=line,
                column=column,
            )
        if item_name in named:
            raise ExperimentError(
                "experiment-name",
                f"{item_name} is given a value twice (first at line {named[item_name][0]})",
                file=file,
                line=line,
                column=column,
            )
        named[item_name] = (line, column)
    _check_extent_clauses(experiment, extents, file)
    if point.kind == "computation":
        missing = [
            p.name
            for p in point.parameters
            if p.name not in named and p.name not in prepared_fields
        ]
        if missing:
            raise ExperimentError(
                "experiment-name",
                f"{experiment.program} needs a value for "
                + ", ".join(missing)
                + "; give each with data, fix, or sweep",
                file=file,
                line=experiment.line,
                column=experiment.col,
            )
    data = tuple(
        _planned_data(file, experiment.name, item, locked=locked)
        for item in experiment.content_data()
    )
    if locked and experiment.reference is not None:
        resolve_pin(file, experiment.name, experiment.reference, locked=True)
    check_relation_pins(
        file, experiment.name, relation_tables(file, flat), locked=locked
    )
    if model is not None:
        content = ModuleContent(model.checked_module)
        entry_hash = tagged_digest(
            "experiment-fit-entry",
            [
                content.hashes.declaration("entry", entry_name).hash,
                content.value_hash(
                    "companions",
                    (
                        model.schema.scoped_interpretations,
                        model.schema.closed_interpretations,
                        model.schema.packed_interpretations,
                    ),
                ),
                entry_source_digest(model.source, entry_name),
            ],
        )
    else:
        entry_hash = (
            ModuleContent(module)
            .hashes.declaration(
                "entry" if point.kind == "program" else "computation", entry_name
            )
            .hash
        )
    if method.kind == "learn":
        # A plan can choose declared query providers by name. Include the
        # checked source closure even when the builder contains only strings.
        entry_hash = tagged_digest(
            "experiment-learning-entry",
            [
                entry_hash,
                PROVIDER,
                program_source_digest(ProgramSource.of_graph(graph, links)),
            ],
        )
    run_entry_hash = (
        tagged_digest(
            "experiment-prepared-entry",
            [
                entry_hash,
                [
                    [stage.source.binder.name, stage.digest, list(stage.arguments)]
                    for stage in stages
                ],
            ],
        )
        if stages
        else entry_hash
    )
    reports: tuple[PlannedReport, ...] = ()
    report_entry: str | None = None
    if model is not None:
        program_entry = next(item for item in module.entries if item.name == entry_name)
        module, reports, report_entry = _reports(
            module,
            program_entry,
            file,
            experiment.line,
            partial(name_writer(flat.module.spellings), line=experiment.line),
        )
    fixed = tuple(
        PointValue(name=item.name, value=item.value) for item in experiment.fixed
    )
    evidence = _evidence(experiment, method.kind, file)
    points: list[ExperimentPoint] = []
    sweeps = experiment.sweeps
    for position, index in enumerate(
        itertools.product(*(range(len(sweep.values)) for sweep in sweeps))
    ):
        swept = tuple(
            PointValue(name=sweep.name, value=sweep.values[at])
            for sweep, at in zip(sweeps, index, strict=True)
        )
        points.append(
            ExperimentPoint(
                index=tuple(index),
                sweep=swept,
                hash=point_hash(
                    kind=method.kind,
                    entry_hash=run_entry_hash,
                    data=data,
                    values=(*fixed, *swept),
                    method=method.name,
                    options=options,
                    seed=experiment.seed,
                    upstream=tuple(
                        (
                            item.name,
                            item.select or "",
                            source.points[item.points[position]].hash,
                        )
                        for item, source in zip(upstreams, upstream_plans, strict=True)
                    ),
                    reports=tuple(item.name for item in reports),
                    evidence=evidence,
                    nulls=nulls,
                ),
            )
        )
    plan = ExperimentPlan(
        name=experiment.name,
        file=file,
        line=experiment.line,
        program_line=experiment.program_line,
        root=module_display(flat.root),
        entry=entry_name,
        program=experiment.program,
        entry_kind=point.kind,
        entry_hash=entry_hash,
        method=method.name,
        kind=method.kind,
        options=options,
        seed=experiment.seed,
        data=data,
        fixed=fixed,
        points=tuple(points),
        hash=experiment_hash(tuple(points)),
        sources=_sources(flat),
        links=experiment.links,
        handlers=tuple(
            f"{item.instance} with {item.handler.name}" for item in experiment.handlers
        ),
        module=module,
        model=model,
        locked=locked,
        preparation=stages,
        upstreams=upstreams,
        upstream_plans=upstream_plans,
        indexing=indexing,
        reports=reports,
        report_entry=report_entry,
        evidence=evidence,
        nulls=nulls,
    )
    planned[(me.file, me.name)] = plan
    return plan


__all__ = [
    "EXPERIMENT_FORMAT",
    "DirectExperimentModules",
    "ExperimentModules",
    "ExperimentPlan",
    "ExperimentPoint",
    "ExperimentRef",
    "PlannedData",
    "PlannedEvidence",
    "PlannedReport",
    "PlannedUpstream",
    "PointValue",
    "SourceFile",
    "WRAPPER_MEMBER",
    "declared_experiments",
    "experiment_hash",
    "lock_experiment",
    "plan_experiment",
    "read_files",
    "selected_site",
    "point_hash",
    "read_planned_bytes",
    "swhid",
    "upstream_experiment",
    "using_experiment_modules",
]
