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
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.dsl import Compiler, check_module_language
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
    ExperimentDecl,
    ExperimentHandler,
    ExperimentLink,
)
from quivers.dsl.ast_nodes.qiec import QiecBinder, QiecRelationDecl
from quivers.dsl.literate.tangle import module_stem, read_module_text
from quivers.dsl.modules import (
    FlatProgram,
    interpret,
    load_file_graph,
    module_display,
)
from quivers.dsl.parser import parse
from quivers.experiments._lockfile import (
    RelationTable,
    check_relation_pins,
    resolve_pin,
    write_lock,
)
from quivers.experiments._preparation import (
    PlannedPreparation,
    check_experiment_bindings,
)
from quivers.experiments.data import checked_data_reader, data_reader_key
from quivers.experiments.errors import ExperimentError
from quivers.experiments.methods import (
    ExperimentMethod,
    MethodKind,
    OptionValue,
    experiment_method,
    experiment_methods,
)
from quivers.incremental.fits import program_source_digest
from quivers.modeling.model import Model
from quivers.modeling.source import ProgramSource
from quivers.packages.workspace import load_package_file
from quivers.qiec.content_hash import (
    CoreJson,
    ModuleContent,
    content_digest,
    tagged_digest,
)
from quivers.qiec.entries import EntryPoint, entry_point
from quivers.qiec.holes import HoleError, refuse_holes
from quivers.qiec.module import QiecModule
from quivers.qiec.names import member_name

EXPERIMENT_FORMAT = "qvr-experiment/v2"
"""The format of an experiment's hash inputs; part of every hash."""

WRAPPER_MEMBER = "entry"
"""The member name of the computation that installs an experiment's handlers:
experiment ``E`` runs ``E.entry``."""


class PlannedData(dx.Model):
    """A data clause with its file resolved.

    Parameters
    ----------
    name : str
        The parameter or site it gives a value to.
    path : str
        The file, absolute.
    written : str
        The path as the experiment writes it.
    pin : ContentPin | None
        The resolved content hash.
    inline_pin : bool
        Whether the source declares the pin directly.
    reader_identity : str or None
        The typed reader and schema, or None for a JSON-shaped reader.
    line : int
        The clause's line.
    column : int
        The clause's column.
    """

    name: str
    path: str
    written: str
    pin: ContentPin | None
    line: int
    column: int
    inline_pin: bool = True
    reader_identity: str | None = None

    @property
    def reader(self) -> str:
        """The data reader identity that participates in cache keys."""
        return self.reader_identity or data_reader_key(Path(self.path))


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
    """

    name: str
    file: str
    line: int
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
        With code ``experiment-option`` for an option the method does not
        have, one given twice, or a value of the wrong type or below the
        option's minimum.
    """
    given: dict[str, OptionValue] = {}
    for item in experiment.infer.options:
        option = method.option(item.name)
        if option is None:
            names = ", ".join(entry.name for entry in method.options) or "none"
            raise ExperimentError(
                "experiment-option",
                f"{method.name} has no option {item.name!r}; its options are {names}",
                file=file,
                line=item.line,
                column=item.col,
            )
        if item.name in given:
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
        )
        if not valid:
            raise ExperimentError(
                "experiment-option",
                f"option {item.name!r} of {method.name} is a {option.type}, not {item.value}",
                file=file,
                line=item.line,
                column=item.col,
            )
        if (
            option.minimum is not None
            and not isinstance(value, bool)
            and value < option.minimum
        ):
            raise ExperimentError(
                "experiment-option",
                f"option {item.name!r} of {method.name} is at least "
                f"{option.minimum:g}, not {item.value}",
                file=file,
                line=item.line,
                column=item.col,
            )
        given[item.name] = (
            float(value) if option.type == "float" else cast(OptionValue, value)
        )
    resolved = {
        option.name: given.get(option.name, option.default) for option in method.options
    }
    return tuple(
        PointValue(name=name, value=json.dumps(resolved[name]))
        for name in sorted(resolved)
    )


def point_hash(
    *,
    kind: MethodKind,
    entry_hash: str,
    data: tuple[PlannedData, ...],
    values: tuple[PointValue, ...],
    method: str,
    options: tuple[PointValue, ...],
    seed: int,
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

    Returns
    -------
    str
        The digest of the experiment format and every input, each list
        sorted by name, so the order clauses are written in does not
        change it.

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
    return tagged_digest(
        "experiment-point",
        cast(
            CoreJson,
            {
                "format": EXPERIMENT_FORMAT,
                "kind": kind,
                "entry": entry_hash,
                "data": sorted(pins),
                "values": sorted([item.name, item.value] for item in values),
                "method": method,
                "options": [[item.name, item.value] for item in options],
                "seed": seed,
            },
        ),
    )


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
        The lockfile, which records the experiment's data and reference
        clauses and the table of every table-backed relation its module
        graph declares.
    """
    declared = _select(declared_experiments(path), name, str(path))
    links = {link.hole: link.module for link in declared.links}
    packaged = load_package_file(path, links=links) if roots is None else None
    graph = (
        packaged
        if packaged is not None
        else load_file_graph(path, roots=roots, links=links)
    )
    relations = relation_tables(str(path), interpret(graph))
    return write_lock(path, declared, update=update, relations=relations)


def _planned_data(
    file: str, experiment: str, item: ExperimentData, *, locked: bool
) -> PlannedData:
    path = (Path(file).resolve().parent / item.path).resolve()
    reader = checked_data_reader(path)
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
        written=item.path,
        pin=resolve_pin(file, experiment, item, locked=locked),
        inline_pin=item.pin is not None,
        line=item.line,
        column=item.col,
        reader_identity=identity,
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
    from quivers.dsl._relation_tables import table_path
    from quivers.dsl._relation_expansion import RelationExpansionError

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


def _checked_module(
    flat: FlatProgram,
    path: Path,
    roots: tuple[str | Path, ...] | None,
    name: str | None,
    module_name: str,
    file: str,
) -> QiecModule | None:
    """The checked module an experiment plans with, kept in the project cache.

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
        The checked module.
    """
    from quivers.cli._module_cache import (
        CheckedTarget,
        checked_files,
        module_key,
        read_checked,
        write_checked,
    )
    from quivers.cli._project_cache import current_store

    current = current_store()
    key = (
        module_key(path, roots, current[1], f"experiment {name or ''}")
        if current is not None
        else None
    )
    if current is not None and key is not None:
        kept = read_checked(current[0], key)
        if kept is not None:
            return kept.module
    module = Compiler(flat.module, module_name=module_name, file_path=file).qiec_module
    if current is not None and key is not None and module is not None:
        write_checked(
            current[0],
            key,
            CheckedTarget(module=module, root=module_name, ties=None),  # type: ignore[arg-type]
            checked_files(flat, path),
            path,
        )
    return module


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
    module_name = module_stem(path)
    check_module_language(flat, module_name=module_name, file_path=file)
    module = _checked_module(flat, Path(path), roots, name, module_name, file)
    if module is None:
        raise ExperimentError(
            "experiment-entry",
            f"{experiment.program} is not an entry of the checked module",
            file=file,
            line=experiment.program_line,
        )
    try:
        refuse_holes(module, action="an experiment run")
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
        from quivers.learning.qvr import validate_learning_entry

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
        model = Model(ProgramSource.of_graph(graph, links), entry=entry_name)
        accepted = {parameter.name for parameter in model.schema.entry.parameters}
        kind_label = "parameter of the program"
    else:
        accepted = {parameter.name for parameter in point.parameters} | set(point.sites)
        kind_label = (
            "parameter or sample site of the program"
            if point.kind == "program"
            else "parameter of the computation"
        )
    initial = (
        *((item.name, item.line, item.col) for item in experiment.data),
        *((item.name, item.line, item.col) for item in experiment.fixed),
        *((item.name, item.line, item.col) for item in experiment.sweeps),
    )
    module, stages = check_experiment_bindings(
        module, flat.module, file, experiment, entry=entry_name
    )
    preparation_inputs = {name for stage in stages for name in stage.arguments}
    prepared_fields = {stage.source.binder.name for stage in stages}
    named: dict[str, tuple[int, int]] = {}
    for item_name, line, column in initial:
        if item_name not in accepted and item_name not in preparation_inputs:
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
        for item in experiment.data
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
                program_source_digest(model.source),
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
        from quivers.learning.plan import PROVIDER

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
    fixed = tuple(
        PointValue(name=item.name, value=item.value) for item in experiment.fixed
    )
    points: list[ExperimentPoint] = []
    sweeps = experiment.sweeps
    for index in itertools.product(*(range(len(sweep.values)) for sweep in sweeps)):
        swept = tuple(
            PointValue(name=sweep.name, value=sweep.values[position])
            for sweep, position in zip(sweeps, index, strict=True)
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
                ),
            )
        )
    return ExperimentPlan(
        name=experiment.name,
        file=file,
        line=experiment.line,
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
    )


__all__ = [
    "EXPERIMENT_FORMAT",
    "ExperimentPlan",
    "ExperimentPoint",
    "PlannedData",
    "PointValue",
    "SourceFile",
    "WRAPPER_MEMBER",
    "declared_experiments",
    "experiment_hash",
    "lock_experiment",
    "plan_experiment",
    "point_hash",
    "swhid",
]
