"""Tree walker for ``experiment`` declarations.

The walker reads an ``experiment_decl`` into
[`ExperimentDecl`][quivers.dsl.ast_nodes.experiments.ExperimentDecl]. The
entry and the handlers' instances and names are references, read through the
tree's name view, so they arrive resolved to flat-program names. Each value
an experiment writes is a literal and is kept as canonical JSON text.
"""

from __future__ import annotations

import json
import re

from quivers.dsl.ast_nodes.experiments import (
    ContentPin,
    ExperimentData,
    ExperimentDataDependency,
    ExperimentDataExperiment,
    ExperimentDataFile,
    ExperimentDataSource,
    ExperimentDecl,
    ExperimentEvidence,
    ExperimentHandler,
    ExperimentInfer,
    ExperimentLink,
    ExperimentBinding,
    ExperimentNull,
    ExperimentReference,
    ExperimentSweep,
    ExperimentValue,
)
from quivers.dsl.ast_nodes.qiec import QiecHandlerApplication, QiecReturnComputation
from quivers.dsl.parser._helpers import _field_text, _required_field
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.qiec import (
    _walk_computation,
    _walk_local,
    _walk_static_arguments,
    _walk_value,
)
from quivers.dsl.parser.testing import _docs

EXPERIMENT_KIND = "experiment_decl"
"""The vertex kind of an experiment declaration."""

_PIN = re.compile(r"@(?P<algorithm>[a-z][a-z0-9]*):(?P<digest>[0-9a-f]+)")
_ESCAPE = re.compile(r"\\(.)")
_INTEGER = re.compile(r"-?[0-9]+")
_SINGLE_CLAUSES = frozenset(
    {
        "experiment_program",
        "experiment_infer",
        "experiment_seed",
        "experiment_reference",
    }
)
_CLAUSE_WORD = {
    "experiment_program": "program",
    "experiment_infer": "infer",
    "experiment_seed": "seed",
    "experiment_reference": "reference",
}


def _raw(t: _Tree, vid: str) -> str:
    consts = t.consts(vid)
    return t.source[int(consts["start-byte"]) : int(consts["end-byte"])].decode("utf-8")


def _located(t: _Tree, vid: str, message: str) -> ParseError:
    line, col = t.line_col(vid)
    return ParseError(f"line {line}, col {col}: {message}")


def string_content(text: str) -> str:
    """The characters a string literal denotes.

    Parameters
    ----------
    text : str
        The literal, quotes included.

    Returns
    -------
    str
        Its content, with each backslash escape replaced by the character
        it escapes.
    """
    return _ESCAPE.sub(lambda match: match.group(1), text[1:-1])


def _data_source(t: _Tree, vid: str) -> ExperimentDataSource:
    """Read where a data clause takes its value from.

    Parameters
    ----------
    t : _Tree
        The parse.
    vid : str
        The ``experiment_data`` vertex.

    Returns
    -------
    ExperimentDataSource
        Another experiment's result when the clause names one, with its
        ``select`` option; a package data dependency when it names one;
        else the file with its pin.

    Raises
    ------
    ParseError
        If the clause has none of a path, a dependency, and an experiment,
        or its ``select`` option is malformed.
    """
    experiment = t.field(vid, "experiment")
    if experiment is not None:
        block = t.field(vid, "options")
        return ExperimentDataExperiment(
            experiment=_raw(t, experiment),
            select=None if block is None else _select(t, block),
        )
    dependency = t.field(vid, "dependency")
    if dependency is not None:
        return ExperimentDataDependency(name=string_content(_raw(t, dependency)))
    return ExperimentDataFile(
        path=string_content(_raw(t, _required_field(t, vid, "path"))),
        pin=_pin(t, vid),
    )


def _pin(t: _Tree, vid: str) -> ContentPin | None:
    pin = t.field(vid, "pin")
    if pin is None:
        return None
    match = _PIN.fullmatch(_raw(t, pin))
    if match is None:
        raise _located(t, pin, f"malformed content pin {_raw(t, pin)!r}")
    return ContentPin(algorithm=match["algorithm"], digest=match["digest"])


def _json_value(t: _Tree, vid: str) -> str | int | float | bool | list[object]:
    kind = t.kind(vid)
    if kind == "signed_number":
        text = _raw(t, vid)
        return int(text) if _INTEGER.fullmatch(text) else float(text)
    if kind == "string":
        return string_content(_raw(t, vid))
    if kind == "identifier":
        word = _raw(t, vid)
        if word in ("true", "false"):
            return word == "true"
        raise _located(
            t,
            vid,
            f"an experiment value is a literal; {word!r} names no literal "
            "(write a number, a string, true, false, or a list of them)",
        )
    if kind == "option_list":
        return [_json_value(t, item) for item in t.fields(vid, "item")]
    raise _located(
        t,
        vid,
        "an experiment value is a literal (a number, a string, true, false, "
        "or a list of them)",
    )


def literal_json(t: _Tree, vid: str) -> str:
    """The canonical JSON text of a literal experiment value.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The value's vertex: a number, a string, ``true``/``false``, or a
        list of them.

    Returns
    -------
    str
        Its JSON text, with sorted keys and no insignificant whitespace.

    Raises
    ------
    ParseError
        If the value is not a literal.
    """
    return json.dumps(_json_value(t, vid), sort_keys=True, separators=(",", ":"))


def _named_value(
    t: _Tree, vid: str, name_field: str, value_field: str
) -> ExperimentValue:
    line, col = t.line_col(vid)
    return ExperimentValue(
        name=_raw(t, _required_field(t, vid, name_field)),
        value=literal_json(t, _required_field(t, vid, value_field)),
        line=line,
        col=col,
    )


def _option(t: _Tree, vid: str) -> ExperimentValue:
    value = t.field(vid, "value")
    line, col = t.line_col(vid)
    key = _raw(t, _required_field(t, vid, "key"))
    if value is None:
        raise _located(t, vid, f"option {key!r} needs a value: write {key} = VALUE")
    return ExperimentValue(name=key, value=literal_json(t, value), line=line, col=col)


_SELECTORS = "select=mean, select=mean(SITE), select=draws(K), or select=draws(K, SITE)"


def _select(t: _Tree, block: str) -> str:
    """The canonical spelling of an upstream data clause's projection.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    block : str
        The clause's ``option_block`` vertex.

    Returns
    -------
    str
        ``mean``, ``mean(SITE)``, ``draws(K)``, or ``draws(K, SITE)``.

    Raises
    ------
    ParseError
        If the block holds another option, no ``select``, or a projection
        of another form; located at the option.
    """
    entries = [
        child for child in t.positional(block) if t.kind(child) == "option_entry"
    ]
    select: str | None = None
    for entry in entries:
        key = _raw(t, _required_field(t, entry, "key"))
        if key != "select":
            raise _located(
                t,
                entry,
                f"an upstream data clause takes the option select, not {key!r}",
            )
        if select is not None:
            raise _located(t, entry, "select is given twice")
        value = t.field(entry, "value")
        if value is None:
            raise _located(t, entry, f"select needs a value: write {_SELECTORS}")
        kind = t.kind(value)
        if kind == "identifier" and _raw(t, value) == "mean":
            select = "mean"
            continue
        if kind == "option_call":
            head = _raw(t, _required_field(t, value, "func"))
            arguments = t.fields(value, "args")
            kinds = [t.kind(item) for item in arguments]
            texts = [_raw(t, item) for item in arguments]
            if head == "mean" and kinds == ["identifier"]:
                select = f"mean({texts[0]})"
                continue
            if (
                head == "draws"
                and kinds[:1] == ["signed_number"]
                and re.fullmatch(r"[1-9][0-9]*", texts[0])
                and kinds[1:] in ([], ["identifier"])
            ):
                select = f"draws({', '.join(texts)})"
                continue
        raise _located(
            t,
            value,
            f"select is {_raw(t, value)!r}; a projection of a fit is written "
            f"{_SELECTORS}, with K a positive integer",
        )
    if select is None:
        raise _located(
            t, block, f"the option block names no projection: write {_SELECTORS}"
        )
    return select


def _handler(t: _Tree, vid: str) -> ExperimentHandler:
    line, col = t.line_col(vid)
    application = _required_field(t, vid, "handler")
    handler_line, handler_col = t.line_col(application)
    return ExperimentHandler(
        instance=_field_text(t, vid, "instance"),
        handler=QiecHandlerApplication(
            name=_field_text(t, application, "name"),
            static_arguments=_walk_static_arguments(t, application, "arguments"),
            values=tuple(
                _walk_value(t, child) for child in t.fields(application, "values")
            ),
            line=handler_line,
            col=handler_col,
        ),
        line=line,
        col=col,
    )


def _block_value(t: _Tree, vid: str) -> str:
    """The canonical JSON text of a comparison block's value.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The value's vertex.

    Returns
    -------
    str
        A bare name (a sweep) as a JSON string; any other value as
        `literal_json` reads it.
    """
    if t.kind(vid) == "identifier" and _raw(t, vid) not in ("true", "false"):
        return json.dumps(_raw(t, vid))
    return literal_json(t, vid)


def _evidence(t: _Tree, vid: str) -> ExperimentEvidence:
    """Read an ``evidence`` clause.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``experiment_evidence`` vertex.

    Returns
    -------
    ExperimentEvidence
        The estimator, its options, and the comparison block's entries.

    Raises
    ------
    ParseError
        If an option or a comparison entry has no value or a value that is
        not a literal or a name.
    """
    line, col = t.line_col(vid)
    block = t.field(vid, "comparison")
    comparison: list[ExperimentValue] = []
    if block is not None:
        for entry in t.positional(block):
            if t.kind(entry) != "option_entry":
                continue
            key = _raw(t, _required_field(t, entry, "key"))
            value = t.field(entry, "value")
            if value is None:
                raise _located(
                    t,
                    entry,
                    f"comparison entry {key!r} needs a value: write {key} = VALUE",
                )
            entry_line, entry_col = t.line_col(entry)
            comparison.append(
                ExperimentValue(
                    name=key,
                    value=_block_value(t, value),
                    line=entry_line,
                    col=entry_col,
                )
            )
    return ExperimentEvidence(
        estimator=_raw(t, _required_field(t, vid, "estimator")),
        options=tuple(_option(t, item) for item in t.fields(vid, "options")),
        comparison=tuple(comparison),
        line=line,
        col=col,
    )


def _null(t: _Tree, vid: str) -> ExperimentNull:
    """Read a ``null`` clause.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``experiment_null`` vertex.

    Returns
    -------
    ExperimentNull
        The null's name, options, element, group, and statistic.
    """
    line, col = t.line_col(vid)
    value = t.field(vid, "value")
    statistic = (
        QiecReturnComputation(value=_walk_value(t, value), line=line, col=col)
        if value is not None
        else _walk_computation(t, _required_field(t, vid, "first"))
    )
    return ExperimentNull(
        name=_raw(t, _required_field(t, vid, "name")),
        options=tuple(_option(t, item) for item in t.fields(vid, "options")),
        element=_raw(t, _required_field(t, vid, "element")),
        group=_walk_value(t, _required_field(t, vid, "group")),
        statistic=statistic,
        line=line,
        col=col,
    )


def walk_experiment_decl(t: _Tree, vid: str) -> ExperimentDecl:
    """Walk an ``experiment`` declaration.

    Parameters
    ----------
    t : _Tree
        The parse tree, with the name view to read references through.
    vid : str
        The ``experiment_decl`` vertex.

    Returns
    -------
    ExperimentDecl
        The declaration.

    Raises
    ------
    ParseError
        If a clause that may occur once occurs twice, the ``program``,
        ``infer``, or ``seed`` clause is missing, or a value is not a
        literal; each located at the clause.
    """
    line, col = t.line_col(vid)
    name = _raw(t, _required_field(t, vid, "name"))
    seen: dict[str, str] = {}
    data: list[ExperimentData] = []
    fixed: list[ExperimentValue] = []
    sweeps: list[ExperimentSweep] = []
    bindings: list[ExperimentBinding] = []
    tolerances: list[ExperimentValue] = []
    links: list[ExperimentLink] = []
    handlers: list[ExperimentHandler] = []
    evidence: list[ExperimentEvidence] = []
    nulls: list[ExperimentNull] = []
    program = ""
    program_line = 0
    infer: ExperimentInfer | None = None
    seed: int | None = None
    reference: ExperimentReference | None = None
    for clause in t.fields(vid, "clauses"):
        kind = t.kind(clause)
        clause_line, clause_col = t.line_col(clause)
        if kind in _SINGLE_CLAUSES:
            if kind in seen:
                raise _located(
                    t,
                    clause,
                    f"experiment {name} has a second {_CLAUSE_WORD[kind]} clause; "
                    f"the first is at {seen[kind]}",
                )
            seen[kind] = f"line {clause_line}"
        if kind == "experiment_program":
            program = _field_text(t, clause, "entry")
            program_line = clause_line
        elif kind == "experiment_data":
            data.append(
                ExperimentData(
                    name=_raw(t, _required_field(t, clause, "name")),
                    source=_data_source(t, clause),
                    line=clause_line,
                    col=clause_col,
                )
            )
        elif kind == "experiment_fix":
            fixed.append(_named_value(t, clause, "name", "value"))
        elif kind == "experiment_infer":
            infer = ExperimentInfer(
                method=_raw(t, _required_field(t, clause, "method")),
                options=tuple(_option(t, item) for item in t.fields(clause, "options")),
                line=clause_line,
                col=clause_col,
            )
        elif kind == "experiment_seed":
            seed = int(_raw(t, _required_field(t, clause, "value")))
        elif kind == "experiment_sweep":
            values = tuple(
                json.dumps(_json_value(t, item), sort_keys=True, separators=(",", ":"))
                for item in t.fields(_required_field(t, clause, "values"), "item")
            )
            if not values:
                raise _located(t, clause, "a sweep needs at least one point")
            sweeps.append(
                ExperimentSweep(
                    name=_raw(t, _required_field(t, clause, "name")),
                    values=values,
                    line=clause_line,
                    col=clause_col,
                )
            )
        elif kind == "experiment_let":
            value = t.field(clause, "value")
            rhs = (
                QiecReturnComputation(
                    value=_walk_value(t, value), line=clause_line, col=clause_col
                )
                if value is not None
                else _walk_computation(t, _required_field(t, clause, "first"))
            )
            bindings.append(
                ExperimentBinding(
                    binder=_walk_local(t, _required_field(t, clause, "binder")),
                    rhs=rhs,
                    line=clause_line,
                    col=clause_col,
                )
            )
        elif kind == "experiment_reference":
            reference = ExperimentReference(
                path=string_content(_raw(t, _required_field(t, clause, "path"))),
                pin=_pin(t, clause),
                line=clause_line,
                col=clause_col,
            )
        elif kind == "experiment_tolerance":
            tolerances.extend(_option(t, item) for item in t.fields(clause, "entries"))
        elif kind == "link_decl":
            links.append(
                ExperimentLink(
                    hole=_raw(t, _required_field(t, clause, "hole")),
                    module=_raw(t, _required_field(t, clause, "module")),
                    line=clause_line,
                    col=clause_col,
                )
            )
        elif kind == "experiment_handle":
            handlers.append(_handler(t, clause))
        elif kind == "experiment_evidence":
            evidence.append(_evidence(t, clause))
        elif kind == "experiment_null":
            nulls.append(_null(t, clause))
        else:
            raise _located(t, clause, f"unexpected experiment clause {kind}")

    def missing(word: str) -> ParseError:
        return ParseError(
            f"line {line}, col {col}: experiment {name} has no {word} clause; "
            "an experiment states its entry (program), its inference "
            "configuration (infer), and its seed (seed)"
        )

    if not program:
        raise missing("program")
    if infer is None:
        raise missing("infer")
    if seed is None:
        raise missing("seed")
    return ExperimentDecl(
        name=name,
        program=program,
        program_line=program_line,
        infer=infer,
        seed=seed,
        data=tuple(data),
        fixed=tuple(fixed),
        sweeps=tuple(sweeps),
        bindings=tuple(bindings),
        reference=reference,
        tolerances=tuple(tolerances),
        links=tuple(links),
        handlers=tuple(handlers),
        evidence=tuple(evidence),
        nulls=tuple(nulls),
        docs=_docs(t, vid),
        line=line,
        col=col,
    )


__all__ = ["EXPERIMENT_KIND", "literal_json", "string_content", "walk_experiment_decl"]
