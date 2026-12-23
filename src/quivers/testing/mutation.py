"""Mutation testing: perturb a module and see whether its tests notice.

A test suite proves what it rejects. `mutate_module` makes small changes to
a module's code, one at a time, each a *mutant*, and runs the module's
tests against every mutant:

* ``drop-rule``: remove one inference rule (a deduction's ``rule``, or a
  top-level ``rule``);
* ``drop-entry``: remove one lexical entry;
* ``swap-category``: give one lexical entry the category of the next entry
  in its lexicon with a different one;
* ``constant``: replace one literal in a computation, handler, or program
  by another value (an integer ``n`` by ``n + 1`` and ``n - 1``, a real ``c``
  by ``0`` and ``2c``, or ``1`` when ``c`` is zero; a truth value by its
  negation).

A mutant is *killed* when some test fails or errs against it, *survives*
when every test still passes, and is *invalid* when the compiler rejects
it, so no test needs to. A surviving mutant is a change to the code that no
test can tell apart from the original: either the suite misses a behavior,
or the mutant is equivalent to the original.

The tests themselves are never mutated, and the module must pass its tests
before any mutant runs. A module is mutated as it runs, its module graph
interpreted into one flat program; the mutants change the root module's
code, or the code of the imported modules named instead, so a library's
rules are mutated under the tests of a module that imports it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers.dsl import ParseError
from quivers.dsl.ast_nodes import Module
from quivers.dsl.ast_nodes.module import Statement
from quivers.dsl.modules import (
    FlatProgram,
    ModuleError,
    ModuleIdentity,
    SourceModule,
    module_display,
    parse_module_path,
)
from quivers.dsl.ast_nodes.declarations import LexiconEntry, RuleDecl, SequentRule
from quivers.dsl.ast_nodes.let_expressions import LetExprBool, LetExprLiteral
from quivers.testing.runner import ModuleReport, check_module, load_program, run_test

type Operator = Literal["drop-rule", "drop-entry", "swap-category", "constant"]
"""How a mutant changes the code."""

type MutantStatus = Literal["killed", "survived", "invalid"]
"""What the tests made of a mutant."""

type Step = tuple[str, int | None]
"""One step into an AST: a field, and an index when the field is a tuple."""

type Location = tuple[Step, ...]
"""Where a node sits in a module's AST."""

_DROPPABLE: dict[type[dx.Model], Operator] = {
    SequentRule: "drop-rule",
    RuleDecl: "drop-rule",
    LexiconEntry: "drop-entry",
}
"""The clause types whose removal is a mutant, and the operator naming it."""


class Mutant(dx.Model):
    """One change to a module and what the tests made of it.

    Parameters
    ----------
    index
        Its position among the module's mutants.
    operator
        The kind of change.
    description
        The change, in words.
    line
        The source line of the changed node, in its own file.
    col
        Its source column.
    file
        The file of the changed node.
    status
        ``killed``, ``survived``, or ``invalid``.
    killed_by
        The first test that failed against it, when killed.
    message
        Why the test failed, or why the compiler rejected the mutant.
    """

    index: int
    operator: Operator
    description: str
    line: int = 0
    col: int = 0
    file: str = ""
    status: MutantStatus = "survived"
    killed_by: str = ""
    message: str = ""

    def to_data(self) -> dict[str, str | int]:
        """The mutant as JSON data.

        Returns
        -------
        dict[str, str | int]
            Every field.
        """
        return {
            "index": self.index,
            "operator": self.operator,
            "description": self.description,
            "line": self.line,
            "col": self.col,
            "file": self.file,
            "status": self.status,
            "killed_by": self.killed_by,
            "message": self.message,
        }


class MutationReport(dx.Model):
    """A module's mutants and how its tests fared against them.

    Parameters
    ----------
    path
        The module.
    baseline
        The tests' report on the unmutated module.
    mutants
        Every mutant, in the order made.
    error
        Why no mutant ran: the module failed to load, has no tests, or its
        tests do not pass as written; empty otherwise.
    """

    path: str
    baseline: ModuleReport
    mutants: tuple[Mutant, ...] = ()
    error: str = ""

    @property
    def survivors(self) -> tuple[Mutant, ...]:
        """The mutants no test rejected.

        Returns
        -------
        tuple[Mutant, ...]
            The survivors.
        """
        return tuple(item for item in self.mutants if item.status == "survived")

    @property
    def ok(self) -> bool:
        """Whether every valid mutant was killed.

        Returns
        -------
        bool
            The verdict; ``False`` when no mutant ran.
        """
        return not self.error and not self.survivors

    def to_data(self) -> dict[str, str | bool | int | dict | list]:
        """The report as JSON data.

        Returns
        -------
        dict
            The counts by status, the survivors, every mutant, and the
            baseline.
        """
        counts = {
            status: sum(item.status == status for item in self.mutants)
            for status in ("killed", "survived", "invalid")
        }
        valid = counts["killed"] + counts["survived"]
        data: dict[str, str | bool | int | dict | list] = {
            "path": self.path,
            "ok": self.ok,
            "counts": counts,
            "score": f"{counts['killed']}/{valid}",
            "survivors": [item.to_data() for item in self.survivors],
            "mutants": [item.to_data() for item in self.mutants],
            "baseline": self.baseline.to_data(),
        }
        if self.error:
            data["error"] = self.error
        return data


def _fields(node: dx.Model) -> tuple[str, ...]:
    """The field names of an AST node.

    Parameters
    ----------
    node : dx.Model
        The node.

    Returns
    -------
    tuple[str, ...]
        Its declared fields.
    """
    return tuple(type(node).__field_specs__)


def _walk(
    node: dx.Model, location: Location = ()
) -> Iterator[tuple[Location, dx.Model]]:
    """Every AST node under ``node``, with its location, parents first.

    Parameters
    ----------
    node : dx.Model
        The root.
    location : Location
        The root's location.

    Returns
    -------
    Iterator[tuple[Location, dx.Model]]
        The nodes.
    """
    yield location, node
    for name in _fields(node):
        value = getattr(node, name)
        if isinstance(value, dx.Model):
            yield from _walk(value, (*location, (name, None)))
        elif isinstance(value, tuple):
            for index, item in enumerate(value):
                if isinstance(item, dx.Model):
                    yield from _walk(item, (*location, (name, index)))


def _replace(node: dx.Model, location: Location, new: dx.Model | None) -> dx.Model:
    """A copy of ``node`` with the node at ``location`` replaced or removed.

    Parameters
    ----------
    node : dx.Model
        The root.
    location : Location
        Where the replaced node sits; non-empty.
    new : dx.Model | None
        The replacement, or ``None`` to remove a tuple element.

    Returns
    -------
    dx.Model
        The new root.

    Raises
    ------
    ValueError
        If ``new`` is ``None`` for a node that is not a tuple element.
    """
    (name, index), rest = location[0], location[1:]
    value = getattr(node, name)
    if index is None:
        if not rest:
            if new is None:
                raise ValueError(
                    f"field {name!r} holds one node, which cannot be removed"
                )
            return node.with_(**{name: new})
        return node.with_(**{name: _replace(value, rest, new)})
    items = list(value)
    if not rest:
        if new is None:
            del items[index]
        else:
            items[index] = new
    else:
        items[index] = _replace(items[index], rest, new)
    return node.with_(**{name: tuple(items)})


def _position(node: dx.Model) -> tuple[int, int]:
    """A node's source line and column, where it records them.

    Parameters
    ----------
    node : dx.Model
        The node.

    Returns
    -------
    tuple[int, int]
        The line and column, zero when unrecorded.
    """
    fields = _fields(node)
    line = getattr(node, "line") if "line" in fields else 0
    col = getattr(node, "col") if "col" in fields else 0
    return int(line), int(col)


def _label(node: dx.Model) -> str:
    """How a description names a clause.

    Parameters
    ----------
    node : dx.Model
        A rule or a lexical entry.

    Returns
    -------
    str
        The rule's name, or the entry's words.
    """
    if isinstance(node, LexiconEntry):
        return "lexical entry " + " ".join(repr(word) for word in node.words)
    return f"rule {getattr(node, 'name', '')!r}"


def _constant_variants(
    node: LetExprLiteral | LetExprBool,
) -> tuple[tuple[dx.Model, str], ...]:
    """The replacements of one literal.

    Parameters
    ----------
    node : LetExprLiteral | LetExprBool
        The literal.

    Returns
    -------
    tuple[tuple[dx.Model, str], ...]
        Each replacement with its description.
    """
    if isinstance(node, LetExprBool):
        flipped = "false" if node.value else "true"
        return (
            (
                node.with_(value=not node.value),
                f"{str(node.value).lower()} -> {flipped}",
            ),
        )
    if node.integral:
        value = int(node.value)
        return tuple(
            (node.with_(value=candidate), f"{value} -> {candidate}")
            for candidate in (value + 1, value - 1)
        )
    value = float(node.value)
    candidates = (1.0,) if value == 0 else (0.0, 2 * value)
    return tuple(
        (node.with_(value=candidate), f"{value!r} -> {candidate!r}")
        for candidate in candidates
    )


def _with_code(module: Module, code: dx.Model) -> Module:
    """A module with its tests and the code of a mutated copy.

    Parameters
    ----------
    module : Module
        The original module.
    code : dx.Model
        The mutated code, a `Module` without tests.

    Returns
    -------
    Module
        The original tests over the mutated statements.

    Raises
    ------
    TypeError
        If ``code`` is not a module.
    """
    if not isinstance(code, Module):
        raise TypeError("a mutated module is a module")
    return module.with_(statements=code.statements)


def mutants_of(
    module: Module, targets: Callable[[Statement], bool] | None = None
) -> Iterator[tuple[Operator, str, int, int, Module]]:
    """Every mutant of a module's code, in source order by operator.

    Parameters
    ----------
    module : Module
        The parsed module; its tests are kept unchanged in every mutant.
    targets : Callable[[Statement], bool] | None
        Which top-level statements are mutated; all when ``None``.

    Returns
    -------
    Iterator[tuple[Operator, str, int, int, Module]]
        The operator, a description, the line and column, and the mutated
        module.
    """
    code = Module(statements=module.statements)
    nodes = [
        (location, node)
        for location, node in _walk(code)
        if targets is None
        or (
            location
            and location[0][1] is not None
            and targets(module.statements[location[0][1]])
        )
    ]
    for location, node in nodes:
        operator = _DROPPABLE.get(type(node))
        if operator is None or not location or location[-1][1] is None:
            continue
        line, col = _position(node)
        mutated = _replace(code, location, None)
        yield (
            operator,
            f"remove {_label(node)}",
            line,
            col,
            _with_code(module, mutated),
        )
    for location, node in nodes:
        if not isinstance(node, LexiconEntry):
            continue
        parent_location, (field, index) = location[:-1], location[-1]
        parent = code
        for name, position in parent_location:
            value = getattr(parent, name)
            parent = value if position is None else value[position]
        siblings: tuple[LexiconEntry, ...] = getattr(parent, field)
        if index is None:
            continue
        replacement = next(
            (
                sibling.category
                for sibling in (*siblings[index + 1 :], *siblings[:index])
                if sibling.category != node.category
            ),
            None,
        )
        if replacement is None:
            continue
        line, col = _position(node)
        mutated = _replace(code, location, node.with_(category=replacement))
        yield (
            "swap-category",
            f"give {_label(node)} the category of another entry",
            line,
            col,
            _with_code(module, mutated),
        )
    for location, node in nodes:
        if not isinstance(node, LetExprLiteral | LetExprBool):
            continue
        line, col = _position(node)
        for replacement, description in _constant_variants(node):
            mutated = _replace(code, location, replacement)
            yield (
                "constant",
                description,
                line,
                col,
                _with_code(module, mutated),
            )


OPERATORS: tuple[Operator, ...] = (
    "drop-rule",
    "drop-entry",
    "swap-category",
    "constant",
)
"""Every mutation operator, in the order mutants are made."""


def mutate_module(
    path: Path,
    operators: tuple[Operator, ...] = OPERATORS,
    modules: tuple[str, ...] = (),
    *,
    roots: tuple[Path, ...] | None = None,
) -> MutationReport:
    """Run a module's tests against every mutant of its code.

    Parameters
    ----------
    path : Path
        The module file.
    operators : tuple[Operator, ...]
        The operators whose mutants run; every operator by default.
    modules : tuple[str, ...]
        The module paths whose code is mutated, among those the module
        imports; the module's own code when empty.
    roots : tuple[Path, ...] or None
        Explicit module search roots, when given.

    Returns
    -------
    MutationReport
        Every mutant's status, and the survivors.
    """
    try:
        flat = load_program(path, roots=roots)
    except (OSError, ParseError, ModuleError, ValueError) as error:
        return MutationReport(
            path=str(path),
            baseline=ModuleReport(path=str(path), error=str(error)),
            error=str(error),
        )
    parsed = flat.module
    try:
        targets = _targets(flat, modules)
    except ValueError as error:
        return MutationReport(
            path=str(path),
            baseline=ModuleReport(path=str(path), error=str(error)),
            error=str(error),
        )
    try:
        checked = check_module(flat, str(path))
    except Exception as error:  # noqa: BLE001 - every compile failure is reported
        message = f"{type(error).__name__}: {error}"
        return MutationReport(
            path=str(path),
            baseline=ModuleReport(path=str(path), error=message),
            error=message,
        )
    baseline = ModuleReport(
        path=str(path),
        digest=checked.digest,
        results=tuple(run_test(checked, test) for test in parsed.tests),
    )
    if not parsed.tests:
        return MutationReport(
            path=str(path), baseline=baseline, error="the module declares no tests"
        )
    if not baseline.ok:
        return MutationReport(
            path=str(path),
            baseline=baseline,
            error="the module's tests do not pass as written, so no mutant can be judged",
        )

    def chosen(statement: Statement) -> bool:
        line = getattr(statement, "line", 0)
        return flat.source_map.module_at(int(line)) in targets

    mutants: list[Mutant] = []
    selected = (item for item in mutants_of(parsed, chosen) if item[0] in operators)
    for index, (operator, description, line, col, mutated) in enumerate(selected):
        judged = _judge(
            index,
            operator,
            description,
            line,
            col,
            flat.with_(module=mutated),
            str(path),
        )
        located = flat.source_map.locate(line, col)
        if located is not None:
            judged = judged.with_(file=located.file, line=located.line)
        mutants.append(judged)
    return MutationReport(path=str(path), baseline=baseline, mutants=tuple(mutants))


def _targets(flat: FlatProgram, modules: tuple[str, ...]) -> frozenset[ModuleIdentity]:
    """The modules whose code a mutation run changes.

    Parameters
    ----------
    flat : FlatProgram
        The program.
    modules : tuple[str, ...]
        Module paths; the root when empty.

    Returns
    -------
    frozenset[ModuleIdentity]
        The modules.

    Raises
    ------
    ValueError
        If a path names no module of the program.
    """
    if not modules:
        return frozenset({flat.root})
    present = {span.module for span in flat.source_map.spans}
    found: set[ModuleIdentity] = set()
    for text in modules:
        identity = SourceModule(path=parse_module_path(text))
        if identity not in present:
            raise ValueError(
                f"module {text} is not in the program; it imports "
                + ", ".join(sorted(module_display(item) for item in present))
            )
        found.add(identity)
    return frozenset(found)


def _judge(
    index: int,
    operator: Operator,
    description: str,
    line: int,
    col: int,
    mutated: FlatProgram,
    path: str,
) -> Mutant:
    """Run the tests against one mutant.

    Parameters
    ----------
    index : int
        The mutant's position.
    operator : Operator
        Its kind.
    description : str
        The change.
    line : int
        Its source line.
    col : int
        Its source column.
    mutated : FlatProgram
        The flat program with its run-time program mutated, tests included.
        It is checked as every entry point checks a program, so a mutant
        that does not load (a model that breaks its theory's laws, say) is
        invalid, never surviving.
    path : str
        The module's file.

    Returns
    -------
    Mutant
        The mutant with its status.
    """
    mutant = Mutant(
        index=index, operator=operator, description=description, line=line, col=col
    )
    try:
        checked = check_module(mutated, path)
    except Exception as error:  # noqa: BLE001 - a rejected mutant is invalid, whatever the reason
        return mutant.with_(
            status="invalid", message=f"{type(error).__name__}: {error}"
        )
    for test in mutated.module.tests:
        result = run_test(checked, test)
        if result.status != "passed":
            return mutant.with_(
                status="killed",
                killed_by=f"{test.kind} {test.name!r}",
                message=result.message,
            )
    return mutant


__all__ = [
    "OPERATORS",
    "Mutant",
    "MutantStatus",
    "MutationReport",
    "Operator",
    "mutants_of",
    "mutate_module",
]
