"""Compile a clause matrix to a decision tree, after Maranget.

The clause matrix has one column per value still to be examined (an
*occurrence*, named by its path from the scrutinee) and one row per
clause. Compilation picks a column the first row needs, tests that value
once, and continues with the *specialized* matrix in each outcome: for an
alternative ``K``, the rows whose pattern in the column is ``K(...)`` or a
wildcard, with ``K``'s fields as new columns; for the alternatives no row
names, the *default* matrix of the wildcard rows. A row whose remaining
patterns are all wildcards selects its clause, behind the clause's guard
when it has one (Maranget 2008).

Each value is tested at most once on any path from the root. The default
subtree is compiled once and shared by every alternative that reaches it,
so the result is a directed acyclic graph; the elaborator lowers a shared
subtree once.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.dsl.patterns.resolution import (
    RAlternative,
    RAs,
    RBinder,
    RLiteral,
    ROr,
    RVariable,
    RWildcard,
    ResolvedPattern,
)
from quivers.dsl.patterns.coverage import StructureUnder
from quivers.dsl.patterns.structures import (
    Alternative,
    MatchStructure,
    branch_equations,
)
from quivers.qiec.coverage import IndexEquation
from quivers.qiec.identifiers import StaticScopeId
from quivers.dsl.ast_nodes import QiecTypeExpr
from quivers.qiec.types import TypeExpr


type Occurrence = tuple[str, ...]
"""A path from the scrutinee: each step names an alternative and a field."""


def step(key: str, position: int) -> str:
    """One step of an occurrence: a field of an alternative.

    Parameters
    ----------
    key : str
        The alternative's key.
    position : int
        The field's position.

    Returns
    -------
    str
        The step, ``key#position``.
    """
    return f"{key}#{position}"


def parse_step(text: str) -> tuple[str, int]:
    """Split an occurrence step into its alternative and field.

    Parameters
    ----------
    text : str
        A step made by `step`.

    Returns
    -------
    tuple[str, int]
        The alternative's key and the field's position.
    """
    key, position = text.rsplit("#", 1)
    return key, int(position)


class ValueBinding(dx.Model):
    """A name a clause binds and where its value comes from.

    Parameters
    ----------
    name
        The name.
    occurrence
        The occurrence whose value it binds, when it binds one.
    variable
        For a name a binder pattern gives a bound variable, the key of
        the alternative building that variable, or the name of its index
        sort.
    index
        The bound variable's de Bruijn index among the variables of its
        sort.
    annotation
        The authored type the value must have, or ``None``.
    line, col
        Where the name is written.
    """

    name: str
    occurrence: Occurrence = ()
    variable: str | None = None
    index: int = 0
    annotation: QiecTypeExpr | None = None
    line: int = 0
    col: int = 0


class StaticBinding(dx.Model):
    """A static name a clause binds to one of an alternative's statics.

    Parameters
    ----------
    name
        The name.
    occurrence
        The occurrence tested.
    key
        The alternative whose telescope binds it.
    position
        Its position in the telescope.
    """

    name: str
    occurrence: Occurrence
    key: str
    position: int


class Row(dx.Model):
    """One row of a clause matrix.

    Parameters
    ----------
    patterns
        One pattern per column.
    arm
        The clause the row belongs to.
    guarded
        Whether the clause has a guard.
    values
        The value names bound so far.
    statics
        The static names bound so far.
    """

    patterns: tuple[ResolvedPattern, ...]
    arm: int
    guarded: bool = False
    values: tuple[ValueBinding, ...] = ()
    statics: tuple[StaticBinding, ...] = ()


class Node(dx.TaggedUnion, discriminator="kind"):
    """A decision tree node."""


class Leaf(Node):
    """Select a clause.

    Parameters
    ----------
    id
        The node's position in the tree's node table.
    arm
        The clause selected.
    values
        The value names the clause binds.
    statics
        The static names the clause binds.
    guarded
        Whether the clause's guard is tested first.
    otherwise
        The node continued at when the guard fails.
    kind
        The discriminator.
    """

    id: int
    arm: int
    values: tuple[ValueBinding, ...] = ()
    statics: tuple[StaticBinding, ...] = ()
    guarded: bool = False
    otherwise: int | None = None
    kind: Literal["leaf"] = "leaf"


class Branch(dx.Model):
    """One outcome of a switch.

    Parameters
    ----------
    key
        The alternative, for a finite switch.
    literal
        The literal, for a literal switch.
    target
        The node continued at.
    """

    key: str | None = None
    literal: int | str | None = None
    target: int


class Switch(Node):
    """Test one occurrence.

    Parameters
    ----------
    id
        The node's position in the tree's node table.
    occurrence
        The occurrence tested.
    branches
        One branch per possible alternative, or per literal written.
    default
        For a literal switch, the node continued at when no literal
        matches.
    kind
        The discriminator.
    """

    id: int
    occurrence: Occurrence
    branches: tuple[Branch, ...]
    default: int | None = None
    kind: Literal["switch"] = "switch"


class DecisionTree(ValueModel):
    """A compiled match.

    Parameters
    ----------
    nodes
        Every node, indexed by its ``id``. ValueModel decodes this immutable
        tuple once, so traversal does not rebuild it at every edge.
    root
        The root node.
    """

    nodes: tuple[Node, ...]
    root: int

    def node(self, identity: int) -> Node:
        """The node with an id.

        Parameters
        ----------
        identity : int
            The id.

        Returns
        -------
        Node
            The node.
        """
        return self.nodes[identity]

    def references(self) -> dict[int, int]:
        """How many edges point at each node.

        Returns
        -------
        dict[int, int]
            Incoming edge counts, with the root counted once.
        """
        counts: dict[int, int] = {self.root: 1}
        for node in self.nodes:
            for target in _targets(node):
                counts[target] = counts.get(target, 0) + 1
        return counts


def _targets(node: Node) -> tuple[int, ...]:
    """The nodes a node continues at.

    Parameters
    ----------
    node : Node
        The node.

    Returns
    -------
    tuple[int, ...]
        Its successors, with repetitions where several branches share one.
    """
    if isinstance(node, Leaf):
        return () if node.otherwise is None else (node.otherwise,)
    assert isinstance(node, Switch)
    targets = tuple(branch.target for branch in node.branches)
    return targets if node.default is None else (*targets, node.default)


type TypeAt = Callable[[Occurrence], TypeExpr]
"""The type of an occurrence."""


class _Compiler(ValueModel):
    """Builds a decision tree.

    Parameters
    ----------
    structure_of
        Describes the matching structure of a type.
    types
        The type of every occurrence met so far, at resolution skolems.
    nodes
        The nodes built so far.
    """

    structure_of: StructureUnder = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    types: dict[Occurrence, TypeExpr] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    nodes: list[Node] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def add(self, build: Callable[[int], Node]) -> int:
        """Append a node built from its id.

        Parameters
        ----------
        build : Callable[[int], Node]
            Builds the node given its id.

        Returns
        -------
        int
            The id.
        """
        identity = len(self.nodes)
        self.nodes.append(build(identity))
        return identity

    def compile(
        self,
        occurrences: tuple[Occurrence, ...],
        rows: tuple[Row, ...],
        assumptions: tuple[IndexEquation, ...] = (),
    ) -> int:
        """Compile a clause matrix.

        Parameters
        ----------
        occurrences : tuple[Occurrence, ...]
            The columns.
        rows : tuple[Row, ...]
            The rows.
        assumptions : tuple[IndexEquation, ...]
            The index equations the tests on the path here establish.

        Returns
        -------
        int
            The id of the matrix's root node.

        Raises
        ------
        ValueError
            If the matrix has no rows, which coverage rules out before
            compilation starts.
        """
        if not rows:
            raise ValueError("no clause matches; coverage admits no such match")
        rows = tuple(_normalized(row, occurrences) for row in rows)
        first = rows[0]
        refutable = [
            position
            for position, pattern in enumerate(first.patterns)
            if not isinstance(pattern, RWildcard)
        ]
        if not refutable:
            otherwise = (
                self.compile(occurrences, rows[1:], assumptions)
                if first.guarded
                else None
            )
            return self.add(
                lambda identity: Leaf(
                    id=identity,
                    arm=first.arm,
                    values=first.values,
                    statics=first.statics,
                    guarded=first.guarded,
                    otherwise=otherwise,
                )
            )
        column = refutable[0]
        occurrence = occurrences[column]
        structure = self.structure_of(self.types[occurrence], assumptions)
        rest = (*occurrences[:column], *occurrences[column + 1 :])
        if structure.lowering == "literal":
            return self._literal_switch(occurrence, column, rest, rows, assumptions)
        return self._finite_switch(
            structure, occurrence, column, occurrences, rows, assumptions
        )

    def _finite_switch(
        self,
        structure: MatchStructure,
        occurrence: Occurrence,
        column: int,
        occurrences: tuple[Occurrence, ...],
        rows: tuple[Row, ...],
        assumptions: tuple[IndexEquation, ...],
    ) -> int:
        """Test an occurrence of a finite type.

        Parameters
        ----------
        structure : MatchStructure
            The occurrence type's structure.
        occurrence : Occurrence
            The occurrence.
        column : int
            Its column.
        occurrences : tuple[Occurrence, ...]
            Every column.
        rows : tuple[Row, ...]
            The rows.
        assumptions : tuple[IndexEquation, ...]
            The index equations in force.

        Returns
        -------
        int
            The switch's id.
        """
        named = {key for row in rows for key in _head_keys(row.patterns[column])}
        rest = (*occurrences[:column], *occurrences[column + 1 :])
        default: int | None = None
        branches: list[Branch] = []
        for alternative in structure.alternatives():
            if not structure.possible(alternative):
                continue
            if alternative.key in named:
                statics = structure.skolems(
                    alternative,
                    StaticScopeId.derive("pattern-tree", occurrence, alternative.key),
                )
                fields = structure.field_types(alternative, statics)
                inner = (
                    *assumptions,
                    *branch_equations(structure, alternative, statics),
                )
                children = tuple(
                    (*occurrence, step(alternative.key, position))
                    for position in range(alternative.arity)
                )
                for child, type_ in zip(children, fields, strict=True):
                    self.types[child] = type_
                specialized = tuple(
                    row
                    for source in rows
                    for row in _specialize(source, column, occurrence, alternative)
                )
                target = self.compile(
                    (*occurrences[:column], *children, *occurrences[column + 1 :]),
                    specialized,
                    inner,
                )
            else:
                if default is None:
                    default = self.compile(
                        rest, _default(rows, column, occurrence), assumptions
                    )
                target = default
            branches.append(Branch(key=alternative.key, target=target))
        return self.add(
            lambda identity: Switch(
                id=identity, occurrence=occurrence, branches=tuple(branches)
            )
        )

    def _literal_switch(
        self,
        occurrence: Occurrence,
        column: int,
        rest: tuple[Occurrence, ...],
        rows: tuple[Row, ...],
        assumptions: tuple[IndexEquation, ...],
    ) -> int:
        """Test an occurrence of a literal domain.

        Parameters
        ----------
        occurrence : Occurrence
            The occurrence.
        column : int
            Its column.
        rest : tuple[Occurrence, ...]
            The other columns.
        rows : tuple[Row, ...]
            The rows.
        assumptions : tuple[IndexEquation, ...]
            The index equations in force.

        Returns
        -------
        int
            The switch's id.
        """
        literals: list[int | str] = []
        for row in rows:
            for value in _head_literals(row.patterns[column]):
                if value not in literals:
                    literals.append(value)
        branches = []
        for value in literals:
            specialized = tuple(
                row
                for source in rows
                for row in _specialize_literal(source, column, value)
            )
            branches.append(
                Branch(
                    literal=value, target=self.compile(rest, specialized, assumptions)
                )
            )
        default = self.compile(rest, _default(rows, column, occurrence), assumptions)
        return self.add(
            lambda identity: Switch(
                id=identity,
                occurrence=occurrence,
                branches=tuple(branches),
                default=default,
            )
        )


def _normalized(row: Row, occurrences: tuple[Occurrence, ...]) -> Row:
    """Move variable and as-pattern bindings out of a row's columns.

    Parameters
    ----------
    row : Row
        The row.
    occurrences : tuple[Occurrence, ...]
        The occurrence of each column.

    Returns
    -------
    Row
        The row with every variable a wildcard and its binding recorded,
        and every as-pattern replaced by its pattern.
    """
    patterns: list[ResolvedPattern] = []
    values = list(row.values)
    for pattern, occurrence in zip(row.patterns, occurrences, strict=True):
        while True:
            if isinstance(pattern, RVariable):
                values.append(
                    ValueBinding(
                        name=pattern.name,
                        occurrence=occurrence,
                        annotation=pattern.annotation,
                        line=pattern.line,
                        col=pattern.col,
                    )
                )
                pattern = RWildcard(line=pattern.line, col=pattern.col)
                continue
            if isinstance(pattern, RAs):
                values.append(
                    ValueBinding(
                        name=pattern.name,
                        occurrence=occurrence,
                        line=pattern.line,
                        col=pattern.col,
                    )
                )
                pattern = pattern.pattern
                continue
            if isinstance(pattern, RBinder):
                for position, (name, variable) in enumerate(
                    zip(pattern.names, pattern.variables, strict=True)
                ):
                    values.append(
                        ValueBinding(
                            name=name,
                            variable=variable,
                            index=pattern.variables[position + 1 :].count(variable),
                            line=pattern.line,
                            col=pattern.col,
                        )
                    )
                pattern = pattern.body
                continue
            if (
                isinstance(pattern, ROr)
                and any(isinstance(item, RWildcard) for item in pattern.alternatives)
                and not _binds(pattern)
            ):
                pattern = RWildcard(line=pattern.line, col=pattern.col)
                continue
            break
        patterns.append(pattern)
    return row.with_(patterns=tuple(patterns), values=tuple(values))


def _binds(pattern: ResolvedPattern) -> bool:
    """Whether a pattern binds any name.

    Parameters
    ----------
    pattern : ResolvedPattern
        The pattern.

    Returns
    -------
    bool
        True when a variable, as-pattern, binder, or static name occurs.
    """
    if isinstance(pattern, RVariable | RAs | RBinder):
        return True
    if isinstance(pattern, ROr):
        return any(_binds(item) for item in pattern.alternatives)
    if isinstance(pattern, RAlternative):
        return bool(pattern.statics) or any(_binds(item) for item in pattern.arguments)
    return False


def _head_keys(pattern: ResolvedPattern) -> tuple[str, ...]:
    """The alternatives a column pattern names at its head.

    Parameters
    ----------
    pattern : ResolvedPattern
        A normalized column pattern.

    Returns
    -------
    tuple[str, ...]
        The keys named, looking through or-patterns.
    """
    if isinstance(pattern, RAlternative):
        return (pattern.alternative.key,)
    if isinstance(pattern, ROr):
        return tuple(key for item in pattern.alternatives for key in _head_keys(item))
    if isinstance(pattern, RAs):
        return _head_keys(pattern.pattern)
    return ()


def _head_literals(pattern: ResolvedPattern) -> tuple[int | str, ...]:
    """The literals a column pattern names at its head.

    Parameters
    ----------
    pattern : ResolvedPattern
        A normalized column pattern.

    Returns
    -------
    tuple[int | str, ...]
        The literals named, looking through or-patterns.
    """
    if isinstance(pattern, RLiteral):
        return (pattern.value,)
    if isinstance(pattern, ROr):
        return tuple(
            value for item in pattern.alternatives for value in _head_literals(item)
        )
    if isinstance(pattern, RAs):
        return _head_literals(pattern.pattern)
    return ()


def _replace(row: Row, column: int, patterns: tuple[ResolvedPattern, ...]) -> Row:
    """Replace one column of a row by several.

    Parameters
    ----------
    row : Row
        The row.
    column : int
        The column replaced.
    patterns : tuple[ResolvedPattern, ...]
        The patterns put in its place.

    Returns
    -------
    Row
        The new row.
    """
    return row.with_(
        patterns=(*row.patterns[:column], *patterns, *row.patterns[column + 1 :])
    )


def _specialize(
    row: Row, column: int, occurrence: Occurrence, alternative: Alternative
) -> tuple[Row, ...]:
    """The rows a row contributes when the column is built by an alternative.

    Parameters
    ----------
    row : Row
        A normalized row.
    column : int
        The column tested.
    occurrence : Occurrence
        Its occurrence.
    alternative : Alternative
        The alternative.

    Returns
    -------
    tuple[Row, ...]
        No row when the pattern names another alternative; one row per
        matching or-pattern alternative otherwise, with the alternative's
        fields as new columns.
    """
    pattern = row.patterns[column]
    if isinstance(pattern, RWildcard):
        return (
            _replace(
                row,
                column,
                tuple(
                    RWildcard(line=pattern.line, col=pattern.col)
                    for _ in range(alternative.arity)
                ),
            ),
        )
    if isinstance(pattern, ROr):
        expanded: list[Row] = []
        for item in pattern.alternatives:
            candidate = _replace(row, column, (item,))
            fixed = _renormalize(candidate, column, occurrence)
            expanded.extend(_specialize(fixed, column, occurrence, alternative))
        return tuple(expanded)
    if isinstance(pattern, RAlternative) and pattern.alternative.key == alternative.key:
        statics = (
            *row.statics,
            *(
                StaticBinding(
                    name=name,
                    occurrence=occurrence,
                    key=alternative.key,
                    position=index,
                )
                for index, name in enumerate(pattern.statics)
            ),
        )
        return (_replace(row, column, pattern.arguments).with_(statics=statics),)
    return ()


def _specialize_literal(row: Row, column: int, value: int | str) -> tuple[Row, ...]:
    """The rows a row contributes when the column equals a literal.

    Parameters
    ----------
    row : Row
        A normalized row.
    column : int
        The column tested.
    value : int or str
        The literal.

    Returns
    -------
    tuple[Row, ...]
        The row without the column when its pattern is the literal or a
        wildcard, one per matching or-alternative, and none otherwise.
    """
    pattern = row.patterns[column]
    if isinstance(pattern, RWildcard):
        return (_replace(row, column, ()),)
    if isinstance(pattern, RLiteral) and pattern.value == value:
        return (_replace(row, column, ()),)
    if isinstance(pattern, ROr):
        return tuple(
            specialized
            for item in pattern.alternatives
            for specialized in _specialize_literal(
                _replace(row, column, (item,)), column, value
            )
        )
    return ()


def _renormalize(row: Row, column: int, occurrence: Occurrence) -> Row:
    """Normalize the one column of a row an or-pattern expanded into.

    Parameters
    ----------
    row : Row
        The row.
    column : int
        The column.
    occurrence : Occurrence
        Its occurrence.

    Returns
    -------
    Row
        The row with that column's bindings recorded.
    """
    single = Row(
        patterns=(row.patterns[column],),
        arm=row.arm,
        guarded=row.guarded,
        values=row.values,
        statics=row.statics,
    )
    normalized = _normalized(single, (occurrence,))
    return _replace(row, column, normalized.patterns).with_(values=normalized.values)


def _default(
    rows: tuple[Row, ...], column: int, occurrence: Occurrence
) -> tuple[Row, ...]:
    """The rows that match whatever alternative the column has.

    Parameters
    ----------
    rows : tuple[Row, ...]
        Normalized rows.
    column : int
        The column.
    occurrence : Occurrence
        Its occurrence.

    Returns
    -------
    tuple[Row, ...]
        The wildcard rows without the column, one per wildcard alternative
        of an or-pattern.
    """
    return tuple(
        result for row in rows for result in _default_row(row, column, occurrence)
    )


def _default_row(row: Row, column: int, occurrence: Occurrence) -> tuple[Row, ...]:
    """The default rows one row contributes.

    Parameters
    ----------
    row : Row
        A normalized row.
    column : int
        The column.
    occurrence : Occurrence
        Its occurrence.

    Returns
    -------
    tuple[Row, ...]
        The row without the column when its pattern matches anything, the
        default rows of each or-alternative, and none otherwise.
    """
    pattern = row.patterns[column]
    if isinstance(pattern, RWildcard):
        return (_replace(row, column, ()),)
    if isinstance(pattern, ROr):
        return tuple(
            result
            for item in pattern.alternatives
            for result in _default_row(
                _renormalize(_replace(row, column, (item,)), column, occurrence),
                column,
                occurrence,
            )
        )
    return ()


def compile_match(
    patterns: tuple[tuple[ResolvedPattern, bool], ...],
    scrutinee: TypeExpr,
    structure_of: StructureUnder,
    assumptions: tuple[IndexEquation, ...] = (),
) -> DecisionTree:
    """Compile clauses to a decision tree.

    Parameters
    ----------
    patterns : tuple[tuple[ResolvedPattern, bool], ...]
        Each clause's resolved pattern and whether it is guarded, in order.
    scrutinee : TypeExpr
        The type of the value matched.
    structure_of : StructureUnder
        Describes the matching structure of a type under index equations.
    assumptions : tuple[IndexEquation, ...]
        The index equations the enclosing matches established.

    Returns
    -------
    DecisionTree
        The tree. Every possible value reaches a leaf, given that coverage
        has accepted the clauses.
    """
    compiler = _Compiler(structure_of=structure_of)
    compiler.types[()] = scrutinee
    rows = tuple(
        Row(patterns=(pattern,), arm=arm, guarded=guarded)
        for arm, (pattern, guarded) in enumerate(patterns)
    )
    root = compiler.compile(((),), rows, assumptions)
    return DecisionTree(nodes=tuple(compiler.nodes), root=root)


def leaf_counts(tree: DecisionTree, shared: frozenset[int]) -> dict[int, int]:
    """How many times each clause body would be lowered.

    Parameters
    ----------
    tree : DecisionTree
        The tree.
    shared : frozenset[int]
        Nodes lowered once however many edges reach them.

    Returns
    -------
    dict[int, int]
        For each clause, the number of leaves selecting it on the lowered
        tree, counting a node reached by several edges once per edge
        unless it is shared.
    """
    counts: dict[int, int] = {}

    def lowered(identity: int, seen: set[int]) -> None:
        node = tree.node(identity)
        if isinstance(node, Leaf):
            counts[node.arm] = counts.get(node.arm, 0) + 1
        for target in _targets(node):
            if target in shared:
                if target not in seen:
                    seen.add(target)
                    lowered(target, seen)
                continue
            lowered(target, seen)

    seen: set[int] = set()
    if tree.root in shared:
        seen.add(tree.root)
    lowered(tree.root, seen)
    return counts


def lowered_size(tree: DecisionTree, shared: frozenset[int]) -> int:
    """The number of nodes the lowered tree contains.

    Parameters
    ----------
    tree : DecisionTree
        The tree.
    shared : frozenset[int]
        Nodes lowered once however many edges reach them.

    Returns
    -------
    int
        Nodes counted once per path to them, except shared nodes, which
        are counted once.
    """
    seen: set[int] = set()

    def size(identity: int) -> int:
        node = tree.node(identity)
        total = 1
        for target in _targets(node):
            if target in shared:
                if target in seen:
                    continue
                seen.add(target)
            total += size(target)
        return total

    return size(tree.root)


__all__ = [
    "Branch",
    "DecisionTree",
    "Leaf",
    "Node",
    "Occurrence",
    "Row",
    "StaticBinding",
    "Switch",
    "ValueBinding",
    "compile_match",
    "parse_step",
    "step",
    "leaf_counts",
    "lowered_size",
]
