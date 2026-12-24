"""Content identity of QVR source: core hashes beside source hashes.

A program has two identities, recorded separately:

- its **core identity**: the content hash of every checked QIEC declaration
  ([`module_hashes`][quivers.qiec.content_hash.module_hashes]), domain-separated
  by the core format, so any surface syntax that elaborates to the same core
  has the same hashes and a syntactic migration hop preserves them;
- its **source identity**: one hash per top-level statement of the source,
  keyed by the panproto commit of the grammar the source is written in, plus
  the hash of the exact bytes.

A statement's source hash is alpha-normalized as far as the source's own name
analysis ([`analyze_names`][quivers.dsl.parser.scopes.analyze_names]) reaches:
comments, blank lines, indentation width, spacing, and number spelling are
dropped; a name the statement declares becomes its position among the
statement's declarations; a local binder and the references it binds become
the ordinal of the name's first occurrence; and a reference to a name another
statement declares becomes that statement's source hash, with mutually
referring statements hashed as one canonically ordered component, as in the
core. Every other token (keywords, operators, literals, option keys, builtin
names, the labels of a deduction's body) is kept as written.

The source identity covers what the checked core does not yet record (a
relation's arcs, a loss, a declared morphism type, the learnability of a
deduction rule, ...), which is why a fit is keyed by both. Because it is a
function of the surface syntax, a migration hop may change it, and it is
recorded with the grammar commit it was computed under.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib import resources
import json
from pathlib import Path
import re
from typing import cast

import didactic.api as dx

from quivers._grammar_manifest import SCHEMA_COMMITS
from quivers.dsl.parser._registry import _Tree
from quivers.dsl.parser.core import file_names, parse_tree
from quivers.dsl.parser.scopes import FileNames, Occurrence, top_level_statements
from quivers.dsl.compiler import CompileError
from quivers.dsl.loading import check_module_language
from quivers.dsl.modules import FlatProgram, ModuleError, interpret_source
from quivers.dsl.modules.graph import ModuleGraph
from quivers.dsl.modules.identity import (
    HoleModule,
    ModuleIdentity,
    flat_name,
    module_display,
)
from quivers.dsl.modules.interpret import symbol_flat_name
from quivers.dsl.modules.linking import linked_identity, unfilled
from quivers.dsl.modules.resolve import Symbol
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_tooling import analyze_module
from quivers.qiec.content_hash import (
    CoreJson,
    ModuleContent,
    ModuleHashes,
    canonical_json,
    canonical_order,
    content_digest,
    tagged_digest,
)
from quivers.qiec.module import QiecModule

_COMMENT_KINDS = frozenset({"line_comment", "block_comment", "doc_comment"})
"""Tree kinds whose text is commentary, dropped from a statement's form."""

_OPEN = frozenset({"(", "[", "{"})
_CLOSE = frozenset({")", "]", "}"})


class IdentityError(ValueError):
    """A source cannot be identified: it does not parse or does not check."""


class SourceHash(dx.Model):
    """The hash of a source's exact bytes.

    Parameters
    ----------
    grammar : str
        The panproto schema commit of the grammar the source is written in.
    digest : str
        The BLAKE3 digest of the bytes.
    """

    grammar: str
    digest: str


class StatementHash(dx.Model):
    """The alpha-normalized source hash of one top-level statement.

    Parameters
    ----------
    kind : str
        The statement's grammar kind (``program_decl``, ``object_decl``, ...).
    names : tuple[str, ...]
        The names it declares, in order (metadata).
    hash : str
        Its source hash: the component hash when no other statement refers
        back to it, else ``<component>.<member>``.
    """

    kind: str
    names: tuple[str, ...]
    hash: str


class ProgramIdentity(dx.Model):
    """Every identity of one checked source.

    Parameters
    ----------
    core : ModuleHashes
        The core hashes of its checked declarations.
    statements : tuple[StatementHash, ...]
        The source hash of each top-level statement, in source order.
    source : SourceHash
        The hash of the exact bytes.
    digest : str
        The digest of the core module digest and the multiset of statement
        hashes under the grammar commit: what a fit of this program is keyed
        by.
    """

    core: ModuleHashes
    statements: tuple[StatementHash, ...]
    source: SourceHash
    digest: str


def head_grammar() -> str:
    """The panproto schema commit of the grammar this checkout parses.

    Returns
    -------
    str
        The commit pinned for ``HEAD`` in the migration manifest.
    """
    return SCHEMA_COMMITS["HEAD"]


def source_hash(source: bytes, *, grammar: str) -> SourceHash:
    """The hash of a source's exact bytes.

    Parameters
    ----------
    source : bytes
        The bytes.
    grammar : str
        The schema commit of the grammar they are written in.

    Returns
    -------
    SourceHash
        The grammar commit with the BLAKE3 digest of the bytes.
    """
    return SourceHash(grammar=grammar, digest=content_digest(source))


def _grammar_operators() -> tuple[str, ...]:
    """Every punctuation token of the grammar, longest first.

    Returns
    -------
    tuple[str, ...]
        The grammar's non-word string literals, so a statement is tokenized
        exactly as the grammar's lexer splits operators.
    """
    text = (
        resources.files("quivers.dsl._grammar_data")
        .joinpath("grammar.json")
        .read_text(encoding="utf-8")
    )
    found: set[str] = set()
    pending: list[CoreJson] = [json.loads(text)["rules"]]
    while pending:
        rule = pending.pop()
        if isinstance(rule, dict):
            value = rule.get("value")
            if (
                rule.get("type") == "STRING"
                and isinstance(value, str)
                and value
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+", value) is None
            ):
                found.add(value)
            pending.extend(rule.values())
        elif isinstance(rule, list):
            pending.extend(rule)
    return tuple(sorted(found, key=lambda item: (-len(item), item)))


_PLACEHOLDER = ""


def _token_pattern() -> re.Pattern[str]:
    """The lexical pattern a statement's text is split with.

    Returns
    -------
    re.Pattern[str]
        Placeholders for normalized names, string literals, numbers, words,
        the grammar's operators (longest first), and any other single
        character.
    """
    operators = "|".join(re.escape(item) for item in _grammar_operators())
    return re.compile(
        rf"{_PLACEHOLDER}\d+{_PLACEHOLDER}"
        r'|"(?:[^"\\\n]|\\.)*"'
        r"|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
        r"|[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
        rf"|{operators}"
        r"|\S"
    )


_TOKENS = _token_pattern()


def _number(token: str) -> CoreJson:
    """The canonical form of a numeric token.

    Parameters
    ----------
    token : str
        The token as written.

    Returns
    -------
    CoreJson
        ``{"$i": text}`` for an integer, ``{"$f": repr}`` for a float, so the
        spelling (``1e3``, ``1000.0``) does not matter but the kind does.
    """
    if re.fullmatch(r"\d+", token):
        return {"$i": str(int(token))}
    return {"$f": repr(float(token))}


def _span(tree: _Tree, vid: str) -> tuple[int, int]:
    """The byte span of a vertex.

    Parameters
    ----------
    tree : _Tree
        The tree.
    vid : str
        The vertex.

    Returns
    -------
    tuple[int, int]
        Its start and end byte offsets.
    """
    consts = tree.consts(vid)
    return int(consts["start-byte"]), int(consts["end-byte"])


class _Statement(dx.Model):
    """One top-level statement under normalization.

    Parameters
    ----------
    index : int
        Its position among the top-level statements.
    kind : str
        Its grammar kind.
    start : int
        Its first byte.
    end : int
        Its end byte.
    declared : tuple[str, ...]
        The names it declares, in order.
    """

    index: int
    kind: str
    start: int
    end: int
    declared: tuple[str, ...]


class _SourceNormalizer:
    """Builds the source forms of the statements of one parsed file.

    Parameters
    ----------
    source : bytes
        The file's bytes.
    tree : _Tree
        Its parse tree.
    names : FileNames
        Its name analysis.
    """

    def __init__(self, source: bytes, tree: _Tree, names: FileNames) -> None:
        self.source = source
        self.statements: list[_Statement] = []
        vids = top_level_statements(tree)
        declared: dict[int, list[str]] = {}
        for item in names.declarations:
            declared.setdefault(item.statement, []).append(item.name)
        for index, vid in enumerate(vids):
            start, end = _span(tree, vid)
            self.statements.append(
                _Statement(
                    index=index,
                    kind=tree.kind(vid),
                    start=start,
                    end=end,
                    declared=tuple(declared.get(index, ())),
                )
            )
        self.owner: dict[str, int] = {}
        for statement in self.statements:
            for name in statement.declared:
                self.owner.setdefault(name, statement.index)
        self.comments = sorted(
            _span(tree, vid)
            for vid in tree.vertices
            if tree.kind(vid) in _COMMENT_KINDS
        )
        self.occurrences: dict[int, list[Occurrence]] = {}
        for occurrence in names.occurrences:
            self.occurrences.setdefault(occurrence.statement, []).append(occurrence)

    def target(self, occurrence: Occurrence) -> int | None:
        """The statement a module-level reference refers to.

        Parameters
        ----------
        occurrence : Occurrence
            A reference.

        Returns
        -------
        int or None
            The index of the statement declaring the reference's name (or
            the first segment of a dotted name), or None for a name this file
            does not declare: a builtin, or a name another module provides.
        """
        if occurrence.role != "reference" or occurrence.local:
            return None
        owner = self.owner.get(occurrence.text)
        if owner is None:
            owner = self.owner.get(occurrence.segments[0])
        return owner

    def dependencies(self) -> dict[int, tuple[int, ...]]:
        """The statements each statement refers to.

        Returns
        -------
        dict[int, tuple[int, ...]]
            For each statement, the sorted indices of the other statements its
            module-level references resolve to.
        """
        edges: dict[int, tuple[int, ...]] = {}
        for statement in self.statements:
            found = {
                target
                for occurrence in self.occurrences.get(statement.index, [])
                if (target := self.target(occurrence)) is not None
                and target != statement.index
            }
            edges[statement.index] = tuple(sorted(found))
        return edges

    def form(
        self,
        statement: _Statement,
        resolve: Mapping[int, CoreJson],
        internal: list[int],
    ) -> CoreJson:
        """The normalized form of one statement.

        Parameters
        ----------
        statement : _Statement
            The statement.
        resolve : Mapping[int, CoreJson]
            The form each referenced statement's references take: its hash,
            or a position within the component being hashed.
        internal : list[int]
            Receives the statements of the current component this statement
            refers to, in occurrence order.

        Returns
        -------
        CoreJson
            The statement's kind and its logical lines, each a nesting depth
            and a token list.

        Raises
        ------
        IdentityError
            If a reference resolves to a statement with no form yet.
        """
        replacements: list[tuple[int, int, CoreJson]] = []
        local: dict[str, int] = {}
        declared = {name: i for i, name in enumerate(statement.declared)}
        for occurrence in self.occurrences.get(statement.index, []):
            replacement: CoreJson
            if occurrence.role == "declaration":
                replacement = {"$d": declared.get(occurrence.text, len(declared))}
            elif occurrence.role == "binder" or (
                occurrence.role == "reference" and occurrence.local
            ):
                head = occurrence.segments[0]
                ordinal = local.setdefault(head, len(local))
                replacement = {
                    "$l": ordinal,
                    "members": list(occurrence.segments[1:]),
                }
            else:
                target = self.target(occurrence)
                if target is None:
                    continue
                if target == statement.index:
                    head = occurrence.segments[0]
                    replacement = {
                        "$d": declared.get(
                            occurrence.text, declared.get(head, len(declared))
                        ),
                        "members": list(occurrence.segments[1:])
                        if occurrence.text not in declared
                        else [],
                    }
                else:
                    if target not in resolve:
                        raise IdentityError(
                            f"statement {statement.index} refers to statement "
                            f"{target}, which has no source hash yet"
                        )
                    internal.append(target)
                    owner = self.statements[target]
                    member = (
                        occurrence.text
                        if occurrence.text in owner.declared
                        else occurrence.segments[0]
                    )
                    replacement = {
                        "$r": resolve[target],
                        "name": owner.declared.index(member),
                        "members": list(occurrence.segments[1:])
                        if member != occurrence.text
                        else [],
                    }
            replacements.append((occurrence.start, occurrence.end, replacement))
        for start, end in self.comments:
            if statement.start <= start and end <= statement.end:
                replacements.append((start, end, None))
        replacements.sort(key=lambda item: item[0])
        pieces: list[str] = []
        table: list[CoreJson] = []
        cursor = statement.start
        for start, end, replacement in replacements:
            if start < cursor:
                continue
            pieces.append(self.source[cursor:start].decode("utf-8"))
            if replacement is not None:
                pieces.append(f"{_PLACEHOLDER}{len(table)}{_PLACEHOLDER}")
                table.append(replacement)
            cursor = end
        pieces.append(self.source[cursor : statement.end].decode("utf-8"))
        return {"kind": statement.kind, "lines": _lines("".join(pieces), table)}


def _lines(text: str, table: list[CoreJson]) -> CoreJson:
    """Split normalized statement text into logical lines of tokens.

    Parameters
    ----------
    text : str
        The statement's text with names replaced by placeholders and
        comments removed.
    table : list[CoreJson]
        The form of each placeholder.

    Returns
    -------
    CoreJson
        One ``[depth, tokens]`` entry per logical line. Blank lines are
        dropped, lines continued inside brackets are joined, and a line's
        depth is its position in the stack of enclosing indentation widths,
        so the width of an indent does not matter but the nesting does.
    """
    lines: list[CoreJson] = []
    widths: list[int] = [0]
    current: list[CoreJson] = []
    depth = 0
    brackets = 0
    for physical in text.split("\n"):
        tokens = _TOKENS.findall(physical)
        if not tokens:
            continue
        if brackets == 0:
            indent = len(physical.expandtabs(8)) - len(physical.expandtabs(8).lstrip())
            while indent < widths[-1]:
                widths.pop()
            if indent > widths[-1]:
                widths.append(indent)
            depth = len(widths) - 1
            current = []
            lines.append([depth, current])
        for token in tokens:
            if token.startswith(_PLACEHOLDER):
                current.append(table[int(token.strip(_PLACEHOLDER))])
                continue
            if token in _OPEN:
                brackets += 1
            elif token in _CLOSE:
                brackets = max(0, brackets - 1)
            current.append(_number(token) if token[0].isdigit() else token)
    return lines


def statement_hashes(
    source: bytes, tree: _Tree, names: FileNames
) -> tuple[StatementHash, ...]:
    """The alpha-normalized source hash of every top-level statement.

    Parameters
    ----------
    source : bytes
        The file's bytes.
    tree : _Tree
        Its parse tree.
    names : FileNames
        Its name analysis.

    Returns
    -------
    tuple[StatementHash, ...]
        One hash per statement, in source order. A statement's hash covers
        the hashes of the statements it refers to, so it changes when they
        do; statements that refer to one another are hashed as one component.

    Raises
    ------
    IdentityError
        If a reference cannot be resolved.
    """
    normalizer = _SourceNormalizer(source, tree, names)
    edges = normalizer.dependencies()
    resolved: dict[int, CoreJson] = {}
    hashes: dict[int, str] = {}
    for component in _statement_components(edges):
        members = set(component)

        def serialize(order: list[int], *, erase: bool = False) -> str:
            """The component's serialization in one member order.

            Parameters
            ----------
            order : list[int]
                The members, in the order to serialize them.
            erase : bool
                Whether references into the component are erased rather
                than numbered by position.

            Returns
            -------
            str
                The canonical JSON of the members' forms.
            """
            positions: dict[int, CoreJson] = {
                member: ({"$self": None} if erase else {"$self": i})
                for i, member in enumerate(order)
            }
            forms = [
                normalizer.form(
                    normalizer.statements[member], {**resolved, **positions}, []
                )
                for member in order
            ]
            return canonical_json(forms)

        if len(component) == 1:
            order = component
        else:
            colors: dict[int, str] = {}
            successors: dict[int, tuple[int, ...]] = {}
            for member in component:
                internal: list[int] = []
                form = normalizer.form(
                    normalizer.statements[member],
                    {**resolved, **{item: {"$self": None} for item in members}},
                    internal,
                )
                colors[member] = tagged_digest("statement-cycle-free", form)
                successors[member] = tuple(item for item in internal if item in members)
            order = canonical_order(component, colors, successors, serialize)
        unit = tagged_digest("statements", json.loads(serialize(order)))
        for position, member in enumerate(order):
            hashes[member] = unit if len(order) == 1 else f"{unit}.{position}"
            resolved[member] = hashes[member]
    return tuple(
        StatementHash(
            kind=statement.kind,
            names=statement.declared,
            hash=hashes[statement.index],
        )
        for statement in normalizer.statements
    )


def _statement_components(edges: Mapping[int, tuple[int, ...]]) -> list[list[int]]:
    """Strongly connected components of statements, dependencies first.

    Parameters
    ----------
    edges : Mapping[int, tuple[int, ...]]
        Each statement's references to other statements.

    Returns
    -------
    list[list[int]]
        The components, each after the components it refers to.
    """
    index_of: dict[int, int] = {}
    low: dict[int, int] = {}
    stack: list[int] = []
    on_stack: set[int] = set()
    components: list[list[int]] = []
    counter = 0
    for root in sorted(edges):
        if root in index_of:
            continue
        work: list[tuple[int, int]] = [(root, 0)]
        while work:
            node, position = work.pop()
            if position == 0:
                index_of[node] = low[node] = counter
                counter += 1
                stack.append(node)
                on_stack.add(node)
            successors = edges[node]
            if position < len(successors):
                work.append((node, position + 1))
                successor = successors[position]
                if successor not in index_of:
                    work.append((successor, 0))
                elif successor in on_stack:
                    low[node] = min(low[node], index_of[successor])
                continue
            if low[node] == index_of[node]:
                component: list[int] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
    return components


type _StatementNode = tuple[ModuleIdentity, int]
"""A top-level statement: the module file it is in and its index there."""


def _declaring_statement(
    graph: ModuleGraph,
    declared: Mapping[tuple[ModuleIdentity, str], _StatementNode],
    symbol: Symbol,
) -> _StatementNode:
    """The statement that declares a module-level name.

    Parameters
    ----------
    graph : ModuleGraph
        The module graph.
    declared : Mapping[tuple[ModuleIdentity, str], _StatementNode]
        The statement of each name of each module of the graph.
    symbol : Symbol
        The name; a name of a hole is the name the hole's filler gives it.

    Returns
    -------
    _StatementNode
        The declaring statement.

    Raises
    ------
    IdentityError
        If the hole is not filled, its filler does not give the name, or no
        statement of the graph declares it.
    """
    module = symbol.module
    if isinstance(module, HoleModule):
        link = graph.links.get(module)
        if link is None:
            raise IdentityError(f"hole {module_display(module)} is not filled")
        item = graph.interface(link.filler).get(symbol.name)
        if item is None:
            raise IdentityError(
                f"{module_display(link.filler)} fills hole {module_display(module)} "
                f"without {symbol.name!r}"
            )
        return _declaring_statement(
            graph, declared, Symbol(module=item.origin, name=item.origin_name)
        )
    found = declared.get((module, symbol.name))
    if found is None:
        raise IdentityError(f"no statement declares {flat_name(module, symbol.name)!r}")
    return found


def entry_statements(
    graph: ModuleGraph, entry: str
) -> dict[ModuleIdentity, tuple[int, ...]]:
    """The top-level statements of each module file a program entry reaches.

    The entry's declaration is reached, and so is every statement that
    declares a name a reached statement refers to, in its own file or
    through an import, an open, or a filled hole, as the module system
    resolves the reference. The ``import``, ``open``, ``hole``, and
    ``link`` statements of every file with a reached statement are reached
    too, since they decide what its names resolve to. A statement that
    declares nothing, such as an experiment or a test, is reached only
    through these rules, so it never is: it reads the program rather than
    defining it.

    Parameters
    ----------
    graph : ModuleGraph
        The checked module graph.
    entry : str
        The entry's flat-program name: a root declaration's own name, or
        ``module:name``, including a linked instance such as
        ``model(study):fit`` (see
        [`symbol_flat_name`][quivers.dsl.modules.interpret.symbol_flat_name]);
        a member a declaration generates, ``name.member``, is reached
        through that declaration.

    Returns
    -------
    dict[ModuleIdentity, tuple[int, ...]]
        For each module file with a reached statement, the sorted indices
        of those statements.

    Raises
    ------
    IdentityError
        If no statement declares the entry, or a reference resolves to a
        name no statement declares.
    """
    declared: dict[tuple[ModuleIdentity, str], _StatementNode] = {}
    fillings = graph.fillings()
    closure = graph.hole_closure() if fillings else {}
    for identity, checked in graph.checked.items():
        # An imported program runs under its linked name. References in
        # the source graph still point to the original declaration.
        linked = identity
        if identity != graph.root and not unfilled(closure, fillings, identity):
            linked = linked_identity(identity, closure, fillings)
        for item in checked.names.declarations:
            node = declared.setdefault(
                (identity, item.name), (checked.source.identity, item.statement)
            )
            if linked != identity:
                declared[linked, item.name] = node
    edges: dict[_StatementNode, set[_StatementNode]] = {}
    for checked in graph.checked.values():
        file = checked.source.identity
        names = graph.loaded[file].names
        statement_at = {
            occurrence.start: occurrence.statement
            for occurrence in (*names.occurrences, *names.nested)
        }
        for resolution in checked.resolutions:
            if resolution.symbol is None or resolution.role in (
                "declaration",
                "import",
            ):
                continue
            edges.setdefault((file, statement_at[resolution.start]), set()).add(
                _declaring_statement(graph, declared, resolution.symbol)
            )
    candidates = [
        (len(flat), node)
        for (identity, name), node in declared.items()
        if (flat := symbol_flat_name(Symbol(module=identity, name=name), graph.root))
        == entry
        or entry.startswith(f"{flat}.")
    ]
    if not candidates:
        raise IdentityError(f"no statement declares the entry {entry!r}")
    reached: set[_StatementNode] = set()
    pending = [max(candidates, key=lambda candidate: candidate[0])[1]]
    while pending:
        node = pending.pop()
        if node in reached:
            continue
        reached.add(node)
        pending.extend(edges.get(node, ()))
        file = node[0]
        pending.extend(
            (file, index) for index in range(graph.loaded[file].names.first_declaration)
        )
    statements: dict[ModuleIdentity, list[int]] = {}
    for file, index in reached:
        statements.setdefault(file, []).append(index)
    return {file: tuple(sorted(indices)) for file, indices in statements.items()}


def entry_statements_digest(
    graph: ModuleGraph, entry: str, *, grammar: str | None = None
) -> str:
    """The digest of the source statements a program entry reaches.

    Parameters
    ----------
    graph : ModuleGraph
        The checked module graph.
    entry : str
        The entry's flat-program name (see `entry_statements`).
    grammar : str or None
        The schema commit of the grammar the sources are written in;
        `head_grammar` when None.

    Returns
    -------
    str
        The digest of the grammar commit and, for each module file with a
        reached statement, its path with the multiset of the reached
        statements' alpha-normalized source hashes: invariant under
        comments, formatting, renaming, and any edit to a statement the
        entry does not reach, and changed by any other edit to a reached
        statement, in the root or in an imported module.

    Raises
    ------
    IdentityError
        If the entry or a reference does not resolve (see
        `entry_statements`).
    """
    commit = head_grammar() if grammar is None else grammar
    modules: list[CoreJson] = []
    for file, indices in sorted(
        entry_statements(graph, entry).items(),
        key=lambda item: module_display(item[0]),
    ):
        loaded = graph.loaded[file]
        hashes = statement_hashes(
            loaded.source.text.encode("utf-8"), loaded.tree, loaded.names
        )
        modules.append(
            [
                module_display(file),
                cast(
                    CoreJson,
                    sorted(
                        [hashes[index].kind, hashes[index].hash] for index in indices
                    ),
                ),
            ]
        )
    return tagged_digest("entry-statements", [commit, modules])


def check_generic_code(flat: FlatProgram, *, module_name: str, file_path: str) -> None:
    """Refuse a flat program whose generic code does not check.

    A functor's body, a computation with module parameters, a sealed
    module and a signature match are checked in the checking program, at
    their signatures; the run-time program does not check them again at
    their instances. A module is thus checked, and has an identity, only
    when both programs are.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    module_name : str
        The name its identities derive from.
    file_path : str
        The root module's file.

    Raises
    ------
    IdentityError
        If the checking program is refused, at the refusal's position in
        the module it comes from.
    """
    try:
        check_module_language(flat, module_name=module_name, file_path=file_path)
    except ModuleError as error:
        at = error.diagnostic.location
        raise IdentityError(
            f"{at.file}:{at.line}:{at.column}: [{error.code}] "
            f"{error.diagnostic.message}"
        ) from error
    except QiecDiagnosticError as error:
        raise IdentityError(
            f"{error.file}:{error.line}:{error.column}: [{error.code}] {error.message}"
        ) from error
    except CompileError as error:
        raise IdentityError(f"{file_path}: [compile] {error}") from error


def check_source(
    source: bytes,
    *,
    module_name: str,
    file_path: str,
    roots: tuple[str | Path, ...] = (),
) -> QiecModule:
    """Interpret and check a source, with its imports, down to its QIEC module.

    The source is the root of a module graph (`quivers.dsl.modules`): its
    imports are found in the standard library and below ``roots``, and the
    flat program is what is checked and hashed.

    Parameters
    ----------
    source : bytes
        The source.
    module_name : str
        The name stable identities derive from (metadata of every hash).
    file_path : str
        The path diagnostics name.
    roots : tuple[str | Path, ...]
        Directories the source's imported module paths are relative to.

    Returns
    -------
    QiecModule
        The checked module.

    Raises
    ------
    IdentityError
        If the source does not parse, its module graph does not load or
        resolve, its generic code does not check at its signatures
        (`check_generic_code`), its QIEC lowering reports a diagnostic (located in the
        module it comes from), or a program was not elaborated. A module that failed to check has no
        meaning to hash, and a module missing a program would hash as if the
        program were absent.
    """
    try:
        flat = interpret_source(source.decode("utf-8"), label=file_path, roots=roots)
    except Exception as error:
        raise IdentityError(f"{file_path}: {error}") from error
    check_generic_code(flat, module_name=module_name, file_path=file_path)
    analysis = analyze_module(
        flat.module,
        module_name=module_name,
        file_path=file_path,
        compile_categorical=False,
    )
    if analysis.qiec_diagnostics:
        diagnostic = analysis.qiec_diagnostics[0]
        located = flat.source_map.locate(diagnostic.line, diagnostic.col)
        where = (
            f"{located.file}:{located.line}:{located.column}"
            if located is not None
            else f"{file_path}:{diagnostic.line}:{diagnostic.col}"
        )
        raise IdentityError(f"{where}: [{diagnostic.code}] {diagnostic.message}")
    module = analysis.qiec_module
    if module is None:
        raise IdentityError(f"{file_path}: the source has no checked QIEC module")
    return module


def statements_digest(
    source: str | bytes,
    *,
    file_path: str = "<source>",
    grammar: str | None = None,
) -> str:
    """The digest of a source's statement hashes, without checking it.

    Parameters
    ----------
    source : str or bytes
        The source text.
    file_path : str
        The path diagnostics name.
    grammar : str or None
        The schema commit of the grammar the source is written in;
        `head_grammar` when None.

    Returns
    -------
    str
        The digest of the grammar commit and the multiset of the statements'
        alpha-normalized source hashes: invariant under renaming, reordering,
        comments, and formatting, and changed by any other edit to any
        statement.

    Raises
    ------
    IdentityError
        If the source does not parse.
    """
    data = source.encode("utf-8") if isinstance(source, str) else source
    commit = head_grammar() if grammar is None else grammar
    try:
        tree = parse_tree(data, file_path)
        names = file_names(tree, file_path)
    except Exception as error:
        raise IdentityError(f"{file_path}: {error}") from error
    pairs: list[CoreJson] = [
        [kind, digest]
        for kind, digest in sorted(
            (statement.kind, statement.hash)
            for statement in statement_hashes(data, tree, names)
        )
    ]
    return tagged_digest("statements-digest", [commit, pairs])


def identify(
    source: str | bytes,
    *,
    module_name: str,
    file_path: str = "<source>",
    grammar: str | None = None,
    roots: tuple[str | Path, ...] = (),
) -> ProgramIdentity:
    """Every identity of one source file.

    Parameters
    ----------
    source : str or bytes
        The source text.
    module_name : str
        The module name stable identities derive from.
    file_path : str
        The path diagnostics name.
    grammar : str or None
        The schema commit of the grammar the source is written in;
        `head_grammar` when None.
    roots : tuple[str | Path, ...]
        Directories the source's imported module paths are relative to.

    Returns
    -------
    ProgramIdentity
        Its core hashes, statement source hashes, and source hash.

    Raises
    ------
    IdentityError
        If the source does not parse or check.
    """
    data = source.encode("utf-8") if isinstance(source, str) else source
    commit = head_grammar() if grammar is None else grammar
    module = check_source(
        data, module_name=module_name, file_path=file_path, roots=roots
    )
    core = ModuleContent(module).hashes
    tree = parse_tree(data, file_path)
    statements = statement_hashes(data, tree, file_names(tree, file_path))
    pairs: list[CoreJson] = [
        [kind, digest]
        for kind, digest in sorted(
            (statement.kind, statement.hash) for statement in statements
        )
    ]
    digest = tagged_digest("program", [core.module, commit, pairs])
    return ProgramIdentity(
        core=core,
        statements=statements,
        source=source_hash(data, grammar=commit),
        digest=digest,
    )


__all__ = [
    "IdentityError",
    "ProgramIdentity",
    "SourceHash",
    "StatementHash",
    "check_source",
    "entry_statements",
    "entry_statements_digest",
    "head_grammar",
    "identify",
    "source_hash",
    "statement_hashes",
    "statements_digest",
]
