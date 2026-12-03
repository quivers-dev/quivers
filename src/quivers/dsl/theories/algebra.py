"""The module algebra of theories: sums, renamings, hidings, instantiations.

Each operation builds a new presentation whose origin is the text of the
expression, so the same expression denotes the same theory wherever it
is written:

* a **sum** ``A + B over C`` includes its summands; their common includes
  are shared by origin, and ``over`` must declare exactly the theories
  they share;
* a **renaming** ``e renaming (a => b)`` is a copy of ``e`` whose renamed
  symbols, and the symbols of every included theory a renaming moves,
  become its own; the renaming is a view, checked by panproto;
* a **hiding** ``e hiding (a)`` keeps the symbols and laws of ``e`` that
  do not mention a hidden symbol;
* an **instantiation** ``G[P := X via v]`` is the pushout of ``G`` and
  ``X`` over the parameter's theory, along the parameter's inclusion and
  the fitting view ``v``, computed by panproto.

An included theory survives an operation by origin exactly when the
operation leaves all of its symbols alone; the rest of the presentation
becomes the result's own declarations.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from quivers.gat import (
    MorphismRecord,
    check_view,
    compose_span,
    composed_theory,
)
from quivers.gat.engine import Json
from quivers.gat.errors import CompositionRefused, ViewRefused
from quivers.gat.records import Discharged, Provenance, SymbolKind
from quivers.dsl.theories.presentation import (
    LocalLaw,
    LocalOperation,
    LocalPart,
    LocalSort,
    assemble,
    operation_entries,
    operation_inputs,
    operations_of,
    rename_operation_entry,
    rename_sort_entry,
    rename_term,
    sort_arguments,
    sort_entries,
    sort_head,
    sort_parameters_of,
    sorts_of,
)
from quivers.dsl.theories.values import (
    CheckedView,
    Member,
    MemberKind,
    TheoryError,
    TheoryValue,
)


def term_operations(term: Json) -> set[str]:
    """The operations applied in a serialized term.

    Parameters
    ----------
    term : Json
        A term in panproto's serialized shape.

    Returns
    -------
    set of str
        Every operation it applies.
    """
    found: set[str] = set()
    stack: list[Json] = [term]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            application = current.get("App")
            if isinstance(application, dict):
                op = application.get("op")
                if isinstance(op, str):
                    found.add(op)
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return found


def law_terms(value: TheoryValue, flat: str) -> tuple[Json, Json]:
    """The serialized sides of a law of a theory.

    Parameters
    ----------
    value : TheoryValue
        The theory.
    flat : str
        The law's flat name.

    Returns
    -------
    tuple of Json
        Its left and right sides.

    Raises
    ------
    KeyError
        If the theory has no law of that name.
    """
    for entry in (*value.theory.eqs, *value.theory.directed_eqs):
        if isinstance(entry, dict) and entry.get("name") == flat:
            return entry["lhs"], entry["rhs"]
    raise KeyError(f"theory {value.name!r} has no law {flat!r}")


def maximal(origins: Sequence[str], registry: Mapping[str, TheoryValue]) -> list[str]:
    """The origins not included by another of the given origins.

    Parameters
    ----------
    origins : sequence of str
        Origins, closed under inclusion.
    registry : mapping of str to TheoryValue
        Every theory by origin.

    Returns
    -------
    list of str
        The maximal ones, in the given order.
    """
    return [
        origin
        for origin in origins
        if not any(
            origin in registry[other].closure for other in origins if other != origin
        )
    ]


def _members_of(origin: str, registry: Mapping[str, TheoryValue]) -> tuple[Member, ...]:
    """Every member of a theory, its includes' members among them.

    Parameters
    ----------
    origin : str
        The theory.
    registry : mapping of str to TheoryValue
        Every theory by origin.

    Returns
    -------
    tuple of Member
        The members.
    """
    return registry[origin].members


def _moved_local(member: Member, value: TheoryValue) -> str:
    """The local name a law keeps when it moves into a derived theory.

    Parameters
    ----------
    member : Member
        The law.
    value : TheoryValue
        The theory it moves from.

    Returns
    -------
    str
        Its own local name when ``value`` declares it, otherwise its flat
        name, so that two moved laws never share a name.
    """
    return member.local if member.origin == value.name else member.name


def _local_part(
    value: TheoryValue,
    moved: set[str],
    sort_names: Mapping[str, str],
    op_names: Mapping[str, str],
    keep_symbol: set[str],
    rendered: Mapping[str, tuple[Json, Json]],
) -> LocalPart:
    """The own declarations of a theory derived from ``value``.

    Parameters
    ----------
    value : TheoryValue
        The source theory.
    moved : set of str
        The origins whose symbols become own.
    sort_names : mapping of str to str
        The new name of each sort.
    op_names : mapping of str to str
        The new name of each operation.
    keep_symbol : set of str
        The sorts and operations kept; the others are dropped.
    rendered : mapping of str to (Json, Json)
        The new sides of each kept law of a moved origin, by flat name.

    Returns
    -------
    LocalPart
        The derived theory's own declarations.
    """
    sort_table = sort_entries(value.theory)
    op_table = operation_entries(value.theory)
    sorts: list[LocalSort] = []
    operations: list[LocalOperation] = []
    laws: list[LocalLaw] = []
    for member in value.members:
        if member.origin not in moved:
            continue
        if member.kind == "sort" and member.name in keep_symbol:
            sorts.append(
                LocalSort(
                    name=sort_names[member.name],
                    serialized=json.dumps(
                        rename_sort_entry(sort_table[member.name], sort_names, op_names)
                    ),
                    line=member.line,
                    col=member.col,
                )
            )
        elif member.kind == "op" and member.name in keep_symbol:
            operations.append(
                LocalOperation(
                    name=op_names[member.name],
                    serialized=json.dumps(
                        rename_operation_entry(
                            op_table[member.name], sort_names, op_names
                        )
                    ),
                    line=member.line,
                    col=member.col,
                )
            )
        elif member.kind in ("eq", "rule") and member.name in rendered:
            lhs, rhs = rendered[member.name]
            laws.append(
                LocalLaw(
                    local=_moved_local(member, value),
                    sides=json.dumps([lhs, rhs]),
                    oriented=member.kind == "rule",
                    line=member.line,
                    col=member.col,
                )
            )
    return LocalPart(
        sorts=tuple(sorts),
        operations=tuple(operations),
        laws=tuple(laws),
        assume_terminating=value.rules.termination == "assumed",
    )


def rename(
    value: TheoryValue,
    renames: Sequence[tuple[str, str, int, int]],
    registry: Mapping[str, TheoryValue],
    *,
    name: str,
    line: int,
    col: int,
) -> TheoryValue:
    """A copy of a theory with some sorts and operations renamed.

    Parameters
    ----------
    value : TheoryValue
        The theory.
    renames : sequence of (source, target, line, col)
        The renamed symbols and their new names.
    registry : mapping of str to TheoryValue
        Every theory by origin.
    name : str
        The copy's origin.
    line, col : int
        Where the renaming is written.

    Returns
    -------
    TheoryValue
        The copy.

    Raises
    ------
    TheoryError
        If a renamed name is not a sort or operation of the theory, two
        symbols get one name, or a new name is already taken.
    """
    sorts = list(sorts_of(value.theory))
    ops = operations_of(value.theory)
    mapping: dict[str, str] = {}
    for source, target, r_line, r_col in renames:
        if source not in sorts and source not in ops:
            raise TheoryError(
                f"{source!r} is not a sort or operation of theory {value.name!r}",
                r_line,
                r_col,
            )
        if source in mapping:
            raise TheoryError(f"{source!r} is renamed twice", r_line, r_col)
        mapping[source] = target
    targets = [mapping.get(s, s) for s in (*sorts, *ops)]
    for source, target, r_line, r_col in renames:
        if targets.count(target) > 1:
            raise TheoryError(
                f"renaming {source!r} to {target!r} gives two symbols of theory "
                f"{value.name!r} the name {target!r}",
                r_line,
                r_col,
            )
    renamed = set(mapping)
    fixed = [
        origin
        for origin in value.closure
        if not any(
            m.kind in ("sort", "op") and m.name in renamed
            for m in _members_of(origin, registry)
        )
    ]
    moved = (set(value.closure) - set(fixed)) | {value.name}
    sort_names = {s: mapping.get(s, s) for s in sorts}
    op_names = {o: mapping.get(o, o) for o in ops}
    morphism = MorphismRecord(
        name=f"{name}#renaming",
        domain=value.theory.name,
        codomain=name,
        sort_map=sort_names,
        op_renames=op_names,
    )
    rendered: dict[str, tuple[Json, Json]] = {}
    for member in value.members:
        if member.kind in ("eq", "rule") and member.origin in moved:
            lhs, rhs = law_terms(value, member.name)
            rendered[member.name] = (
                rename_term(lhs, op_names),
                rename_term(rhs, op_names),
            )
    local = _local_part(
        value, moved, sort_names, op_names, set(sorts) | set(ops), rendered
    )
    copy = assemble(
        name,
        [registry[o] for o in maximal(fixed, registry)],
        local,
        registry,
        line=line,
        col=col,
    )
    _certify(morphism.with_(codomain=copy.theory.name), value, copy, line, col)
    return copy


def _certify(
    morphism: MorphismRecord,
    domain: TheoryValue,
    codomain: TheoryValue,
    line: int,
    col: int,
) -> None:
    """Check that a renaming is a view that discharges every law.

    Parameters
    ----------
    morphism : MorphismRecord
        The renaming.
    domain : TheoryValue
        The renamed theory.
    codomain : TheoryValue
        The copy.
    line, col : int
        Where the renaming is written.

    Raises
    ------
    TheoryError
        If panproto does not accept the renaming as a theory morphism that
        sends every law to a law of the copy.
    """
    try:
        checked = check_view(morphism, domain.theory, codomain.theory)
    except ViewRefused as error:
        raise TheoryError(
            f"the renaming of theory {domain.name!r} is not a theory morphism: "
            f"{error.message}",
            line,
            col,
        ) from error
    for obligation in checked.obligations:
        if not isinstance(obligation, Discharged):
            raise TheoryError(
                f"the renaming of theory {domain.name!r} does not send the law "
                f"{obligation.equation!r} to a law of the copy",
                line,
                col,
            )


def _depending(value: TheoryValue, hidden: set[str]) -> set[str]:
    """The sorts and operations whose signatures mention hidden symbols.

    Parameters
    ----------
    value : TheoryValue
        The theory.
    hidden : set of str
        Hidden sorts and operations.

    Returns
    -------
    set of str
        Every sort whose parameters, and every operation whose inputs or
        output, mention a hidden symbol or one that does, transitively.
    """
    sort_table = sort_entries(value.theory)
    op_table = operation_entries(value.theory)
    closed = set(hidden)
    changed = True
    while changed:
        changed = False
        for name, entry in (*sort_table.items(), *op_table.items()):
            if name in closed:
                continue
            if name in sort_table and entry is sort_table[name]:
                expressions = [e for _, e in sort_parameters_of(entry)]
            else:
                expressions = [e for _, e, _ in operation_inputs(entry)]
                if isinstance(entry, dict):
                    expressions.append(entry.get("output"))
            mentioned: set[str] = set()
            for expression in expressions:
                mentioned.add(sort_head(expression))
                for argument in sort_arguments(expression):
                    mentioned |= term_operations(argument)
            if mentioned & closed:
                closed.add(name)
                changed = True
    return closed - hidden


def hide(
    value: TheoryValue,
    names: Sequence[tuple[str, int, int]],
    registry: Mapping[str, TheoryValue],
    *,
    name: str,
    line: int,
    col: int,
) -> TheoryValue:
    """A theory without some sorts and operations, and the laws that use them.

    Hiding a sort hides every operation whose signature mentions it.

    Parameters
    ----------
    value : TheoryValue
        The theory.
    names : sequence of (name, line, col)
        The hidden sorts and operations.
    registry : mapping of str to TheoryValue
        Every theory by origin.
    name : str
        The result's origin.
    line, col : int
        Where the hiding is written.

    Returns
    -------
    TheoryValue
        The visible part.

    Raises
    ------
    TheoryError
        If a hidden name is not a sort or operation of the theory.
    """
    sorts = list(sorts_of(value.theory))
    ops = operations_of(value.theory)
    hidden: set[str] = set()
    for hidden_name, h_line, h_col in names:
        if hidden_name not in sorts and hidden_name not in ops:
            raise TheoryError(
                f"{hidden_name!r} is not a sort or operation of theory {value.name!r}",
                h_line,
                h_col,
            )
        hidden.add(hidden_name)
    hidden |= _depending(value, hidden)
    fixed = [
        origin
        for origin in value.closure
        if not any(
            m.kind in ("sort", "op") and m.name in hidden
            for m in _members_of(origin, registry)
        )
    ]
    moved = (set(value.closure) - set(fixed)) | {value.name}
    rendered: dict[str, tuple[Json, Json]] = {}
    for member in value.members:
        if member.kind in ("eq", "rule") and member.origin in moved:
            lhs, rhs = law_terms(value, member.name)
            if (term_operations(lhs) | term_operations(rhs)) & hidden:
                continue
            rendered[member.name] = (lhs, rhs)
    keep = (set(sorts) | set(ops)) - hidden
    local = _local_part(
        value,
        moved,
        {s: s for s in sorts},
        {o: o for o in ops},
        keep,
        rendered,
    )
    return assemble(
        name,
        [registry[o] for o in maximal(fixed, registry)],
        local,
        registry,
        line=line,
        col=col,
    )


_MEMBER_KINDS: dict[SymbolKind, MemberKind] = {
    "sort": "sort",
    "op": "op",
    "eq": "eq",
    "directed_eq": "rule",
}
"""The member kind of each kind of symbol panproto's provenance records."""


def _from_node(provenance: Provenance, kind: SymbolKind, image: str, node: str) -> bool:
    """Whether a symbol of a composite has a source in one node.

    Parameters
    ----------
    provenance : Provenance
        The composite's provenance.
    kind : SymbolKind
        The symbol's kind.
    image : str
        Its name in the composite.
    node : str
        The node.

    Returns
    -------
    bool
        Whether some source of the symbol lies in ``node``.
    """
    return any(ref.node == node for ref in provenance.members(kind, image))


def _origin_in(
    provenance: Provenance, generic: TheoryValue, kind: SymbolKind, image: str
) -> str | None:
    """The origin a symbol of a pushout has in the generic theory.

    Parameters
    ----------
    provenance : Provenance
        The pushout's provenance, whose node ``G`` is the generic theory.
    generic : TheoryValue
        The generic theory.
    kind : SymbolKind
        The symbol's kind.
    image : str
        Its name in the pushout.

    Returns
    -------
    str or None
        The origin of its source in the generic theory, or ``None`` when it
        has none there.
    """
    for ref in provenance.members(kind, image):
        if ref.node == "G":
            member = generic.member(_MEMBER_KINDS[kind], ref.name)
            if member is not None:
                return member.origin
    return None


def instantiate(
    generic: TheoryValue,
    parameter: str,
    actual: TheoryValue,
    fitting: CheckedView | None,
    registry: Mapping[str, TheoryValue],
    *,
    name: str,
    line: int,
    col: int,
) -> TheoryValue:
    """A generic theory instantiated at one parameter, by pushout.

    Parameters
    ----------
    generic : TheoryValue
        The generic theory.
    parameter : str
        The parameter instantiated.
    actual : TheoryValue
        The theory it is instantiated with.
    fitting : CheckedView or None
        The fitting view from the parameter's theory to ``actual``, or
        ``None`` when ``actual`` includes the parameter's theory.
    registry : mapping of str to TheoryValue
        Every theory by origin.
    name : str
        The result's origin.
    line, col : int
        Where the instantiation is written.

    Returns
    -------
    TheoryValue
        The pushout of ``generic`` and ``actual`` over the parameter's
        theory, generic in its remaining parameters.

    Raises
    ------
    TheoryError
        If the theory has no such parameter, the fitting view does not go
        from the parameter's theory to ``actual``, or panproto refuses the
        pushout.
    """
    found = [p for p in generic.parameters if p.name == parameter]
    if not found:
        raise TheoryError(
            f"theory {generic.name!r} has no parameter {parameter!r}", line, col
        )
    formal = registry[found[0].theory]
    if fitting is None:
        if not actual.reaches(formal.name):
            raise TheoryError(
                f"theory {actual.name!r} does not include {formal.name!r}, the theory "
                f"of parameter {parameter!r}; give a fitting view with `via`",
                line,
                col,
            )
        leg = MorphismRecord(
            name=f"{name}#fit",
            domain=formal.theory.name,
            codomain=actual.theory.name,
            sort_map={s: s for s in sorts_of(formal.theory)},
            op_renames={o: o for o in operations_of(formal.theory)},
        )
    else:
        if fitting.domain != formal.name or fitting.codomain != actual.name:
            raise TheoryError(
                f"view {fitting.name!r} goes from {fitting.domain!r} to "
                f"{fitting.codomain!r}; parameter {parameter!r} needs a view from "
                f"{formal.name!r} to {actual.name!r}",
                line,
                col,
            )
        leg = fitting.morphism
    parameter_part = {formal.name, *formal.closure}
    inclusion = MorphismRecord(
        name=f"{name}#parameter",
        domain=formal.theory.name,
        codomain=generic.theory.name,
        sort_map={s: s for s in sorts_of(formal.theory)},
        op_renames={o: o for o in operations_of(formal.theory)},
    )
    try:
        pushout = compose_span(
            ("P", formal.theory),
            ("G", generic.theory),
            ("X", actual.theory),
            inclusion,
            leg,
            result_name=name,
        )
    except CompositionRefused as error:
        raise TheoryError(
            f"the instantiation of {generic.name!r} at {parameter!r} := "
            f"{actual.name!r} has no pushout: {error.message}",
            line,
            col,
        ) from error
    flat = composed_theory(pushout)
    provenance = pushout.provenance
    independent = [
        origin
        for origin in generic.closure
        if not any(registry[origin].reaches(p) for p in parameter_part)
    ]
    kept = set(independent)

    sorts: list[LocalSort] = []
    for sort in sorts_of(flat):
        if (
            _from_node(provenance, "sort", sort, "X")
            or _origin_in(provenance, generic, "sort", sort) in kept
        ):
            continue
        sorts.append(
            LocalSort(
                name=sort,
                serialized=json.dumps(sort_entries(flat)[sort]),
                line=line,
                col=col,
            )
        )
    operations: list[LocalOperation] = []
    for op, entry in operation_entries(flat).items():
        if (
            _from_node(provenance, "op", op, "X")
            or _origin_in(provenance, generic, "op", op) in kept
        ):
            continue
        operations.append(
            LocalOperation(name=op, serialized=json.dumps(entry), line=line, col=col)
        )
    laws: list[LocalLaw] = []
    law_kinds: tuple[tuple[SymbolKind, list[Json]], ...] = (
        ("eq", flat.eqs),
        ("directed_eq", flat.directed_eqs),
    )
    for kind, entries in law_kinds:
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            law = entry.get("name")
            if not isinstance(law, str):
                continue
            if (
                _from_node(provenance, kind, law, "X")
                or _origin_in(provenance, generic, kind, law) in kept
            ):
                continue
            member = generic.member(_MEMBER_KINDS[kind], law)
            local = law if member is None else _moved_local(member, generic)
            laws.append(
                LocalLaw(
                    local=local,
                    sides=json.dumps([entry["lhs"], entry["rhs"]]),
                    oriented=kind == "directed_eq",
                    line=member.line if member else line,
                    col=member.col if member else col,
                )
            )
    local = LocalPart(
        sorts=tuple(sorts),
        operations=tuple(operations),
        laws=tuple(laws),
        assume_terminating=generic.rules.termination == "assumed",
    )
    includes = [actual, *(registry[o] for o in maximal(independent, registry))]
    return assemble(
        name,
        includes,
        local,
        registry,
        parameters=tuple(p for p in generic.parameters if p.name != parameter),
        line=line,
        col=col,
    )


def summed(
    summands: Sequence[TheoryValue],
    shared: Sequence[tuple[TheoryValue, int, int]],
    registry: Mapping[str, TheoryValue],
    *,
    name: str,
    line: int,
    col: int,
) -> TheoryValue:
    """The colimit of theories over the theories they share.

    Parameters
    ----------
    summands : sequence of TheoryValue
        The theories composed.
    shared : sequence of (TheoryValue, line, col)
        The theories declared shared.
    registry : mapping of str to TheoryValue
        Every theory by origin.
    name : str
        The result's origin.
    line, col : int
        Where the sum is written.

    Returns
    -------
    TheoryValue
        The colimit.

    Raises
    ------
    TheoryError
        If a declared shared theory is not included by two summands, two
        summands share a theory ``over`` does not declare, or panproto
        refuses the colimit.
    """
    reach = [{s.name, *s.closure} for s in summands]
    declared: set[str] = set()
    for theory, s_line, s_col in shared:
        holders = [
            s.name for s, r in zip(summands, reach, strict=True) if theory.name in r
        ]
        if len(holders) < 2:
            raise TheoryError(
                f"theory {theory.name!r} is declared shared, but "
                + (
                    f"only {holders[0]!r} includes it"
                    if holders
                    else "no summand includes it"
                ),
                s_line,
                s_col,
            )
        declared |= {theory.name, *theory.closure}
    for i, left in enumerate(summands):
        for j in range(i + 1, len(summands)):
            right = summands[j]
            common = (reach[i] & reach[j]) - declared
            if common:
                first = next(o for o in (*left.closure, left.name) if o in common)
                raise TheoryError(
                    f"{left.name!r} and {right.name!r} both include {first!r}, which "
                    f"`over` does not declare shared; write `over {first}`",
                    line,
                    col,
                )
    return assemble(name, summands, LocalPart(), registry, line=line, col=col)


__all__ = [
    "hide",
    "instantiate",
    "law_terms",
    "maximal",
    "rename",
    "summed",
    "term_operations",
]
