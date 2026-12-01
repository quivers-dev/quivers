"""Presentations as panproto theories, and their colimits.

A theory's own declarations (`LocalPart`) are checked with the equation
checker of binding signatures, over the first-order signature of the
theory's sorts and operations and those it includes. `assemble` then
builds the theory's flat presentation as the colimit of a diagram, so
that every symbol keeps its identity of origin:

* one node per origin ``X`` the theory includes, directly or not, holding
  ``X``'s signature and only the laws ``X`` declares;
* one law-free node per included signature, with an inclusion into the
  node of its origin and into the node of every theory that includes it,
  so that the diagram identifies exactly the symbols that share an origin;
* one node for the theory's own declarations, with an inclusion from the
  part of each directly included signature they mention.

panproto computes the colimit in explicit-identity mode and refuses a
clash: two symbols of one name and different origins are never merged,
and the refusal names both sources. Every law enters the colimit once,
from the node of the origin that declares it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import didactic.api as dx
import panproto

from quivers.gat import (
    ComposedTheory,
    CompositionRefused,
    DiagramEdge,
    NameClash,
    compose_diagram,
    composed_theory,
    inclusion_by_names,
    rewrite_system_report,
)
from quivers.gat.engine import Json
from quivers.gat.records import SymbolKind
from quivers.dsl.ast_nodes.structural import EquationDecl
from quivers.dsl.theories.values import (
    Member,
    RuleCheck,
    TheoryError,
    TheoryParameter,
    TheoryValue,
)
from quivers.structural.patterns import (
    Metavariable,
    PatternApplication,
    PatternArgument,
    PatternError,
    resolve,
)
from quivers.structural.rewriting import RewriteError, make_equation
from quivers.structural.signature import Constructor, Signature, Sort


class LocalSort(dx.Model):
    """A sort a theory declares itself.

    Parameters
    ----------
    name : str
        The sort.
    line, col : int
        Where it is declared.
    """

    name: str
    line: int = 0
    col: int = 0


class LocalOperation(dx.Model):
    """An operation a theory declares itself.

    Parameters
    ----------
    name : str
        The operation.
    inputs : tuple of str
        The sort of each argument.
    output : str
        The sort of its result.
    line, col : int
        Where it is declared.
    """

    name: str
    inputs: tuple[str, ...] = ()
    output: str
    line: int = 0
    col: int = 0


class LocalLaw(dx.Model):
    """A checked equation or rule a theory declares itself.

    Parameters
    ----------
    local : str
        Its name as declared.
    lhs, rhs : str
        Its sides, in panproto's term syntax.
    oriented : bool
        Whether it is a rule ``lhs ~> rhs``.
    line, col : int
        Where it is declared.
    """

    local: str
    lhs: str
    rhs: str
    oriented: bool = False
    line: int = 0
    col: int = 0


class LocalPart(dx.Model):
    """The declarations of a theory that are not included from another.

    Parameters
    ----------
    sorts : tuple of LocalSort
        Its sorts.
    operations : tuple of LocalOperation
        Its operations.
    laws : tuple of LocalLaw
        Its equations and rules.
    assume_terminating : bool
        Whether termination of the rules it can reach is assumed.
    """

    sorts: tuple[LocalSort, ...] = ()
    operations: tuple[LocalOperation, ...] = ()
    laws: tuple[LocalLaw, ...] = ()
    assume_terminating: bool = False

    def is_empty(self) -> bool:
        """Whether it declares nothing.

        Returns
        -------
        bool
            Whether there are no sorts, operations, or laws.
        """
        return not (self.sorts or self.operations or self.laws)


# ---------------------------------------------------------------------------
# panproto theories from parts
# ---------------------------------------------------------------------------


def _sort_name(entry: Json) -> str:
    """The name of a serialized sort.

    Parameters
    ----------
    entry : Json
        A sort in panproto's serialized shape.

    Returns
    -------
    str
        Its name.

    Raises
    ------
    ValueError
        If the entry is not a sort.
    """
    if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
        raise ValueError(f"not a serialized sort: {entry!r}")
    name = entry["name"]
    assert isinstance(name, str)
    return name


def operation_signature(
    entry: Json,
) -> tuple[str, tuple[str, ...], tuple[str, ...], str]:
    """Read a serialized operation.

    Parameters
    ----------
    entry : Json
        An operation in panproto's serialized shape.

    Returns
    -------
    tuple
        Its name, its input names, its input sorts, and its output sort.

    Raises
    ------
    ValueError
        If the entry is not an operation.
    """
    if not isinstance(entry, dict):
        raise ValueError(f"not a serialized operation: {entry!r}")
    name = entry.get("name")
    output = entry.get("output")
    inputs = entry.get("inputs")
    if not isinstance(name, str) or not isinstance(output, str):
        raise ValueError(f"not a serialized operation: {entry!r}")
    if not isinstance(inputs, list):
        raise ValueError(f"not a serialized operation: {entry!r}")
    names: list[str] = []
    sorts: list[str] = []
    for item in inputs:
        if not isinstance(item, list | tuple) or len(item) != 3:
            raise ValueError(f"not an operation input: {item!r}")
        input_name, input_sort = item[0], item[1]
        if not isinstance(input_name, str) or not isinstance(input_sort, str):
            raise ValueError(f"not an operation input: {item!r}")
        names.append(input_name)
        sorts.append(input_sort)
    return name, tuple(names), tuple(sorts), output


def sorts_of(theory: panproto.Theory) -> tuple[str, ...]:
    """The sorts of a theory.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.

    Returns
    -------
    tuple of str
        Its sorts, in declaration order.
    """
    return tuple(_sort_name(s) for s in theory.sorts)


def operations_of(
    theory: panproto.Theory,
) -> dict[str, tuple[tuple[str, ...], tuple[str, ...], str]]:
    """The operations of a theory.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.

    Returns
    -------
    dict
        Each operation's input names, input sorts, and output sort, by name.
    """
    found: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {}
    for entry in theory.ops:
        name, names, sorts, output = operation_signature(entry)
        found[name] = (names, sorts, output)
    return found


def input_names(arity: int) -> list[str]:
    """The names panproto gives an operation's inputs.

    Parameters
    ----------
    arity : int
        The number of inputs.

    Returns
    -------
    list of str
        ``x0``, ``x1``, ...: an operation's inputs are positional, and a
        derived term refers to them by these names.
    """
    return [f"x{index}" for index in range(arity)]


def with_laws(
    theory: panproto.Theory, name: str, eqs: list[Json], directed: list[Json]
) -> panproto.Theory:
    """A theory's signature with given laws in place of its own.

    Parameters
    ----------
    theory : panproto.Theory
        The theory whose sorts and operations are kept.
    name : str
        The new theory's name.
    eqs : list of Json
        Its equations, serialized.
    directed : list of Json
        Its rules, serialized.

    Returns
    -------
    panproto.Theory
        The theory.
    """
    spec = theory.to_dict()
    spec["name"] = name
    spec["eqs"] = eqs
    spec["directed_eqs"] = directed
    return panproto.create_theory(spec)


def restricted(
    theory: panproto.Theory, name: str, sorts: set[str], ops: set[str]
) -> panproto.Theory:
    """A law-free theory of some of a theory's sorts and operations.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.
    name : str
        The restriction's name.
    sorts : set of str
        The sorts kept; every sort a kept operation mentions must be among
        them.
    ops : set of str
        The operations kept.

    Returns
    -------
    panproto.Theory
        The restriction, in the theory's declaration order.
    """
    spec = theory.to_dict()
    spec["name"] = name
    spec["sorts"] = [s for s in theory.sorts if _sort_name(s) in sorts]
    spec["ops"] = [o for o in theory.ops if operation_signature(o)[0] in ops]
    spec["eqs"] = []
    spec["directed_eqs"] = []
    return panproto.create_theory(spec)


def law_entries(
    theory: panproto.Theory, names: set[str]
) -> tuple[list[Json], list[Json]]:
    """The serialized equations and rules of a theory with given names.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.
    names : set of str
        The laws kept.

    Returns
    -------
    tuple of two lists
        The equations and the rules, in declaration order.
    """
    eqs = [e for e in theory.eqs if isinstance(e, dict) and e.get("name") in names]
    directed = [
        e for e in theory.directed_eqs if isinstance(e, dict) and e.get("name") in names
    ]
    return eqs, directed


def build_local(
    name: str,
    base: panproto.Theory | None,
    local: LocalPart,
    origin: str,
    mentioned: tuple[set[str], set[str]],
) -> panproto.Theory:
    """The theory of a presentation's own declarations.

    Parameters
    ----------
    name : str
        The theory's name.
    base : panproto.Theory or None
        The colimit of the included theories, whose mentioned sorts and
        operations are declared first.
    local : LocalPart
        The own declarations.
    origin : str
        The origin the own laws are qualified by.
    mentioned : tuple of two sets of str
        The included sorts and operations the own declarations mention.

    Returns
    -------
    panproto.Theory
        The mentioned included symbols, the own symbols, and the own laws.
    """
    builder = panproto.TheoryBuilder(name)
    mentioned_sorts, mentioned_ops = mentioned
    if base is not None:
        for sort in sorts_of(base):
            if sort in mentioned_sorts:
                builder.sort(sort)
    for sort in local.sorts:
        builder.sort(sort.name)
    if base is not None:
        for op, (names, sorts, output) in operations_of(base).items():
            if op in mentioned_ops:
                builder.op(op, list(sorts), output, input_names=list(names))
    for operation in local.operations:
        builder.op(
            operation.name,
            list(operation.inputs),
            operation.output,
            input_names=input_names(len(operation.inputs)),
        )
    for law in local.laws:
        qualified = law_name(origin, law.local)
        if law.oriented:
            builder.directed_eq(qualified, law.lhs, law.rhs, law.rhs)
        else:
            builder.eq(qualified, law.lhs, law.rhs)
    return builder.build()


def law_name(origin: str, local: str) -> str:
    """The flat name of a law: its local name qualified by its origin.

    Parameters
    ----------
    origin : str
        The theory that declares it.
    local : str
        Its name as declared.

    Returns
    -------
    str
        ``origin.local``, so two origins' laws never share a name.
    """
    return f"{origin}.{local}"


# ---------------------------------------------------------------------------
# checking a theory's own declarations
# ---------------------------------------------------------------------------


def first_order_signature(
    name: str, sorts: Sequence[str], ops: Mapping[str, tuple[tuple[str, ...], str]]
) -> Signature:
    """The binding signature of a first-order presentation.

    Parameters
    ----------
    name : str
        The signature's name.
    sorts : sequence of str
        Its sorts.
    ops : mapping of str to (input sorts, output sort)
        Its operations.

    Returns
    -------
    Signature
        A signature whose sorts are object sorts and whose constructors
        bind nothing, so that the equation checker of binding signatures
        checks the presentation's equations.
    """
    return Signature(
        name=name,
        sorts_t=tuple(Sort(name=s, kind="object") for s in sorts),
        constructors_t=tuple(
            Constructor(name=op, domain=inputs, codomain=output)
            for op, (inputs, output) in ops.items()
        ),
    )


def _render_pattern(pattern: PatternArgument, where: str, line: int, col: int) -> str:
    """Render a checked first-order pattern in panproto's term syntax.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    where : str
        What the pattern belongs to, for the refusal.
    line, col : int
        Where it is written.

    Returns
    -------
    str
        ``op(t, ...)`` for an application (``op()`` for a constant) and
        the name for a variable.

    Raises
    ------
    TheoryError
        If the pattern is not first order: a variable applied to arguments,
        a bound variable, or a literal.
    """
    if isinstance(pattern, PatternApplication):
        arguments = ", ".join(
            _render_pattern(a, where, line, col) for a in pattern.args
        )
        return f"{pattern.op}({arguments})"
    if isinstance(pattern, Metavariable):
        if pattern.args:
            raise TheoryError(
                f"{where}: the variable {pattern.name!r} is applied to arguments; "
                "the terms of a theory are first order",
                line,
                col,
            )
        return pattern.name
    raise TheoryError(
        f"{where}: {pattern!r} is not a term of the theory's operations; a theory's "
        "terms are built from its operations and variables",
        line,
        col,
    )


def check_laws(
    owner: str,
    equations: Sequence[EquationDecl],
    signature: Signature,
) -> tuple[LocalLaw, ...]:
    """Check a theory's equations and rules over its signature.

    Each side is resolved and sort-checked by the equation checker of
    binding signatures (`quivers.structural.rewriting.make_equation`): a
    bare name is an operation when the signature declares one and a
    variable otherwise, both sides have one sort, and every variable of a
    rule's right side occurs on its left.

    Parameters
    ----------
    owner : str
        The theory, for refusals.
    equations : sequence of EquationDecl
        The declared equations and rules.
    signature : Signature
        The theory's signature, included symbols and own together.

    Returns
    -------
    tuple of LocalLaw
        The checked laws in panproto's term syntax.

    Raises
    ------
    TheoryError
        If two laws share a name, or a law is ill-sorted or not first
        order, located at the law.
    """
    seen: set[str] = set()
    laws: list[LocalLaw] = []
    for equation in equations:
        if equation.name in seen:
            raise TheoryError(
                f"theory {owner!r} declares the law {equation.name!r} twice",
                equation.line,
                equation.col,
            )
        seen.add(equation.name)
        where = f"theory {owner!r}, law {equation.name!r}"
        try:
            left = resolve(equation.left, signature)
            right = resolve(equation.right, signature)
            if not isinstance(
                left, PatternApplication | Metavariable
            ) or not isinstance(right, PatternApplication | Metavariable):
                raise TheoryError(
                    f"{where}: a law relates terms of the theory's operations and "
                    "variables, not literals",
                    equation.line,
                    equation.col,
                )
            make_equation(
                equation.name,
                left,
                right,
                signature,
                oriented=equation.oriented,
                line=equation.line,
                col=equation.col,
            )
        except (PatternError, RewriteError) as error:
            raise TheoryError(
                f"{where}: {error}", equation.line, equation.col
            ) from error
        laws.append(
            LocalLaw(
                local=equation.name,
                lhs=_render_pattern(left, where, equation.line, equation.col),
                rhs=_render_pattern(right, where, equation.line, equation.col),
                oriented=equation.oriented,
                line=equation.line,
                col=equation.col,
            )
        )
    return tuple(laws)


def _mentioned(
    local: LocalPart, base: panproto.Theory | None
) -> tuple[set[str], set[str]]:
    """The included sorts and operations a theory's own declarations mention.

    Parameters
    ----------
    local : LocalPart
        The own declarations.
    base : panproto.Theory or None
        The colimit of the included theories.

    Returns
    -------
    tuple of two sets of str
        The mentioned included sorts (closed under the sorts of the
        mentioned operations) and operations.
    """
    if base is None:
        return set(), set()
    base_sorts = set(sorts_of(base))
    base_ops = operations_of(base)
    sorts: set[str] = set()
    ops: set[str] = set()
    for operation in local.operations:
        sorts.update(
            s for s in (*operation.inputs, operation.output) if s in base_sorts
        )
    for law in local.laws:
        for token in _term_tokens(law.lhs) + _term_tokens(law.rhs):
            if token in base_ops:
                ops.add(token)
    for op in ops:
        _, input_sorts, output = base_ops[op]
        sorts.update((*input_sorts, output))
    return sorts, ops


def _term_tokens(term: str) -> list[str]:
    """The names applied in a term of panproto's term syntax.

    Parameters
    ----------
    term : str
        The term, built by `_render_pattern`.

    Returns
    -------
    list of str
        Every name immediately followed by ``(``.
    """
    names: list[str] = []
    current = ""
    for character in term:
        if character == "(":
            if current:
                names.append(current)
            current = ""
        elif character in ", )":
            current = ""
        else:
            current += character
    return names


# ---------------------------------------------------------------------------
# colimits with identity of origin
# ---------------------------------------------------------------------------


class _Diagram:
    """Nodes and edges of the diagram of a presentation, with readable labels.

    panproto labels contain neither ``.`` nor ``#``, and an origin may
    contain both, so every node gets a short label and the diagram keeps
    which origin each label stands for.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, panproto.Theory] = {}
        self.edges: list[DiagramEdge] = []
        self.origins: dict[str, str] = {}

    def node(self, prefix: str, origin: str, theory: panproto.Theory) -> str:
        """Add a node.

        Parameters
        ----------
        prefix : str
            ``L`` for an origin's laws, ``S`` for a signature, ``R`` for a
            restricted signature, ``own`` for the own declarations.
        origin : str
            The origin the node stands for.
        theory : panproto.Theory
            Its theory.

        Returns
        -------
        str
            Its label.
        """
        label = f"{prefix}{len(self.nodes)}"
        self.nodes[label] = theory
        self.origins[label] = origin
        return label

    def edge(self, source: str, target: str) -> None:
        """Add the identity-on-names inclusion between two nodes.

        Parameters
        ----------
        source : str
            The included node.
        target : str
            The including node.
        """
        self.edges.append(
            DiagramEdge(
                source=source,
                target=target,
                morphism=inclusion_by_names(
                    self.nodes[source],
                    self.nodes[target].name,
                    f"{source}_into_{target}",
                ),
            )
        )


def _refusal(
    error: CompositionRefused,
    diagram: _Diagram,
    owner: str,
    members: Mapping[tuple[str, str], Member],
    line: int,
    col: int,
) -> TheoryError:
    """A located refusal naming both sources of a composition conflict.

    Parameters
    ----------
    error : CompositionRefused
        panproto's refusal.
    diagram : _Diagram
        The diagram, for the origin of each node.
    owner : str
        The theory being composed.
    members : mapping
        Every member by (origin, local name), for the declaration lines.
    line, col : int
        Where the composite is written.

    Returns
    -------
    TheoryError
        The refusal.
    """
    conflict = error.conflict
    if isinstance(conflict, NameClash):
        sources: list[str] = []
        for group in conflict.classes:
            described = []
            for ref in group:
                origin = diagram.origins.get(ref.node, ref.node)
                member = members.get((origin, ref.name))
                place = (
                    f" (line {member.line})"
                    if member is not None and member.line
                    else ""
                )
                described.append(f"{origin}{place}")
            text = " and ".join(dict.fromkeys(described))
            if text not in sources:
                sources.append(text)
        kind = {"sort": "sort", "op": "operation", "eq": "law", "directed_eq": "rule"}
        what = kind.get(conflict.symbol_kind, conflict.symbol_kind)
        return TheoryError(
            f"theory {owner!r}: the {what} {conflict.name!r} is declared by both "
            f"{' and by '.join(sources)}, and no shared theory relates them; rename "
            f"one of them with `renaming`, or declare it once in a theory both include",
            line,
            col,
        )
    return TheoryError(f"theory {owner!r}: {error.message}", line, col)


def assemble(
    name: str,
    includes: Sequence[TheoryValue],
    local: LocalPart,
    registry: Mapping[str, TheoryValue],
    *,
    parameters: tuple[TheoryParameter, ...] = (),
    line: int = 0,
    col: int = 0,
) -> TheoryValue:
    """Compose a presentation from what it includes and what it declares.

    Parameters
    ----------
    name : str
        The presentation's origin.
    includes : sequence of TheoryValue
        The theories it includes directly.
    local : LocalPart
        Its own checked declarations.
    registry : mapping of str to TheoryValue
        Every theory elaborated so far, by origin.
    parameters : tuple of TheoryParameter
        Its parameters, for a generic theory.
    line, col : int
        Where it is declared.

    Returns
    -------
    TheoryValue
        The presentation.

    Raises
    ------
    TheoryError
        If panproto refuses the colimit, naming both sources of a clash,
        or a rule system is not confluent or not shown terminating.
    """
    direct = tuple(dict.fromkeys(i.name for i in includes))
    closure: list[str] = []
    for include in includes:
        for origin in (*include.closure, include.name):
            if origin not in closure:
                closure.append(origin)
    members: dict[tuple[str, str], Member] = {}
    for origin in closure:
        for member in registry[origin].members:
            members.setdefault((member.origin, member.local), member)
    diagram = _Diagram()
    law_nodes: dict[str, str] = {}
    for origin in closure:
        law_nodes[origin] = diagram.node("L", origin, registry[origin].own)
    included_by: dict[str, list[str]] = {}
    for origin in closure:
        for included in registry[origin].includes:
            included_by.setdefault(included, []).append(origin)
    for included, includers in included_by.items():
        signature = diagram.node("S", included, registry[included].signature)
        diagram.edge(signature, law_nodes[included])
        for includer in includers:
            diagram.edge(signature, law_nodes[includer])
    base: panproto.Theory | None = None
    composition: ComposedTheory | None = None
    if closure:
        try:
            composition = compose_diagram(
                diagram.nodes, diagram.edges, result_name=name
            )
        except CompositionRefused as error:
            raise _refusal(error, diagram, name, members, line, col) from error
        base = composed_theory(composition)
    own_members: list[Member] = []
    own_label = ""
    if not local.is_empty():
        mentioned = _mentioned(local, base)
        own_theory = build_local(f"{name}#own", base, local, name, mentioned)
        own_label = diagram.node("own", name, own_theory)
        mentioned_sorts, mentioned_ops = mentioned
        for origin in direct:
            value = registry[origin]
            sorts = set(sorts_of(value.signature)) & mentioned_sorts
            ops = set(operations_of(value.signature)) & mentioned_ops
            if not sorts and not ops:
                continue
            for op in ops:
                _, input_sorts, output = operations_of(value.signature)[op]
                sorts.update((*input_sorts, output))
            part = diagram.node(
                "R",
                origin,
                restricted(value.signature, f"{origin}#used_by#{name}", sorts, ops),
            )
            diagram.edge(part, law_nodes[origin])
            diagram.edge(part, own_label)
        own_members.extend(
            Member(
                kind="sort",
                name=s.name,
                origin=name,
                local=s.name,
                line=s.line,
                col=s.col,
            )
            for s in local.sorts
        )
        own_members.extend(
            Member(
                kind="op",
                name=o.name,
                origin=name,
                local=o.name,
                line=o.line,
                col=o.col,
            )
            for o in local.operations
        )
        own_members.extend(
            Member(
                kind="rule" if law.oriented else "eq",
                name=law_name(name, law.local),
                origin=name,
                local=law.local,
                line=law.line,
                col=law.col,
            )
            for law in local.laws
        )
        for member in own_members:
            members[(name, member.local)] = member
        try:
            composition = compose_diagram(
                diagram.nodes, diagram.edges, result_name=name
            )
        except CompositionRefused as error:
            raise _refusal(error, diagram, name, members, line, col) from error
    if composition is None:
        flat = panproto.TheoryBuilder(name).build()
    else:
        flat = composed_theory(composition)
    all_members: list[Member] = []
    for origin in closure:
        for member in registry[origin].own_members():
            all_members.append(
                _law_image(member, composition, law_nodes[origin], name, line, col)
            )
    if not local.is_empty():
        own_members = [
            _law_image(member, composition, own_label, name, line, col)
            for member in own_members
        ]
    all_members.extend(own_members)
    own_law_names = {m.name for m in own_members if m.kind in ("eq", "rule")}
    eqs, directed = law_entries(flat, own_law_names)
    value = TheoryValue(
        name=name,
        theory=flat,
        own=with_laws(flat, name, eqs, directed),
        signature=with_laws(flat, f"{name}#signature", [], []),
        members=tuple(all_members),
        includes=direct,
        closure=tuple(closure),
        parameters=parameters,
        composition=composition,
        line=line,
        col=col,
    )
    return value.with_(rules=check_rules(value, local.assume_terminating))


def _law_image(
    member: Member,
    composition: ComposedTheory | None,
    label: str,
    owner: str,
    line: int,
    col: int,
) -> Member:
    """A member with a law renamed to the law of the colimit it became.

    panproto's colimit identifies two laws of one presentation that state
    the same equation, so a law's name in the flat theory is the name of
    its class, which the composition's provenance records.

    Parameters
    ----------
    member : Member
        A member of a node of the diagram.
    composition : ComposedTheory or None
        The colimit.
    label : str
        The node's label.
    owner : str
        The theory being composed, for the refusal.
    line, col : int
        Where it is declared.

    Returns
    -------
    Member
        The member, a law named by its image.

    Raises
    ------
    TheoryError
        If the provenance has no image for a law, which would mean the
        colimit dropped it.
    """
    if member.kind not in ("eq", "rule") or composition is None:
        return member
    kind: SymbolKind = "eq" if member.kind == "eq" else "directed_eq"
    image = composition.provenance.image(kind, label, member.name)
    if image is None:
        raise TheoryError(
            f"theory {owner!r}: the colimit has no image of the law {member.local!r} "
            f"of {member.origin!r}",
            line,
            col,
        )
    return member.with_(name=image)


def check_rules(value: TheoryValue, assume_terminating: bool) -> RuleCheck:
    """Check the confluence and termination of a theory's rules.

    Parameters
    ----------
    value : TheoryValue
        The theory.
    assume_terminating : bool
        Whether the theory assumes its rules terminate.

    Returns
    -------
    RuleCheck
        Confluence is established when every critical pair joins;
        termination is established by the lexicographic path ordering or
        recorded as assumed.

    Raises
    ------
    TheoryError
        If a critical pair does not join, or a rule is not oriented by the
        path ordering and termination is not assumed, located at the rule.
    """
    if not value.theory.directed_eqs:
        return RuleCheck()
    report = rewrite_system_report(value.theory)
    for pair in report.critical_pairs:
        if not pair.joins:
            member = value.member("rule", pair.rule_a)
            raise TheoryError(
                f"theory {value.name!r}: the rules {_local(value, pair.rule_a)!r} and "
                f"{_local(value, pair.rule_b)!r} overlap in a critical pair whose "
                f"sides {pair.left} and {pair.right} do not rewrite to a common "
                "term, so the rules are not confluent",
                member.line if member else value.line,
                member.col if member else value.col,
            )
    if report.termination_violations:
        if assume_terminating:
            return RuleCheck(termination="assumed")
        violation = report.termination_violations[0]
        member = value.member("rule", violation.rule)
        raise TheoryError(
            f"theory {value.name!r}: termination of the rule "
            f"{_local(value, violation.rule)!r} is not shown by the lexicographic "
            f"path ordering ({violation.reason}); write `assume terminating` in the "
            "equations block to record it as an assumption",
            member.line if member else value.line,
            member.col if member else value.col,
        )
    return RuleCheck(termination="assumed" if assume_terminating else "established")


def _local(value: TheoryValue, flat: str) -> str:
    """The declared name of a law of a theory, from its flat name.

    Parameters
    ----------
    value : TheoryValue
        The theory.
    flat : str
        The law's flat name.

    Returns
    -------
    str
        ``local`` when the theory declares it, ``origin.local`` otherwise.
    """
    for member in value.members:
        if member.name == flat:
            return member.local if member.origin == value.name else member.name
    return flat


def signature_of(value: TheoryValue, extra: LocalPart | None = None) -> Signature:
    """The first-order binding signature of a theory, with extra declarations.

    Parameters
    ----------
    value : TheoryValue or None
        The theory whose sorts and operations it holds.
    extra : LocalPart or None
        Further sorts and operations.

    Returns
    -------
    Signature
        The signature the equation checker resolves terms against.
    """
    sorts = list(sorts_of(value.theory))
    ops = {op: (s, out) for op, (_, s, out) in operations_of(value.theory).items()}
    if extra is not None:
        sorts.extend(s.name for s in extra.sorts if s.name not in sorts)
        for operation in extra.operations:
            ops[operation.name] = (operation.inputs, operation.output)
    return first_order_signature(value.name, sorts, ops)


__all__ = [
    "LocalLaw",
    "LocalOperation",
    "LocalPart",
    "LocalSort",
    "assemble",
    "build_local",
    "check_laws",
    "check_rules",
    "first_order_signature",
    "input_names",
    "law_entries",
    "law_name",
    "operation_signature",
    "operations_of",
    "restricted",
    "signature_of",
    "sorts_of",
    "with_laws",
]
