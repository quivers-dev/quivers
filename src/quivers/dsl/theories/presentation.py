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
import json

import panproto


from quivers.gat import (
    ComposedTheory,
    CompositionRefused,
    DiagramEdge,
    IllTypedResult,
    IllTypedTransport,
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
    serialized : str
        The sort in panproto's serialized shape, with its parameters.
    line, col : int
        Where it is declared.
    """

    name: str
    serialized: str
    line: int = 0
    col: int = 0

    @property
    def entry(self) -> Json:
        """The declaration in panproto's serialized shape.

        Returns
        -------
        Json
            The parsed `serialized` text.
        """
        value: Json = json.loads(self.serialized)
        return value


class LocalOperation(dx.Model):
    """An operation a theory declares itself.

    Parameters
    ----------
    name : str
        The operation.
    serialized : str
        The operation in panproto's serialized shape: its inputs, each with
        a name, a sort expression, and whether it is implicit, and its
        output sort expression.
    line, col : int
        Where it is declared.
    """

    name: str
    serialized: str
    line: int = 0
    col: int = 0

    @property
    def entry(self) -> Json:
        """The declaration in panproto's serialized shape.

        Returns
        -------
        Json
            The parsed `serialized` text.
        """
        value: Json = json.loads(self.serialized)
        return value


class LocalLaw(dx.Model):
    """A checked equation or rule a theory declares itself.

    Parameters
    ----------
    local : str
        Its name as declared.
    sides : str
        Its two sides, as panproto serializes terms, in one JSON list.
    oriented : bool
        Whether it is a rule ``lhs ~> rhs``.
    line, col : int
        Where it is declared.
    """

    local: str
    sides: str
    oriented: bool = False
    line: int = 0
    col: int = 0

    @property
    def lhs(self) -> Json:
        """The left side.

        Returns
        -------
        Json
            The serialized term.
        """
        value: Json = json.loads(self.sides)[0]
        return value

    @property
    def rhs(self) -> Json:
        """The right side.

        Returns
        -------
        Json
            The serialized term.
        """
        value: Json = json.loads(self.sides)[1]
        return value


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
# serialized sorts, operations, and terms
# ---------------------------------------------------------------------------


def sort_entry(name: str, parameters: Sequence[tuple[str, Json]] = ()) -> Json:
    """A sort in panproto's serialized shape.

    Parameters
    ----------
    name : str
        The sort.
    parameters : sequence of (str, Json)
        Its parameters and their sort expressions, for a dependent sort.

    Returns
    -------
    Json
        The serialized sort.
    """
    return {
        "name": name,
        "params": [{"name": p, "sort": s} for p, s in parameters],
        "kind": "Structural",
        "closure": "Open",
    }


def operation_entry(
    name: str, inputs: Sequence[tuple[str, Json, bool]], output: Json
) -> Json:
    """An operation in panproto's serialized shape.

    Parameters
    ----------
    name : str
        The operation.
    inputs : sequence of (str, Json, bool)
        Each input's name, sort expression, and whether it is implicit.
    output : Json
        The output sort expression.

    Returns
    -------
    Json
        The serialized operation.
    """
    return {
        "name": name,
        "inputs": [[n, s, "Yes" if implicit else "No"] for n, s, implicit in inputs],
        "output": output,
    }


def sort_head(expression: Json) -> str:
    """The sort a sort expression applies.

    Parameters
    ----------
    expression : Json
        A serialized sort expression: a name, or ``{"name", "args"}``.

    Returns
    -------
    str
        The sort's name.

    Raises
    ------
    ValueError
        If the value is not a sort expression.
    """
    if isinstance(expression, str):
        return expression
    if isinstance(expression, dict) and isinstance(expression.get("name"), str):
        return str(expression["name"])
    raise ValueError(f"not a serialized sort expression: {expression!r}")


def sort_arguments(expression: Json) -> list[Json]:
    """The argument terms of a sort expression.

    Parameters
    ----------
    expression : Json
        A serialized sort expression.

    Returns
    -------
    list of Json
        Its argument terms, empty for a plain sort.
    """
    if isinstance(expression, dict) and isinstance(expression.get("args"), list):
        args = expression["args"]
        assert isinstance(args, list)
        return list(args)
    return []


def operation_inputs(entry: Json) -> list[tuple[str, Json, bool]]:
    """Every input of a serialized operation.

    Parameters
    ----------
    entry : Json
        The operation in panproto's serialized shape.

    Returns
    -------
    list of (str, Json, bool)
        Each input's name, sort expression, and whether it is implicit.

    Raises
    ------
    ValueError
        If the entry is not an operation.
    """
    inputs = entry.get("inputs") if isinstance(entry, dict) else None
    if not isinstance(inputs, list):
        raise ValueError(f"not a serialized operation: {entry!r}")
    found: list[tuple[str, Json, bool]] = []
    for item in inputs:
        if not isinstance(item, list | tuple) or len(item) != 3:
            raise ValueError(f"not an operation input: {item!r}")
        name, sort, implicit = item
        if not isinstance(name, str):
            raise ValueError(f"not an operation input: {item!r}")
        found.append((name, sort, implicit == "Yes"))
    return found


def _term_json(pattern: PatternArgument, where: str, line: int, col: int) -> Json:
    """A checked first-order pattern as panproto serializes terms.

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
    Json
        ``{"App": {"op", "args"}}`` for an application and ``{"Var"}`` for
        a variable.

    Raises
    ------
    TheoryError
        If the pattern is not first order: a variable applied to arguments,
        a bound variable, or a literal.
    """
    if isinstance(pattern, PatternApplication):
        return {
            "App": {
                "op": pattern.op,
                "args": [_term_json(a, where, line, col) for a in pattern.args],
            }
        }
    if isinstance(pattern, Metavariable):
        if pattern.args:
            raise TheoryError(
                f"{where}: the variable {pattern.name!r} is applied to arguments; "
                "the terms of a theory are first order",
                line,
                col,
            )
        return {"Var": pattern.name}
    raise TheoryError(
        f"{where}: {pattern!r} is not a term of the theory's operations; a theory's "
        "terms are built from its operations and variables",
        line,
        col,
    )


def rename_term(term: Json, ops: Mapping[str, str]) -> Json:
    """A serialized term with operations renamed.

    Parameters
    ----------
    term : Json
        The term.
    ops : mapping of str to str
        New names of operations; others keep theirs.

    Returns
    -------
    Json
        The renamed term.
    """
    if isinstance(term, dict):
        application = term.get("App")
        if isinstance(application, dict):
            op = str(application.get("op"))
            args = application.get("args")
            return {
                "App": {
                    "op": ops.get(op, op),
                    "args": [
                        rename_term(a, ops)
                        for a in (args if isinstance(args, list) else [])
                    ],
                }
            }
    return term


def rename_sort_expression(
    expression: Json, sorts: Mapping[str, str], ops: Mapping[str, str]
) -> Json:
    """A serialized sort expression with sorts and operations renamed.

    Parameters
    ----------
    expression : Json
        The sort expression.
    sorts : mapping of str to str
        New names of sorts.
    ops : mapping of str to str
        New names of operations.

    Returns
    -------
    Json
        The renamed expression.
    """
    head = sort_head(expression)
    arguments = sort_arguments(expression)
    if not arguments:
        return sorts.get(head, head)
    return {
        "name": sorts.get(head, head),
        "args": [rename_term(a, ops) for a in arguments],
    }


def rename_sort_entry(
    entry: Json, sorts: Mapping[str, str], ops: Mapping[str, str]
) -> Json:
    """A serialized sort with sorts and operations renamed.

    Parameters
    ----------
    entry : Json
        The sort.
    sorts : mapping of str to str
        New names of sorts.
    ops : mapping of str to str
        New names of operations.

    Returns
    -------
    Json
        The renamed sort.
    """
    name = _sort_name(entry)
    return sort_entry(
        sorts.get(name, name),
        [
            (p, rename_sort_expression(s, sorts, ops))
            for p, s in sort_parameters_of(entry)
        ],
    )


def rename_operation_entry(
    entry: Json, sorts: Mapping[str, str], ops: Mapping[str, str]
) -> Json:
    """A serialized operation with sorts and operations renamed.

    Parameters
    ----------
    entry : Json
        The operation.
    sorts : mapping of str to str
        New names of sorts.
    ops : mapping of str to str
        New names of operations.

    Returns
    -------
    Json
        The renamed operation.
    """
    name = str(entry["name"]) if isinstance(entry, dict) else ""
    output = entry["output"] if isinstance(entry, dict) else None
    return operation_entry(
        ops.get(name, name),
        [
            (n, rename_sort_expression(s, sorts, ops), implicit)
            for n, s, implicit in operation_inputs(entry)
        ],
        rename_sort_expression(output, sorts, ops),
    )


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
    return str(entry["name"])


def sort_parameters_of(entry: Json) -> list[tuple[str, Json]]:
    """The parameters of one serialized sort.

    Parameters
    ----------
    entry : Json
        The sort.

    Returns
    -------
    list of (str, Json)
        Each parameter's name and sort expression.

    Raises
    ------
    ValueError
        If the parameters are not serialized as panproto writes them.
    """
    params = entry.get("params", []) if isinstance(entry, dict) else []
    if not isinstance(params, list):
        raise ValueError(f"not serialized sort parameters: {params!r}")
    found: list[tuple[str, Json]] = []
    for param in params:
        if not isinstance(param, dict) or not isinstance(param.get("name"), str):
            raise ValueError(f"not a serialized sort parameter: {param!r}")
        found.append((str(param["name"]), param.get("sort")))
    return found


def operation_signature(
    entry: Json,
) -> tuple[str, tuple[str, ...], tuple[str, ...], str]:
    """Read a serialized operation's explicit signature.

    Parameters
    ----------
    entry : Json
        An operation in panproto's serialized shape.

    Returns
    -------
    tuple
        Its name, the names and sorts (by their head) of its explicit
        inputs, which its applications take as arguments, and its output
        sort's head. Implicit inputs are inferred where it is applied.

    Raises
    ------
    ValueError
        If the entry is not an operation.
    """
    if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
        raise ValueError(f"not a serialized operation: {entry!r}")
    explicit = [(n, s) for n, s, implicit in operation_inputs(entry) if not implicit]
    return (
        str(entry["name"]),
        tuple(n for n, _ in explicit),
        tuple(sort_head(s) for _, s in explicit),
        sort_head(entry.get("output")),
    )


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


def sort_parameters(theory: panproto.Theory) -> dict[str, tuple[tuple[str, Json], ...]]:
    """The parameters of each sort of a theory.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.

    Returns
    -------
    dict
        Each sort's parameters as (name, serialized sort) pairs, empty for a
        sort without parameters.
    """
    return {_sort_name(e): tuple(sort_parameters_of(e)) for e in theory.sorts}


def is_dependent(theory: panproto.Theory) -> bool:
    """Whether a theory has a sort with parameters or an implicit input.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.

    Returns
    -------
    bool
        Whether some sort takes parameters or some operation has an
        implicit input.
    """
    return any(sort_parameters(theory).values()) or any(
        implicit for entry in theory.ops for _, _, implicit in operation_inputs(entry)
    )


def operations_of(
    theory: panproto.Theory,
) -> dict[str, tuple[tuple[str, ...], tuple[str, ...], str]]:
    """The explicit signatures of a theory's operations.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.

    Returns
    -------
    dict
        Each operation's explicit input names, their sorts' heads, and its
        output sort's head, by name.
    """
    found: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {}
    for entry in theory.ops:
        name, names, sorts, output = operation_signature(entry)
        found[name] = (names, sorts, output)
    return found


def operation_entries(theory: panproto.Theory) -> dict[str, Json]:
    """The serialized operations of a theory, by name.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.

    Returns
    -------
    dict of str to Json
        Each operation as panproto serializes it.
    """
    return {operation_signature(e)[0]: e for e in theory.ops}


def sort_entries(theory: panproto.Theory) -> dict[str, Json]:
    """The serialized sorts of a theory, by name.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.

    Returns
    -------
    dict of str to Json
        Each sort as panproto serializes it.
    """
    return {_sort_name(e): e for e in theory.sorts}


def input_names(arity: int) -> list[str]:
    """The names panproto gives an operation's unnamed inputs.

    Parameters
    ----------
    arity : int
        The number of inputs.

    Returns
    -------
    list of str
        ``x0``, ``x1``, ...: an unnamed input is positional, and a derived
        term refers to it by this name.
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


def _closed_symbols(
    theory: panproto.Theory, sorts: set[str], ops: set[str]
) -> tuple[set[str], set[str]]:
    """Sorts and operations closed under what their signatures mention.

    Parameters
    ----------
    theory : panproto.Theory
        The theory they belong to.
    sorts : set of str
        Some of its sorts.
    ops : set of str
        Some of its operations.

    Returns
    -------
    tuple of two sets of str
        The sorts and operations, with every sort and operation their
        parameters, inputs, outputs, and sort arguments mention.
    """
    sort_table = sort_entries(theory)
    op_table = operation_entries(theory)
    sorts, ops = set(sorts), set(ops)
    pending: list[Json] = [sort_table[s] for s in sorts if s in sort_table] + [
        op_table[o] for o in ops if o in op_table
    ]
    while pending:
        entry = pending.pop()
        expressions: list[Json] = []
        if isinstance(entry, dict) and "params" in entry:
            expressions = [s for _, s in sort_parameters_of(entry)]
        elif isinstance(entry, dict):
            expressions = [s for _, s, _ in operation_inputs(entry)] + [
                entry.get("output")
            ]
        for expression in expressions:
            head = sort_head(expression)
            if head not in sorts and head in sort_table:
                sorts.add(head)
                pending.append(sort_table[head])
            for argument in sort_arguments(expression):
                for op in _applied_operations(argument):
                    if op not in ops and op in op_table:
                        ops.add(op)
                        pending.append(op_table[op])
    return sorts, ops


def _applied_operations(term: Json) -> set[str]:
    """The operations a serialized term applies.

    Parameters
    ----------
    term : Json
        The term.

    Returns
    -------
    set of str
        Its operations.
    """
    found: set[str] = set()
    pending: list[Json] = [term]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            application = current.get("App")
            if isinstance(application, dict) and isinstance(application.get("op"), str):
                found.add(str(application["op"]))
            pending.extend(current.values())
        elif isinstance(current, list):
            pending.extend(current)
    return found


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
        The sorts kept, with every sort and operation they mention.
    ops : set of str
        The operations kept, with every sort and operation they mention.

    Returns
    -------
    panproto.Theory
        The restriction, in the theory's declaration order.
    """
    sorts, ops = _closed_symbols(theory, sorts, ops)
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


def _expression(term: Json) -> Json:
    """A serialized term as panproto's expression, for a rule's implementation.

    panproto stores a rule's right side a second time as an expression of
    its expression language, where application is curried.

    Parameters
    ----------
    term : Json
        The serialized term.

    Returns
    -------
    Json
        ``{"Var": x}`` for a variable or a constant, and nested binary
        ``{"App": [f, a]}`` applications otherwise.
    """
    if isinstance(term, dict):
        application = term.get("App")
        if isinstance(application, dict):
            expression: Json = {"Var": str(application.get("op"))}
            args = application.get("args")
            for argument in args if isinstance(args, list) else []:
                expression = {"App": [expression, _expression(argument)]}
            return expression
    return term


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
        The included sorts and operations the own declarations mention,
        closed under what their signatures mention.

    Returns
    -------
    panproto.Theory
        The mentioned included symbols, the own symbols, and the own laws.
    """
    mentioned_sorts, mentioned_ops = mentioned
    sorts: list[Json] = []
    ops: list[Json] = []
    if base is not None:
        sorts = [s for s in base.sorts if _sort_name(s) in mentioned_sorts]
        ops = [o for o in base.ops if operation_signature(o)[0] in mentioned_ops]
    sorts.extend(s.entry for s in local.sorts)
    ops.extend(o.entry for o in local.operations)
    eqs: list[Json] = []
    directed: list[Json] = []
    for law in local.laws:
        qualified = law_name(origin, law.local)
        if law.oriented:
            directed.append(
                {
                    "name": qualified,
                    "lhs": law.lhs,
                    "rhs": law.rhs,
                    "impl_term": _expression(law.rhs),
                    "inverse": None,
                    "source_kind": None,
                    "target_kind": None,
                    "coercion_class": "Opaque",
                }
            )
        else:
            eqs.append({"name": qualified, "lhs": law.lhs, "rhs": law.rhs})
    return panproto.create_theory(
        {
            "name": name,
            "extends": [],
            "sorts": sorts,
            "ops": ops,
            "eqs": eqs,
            "directed_eqs": directed,
            "policies": [],
        }
    )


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
    """The binding signature of a presentation's erasure.

    Parameters
    ----------
    name : str
        The signature's name.
    sorts : sequence of str
        Its sorts, by name.
    ops : mapping of str to (input sorts, output sort)
        Each operation's explicit inputs' sorts and output sort, by their
        heads.

    Returns
    -------
    Signature
        A signature whose sorts are object sorts and whose constructors
        bind nothing, so that the equation checker of binding signatures
        checks the presentation's equations up to the arguments of
        dependent sorts, which panproto's typechecker then checks.
    """
    return Signature(
        name=name,
        sorts_t=tuple(Sort(name=s, kind="object") for s in sorts),
        constructors_t=tuple(
            Constructor(name=op, domain=inputs, codomain=output)
            for op, (inputs, output) in ops.items()
        ),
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
    rule's right side occurs on its left. For a theory with dependent
    sorts the check is of the sorts' heads; panproto typechecks the
    arguments when the theory is composed.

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
        The checked laws, serialized.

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
                sides=json.dumps(
                    [
                        _term_json(left, where, equation.line, equation.col),
                        _term_json(right, where, equation.line, equation.col),
                    ]
                ),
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
        The mentioned included sorts and operations, closed under what
        their signatures mention.
    """
    if base is None:
        return set(), set()
    base_sorts = set(sorts_of(base))
    base_ops = set(operations_of(base))
    sorts: set[str] = set()
    ops: set[str] = set()
    expressions: list[Json] = []
    for sort in local.sorts:
        expressions.extend(s for _, s in sort_parameters_of(sort.entry))
    for operation in local.operations:
        expressions.extend(s for _, s, _ in operation_inputs(operation.entry))
        if isinstance(operation.entry, dict):
            expressions.append(operation.entry.get("output"))
    for expression in expressions:
        if sort_head(expression) in base_sorts:
            sorts.add(sort_head(expression))
        for argument in sort_arguments(expression):
            ops |= _applied_operations(argument) & base_ops
    for law in local.laws:
        ops |= (_applied_operations(law.lhs) | _applied_operations(law.rhs)) & base_ops
    return _closed_symbols(base, sorts, ops)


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
    if isinstance(conflict, IllTypedResult | IllTypedTransport):
        return TheoryError(
            f"theory {owner!r}: {error.message}; panproto infers the sort of a law's "
            "variable from the sides, so in a theory with dependent sorts a "
            "variable whose sort arguments the sides do not determine needs an "
            "equation context, which panproto does not provide yet "
            "(panproto/panproto#438)",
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
            _, _, inputs, output = operation_signature(operation.entry)
            ops[operation.name] = (inputs, output)
    return first_order_signature(value.name, sorts, ops)


__all__ = [
    "is_dependent",
    "operation_entries",
    "operation_entry",
    "operation_inputs",
    "rename_operation_entry",
    "rename_sort_entry",
    "rename_sort_expression",
    "rename_term",
    "sort_arguments",
    "sort_entries",
    "sort_entry",
    "sort_head",
    "sort_parameters",
    "sort_parameters_of",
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
