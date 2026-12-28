"""Rule schemata: families of deduction rules indexed by static parameters.

A rule with a static telescope, ``rule r[n : Nat, e : Dir] : ...``, is a
schema: one rule for every assignment of its parameters. A ``rules``
line instantiates it at the assignments its constraints admit,

    rules r[n <= 2, e in Dir] where not (n == 0 && e == Bwd)

and each instance is an ordinary rule, so it takes part in the chart
exactly as a hand-written rule would. A parameter ranges over its sort:
``Bool`` over ``false`` and ``true``, a declared index sort over its
constructors (each must be nullary), and ``Nat`` over the numerals a
bracketed bound (``n <= 2``, ``n < 3``, ``n == 1``) admits. Membership
constraints (``e in {Fwd}``) narrow a domain; every other constraint, and
the ``where`` condition, is a Boolean condition on the assignment.

Instantiation substitutes an assignment into the schema's patterns. A
parameter standing for an index value is the deduction atom of the same
spelling, in argument position or as the head of an application
(``e(X, Y)`` is ``Fwd(X, Y)`` at ``e = Fwd``); a numeral parameter is a
numeral. A slash spine ``Y |e Z ... n`` is the category ``Y`` taking the
``n`` arguments ``Z_1 ... Z_n`` through the slash ``e``, that is
``e(...e(e(Y, Z_1), Z_2)..., Z_n)``; every spine over the same sequence
variable in one rule has the same length, so a premise and the
conclusion share the arguments. A name sequence ``z ... n``, the first of
an application's two arguments, folds the application to the right:
``e(z ... n, B)`` is ``B`` at ``n = 0`` and ``e(z_1, e(z_2, ... e(z_n,
B)))`` otherwise, so ``Lam(z ... n, App(F, G |App z ... n))`` binds the
names the spine applies ``G`` to, the composition combinator of degree
``n``. A sequence shares its variable's length with the rule's spines.

Each instance is named ``r_v1_..._vk`` (the parameters' values in
telescope order). The ``#[shared = F(p, ...)]`` pragma makes the rule's
weight the learnable weight family ``F`` at the index the parameters
take, so instances that agree on that index read one weight; its key is
`shared_weight_key`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from itertools import product
from types import MappingProxyType

from quivers.qiec.names import split_module
from quivers.dsl.ast_nodes import (
    FormerClause,
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprLiteral,
    LetExprNode,
    LetExprUnaryOp,
    LetExprVar,
    ObjectCoproduct,
    ObjectEffectApply,
    ObjectExpr,
    ObjectFeatures,
    ObjectNegated,
    ObjectOffset,
    ObjectScope,
    ObjectSequence,
    ObjectSpine,
    OptionCall,
    OptionEntry,
    OptionName,
    OptionNumber,
    OptionValue,
    QiecIndexBinder,
    QiecIndexDecl,
    QiecNatSort,
    QiecUserIndexSort,
    RuleInstantiation,
    SchemaCondition,
    SchemaConstraint,
    SchemaMembership,
    SequentRule,
    TypeName,
)
from quivers.dsl.emit import _emit_object_expr

type SchemaValue = int | bool | str
"""A value of a schema parameter: a numeral, a Boolean, or an index value."""

SHARED_OPTION = "shared"
"""The option key naming a rule's shared weight family."""

USES_OPTION = "uses"
"""The rule pragma naming a budget that bounds the rule's uses per derivation
branch; a query supplies the budget's value."""


class SchemaError(ValueError):
    """A rule schema or instantiation that does not denote a finite rule set.

    Parameters
    ----------
    message : str
        What is wrong.
    line : int
        Where.
    col : int
        Where.
    """

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(message)
        self.line = line
        self.col = col


class IndexValueNameError(SchemaError):
    """A constraint whose name is an index value and a variable of the schema.

    Parameters
    ----------
    message : str
        What is wrong.
    line : int
        Where.
    col : int
        Where.
    name : str
        The name.
    """

    def __init__(self, message: str, line: int, col: int, name: str) -> None:
        super().__init__(message, line, col)
        self.name = name


def render_value(value: SchemaValue) -> str:
    """The spelling of a parameter value in names and patterns.

    Parameters
    ----------
    value : SchemaValue
        The value.

    Returns
    -------
    str
        ``true``/``false``, the numeral, or the index value's name.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def scoped_binders(rule: SequentRule) -> tuple[QiecIndexBinder, ...]:
    """The binders of a rule's telescope that declare scoped variables.

    A binder ``T : S[N]`` ranges over the terms of the sort ``S`` whose
    free variables lie below the number ``N``, one number for each sort of
    variables such a term can hold, an infinite set that a
    variable bound by a premise picks from as the rule fires; it is a
    variable of the rule, never a parameter a ``rules`` line enumerates.

    Parameters
    ----------
    rule : SequentRule
        A rule.

    Returns
    -------
    tuple[QiecIndexBinder, ...]
        The binders whose sort carries a scope, in telescope order.
    """
    found: list[QiecIndexBinder] = []
    for binder in rule.parameters:
        if not isinstance(binder, QiecIndexBinder):
            continue
        sort = binder.sort
        if not isinstance(sort, QiecUserIndexSort) or not sort.scopes:
            continue
        found.append(binder)
    return tuple(found)


def is_schema(rule: SequentRule) -> bool:
    """Whether a rule is a schema, which a ``rules`` line instantiates.

    Parameters
    ----------
    rule : SequentRule
        A rule.

    Returns
    -------
    bool
        True when its telescope binds anything besides scoped variables.
    """
    return len(rule.parameters) > len(scoped_binders(rule))


def schema_parameters(rule: SequentRule) -> tuple[QiecIndexBinder, ...]:
    """A schema's parameters, refusing a binder that is not over an index sort.

    Parameters
    ----------
    rule : SequentRule
        A rule; a rule with no telescope has no parameters.

    Returns
    -------
    tuple[QiecIndexBinder, ...]
        Its parameters, in telescope order; a scoped variable
        (`scoped_binders`) is none.

    Raises
    ------
    SchemaError
        If the telescope binds a type, an effect, or a row: a schema's
        parameters range over finite static domains.
    """
    scoped = scoped_binders(rule)
    parameters: list[QiecIndexBinder] = []
    for binder in rule.parameters:
        if binder in scoped:
            continue
        if not isinstance(binder, QiecIndexBinder):
            raise SchemaError(
                f"rule schema {rule.name!r}: its telescope binds a type, an effect, "
                "or a row; a schema's parameters range over Nat, Bool, or an index "
                "sort",
                rule.line,
                rule.col,
            )
        parameters.append(binder)
    return tuple(parameters)


def constraint_location(
    constraint: SchemaConstraint, line: int, col: int
) -> tuple[int, int]:
    """Where a constraint is written, or the given location if unknown.

    Parameters
    ----------
    constraint : SchemaConstraint
        The constraint.
    line, col : int
        The location to report when the constraint carries none.

    Returns
    -------
    tuple[int, int]
        The line and the column.
    """
    if isinstance(constraint, SchemaMembership | SchemaCondition) and constraint.line:
        return constraint.line, constraint.col
    return line, col


def _sort_name(binder: QiecIndexBinder) -> str:
    """The name of a binder's sort, for messages."""
    sort = binder.sort
    if isinstance(sort, QiecNatSort):
        return "Nat"
    if isinstance(sort, QiecUserIndexSort):
        return split_module(sort.name)[1]
    return type(sort).__name__.removeprefix("Qiec").removesuffix("Sort")


def _domain(
    rule: SequentRule,
    binder: QiecIndexBinder,
    sorts: Mapping[str, QiecIndexDecl],
    bound: int | None,
    where: RuleInstantiation,
) -> tuple[SchemaValue, ...]:
    """The values a parameter ranges over before membership constraints."""
    sort = binder.sort
    if isinstance(sort, QiecNatSort):
        if bound is None:
            raise SchemaError(
                f"rule schema {rule.name!r}: parameter {binder.name!r} ranges over "
                f"Nat; bound it in the instantiation, e.g. `{where.schema}"
                f"[{binder.name} <= 2]`",
                where.line,
                where.col,
            )
        return tuple(range(bound + 1))
    if isinstance(sort, QiecUserIndexSort):
        declared = sorts.get(sort.name)
        if declared is not None:
            infinite = [item.name for item in declared.constructors if item.arguments]
            if infinite:
                raise SchemaError(
                    f"rule schema {rule.name!r}: parameter {binder.name!r} ranges "
                    f"over index sort {sort.name!r}, whose constructor "
                    f"{infinite[0]!r} takes arguments; a schema parameter ranges "
                    "over a finite sort",
                    binder.line or rule.line,
                    binder.col or rule.col,
                )
            return tuple(split_module(item.name)[1] for item in declared.constructors)
        if sort.name == "Bool":
            return (False, True)
        raise SchemaError(
            f"rule schema {rule.name!r}: parameter {binder.name!r} ranges over "
            f"{sort.name!r}, which is no index sort of the module",
            binder.line or rule.line,
            binder.col or rule.col,
        )
    raise SchemaError(
        f"rule schema {rule.name!r}: parameter {binder.name!r} ranges over "
        f"{_sort_name(binder)}; a schema's parameters range over Nat, Bool, or "
        "an index sort",
        binder.line or rule.line,
        binder.col or rule.col,
    )


def _nat_bound(parameter: str, constraints: tuple[SchemaConstraint, ...]) -> int | None:
    """The largest numeral a bracketed condition admits for a ``Nat`` parameter."""
    bounds: list[int] = []
    for constraint in constraints:
        if not isinstance(constraint, SchemaCondition):
            continue
        condition = constraint.condition
        if not isinstance(condition, LetExprBinOp):
            continue
        left, right, op = condition.left, condition.right, condition.op
        if isinstance(right, LetExprVar) and right.name == parameter:
            left, right = right, left
            op = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "=="}.get(op, op)
        if not (
            isinstance(left, LetExprVar)
            and left.name == parameter
            and isinstance(right, LetExprLiteral)
            and right.integral
        ):
            continue
        value = int(right.value)
        if op == "<=" or op == "==":
            bounds.append(value)
        elif op == "<":
            bounds.append(value - 1)
    return min(bounds) if bounds else None


def evaluate_condition(
    node: LetExprNode,
    environment: Mapping[str, SchemaValue],
    values: frozenset[str],
    where: tuple[str, int, int],
) -> SchemaValue:
    """Evaluate a constraint over one assignment.

    Parameters
    ----------
    node : LetExprNode
        The expression.
    environment : Mapping[str, SchemaValue]
        The parameters' values.
    values : frozenset[str]
        The index values in scope, which a name may spell.
    where : tuple[str, int, int]
        The schema's name and the instantiation's location, for refusals.

    Returns
    -------
    SchemaValue
        The expression's value.

    Raises
    ------
    SchemaError
        If the expression uses a name that is neither a parameter nor an
        index value, an operator outside comparisons, arithmetic, and the
        Boolean connectives, or operands of the wrong kind.
    """
    schema, line, col = where

    def fail(message: str) -> SchemaError:
        return SchemaError(f"rules {schema}: {message}", line, col)

    if isinstance(node, LetExprLiteral):
        if not node.integral:
            raise fail(f"the numeral {node.value!r} is not a natural number")
        return int(node.value)
    if isinstance(node, LetExprBool):
        return bool(node.value)
    if isinstance(node, LetExprVar):
        if node.name in environment:
            return environment[node.name]
        if node.name in values:
            return node.name
        raise fail(
            f"{node.name!r} is neither a parameter or variable of the schema nor a "
            "value of one of its index sorts"
        )
    if isinstance(node, LetExprUnaryOp):
        operand = evaluate_condition(node.operand, environment, values, where)
        if node.op == "not":
            if not isinstance(operand, bool):
                raise fail("`not` applies to a Boolean")
            return not operand
        if isinstance(operand, bool) or not isinstance(operand, int):
            raise fail("`-` applies to a number")
        return -operand
    if isinstance(node, LetExprBinOp):
        left = evaluate_condition(node.left, environment, values, where)
        right = evaluate_condition(node.right, environment, values, where)
        if node.op in ("&&", "||"):
            if not isinstance(left, bool) or not isinstance(right, bool):
                raise fail(f"`{node.op}` joins Boolean conditions")
            return (left and right) if node.op == "&&" else (left or right)
        if node.op in ("==", "!="):
            if type(left) is not type(right):
                raise fail(
                    f"`{node.op}` compares {render_value(left)!r} with "
                    f"{render_value(right)!r}, values of different sorts"
                )
            return (left == right) if node.op == "==" else (left != right)
        numeric = (
            isinstance(left, int)
            and not isinstance(left, bool)
            and isinstance(right, int)
            and not isinstance(right, bool)
        )
        if not numeric:
            raise fail(f"`{node.op}` applies to numbers")
        assert isinstance(left, int) and isinstance(right, int)
        operations: dict[str, Callable[[int, int], SchemaValue]] = {
            "<": lambda a, b: a < b,
            "<=": lambda a, b: a <= b,
            ">": lambda a, b: a > b,
            ">=": lambda a, b: a >= b,
            "+": lambda a, b: a + b,
            "-": lambda a, b: a - b,
            "*": lambda a, b: a * b,
        }
        operation = operations.get(node.op)
        if operation is None:
            raise fail(f"the operator `{node.op}` has no meaning on parameters")
        return operation(left, right)
    raise fail(f"a {node.kind} expression has no meaning on parameters")


def assignments(
    rule: SequentRule,
    instantiation: RuleInstantiation,
    sorts: Mapping[str, QiecIndexDecl],
) -> Iterator[tuple[SchemaValue, ...]]:
    """Every assignment of a schema's parameters an instantiation admits.

    Parameters
    ----------
    rule : SequentRule
        The schema.
    instantiation : RuleInstantiation
        The ``rules`` entry.
    sorts : Mapping[str, QiecIndexDecl]
        The module's index sorts.

    Yields
    ------
    tuple[SchemaValue, ...]
        One value per parameter, in telescope order, in the order of the
        domains (numerals ascending, index values in declaration order).

    Raises
    ------
    SchemaError
        If a constraint names no parameter, a domain is infinite or
        unknown, or a condition is ill-formed.
    """
    parameters = schema_parameters(rule)
    names = [binder.name for binder in parameters]
    where = (instantiation.schema, instantiation.line, instantiation.col)
    for constraint in instantiation.constraints:
        mentioned = constraint_names(constraint)
        unknown = sorted(mentioned - set(names) - index_values(sorts))
        if (
            isinstance(constraint, SchemaMembership)
            and constraint.parameter not in names
        ):
            unknown = [constraint.parameter]
        if unknown:
            raise SchemaError(
                f"rules {instantiation.schema}: schema {rule.name!r} has no "
                f"parameter or variable {unknown[0]!r}; its parameters are "
                f"{', '.join(names)}",
                *constraint_location(constraint, instantiation.line, instantiation.col),
            )
    constraints = instantiation.constraints
    domains: list[tuple[SchemaValue, ...]] = []
    for binder in parameters:
        domain = _domain(
            rule, binder, sorts, _nat_bound(binder.name, constraints), instantiation
        )
        for constraint in constraints:
            if not (
                isinstance(constraint, SchemaMembership)
                and constraint.parameter == binder.name
            ):
                continue
            if constraint.domain:
                if split_module(constraint.domain)[1] != _sort_name(binder):
                    raise SchemaError(
                        f"rules {instantiation.schema}: parameter {binder.name!r} "
                        f"ranges over {_sort_name(binder)}, not "
                        f"{constraint.domain!r}",
                        constraint.line,
                        constraint.col,
                    )
                continue
            outside = [
                element
                for element in constraint.elements
                if element not in {render_value(value) for value in domain}
            ]
            if outside:
                raise SchemaError(
                    f"rules {instantiation.schema}: {outside[0]!r} is no value of "
                    f"parameter {binder.name!r}, which ranges over "
                    f"{_sort_name(binder)}",
                    constraint.line,
                    constraint.col,
                )
            domain = tuple(
                value for value in domain if render_value(value) in constraint.elements
            )
        domains.append(domain)
    values = index_values(sorts)
    conditions = [
        constraint.condition
        for constraint in constraints
        if isinstance(constraint, SchemaCondition)
    ]
    if instantiation.condition is not None:
        conditions.append(instantiation.condition)
    for assignment in product(*domains):
        environment = dict(zip(names, assignment, strict=True))
        admitted = True
        for condition in conditions:
            verdict = evaluate_condition(condition, environment, values, where)
            if not isinstance(verdict, bool):
                raise SchemaError(
                    f"rules {instantiation.schema}: a constraint is "
                    f"{render_value(verdict)!r}, not a condition",
                    instantiation.line,
                    instantiation.col,
                )
            if not verdict:
                admitted = False
                break
        if admitted:
            yield assignment


def index_values(sorts: Mapping[str, QiecIndexDecl]) -> frozenset[str]:
    """Every nullary index constructor of the module.

    Parameters
    ----------
    sorts : Mapping[str, QiecIndexDecl]
        The module's index sorts.

    Returns
    -------
    frozenset[str]
        The names a constraint may use as values.
    """
    return frozenset(
        split_module(item.name)[1]
        for declared in sorts.values()
        for item in declared.constructors
        if not item.arguments
    )


def condition_names(node: LetExprNode) -> frozenset[str]:
    """The names a condition mentions, applied heads included.

    Parameters
    ----------
    node : LetExprNode
        The condition, or a part of one.

    Returns
    -------
    frozenset[str]
        Each name once.
    """
    found: set[str] = set()
    pending = [node]
    while pending:
        item = pending.pop()
        if isinstance(item, LetExprVar):
            found.add(item.name)
        elif isinstance(item, LetExprBinOp):
            pending.extend((item.left, item.right))
        elif isinstance(item, LetExprUnaryOp):
            pending.append(item.operand)
        elif isinstance(item, LetExprCall):
            found.add(item.func)
            pending.extend(item.args)
    return frozenset(found)


def constraint_names(constraint: SchemaConstraint) -> set[str]:
    """The names a constraint mentions.

    Parameters
    ----------
    constraint : SchemaConstraint
        A constraint.

    Returns
    -------
    set[str]
        The parameter of a membership; every variable of a condition.
    """
    if isinstance(constraint, SchemaMembership):
        return {constraint.parameter}
    if isinstance(constraint, SchemaCondition):
        return set(condition_names(constraint.condition))
    return set()


def _names(pattern: ObjectExpr) -> set[str]:
    """Every identifier a pattern mentions, heads included."""
    if isinstance(pattern, TypeName):
        return {pattern.name}
    if isinstance(pattern, ObjectEffectApply):
        found = {pattern.effect}
        for argument in pattern.args:
            found |= _names(argument)
        return found
    if isinstance(pattern, ObjectSpine):
        return _names(pattern.head) | {pattern.slash, pattern.argument, pattern.length}
    if isinstance(pattern, ObjectSequence):
        return {pattern.argument, pattern.length}
    if isinstance(pattern, ObjectOffset):
        return {pattern.variable}
    if isinstance(pattern, ObjectCoproduct):
        return set().union(*map(_names, pattern.components))
    if isinstance(pattern, ObjectNegated):
        return _names(pattern.value)
    if isinstance(pattern, ObjectScope):
        return set(pattern.names) | _names(pattern.body)
    if isinstance(pattern, ObjectFeatures):
        return {pattern.atom}.union(*map(_names, pattern.features))
    return set()


def spines(pattern: ObjectExpr) -> Iterator[ObjectSpine | ObjectSequence]:
    """Every slash spine and name sequence of a pattern."""
    if isinstance(pattern, ObjectSpine):
        yield pattern
        yield from spines(pattern.head)
    elif isinstance(pattern, ObjectSequence):
        yield pattern
    elif isinstance(pattern, ObjectEffectApply):
        for argument in pattern.args:
            yield from spines(argument)
    elif isinstance(pattern, ObjectScope):
        yield from spines(pattern.body)
    elif isinstance(pattern, ObjectFeatures):
        for feature in pattern.features:
            yield from spines(feature)


def instantiate(
    rule: SequentRule,
    assignment: tuple[SchemaValue, ...],
    formers: Mapping[str, Mapping[str, FormerClause]] = MappingProxyType({}),
) -> SequentRule:
    """The instance of a schema at one assignment.

    Parameters
    ----------
    rule : SequentRule
        The schema.
    assignment : tuple[SchemaValue, ...]
        One value per parameter, in telescope order.
    formers : Mapping[str, Mapping[str, FormerClause]]
        How a value names an operation in a pattern, by index sort and value.

    Returns
    -------
    SequentRule
        The rule, named ``r_v1_..._vk``, whose telescope keeps only the
        schema's scoped variables (`scoped_binders`).

    Raises
    ------
    SchemaError
        If a numeral or a Boolean heads an application or stands for a
        slash, a spine's or a name sequence's length is no numeral, two of
        them over one sequence variable differ in length, a name sequence
        is not the first of an application's two arguments, a scope binds
        a name of a parameter, or a sequence variable's names would capture
        a name the rule already uses.
    """
    parameters = schema_parameters(rule)
    environment = {
        binder.name: value for binder, value in zip(parameters, assignment, strict=True)
    }
    used: set[str] = set()
    for pattern in (*rule.premises, rule.conclusion):
        used |= _names(pattern)
    lengths: dict[str, str] = {}
    for pattern in (*rule.premises, rule.conclusion):
        for spine in spines(pattern):
            known = lengths.setdefault(spine.argument, spine.length)
            if known != spine.length:
                raise SchemaError(
                    f"rule schema {rule.name!r}: the sequence variable "
                    f"{spine.argument!r} has length {known!r} in one place and "
                    f"{spine.length!r} in another",
                    spine.line,
                    spine.col,
                )
    for pattern in (*rule.premises, rule.conclusion):
        plain = _plain_names(pattern)
        clash = sorted(plain & set(lengths))
        if clash:
            raise SchemaError(
                f"rule schema {rule.name!r}: {clash[0]!r} is a sequence variable "
                "and cannot also be an ordinary pattern variable",
                rule.line,
                rule.col,
            )

    def value_of(name: str, line: int, col: int) -> SchemaValue:
        if name in environment:
            return environment[name]
        if name.isdigit():
            return int(name)
        return name

    def atom(name: str, role: str, line: int, col: int) -> str:
        value = value_of(name, line, col)
        if isinstance(value, bool) or isinstance(value, int):
            raise SchemaError(
                f"rule schema {rule.name!r}: {name!r} is "
                f"{render_value(value)!r} here, which cannot be {role}; only a "
                "value of an index sort can",
                line,
                col,
            )
        return value

    selected: dict[str, FormerClause] = {}
    for parameter in parameters:
        if isinstance(parameter.sort, QiecUserIndexSort):
            block = formers.get(parameter.sort.name)
            if block is not None:
                selected[parameter.name] = block[
                    render_value(environment[parameter.name])
                ]

    def applied(
        name: str, args: tuple[ObjectExpr, ...], line: int, col: int
    ) -> ObjectExpr:
        """Instantiate a derived operation without changing the index assignment."""
        clause = selected.get(name)
        if clause is None:
            return ObjectEffectApply(
                effect=atom(name, "the head of an application", line, col),
                args=args,
                line=line,
                col=col,
            )
        if len(args) != len(clause.parameters):
            raise SchemaError(
                f"rule schema {rule.name!r}: {name!r} takes {len(args)} arguments "
                f"here, but its former {clause.constructor!r} on line {clause.line} "
                f"takes {len(clause.parameters)}",
                line,
                col,
            )
        holes = dict(zip(clause.parameters, args, strict=True))

        def fill(term: ObjectExpr) -> ObjectExpr:
            if isinstance(term, TypeName):
                return holes.get(term.name, term)
            if isinstance(term, ObjectEffectApply):
                return term.with_(args=tuple(map(fill, term.args)))
            return term

        return fill(clause.body)

    def names_of(sequence: ObjectSpine | ObjectSequence) -> tuple[TypeName, ...]:
        """The names ``z_1`` through ``z_n`` a sequence variable stands for."""
        length = value_of(sequence.length, sequence.line, sequence.col)
        if isinstance(length, bool) or not isinstance(length, int):
            raise SchemaError(
                f"rule schema {rule.name!r}: the length {sequence.length!r} of "
                f"the sequence variable {sequence.argument!r} is not a natural "
                "number",
                sequence.line,
                sequence.col,
            )
        names: list[TypeName] = []
        for position in range(1, length + 1):
            variable = f"{sequence.argument}_{position}"
            if variable in used:
                raise SchemaError(
                    f"rule schema {rule.name!r}: the sequence variable "
                    f"{sequence.argument!r} stands for the name {variable!r}, "
                    "which the rule already uses; rename one of them",
                    sequence.line,
                    sequence.col,
                )
            names.append(TypeName(name=variable, line=sequence.line, col=sequence.col))
        return tuple(names)

    def substitute(pattern: ObjectExpr) -> ObjectExpr:
        if isinstance(pattern, TypeName):
            if pattern.name in selected:
                return applied(pattern.name, (), pattern.line, pattern.col)
            if pattern.name in environment:
                return pattern.with_(name=render_value(environment[pattern.name]))
            return pattern
        if isinstance(pattern, ObjectOffset):
            if pattern.variable not in environment:
                return pattern
            value = environment[pattern.variable]
            if isinstance(value, bool) or not isinstance(value, int):
                raise SchemaError(
                    f"rule schema {rule.name!r}: {pattern.variable!r} is "
                    f"{render_value(value)!r} here, to which "
                    f"`+ {pattern.offset}` cannot add; only a number can",
                    pattern.line,
                    pattern.col,
                )
            return TypeName(
                name=str(value + pattern.offset), line=pattern.line, col=pattern.col
            )
        if isinstance(pattern, ObjectEffectApply):
            for position, argument in enumerate(pattern.args):
                if isinstance(argument, ObjectSequence) and (
                    position != 0 or len(pattern.args) != 2
                ):
                    raise SchemaError(
                        f"rule schema {rule.name!r}: the name sequence "
                        f"`{argument.argument} ... {argument.length}` must be the "
                        f"first of two arguments, as `{pattern.effect}("
                        f"{argument.argument} ... {argument.length}, B)`, which "
                        f"applies {pattern.effect!r} once per name",
                        argument.line,
                        argument.col,
                    )
            first = pattern.args[0] if pattern.args else None
            if isinstance(first, ObjectSequence):
                result = substitute(pattern.args[1])
                for name in reversed(names_of(first)):
                    result = applied(
                        pattern.effect, (name, result), pattern.line, pattern.col
                    )
                return result
            return applied(
                pattern.effect,
                tuple(substitute(argument) for argument in pattern.args),
                pattern.line,
                pattern.col,
            )
        if isinstance(pattern, ObjectCoproduct):
            return pattern.with_(components=tuple(map(substitute, pattern.components)))
        if isinstance(pattern, ObjectNegated):
            return pattern.with_(value=substitute(pattern.value))
        if isinstance(pattern, ObjectScope):
            taken = next((name for name in pattern.names if name in environment), None)
            if taken is not None:
                raise SchemaError(
                    f"rule schema {rule.name!r}: the scope "
                    f"`{_emit_object_expr(pattern)}` binds {taken!r}, which is a "
                    "parameter of the schema; rename the bound variable",
                    pattern.line,
                    pattern.col,
                )
            return pattern.with_(body=substitute(pattern.body))
        if isinstance(pattern, ObjectFeatures):
            return pattern.with_(
                features=tuple(substitute(feature) for feature in pattern.features)
            )
        if isinstance(pattern, ObjectSpine):
            if pattern.slash not in selected:
                atom(pattern.slash, "a slash", pattern.line, pattern.col)
            result = substitute(pattern.head)
            for name in names_of(pattern):
                result = applied(
                    pattern.slash, (result, name), pattern.line, pattern.col
                )
            return result
        if isinstance(pattern, ObjectSequence):
            raise SchemaError(
                f"rule schema {rule.name!r}: the name sequence "
                f"`{pattern.argument} ... {pattern.length}` stands for several "
                "names, so it is written only as the first argument of an "
                "application, as `Lam(z ... n, B)`",
                pattern.line,
                pattern.col,
            )
        return pattern

    options = tuple(
        _substitute_option(entry, environment, rule) for entry in rule.options
    )
    return SequentRule(
        name="_".join((rule.name, *(render_value(value) for value in assignment))),
        premises=tuple(substitute(premise) for premise in rule.premises),
        conclusion=substitute(rule.conclusion),
        readable=rule.readable,
        guard=rule.guard,
        schema=rule.name,
        parameters=scoped_binders(rule),
        options=options,
        line=rule.line,
        col=rule.col,
    )


def _plain_names(pattern: ObjectExpr) -> set[str]:
    """The identifiers a pattern uses outside the arguments of its spines."""
    if isinstance(pattern, TypeName):
        return {pattern.name}
    if isinstance(pattern, ObjectEffectApply):
        found: set[str] = set()
        for argument in pattern.args:
            found |= _plain_names(argument)
        return found
    if isinstance(pattern, ObjectSpine):
        return _plain_names(pattern.head)
    if isinstance(pattern, ObjectScope):
        return set(pattern.names) | _plain_names(pattern.body)
    if isinstance(pattern, ObjectFeatures):
        return {pattern.atom}.union(*map(_plain_names, pattern.features))
    return set()


def _substitute_option(
    entry: OptionEntry, environment: Mapping[str, SchemaValue], rule: SequentRule
) -> OptionEntry:
    """Resolve the parameters a ``shared`` pragma indexes its weight family by."""
    if entry.key != SHARED_OPTION:
        return entry
    value = entry.value
    if isinstance(value, OptionName):
        return entry
    if not isinstance(value, OptionCall):
        raise SchemaError(
            f"rule {rule.name!r}: `shared` names a weight family, as `shared = F` "
            "or `shared = F(p, ...)`",
            entry.line or rule.line,
            entry.col or rule.col,
        )
    arguments: list[OptionValue] = []
    for argument in value.args:
        if isinstance(argument, OptionName) and argument.value in environment:
            resolved = environment[argument.value]
            arguments.append(
                OptionName(value=render_value(resolved))
                if isinstance(resolved, str | bool)
                else OptionNumber(value=float(resolved))
            )
        else:
            arguments.append(argument)
    return entry.with_(value=value.with_(args=tuple(arguments)))


def shared_weight_key(rule: SequentRule) -> str | None:
    """The weight-family index a rule's ``shared`` pragma reads, if any.

    Parameters
    ----------
    rule : SequentRule
        A rule with no parameters.

    Returns
    -------
    str | None
        ``F`` or ``F[a,b]`` (the family and its index, numerals as
        integers), or ``None`` for a rule without the pragma.

    Raises
    ------
    SchemaError
        If the pragma's value is not a family name or a family applied to
        numerals and names, or still names a parameter.
    """
    for entry in rule.options:
        if entry.key != SHARED_OPTION:
            continue
        value = entry.value
        if isinstance(value, OptionName):
            return value.value
        if isinstance(value, OptionCall):
            rendered: list[str] = []
            parameters = {binder.name for binder in schema_parameters(rule)}
            for argument in value.args:
                if (
                    isinstance(argument, OptionName)
                    and argument.value not in parameters
                ):
                    rendered.append(argument.value)
                elif isinstance(argument, OptionNumber) and argument.value == int(
                    argument.value
                ):
                    rendered.append(str(int(argument.value)))
                else:
                    raise SchemaError(
                        f"rule {rule.name!r}: the shared weight family "
                        f"{value.func!r} is indexed by names and numerals",
                        entry.line or rule.line,
                        entry.col or rule.col,
                    )
            return f"{value.func}[{','.join(rendered)}]"
        raise SchemaError(
            f"rule {rule.name!r}: `shared` names a weight family, as `shared = F` "
            "or `shared = F(p, ...)`",
            entry.line or rule.line,
            entry.col or rule.col,
        )
    return None


def family_parameter_key(key: str) -> str:
    """The agenda engine's parameter key of a shared weight family's index.

    Parameters
    ----------
    key : str
        A `shared_weight_key` (``F`` or ``F[a,b]``).

    Returns
    -------
    str
        An injective spelling without dots: ``_`` doubled, ``[`` as
        ``_L``, ``]`` as ``_R``, ``,`` as ``_C``.
    """
    return (
        key.replace("_", "__").replace("[", "_L").replace("]", "_R").replace(",", "_C")
    )


_PATTERN_TOKEN = re.compile(
    r'"(?:[^"\\]|\\.)*"|(?P<name>[^\W\d][\w\']*(?:\.[^\W\d][\w\']*)*)'
)
"""A string, or an identifier."""


def canonical_rule(rule: SequentRule, atoms: frozenset[str]) -> str:
    """A rule's premises and conclusion up to the names of its variables.

    Parameters
    ----------
    rule : SequentRule
        A rule.
    atoms : frozenset[str]
        The deduction's atoms; every other identifier (not a numeral) of a
        pattern is a variable.

    Returns
    -------
    str
        The patterns with every variable renamed by first occurrence; two
        rules with equal renderings derive the same items.
    """
    renaming: dict[str, str] = {}

    def renamed(token: re.Match[str]) -> str:
        """An identifier's canonical spelling; any other token's own."""
        name = token["name"]
        applied = token.string.startswith("(", token.end())
        if name is None or name in atoms or applied:
            return token[0]
        return renaming.setdefault(name, f"_{len(renaming)}")

    def render(pattern: ObjectExpr) -> str:
        return _PATTERN_TOKEN.sub(renamed, _emit_object_expr(pattern))

    premises = ", ".join(render(premise) for premise in rule.premises)
    return f"{premises} |- {render(rule.conclusion)}"


__all__ = [
    "SHARED_OPTION",
    "SchemaError",
    "SchemaValue",
    "assignments",
    "canonical_rule",
    "condition_names",
    "constraint_names",
    "evaluate_condition",
    "family_parameter_key",
    "index_values",
    "instantiate",
    "constraint_location",
    "render_value",
    "schema_parameters",
    "shared_weight_key",
    "spines",
]
