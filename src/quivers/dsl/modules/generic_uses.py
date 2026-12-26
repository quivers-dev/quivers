"""What generic code over a deduction requires of the atoms its signature leaves open.

A deduction signature's rules fix the arity and slot sorts of every atom
they apply (`quivers.dsl.deduction_reification.slot_classes`). An atom no
rule mentions, such as the category atoms and ``span`` of a rule-free core
that extensions lexicalize, has neither: each extension fixes them. Generic
code over ``Deduction extends S`` that names such an atom fixes them too,
by its uses, and those uses are its principal requirement: ``D.span(i, j,
D.S)`` requires ``span`` to take three slots, the third an item, and ``S``
to take none. A deduction matches the parameter when it gives every
required atom the arity and slot sorts its uses fix.

The uses are read from the checking program, where generic code names a
parameter's constructors by their flat names and every call of another
generic computation passing the parameter on is an instance whose body
names them too, so a requirement of a callee is one of its caller. A slot
is an item where the use puts a value of type ``D.Item``, ``Int`` where it
puts a value of type ``Int``, and otherwise an open class whose sort each
extension fixes and which generic code can only pass on. Two slots share a
class where one variable fills both, so ``D.span(i, j, x) => D.span(j, i,
x)`` requires the first two slots of ``span`` to take one sort.

A value's type is read from the declarations alone, through a type
environment for the locals of each declaration that follows every binding
form of the checking program in scope order: value parameters and
annotated binders have their annotation; ``let x <- c`` has the result
type of the computation ``c`` (a call has its callee's declared result
type, a handled computation its handler's output type, an operation its
declared result type); ``let x = v`` and ``let p = v`` have the type of
``v``; a constructor pattern over a scrutinee whose type applies the
constructor's family gives each field the declared field type, with the
family's parameters instantiated by the scrutinee's type arguments; tuple
patterns, ``as`` patterns, and or-patterns follow the structure of the
type; and handler clauses give their binders the handled operation's
argument types. A value passed where the declarations expect a type (a
callee's parameter, a constructor's field, a return under a declared
result type, an annotation) is checked against it, which fixes a variable
of so far unknown type. Static arguments of a call or constructor are
read from explicit static arguments, else by matching the declared types
against the expected result and the arguments' types. A variable bound to
another variable (``let y = x``, or a pattern over a scrutinee that is a
variable) is the same value and shares its class. A type the
declarations do not determine, such as a builtin's result, leaves the
variable's slots an open class; a type the declarations contradict is the
checker's to report, and the scan learns nothing from it.

Every value, pattern, computation, and handler clause kind has a rule
(`handled_kinds`); a kind without one raises rather than being skipped.
Reading costs time near-linear in the size of the checking program (the
classes are a union-find with path compression, and each node is read
once).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from functools import singledispatchmethod
from typing import Literal

import didactic.api as dx
from didactic.types._typing import FieldValue

from quivers.dsl.ast_nodes import (
    ITEM_SORT,
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprCaseValue,
    LetExprFactor,
    LetExprHole,
    LetExprImaginary,
    LetExprIndex,
    LetExprInjection,
    LetExprLambda,
    LetExprList,
    LetExprLiteral,
    LetExprMethodCall,
    LetExprNode,
    LetExprProjection,
    LetExprRecord,
    LetExprReduction,
    LetExprString,
    LetExprTabulation,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprUnit,
    LetExprVar,
    NotationAntiquote,
    NotationAtom,
    NotationGroup,
    NotationItem,
    QiecAnnotatedValue,
    QiecAsPattern,
    QiecBijectorDecl,
    QiecBindComputation,
    QiecBinder,
    QiecBinderPattern,
    QiecCallComputation,
    QiecCaseComputation,
    QiecComputation,
    QiecComputationDecl,
    QiecConstructorPattern,
    QiecConstructorValue,
    QiecDistributionDecl,
    QiecEffectBinder,
    QiecEffectDecl,
    QiecEffectInstanceDecl,
    QiecEffectRef,
    QiecFamilyConstructor,
    QiecFamilyDecl,
    QiecFunctionType,
    QiecHandleComputation,
    QiecHandlerClause,
    QiecHandlerDecl,
    QiecHandlerOperationClause,
    QiecHandlerReturnClause,
    QiecIfComputation,
    QiecIndexBinder,
    QiecIndexExpr,
    QiecIndexName,
    QiecInstanceComputation,
    QiecLiteralPattern,
    QiecNamePattern,
    QiecOperationDecl,
    QiecOrPattern,
    QiecPattern,
    QiecPatternBind,
    QiecPatternBinding,
    QiecPerformComputation,
    QiecProductType,
    QiecPureBinding,
    QiecQuotation,
    QiecQuotationPattern,
    QiecRecordPattern,
    QiecResumeComputation,
    QiecReturnComputation,
    QiecSequenceComputation,
    QiecStaticArgument,
    QiecTuplePattern,
    QiecTypeBinder,
    QiecTypeExpr,
    QiecTypeName,
    QiecValueParameter,
    QiecWeightedTotal,
    QiecWildcardPattern,
)
from quivers.dsl.deduction_reification import is_fixed_sort, sort_data_key
from quivers.dsl.deduction_symbols import (
    DeductionSymbols,
    abstract_sort,
    shown_sort,
)
from quivers.dsl.modules.errors import SourceLocation, module_error
from quivers.dsl.modules.identity import ParameterModule, flat_name

type Locate = Callable[[int, int], SourceLocation]
"""Map a flat-program line and column to the source location they come from."""

type _Static = QiecTypeExpr | QiecIndexExpr
"""What a static binder is solved to: a type, or an index."""

type _Solution = dict[str, _Static]
"""Static binders solved so far, by name."""

_POSITIONS = frozenset({"line", "col"})
"""The fields of a syntax node that record where it is written, not what it is."""

_INT = QiecTypeName(name="Int")
_REAL = QiecTypeName(name="Real")
_BOOL = QiecTypeName(name="Bool")
_STRING = QiecTypeName(name="String")
_UNIT = QiecTypeName(name="Unit")
_COMPLEX = QiecTypeName(name="Complex")

_BOOLEAN_OPERATORS = frozenset({"==", "!=", "<", "<=", ">", ">=", "&&", "||"})
"""Binary operators whose result is a ``Bool``."""

_INTEGER_OPERATORS = frozenset({"+", "-", "*", "%"})
"""Binary operators whose result is an ``Int`` when both operands are."""


class DeductionRequirement(dx.Model):
    """What generic code requires of one open atom of its parameter.

    Attributes
    ----------
    atom : str
        The atom.
    sorts : tuple[str, ...]
        Per slot, ``"int"``, ``"item"``, or the name of an open class: a
        class of the signature (``slotN``) or one the uses introduce
        (``a``, ``b``, ...).
    use : SourceLocation
        The first use, which fixes the arity.
    fixes : tuple[SourceLocation, ...]
        Per slot, the use that fixes its sort (the first use when no use
        fixes it).
    """

    atom: str
    sorts: tuple[str, ...] = ()
    use: SourceLocation
    fixes: tuple[SourceLocation, ...] = ()

    def render(self, parameter: str) -> str:
        """The requirement as an interface shows it.

        Parameters
        ----------
        parameter : str
            The parameter's name.

        Returns
        -------
        str
            ``requires D.span(a, a, D.Item)``: ``Int``, the parameter's
            items, or a class name per slot.
        """
        if not self.sorts:
            return f"requires {parameter}.{self.atom}"
        slots = ", ".join(_render_sort(sort, parameter) for sort in self.sorts)
        return f"requires {parameter}.{self.atom}({slots})"


def _render_sort(sort: str, parameter: str) -> str:
    """A slot sort as a requirement shows it."""
    if sort == "int":
        return "Int"
    if sort == "item":
        return f"{parameter}.Item"
    return shown_sort(sort, parameter)


def render_slots(sorts: tuple[str, ...]) -> str:
    """Slot sorts as a diagnostic shows them.

    Parameters
    ----------
    sorts : tuple[str, ...]
        ``"int"``, ``"item"``, a data sort or a class name per slot.

    Returns
    -------
    str
        The sorts, parenthesized and comma-separated.
    """
    return f"({', '.join(map(shown_sort, sorts))})"


class _Classes:
    """Union-find over slot and variable classes, each possibly fixed to a sort."""

    def __init__(self) -> None:
        self.parent: list[int] = []
        self.fixed: dict[int, tuple[str, SourceLocation | None]] = {}
        self.signature: dict[int, str] = {}

    def fresh(self) -> int:
        self.parent.append(len(self.parent))
        return len(self.parent) - 1

    def find(self, node: int) -> int:
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != root:
            self.parent[node], node = root, self.parent[node]
        return root

    def fixed_sort(self, node: int) -> str | None:
        """The sort a class is fixed to, if it is fixed.

        Parameters
        ----------
        node : int
            A member of the class.

        Returns
        -------
        str or None
            ``"int"`` or ``"item"``, or ``None`` while the class is open.
        """
        found = self.fixed.get(self.find(node))
        return None if found is None else found[0]

    def fix(
        self, node: int, sort: str, where: SourceLocation | None, what: str
    ) -> None:
        root = self.find(node)
        found = self.fixed.get(root)
        if found is None:
            self.fixed[root] = (sort, where)
            return
        if found[0] != sort and where is not None and found[1] is not None:
            raise module_error(
                "module-abstraction",
                f"generic code uses {what} as {_article(sort)} here and as "
                f"{_article(found[0])} at {found[1].render()}",
                where,
                related=(found[1],),
            )

    def union(self, left: int, right: int, where: SourceLocation, what: str) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        named = self.signature.get(a), self.signature.get(b)
        if named[0] is not None and named[1] is not None and named[0] != named[1]:
            raise module_error(
                "module-abstraction",
                f"generic code gives {what} the sort of two open classes of the "
                f"signature, {named[0]} and {named[1]}, which extensions may "
                "instantiate differently",
                where,
            )
        self.parent[b] = a
        if named[1] is not None:
            self.signature[a] = named[1]
        moved = self.fixed.pop(b, None)
        if moved is None:
            return
        kept = self.fixed.setdefault(a, moved)
        if kept[0] != moved[0] and kept[1] is not None and moved[1] is not None:
            raise module_error(
                "module-abstraction",
                f"generic code relates {what} here to a slot it uses as "
                f"{_article(kept[0])} at {kept[1].render()} and to one it uses "
                f"as {_article(moved[0])} at {moved[1].render()}",
                where,
                related=(kept[1], moved[1]),
            )

    def sort(self, node: int, labels: dict[int, str]) -> str:
        root = self.find(node)
        fixed = self.fixed.get(root)
        if fixed is not None:
            return fixed[0]
        named = self.signature.get(root)
        if named is not None:
            return named
        return labels.setdefault(root, _label(len(labels)))


def _article(sort: str) -> str:
    """A sort with its article, as a conflict names it."""
    if sort_data_key(sort) is not None:
        return f"a value of {shown_sort(sort)}"
    return "an Int" if sort == "int" else "an item"


def _label(index: int) -> str:
    """The name of the ``index``-th open class the uses introduce."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    return letters[index % 26] + ("" if index < 26 else str(index // 26))


def _children(node: dx.Model) -> Iterable[dx.Model]:
    """The models inside a model's fields, in field order."""
    for name in type(node).__field_specs__:
        value = getattr(node, name)
        if isinstance(value, dx.Model):
            yield value
        elif isinstance(value, tuple):
            for item in value:
                if isinstance(item, dx.Model):
                    yield item


def _walk(node: dx.Model) -> Iterable[dx.Model]:
    """Every model inside a model, itself first, in field order."""
    pending = [node]
    while pending:
        current = pending.pop()
        yield current
        pending.extend(reversed(tuple(_children(current))))


def _position(node: dx.Model) -> tuple[int, int]:
    """The flat-program line and column a value or pattern node starts at.

    Parameters
    ----------
    node : dx.Model
        A value or pattern; every kind records its position.

    Returns
    -------
    tuple[int, int]
        Its line and column.
    """
    line = getattr(node, "line")
    column = getattr(node, "col")
    assert isinstance(line, int) and isinstance(column, int)
    return line, column


def _binder_name(binder: QiecBinder) -> str:
    """The name a static binder binds.

    Parameters
    ----------
    binder : QiecBinder
        A type, index, or effect binder.

    Returns
    -------
    str
        Its name.

    Raises
    ------
    TypeError
        If the binder is of a kind with no rule.
    """
    if isinstance(binder, QiecTypeBinder | QiecIndexBinder | QiecEffectBinder):
        return binder.name
    raise TypeError(f"no requirement rule for the binder {type(binder).__name__}")


def _binder_names(binders: Iterable[QiecBinder]) -> tuple[str, ...]:
    """The names a static telescope binds, in order.

    Parameters
    ----------
    binders : Iterable[QiecBinder]
        A telescope: type, index, and effect binders.

    Returns
    -------
    tuple[str, ...]
        Each binder's name.
    """
    return tuple(_binder_name(binder) for binder in binders)


def _solve(
    pattern: _Static, actual: _Static, binders: frozenset[str], solution: _Solution
) -> None:
    """Extend a solution so a declared type instantiates to an actual one.

    Nothing is learned when the two do not match: that mismatch is the
    checker's to report.

    Parameters
    ----------
    pattern : _Static
        A declared type or index, mentioning the binders.
    actual : _Static
        The type or index it is used at.
    binders : frozenset[str]
        The static binders being solved.
    solution : _Solution
        The binders solved so far, extended in place on a match.
    """
    if not binders:
        return
    trial = dict(solution)
    if _match(pattern, actual, binders, trial):
        solution.update(trial)


def _match(
    pattern: FieldValue,
    actual: FieldValue,
    binders: frozenset[str],
    solution: _Solution,
) -> bool:
    """Whether a declared type matches an actual one, solving binders on the way.

    A binder's occurrence (a type or index name it binds) matches any type
    or index, once per solution; everything else matches field by field,
    positions aside, so every type and index kind is matched by its
    structure.

    Parameters
    ----------
    pattern : FieldValue
        A declared type or index, or one of its fields, mentioning the
        binders.
    actual : FieldValue
        The type, index, or field it is used at.
    binders : frozenset[str]
        The static binders being solved.
    solution : _Solution
        The binders solved so far, extended in place.

    Returns
    -------
    bool
        Whether the two match under one solution.
    """
    if isinstance(pattern, QiecTypeName | QiecIndexName) and pattern.name in binders:
        if not isinstance(actual, QiecTypeExpr | QiecIndexExpr):
            return False
        solved = solution.get(pattern.name)
        if solved is None:
            solution[pattern.name] = actual
            return True
        return _match(solved, actual, frozenset(), solution)
    if isinstance(pattern, dx.Model):
        return type(actual) is type(pattern) and all(
            _match(getattr(pattern, name), getattr(actual, name), binders, solution)
            for name in type(pattern).__field_specs__
            if name not in _POSITIONS
        )
    if isinstance(pattern, tuple):
        return (
            isinstance(actual, tuple)
            and len(actual) == len(pattern)
            and all(
                _match(item, other, binders, solution)
                for item, other in zip(pattern, actual, strict=True)
            )
        )
    return pattern == actual


def _instantiate(
    declared: QiecTypeExpr, binders: frozenset[str], solution: _Solution
) -> QiecTypeExpr | None:
    """A declared type with its solved binders substituted.

    Parameters
    ----------
    declared : QiecTypeExpr
        A declared type, mentioning the binders.
    binders : frozenset[str]
        The static binders it may mention.
    solution : _Solution
        The binders solved so far.

    Returns
    -------
    QiecTypeExpr or None
        The instantiated type, or ``None`` when it mentions a binder the
        solution leaves unsolved, or the solution puts a binder's value
        where its kind cannot stand (the checker refuses that application).
    """
    if not binders:
        return declared
    found = _substitute(declared, binders, solution)
    return found if isinstance(found, QiecTypeExpr) else None


class _Unsolved(dx.Model):
    """The mark of a substitution that leaves a binder without a value."""


_UNSOLVED = _Unsolved()


def _substitute(
    declared: FieldValue, binders: frozenset[str], solution: _Solution
) -> FieldValue:
    """A declared type or index, or one of its fields, with its binders substituted.

    Every type and index kind is rebuilt field by field, so a binder's
    occurrence is replaced wherever it stands.

    Parameters
    ----------
    declared : FieldValue
        A declared type or index, or one of its fields, mentioning the
        binders.
    binders : frozenset[str]
        The static binders it may mention.
    solution : _Solution
        The binders solved so far.

    Returns
    -------
    FieldValue
        The instantiated value, or ``_UNSOLVED`` when it mentions a binder
        the solution leaves unsolved, or a solved binder stands where its
        value's kind cannot.
    """
    if isinstance(declared, QiecTypeName | QiecIndexName) and declared.name in binders:
        found = solution.get(declared.name)
        return _UNSOLVED if found is None else found
    if isinstance(declared, dx.Model):
        changes: dict[str, FieldValue] = {}
        for name in type(declared).__field_specs__:
            if name in _POSITIONS:
                continue
            field = getattr(declared, name)
            rebuilt = _substitute(field, binders, solution)
            if rebuilt is _UNSOLVED:
                return _UNSOLVED
            if rebuilt is not field:
                changes[name] = rebuilt
        if not changes:
            return declared
        try:
            return declared.with_(**changes)
        except dx.ValidationError:
            # A binder solved to an index where only a type stands (or the
            # reverse) does not instantiate; the checker refuses it.
            return _UNSOLVED
    if isinstance(declared, tuple):
        items = tuple(_substitute(item, binders, solution) for item in declared)
        if any(item is _UNSOLVED for item in items):
            return _UNSOLVED
        if all(item is old for item, old in zip(items, declared, strict=True)):
            return declared
        return items
    return declared


def _is_int(type_expr: QiecTypeExpr | None) -> bool:
    """Whether a type is ``Int``, wherever it is written.

    Parameters
    ----------
    type_expr : QiecTypeExpr | None
        A type, if known.

    Returns
    -------
    bool
        Whether it names ``Int``.
    """
    return isinstance(type_expr, QiecTypeName) and type_expr.name == "Int"


def _antiquotes(items: Iterable[NotationItem]) -> Iterator[NotationAntiquote]:
    """The splices of a quotation's token tree, in order.

    Parameters
    ----------
    items : Iterable[NotationItem]
        The token tree.

    Yields
    ------
    NotationAntiquote
        Each ``$x`` and ``$(e)``, groups entered.

    Raises
    ------
    TypeError
        If an item is of a kind with no rule.
    """
    for item in items:
        if isinstance(item, NotationAntiquote):
            yield item
        elif isinstance(item, NotationGroup):
            yield from _antiquotes(item.items)
        elif not isinstance(item, NotationAtom):
            raise TypeError(
                f"no requirement rule for the quotation item {type(item).__name__}"
            )


def _spliced(antiquote: NotationAntiquote) -> LetExprNode:
    """The host value a splice stands for: ``e`` for ``$(e)``, ``x`` for ``$x``.

    Parameters
    ----------
    antiquote : NotationAntiquote
        The splice.

    Returns
    -------
    LetExprNode
        The value it splices.
    """
    if antiquote.value is not None:
        return antiquote.value
    assert antiquote.name is not None
    return LetExprVar(name=antiquote.name, line=antiquote.line, col=antiquote.col)


class _Binding(dx.Model):
    """One binding of a local variable.

    Attributes
    ----------
    node : int
        The variable's class.
    type_expr : QiecTypeExpr | None
        Its type, where the declarations determine it.
    """

    node: int
    type_expr: QiecTypeExpr | None = None


class _Resumption(dx.Model):
    """What a handler clause's continuation takes and gives.

    Attributes
    ----------
    value : QiecTypeExpr | None
        The type of the value it resumes with: the operation's result.
    result : QiecTypeExpr | None
        The type it gives back: the handler's output.
    parameters : tuple[QiecTypeExpr, ...]
        The types of the handler's parameters.
    """

    value: QiecTypeExpr | None = None
    result: QiecTypeExpr | None = None
    parameters: tuple[QiecTypeExpr, ...] = ()


class _Parameter:
    """The constructors and families one parameter's uses are read through."""

    def __init__(self, parameter: ParameterModule, stated: DeductionSymbols) -> None:
        self.parameter = parameter
        self.symbols = {symbol.name: symbol for symbol in stated.symbols}
        self.sorts = {
            flat_name(parameter, ITEM_SORT): "item",
            **{
                flat_name(parameter, sort): abstract_sort(sort) for sort in stated.sorts
            },
        }
        self.types = {
            sort: QiecTypeName(name=family) for family, sort in self.sorts.items()
        }
        self.names = {flat_name(parameter, symbol): symbol for symbol in self.symbols}

    def sort(self, symbol: str) -> str:
        """The slot sort holding what a constructor builds."""
        result = self.symbols[symbol].result
        return "item" if result == ITEM_SORT else abstract_sort(result)


class _Declarations:
    """The declarations of the checking program local types are read from."""

    def __init__(self, roots: tuple[dx.Model, ...]) -> None:
        self.computations: dict[str, QiecComputationDecl] = {}
        self.constructors: dict[
            str, list[tuple[QiecFamilyDecl, QiecFamilyConstructor]]
        ] = {}
        self.effects: dict[str, QiecEffectDecl] = {}
        self.instances: dict[str, QiecEffectRef] = {}
        self.handlers: dict[str, QiecHandlerDecl] = {}
        for root in roots:
            for node in _walk(root):
                if isinstance(node, QiecComputationDecl):
                    self.computations.setdefault(node.name, node)
                elif isinstance(node, QiecFamilyDecl):
                    for constructor in node.constructors:
                        self.constructors.setdefault(constructor.name, []).append(
                            (node, constructor)
                        )
                elif isinstance(node, QiecEffectDecl):
                    self.effects.setdefault(node.name, node)
                elif isinstance(node, QiecEffectInstanceDecl):
                    self.instances.setdefault(node.name, node.effect)
                elif isinstance(node, QiecHandlerDecl):
                    self.handlers.setdefault(node.name, node)

    def constructor(
        self, name: str
    ) -> tuple[QiecFamilyDecl, QiecFamilyConstructor] | None:
        """The family constructor a name names, if it names exactly one.

        Parameters
        ----------
        name : str
            A flat constructor name.

        Returns
        -------
        tuple[QiecFamilyDecl, QiecFamilyConstructor] or None
            The family and the constructor, or ``None`` when no family or
            more than one declares it (the checker resolves an overloaded
            name by its expected type).
        """
        found = self.constructors.get(name, ())
        return found[0] if len(found) == 1 else None

    def operation(
        self, effect: QiecEffectRef | None, name: str
    ) -> tuple[QiecEffectDecl, QiecOperationDecl] | None:
        """The declaration of an operation of an effect.

        Parameters
        ----------
        effect : QiecEffectRef | None
            The effect, as an instance refers to it.
        name : str
            The operation.

        Returns
        -------
        tuple[QiecEffectDecl, QiecOperationDecl] or None
            The effect and operation declarations, or ``None`` when the
            checking program declares neither (a builtin effect).
        """
        if effect is None:
            return None
        declared = self.effects.get(effect.name)
        if declared is None:
            return None
        for operation in declared.operations:
            if operation.name == name:
                return declared, operation
        return None


class _Scan:
    """One pass over the checking program's declarations, in scope order."""

    def __init__(
        self,
        parameters: tuple[_Parameter, ...],
        declarations: _Declarations,
        locate: Locate,
    ) -> None:
        self.locate = locate
        self.declarations = declarations
        self.constructors: dict[str, tuple[_Parameter, str]] = {
            name: (parameter, symbol)
            for parameter in parameters
            for name, symbol in parameter.names.items()
        }
        self.families = {
            family: sort
            for parameter in parameters
            for family, sort in parameter.sorts.items()
        }
        self.classes = _Classes()
        self.slots: dict[tuple[ParameterModule, str, int], int] = {}
        self.signature_classes: dict[tuple[ParameterModule, str], int] = {}
        self.uses: dict[tuple[ParameterModule, str], tuple[int, SourceLocation]] = {}
        self.fixes: dict[tuple[ParameterModule, str, int], SourceLocation] = {}
        self.locals: dict[str, list[_Binding]] = {}
        self.instances: dict[str, list[QiecEffectRef]] = {}
        self.frames: list[list[tuple[Literal["value", "instance"], str]]] = []
        self.joining: dict[str, _Binding] | None = None
        self.resumptions: list[_Resumption] = []

    # ------------------------------------------------------------------
    # Scopes and bindings
    # ------------------------------------------------------------------

    @contextmanager
    def _scope(self) -> Iterator[None]:
        """Open a scope whose bindings end when it closes.

        Yields
        ------
        None
            Control, while the scope is open.
        """
        frame: list[tuple[Literal["value", "instance"], str]] = []
        self.frames.append(frame)
        try:
            yield
        finally:
            self.frames.pop()
            for namespace, name in reversed(frame):
                table = self.locals if namespace == "value" else self.instances
                stack = table[name]
                stack.pop()
                if not stack:
                    del table[name]

    def _bind(
        self,
        name: str,
        type_expr: QiecTypeExpr | None,
        line: int,
        column: int,
        source: LetExprNode | None = None,
    ) -> None:
        """Bind a local variable in the innermost scope.

        A variable bound to another variable (``let y = x``, or a pattern
        variable matching a scrutinee that is a variable) is the same
        value, so the two share a class. Inside an or-pattern's later
        alternatives a name the first one bound is the same variable, so
        it is checked against that binding rather than bound again.

        Parameters
        ----------
        name : str
            The variable.
        type_expr : QiecTypeExpr | None
            Its type, where the declarations determine it.
        line : int
            The flat-program line of its binding.
        column : int
            The flat-program column of its binding.
        source : LetExprNode | None
            The value it is bound to, where the binding names one.
        """
        aliased = self._local(source.name) if isinstance(source, LetExprVar) else None
        if self.joining is not None and name in self.joining:
            if type_expr is not None:
                self._expect(name, type_expr, line, column)
            binding = self.joining[name]
        else:
            binding = _Binding(node=self.classes.fresh(), type_expr=type_expr)
            self._fix(binding.node, type_expr, name, line, column)
            self.locals.setdefault(name, []).append(binding)
            self.frames[-1].append(("value", name))
        if aliased is not None:
            self.classes.union(
                binding.node, aliased.node, self.locate(line, column), f"{name!r}"
            )

    def _bind_instance(self, name: str, effect: QiecEffectRef) -> None:
        """Bind an effect instance in the innermost scope.

        Parameters
        ----------
        name : str
            The instance.
        effect : QiecEffectRef
            The effect it is an instance of.
        """
        self.instances.setdefault(name, []).append(effect)
        self.frames[-1].append(("instance", name))

    def _local(self, name: str) -> _Binding | None:
        """The innermost binding of a local variable, if one is in scope."""
        stack = self.locals.get(name)
        return stack[-1] if stack else None

    def _instance(self, name: str) -> QiecEffectRef | None:
        """The effect of an instance in scope or declared at the top level."""
        stack = self.instances.get(name)
        if stack:
            return stack[-1]
        return self.declarations.instances.get(name)

    def _fix(
        self,
        node: int,
        type_expr: QiecTypeExpr | None,
        name: str,
        line: int,
        column: int,
    ) -> None:
        """Fix a variable's class by a type the declarations give it.

        Parameters
        ----------
        node : int
            The variable's class.
        type_expr : QiecTypeExpr | None
            The type, if known.
        name : str
            The variable, as a conflict names it.
        line : int
            The flat-program line the type is given at.
        column : int
            The flat-program column the type is given at.
        """
        sort = self._sort_of(type_expr)
        if sort is not None:
            self.classes.fix(node, sort, self.locate(line, column), f"{name!r}")

    def _sort_of(self, type_expr: QiecTypeExpr | None) -> str | None:
        """The sort of a variable whose type is ``Int`` or a parameter's family."""
        if isinstance(type_expr, QiecTypeName):
            if type_expr.name == "Int":
                return "int"
            return self.families.get(type_expr.name)
        return None

    def _type_of(self, binding: _Binding) -> QiecTypeExpr | None:
        """A variable's type: as bound, or ``Int`` once its class is fixed so."""
        if binding.type_expr is not None:
            return binding.type_expr
        return _INT if self.classes.fixed_sort(binding.node) == "int" else None

    def _expect(
        self, name: str, expected: QiecTypeExpr, line: int, column: int
    ) -> None:
        """Check a local variable against the type a use expects of it.

        A variable of so far unknown type takes the expected type; one of
        known type is the checker's to compare. Either way an expected
        ``Int`` or item fixes the variable's class, so a variable used as
        both is refused at the second use.

        Parameters
        ----------
        name : str
            The variable.
        expected : QiecTypeExpr
            The type the use expects.
        line : int
            The flat-program line of the use.
        column : int
            The flat-program column of the use.
        """
        stack = self.locals[name]
        binding = stack[-1]
        if binding.type_expr is None:
            stack[-1] = binding.with_(type_expr=expected)
        self._fix(binding.node, expected, name, line, column)

    # ------------------------------------------------------------------
    # Declarations
    # ------------------------------------------------------------------

    def statement(self, root: dx.Model) -> None:
        """Read the uses of one statement of the checking program.

        A declaration carrying QIEC code is read in scope order; any other
        statement is walked, and the values, patterns, and computations
        inside it are read in an empty scope.

        Parameters
        ----------
        root : dx.Model
            The statement.
        """
        pending = [root]
        while pending:
            node = pending.pop()
            if isinstance(
                node,
                QiecComputationDecl
                | QiecHandlerDecl
                | QiecDistributionDecl
                | QiecBijectorDecl,
            ):
                with self._scope():
                    self._declaration(node)
            elif isinstance(node, LetExprNode):
                with self._scope():
                    self._value(node, None)
            elif isinstance(node, QiecPattern):
                with self._scope():
                    self._pattern(node, None)
            elif isinstance(node, QiecComputation):
                with self._scope():
                    self._computation(node, None)
            else:
                pending.extend(reversed(tuple(_children(node))))

    def _parameters(self, parameters: Iterable[QiecValueParameter]) -> None:
        """Bind value parameters at their declared types."""
        for parameter in parameters:
            self._bind(
                parameter.name, parameter.type_expr, parameter.line, parameter.col
            )

    def _declaration(
        self,
        node: QiecComputationDecl
        | QiecHandlerDecl
        | QiecDistributionDecl
        | QiecBijectorDecl,
    ) -> None:
        """Read a declaration carrying QIEC code, in the current scope.

        Parameters
        ----------
        node : QiecComputationDecl | QiecHandlerDecl | QiecDistributionDecl | QiecBijectorDecl
            The declaration.
        """
        if isinstance(node, QiecComputationDecl):
            self._parameters(node.parameters)
            self._computation(node.body, node.result_type)
            for local in node.locals:
                with self._scope():
                    self._declaration(local)
            return
        if isinstance(node, QiecHandlerDecl):
            self._parameters(node.parameters)
            for clause in node.clauses:
                with self._scope():
                    self._clause(node, clause)
            return
        self._parameters(node.parameters)
        for member in node.members:
            with self._scope():
                self._declaration(member)

    def _clause(self, handler: QiecHandlerDecl, clause: QiecHandlerClause) -> None:
        """Read one handler clause, binding what it binds.

        Parameters
        ----------
        handler : QiecHandlerDecl
            The handler.
        clause : QiecHandlerClause
            One of its clauses.

        Raises
        ------
        TypeError
            If the clause is of a kind with no rule.
        """
        if isinstance(clause, QiecHandlerReturnClause):
            binder = clause.binder
            self._bind(
                binder.name,
                binder.type_expr or handler.input_type,
                binder.line,
                binder.col,
            )
            self._computation(clause.body, handler.output_type)
            return
        if not isinstance(clause, QiecHandlerOperationClause):
            raise TypeError(
                f"no requirement rule for the handler clause {type(clause).__name__}"
            )
        found = self.declarations.operation(handler.effect, clause.operation)
        arguments: tuple[QiecTypeExpr | None, ...] = ()
        value: QiecTypeExpr | None = None
        if found is not None:
            effect, operation = found
            binders = frozenset(
                (*_binder_names(effect.binders), *_binder_names(operation.binders))
            )
            solution = self._telescope(effect.binders, handler.effect.arguments)
            # The clause names the operation's own binders, which stay rigid.
            solution.update(
                {
                    _binder_name(declared): QiecTypeName(name=_binder_name(named))
                    for declared, named in zip(
                        operation.binders, clause.binders, strict=False
                    )
                }
            )
            arguments = tuple(
                _instantiate(argument, binders, solution)
                for argument in operation.arguments
            )
            value = _instantiate(operation.result, binders, solution)
        for position, binder in enumerate(clause.parameters):
            declared = arguments[position] if position < len(arguments) else None
            self._bind(
                binder.name, binder.type_expr or declared, binder.line, binder.col
            )
        self.resumptions.append(
            _Resumption(
                value=value,
                result=handler.output_type,
                parameters=tuple(
                    parameter.type_expr for parameter in handler.parameters
                ),
            )
        )
        try:
            if clause.body is not None:
                self._computation(clause.body, handler.output_type)
        finally:
            self.resumptions.pop()

    def _telescope(
        self,
        binders: tuple[QiecBinder, ...],
        statics: tuple[QiecStaticArgument, ...] | tuple[_Static, ...],
    ) -> _Solution:
        """The solution explicit static arguments give a telescope.

        Parameters
        ----------
        binders : tuple[QiecBinder, ...]
            The telescope.
        statics : tuple[QiecStaticArgument, ...] | tuple[_Static, ...]
            The explicit static arguments, in telescope order.

        Returns
        -------
        _Solution
            Each binder solved to its argument, or nothing when the counts
            differ (the checker refuses the application).
        """
        if len(statics) != len(binders):
            return {}
        return {
            _binder_name(binder): static
            for binder, static in zip(binders, statics, strict=True)
        }

    # ------------------------------------------------------------------
    # Applications
    # ------------------------------------------------------------------

    def _apply(
        self,
        binders: frozenset[str],
        solution: _Solution,
        pairs: Iterable[tuple[LetExprNode, QiecTypeExpr | None]],
        result: QiecTypeExpr | None,
        expected: QiecTypeExpr | None,
    ) -> QiecTypeExpr | None:
        """Type an application of a declaration to arguments.

        The expected result solves binders first, then each argument in
        order is checked against its declared type as instantiated so far,
        and its own type solves the binders it mentions.

        Parameters
        ----------
        binders : frozenset[str]
            The declaration's static binders.
        solution : _Solution
            The binders explicit static arguments solve.
        pairs : Iterable[tuple[LetExprNode, QiecTypeExpr | None]]
            Each argument with its declared type, if declared.
        result : QiecTypeExpr | None
            The declared result type, if declared.
        expected : QiecTypeExpr | None
            The type the use expects of the application.

        Returns
        -------
        QiecTypeExpr or None
            The application's type, where the declarations determine it.
        """
        if result is not None and expected is not None:
            _solve(result, expected, binders, solution)
        for argument, declared in pairs:
            wanted = (
                None if declared is None else _instantiate(declared, binders, solution)
            )
            actual = self._value(argument, wanted)
            if declared is not None and actual is not None:
                _solve(declared, actual, binders, solution)
        return None if result is None else _instantiate(result, binders, solution)

    def _call(
        self,
        callee: str,
        statics: tuple[QiecStaticArgument, ...],
        arguments: tuple[LetExprNode, ...],
        names: tuple[str, ...],
        expected: QiecTypeExpr | None,
    ) -> QiecTypeExpr | None:
        """Type a call of a named computation or of a local function.

        Parameters
        ----------
        callee : str
            The callee's flat name.
        statics : tuple[QiecStaticArgument, ...]
            Explicit static arguments.
        arguments : tuple[LetExprNode, ...]
            The value arguments.
        names : tuple[str, ...]
            Their parameter names, or empty for a positional call; an
            empty name marks a positional argument.
        expected : QiecTypeExpr | None
            The type the use expects of the call.

        Returns
        -------
        QiecTypeExpr or None
            The call's type, where the declarations determine it: a callee
            the checking program does not declare (a builtin) has none.
        """
        local = self._local(callee)
        if local is not None:
            function = self._type_of(local)
            for argument in arguments:
                if isinstance(function, QiecFunctionType):
                    self._value(argument, function.parameter)
                    function = function.result
                else:
                    self._value(argument, None)
                    function = None
            return function
        declaration = self.declarations.computations.get(callee)
        if declaration is None:
            for argument in arguments:
                self._value(argument, None)
            return None
        by_name = {parameter.name: parameter for parameter in declaration.parameters}
        positional = iter(declaration.parameters)
        pairs: list[tuple[LetExprNode, QiecTypeExpr | None]] = []
        for position, argument in enumerate(arguments):
            name = names[position] if position < len(names) else ""
            parameter = by_name.get(name) if name else next(positional, None)
            pairs.append((argument, None if parameter is None else parameter.type_expr))
        return self._apply(
            frozenset(_binder_names(declaration.binders)),
            self._telescope(declaration.binders, statics) if statics else {},
            pairs,
            declaration.result_type,
            expected,
        )

    def _construct(
        self,
        name: str,
        statics: tuple[QiecStaticArgument, ...],
        fields: tuple[LetExprNode, ...],
        expected: QiecTypeExpr | None,
    ) -> QiecTypeExpr | None:
        """Type a family constructor applied to fields.

        Parameters
        ----------
        name : str
            The constructor's flat name.
        statics : tuple[QiecStaticArgument, ...]
            Explicit static arguments: the family's parameters, then the
            constructor's own telescope.
        fields : tuple[LetExprNode, ...]
            The fields.
        expected : QiecTypeExpr | None
            The type the use expects of the value.

        Returns
        -------
        QiecTypeExpr or None
            The value's type, where the declarations determine it.
        """
        found = self.declarations.constructor(name)
        if found is None:
            for value in fields:
                self._value(value, None)
            return None
        family, constructor = found
        telescope = (*family.parameters, *constructor.binders)
        binders = frozenset((*_binder_names(telescope), *_binder_names(family.indices)))
        declared = (*constructor.arguments, *((None,) * len(fields)))
        return self._apply(
            binders,
            self._telescope(telescope, statics) if statics else {},
            zip(fields, declared[: len(fields)], strict=True),
            constructor.result,
            expected,
        )

    def _perform(
        self, request: QiecPerformComputation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        """Type an operation request.

        Parameters
        ----------
        request : QiecPerformComputation
            The request.
        expected : QiecTypeExpr | None
            The type the use expects of its result.

        Returns
        -------
        QiecTypeExpr or None
            The operation's result type, where the declarations determine it.
        """
        effect = self._instance(request.request.instance)
        found = self.declarations.operation(effect, request.request.operation)
        if found is None or effect is None:
            for argument in request.request.arguments:
                self._value(argument, None)
            return None
        declared, operation = found
        solution = self._telescope(declared.binders, effect.arguments)
        if request.request.static_arguments:
            solution.update(
                self._telescope(operation.binders, request.request.static_arguments)
            )
        arguments = (*operation.arguments, *((None,) * len(request.request.arguments)))
        return self._apply(
            frozenset(
                (*_binder_names(declared.binders), *_binder_names(operation.binders))
            ),
            solution,
            zip(
                request.request.arguments,
                arguments[: len(request.request.arguments)],
                strict=True,
            ),
            operation.result,
            expected,
        )

    # ------------------------------------------------------------------
    # Uses of a parameter's constructors
    # ------------------------------------------------------------------

    def _slot_type(self, parameter: _Parameter, slot: int) -> QiecTypeExpr | None:
        """The type a slot holds once its sort is fixed."""
        sort = self.classes.fixed_sort(slot)
        if sort == "int":
            return _INT
        return None if sort is None else parameter.types.get(sort)

    def _atom_value(
        self,
        found: tuple[_Parameter, str],
        node: LetExprNode,
        arguments: tuple[LetExprNode, ...],
    ) -> QiecTypeExpr:
        """Read a constructor of a parameter's items applied to values.

        Parameters
        ----------
        found : tuple[_Parameter, str]
            The parameter and the constructor's atom.
        node : LetExprNode
            The application.
        arguments : tuple[LetExprNode, ...]
            The values in its slots.

        Returns
        -------
        QiecTypeExpr
            The family of the sort the constructor builds.
        """
        parameter, symbol = found
        core = self._arity(parameter, symbol, len(arguments), *_position(node))
        for position, argument in enumerate(arguments):
            if core is not None and position >= len(core):
                # The checker refuses the extra slot; its value is still read.
                self._value(argument, None)
                continue
            slot = self._slot(parameter, symbol, position, core)
            actual = self._value(argument, self._slot_type(parameter, slot))
            sort = self._value_sort(parameter, actual)
            variable = (
                self._local(argument.name) if isinstance(argument, LetExprVar) else None
            )
            self._relate(
                parameter,
                symbol,
                position,
                slot,
                argument,
                sort,
                None if variable is None else variable.node,
            )
        return parameter.types[parameter.sort(symbol)]

    def _atom_pattern(
        self,
        found: tuple[_Parameter, str],
        node: QiecPattern,
        arguments: tuple[QiecPattern, ...],
    ) -> None:
        """Read a constructor of a parameter's items matched by patterns.

        Parameters
        ----------
        found : tuple[_Parameter, str]
            The parameter and the constructor's atom.
        node : QiecPattern
            The constructor pattern.
        arguments : tuple[QiecPattern, ...]
            The patterns of its slots.
        """
        parameter, symbol = found
        core = self._arity(parameter, symbol, len(arguments), *_position(node))
        for position, argument in enumerate(arguments):
            if core is not None and position >= len(core):
                self._pattern(argument, None)
                continue
            slot = self._slot(parameter, symbol, position, core)
            self._pattern(argument, self._slot_type(parameter, slot))
            bound = self._pattern_variable(argument)
            self._relate(
                parameter,
                symbol,
                position,
                slot,
                argument,
                self._pattern_sort(parameter, argument),
                None if bound is None else bound.node,
            )

    def _arity(
        self, parameter: _Parameter, symbol: str, arity: int, line: int, column: int
    ) -> tuple[str, ...] | None:
        """Record or check the arity a use gives an open atom.

        Parameters
        ----------
        parameter : _Parameter
            The parameter.
        symbol : str
            The atom.
        arity : int
            The number of slots the use fills.
        line : int
            The flat-program line of the use.
        column : int
            The flat-program column of the use.

        Returns
        -------
        tuple[str, ...] or None
            The slot sorts the signature fixes, or ``None`` for an open atom.

        Raises
        ------
        ModuleError
            With code ``module-abstraction`` when the use gives an open
            atom another arity than an earlier one.
        """
        stated = parameter.symbols[symbol]
        if not stated.open:
            return stated.sorts
        where = self.locate(line, column)
        key = (parameter.parameter, symbol)
        first = self.uses.setdefault(key, (arity, where))
        if first[0] != arity:
            raise module_error(
                "module-abstraction",
                f"generic code applies {parameter.parameter.name}.{symbol} to "
                f"{arity} argument(s) here and to {first[0]} at "
                f"{first[1].render()}; its signature leaves the arity open, and "
                "one generic computation fixes it once",
                where,
                related=(first[1],),
            )
        return None

    def _slot(
        self,
        parameter: _Parameter,
        symbol: str,
        position: int,
        core: tuple[str, ...] | None,
    ) -> int:
        """The class of one slot of a constructor."""
        key = (parameter.parameter, symbol, position)
        found = self.slots.get(key)
        if found is not None:
            return found
        slot = self.classes.fresh()
        self.slots[key] = slot
        if core is None:
            return slot
        sort = core[position]
        if is_fixed_sort(sort):
            # The signature fixes it; a use against it is the checker's to
            # report, at the use.
            self.classes.fixed[slot] = (sort, None)
            return slot
        named = self.signature_classes.get((parameter.parameter, sort))
        if named is None:
            self.signature_classes[(parameter.parameter, sort)] = slot
            self.classes.signature[slot] = sort
        else:
            self.classes.parent[slot] = self.classes.find(named)
        return slot

    def _relate(
        self,
        parameter: _Parameter,
        symbol: str,
        position: int,
        slot: int,
        argument: LetExprNode | QiecPattern,
        sort: str | None,
        variable: int | None,
    ) -> None:
        """Relate a slot to what a use puts in it.

        Parameters
        ----------
        parameter : _Parameter
            The parameter.
        symbol : str
            The atom.
        position : int
            The slot's position.
        slot : int
            The slot's class.
        argument : LetExprNode | QiecPattern
            The value or pattern in the slot.
        sort : str | None
            The sort its type fixes, if it fixes one.
        variable : int | None
            The class of the variable it is, if it is one.
        """
        where = self.locate(*_position(argument))
        what = f"slot {position + 1} of {parameter.parameter.name}.{symbol}"
        if sort is not None:
            self.classes.fix(slot, sort, where, what)
            self.fixes.setdefault((parameter.parameter, symbol, position), where)
            return
        if variable is not None:
            self.classes.union(slot, variable, where, what)

    def _value_sort(
        self, parameter: _Parameter, actual: QiecTypeExpr | None
    ) -> str | None:
        """The sort of a slot whose value is an ``Int`` or of a parameter's family."""
        if isinstance(actual, QiecTypeName):
            if actual.name == "Int":
                return "int"
            return parameter.sorts.get(actual.name)
        return None

    def _pattern_sort(self, parameter: _Parameter, argument: QiecPattern) -> str | None:
        """The sort of a slot whose pattern fixes it, if it does."""
        if isinstance(argument, QiecAsPattern):
            return self._pattern_sort(parameter, argument.pattern)
        if isinstance(argument, QiecConstructorPattern | QiecNamePattern):
            name = (
                argument.constructor
                if isinstance(argument, QiecConstructorPattern)
                else argument.name
            )
            found = self.constructors.get(name)
            if found is not None:
                owner, symbol = found
                return parameter.sort(symbol) if owner is parameter else None
            if isinstance(argument, QiecNamePattern):
                bound = self._local(name)
                if bound is not None:
                    return self._value_sort(parameter, self._type_of(bound))
            return None
        if (
            isinstance(argument, QiecLiteralPattern)
            and isinstance(argument.value, LetExprLiteral)
            and argument.value.integral
        ):
            return "int"
        return None

    def _pattern_variable(self, argument: QiecPattern) -> _Binding | None:
        """The binding of the variable a pattern binds whole, if it binds one."""
        if isinstance(argument, QiecAsPattern):
            return self._local(argument.name)
        if (
            isinstance(argument, QiecNamePattern)
            and argument.name not in self.constructors
            and argument.name not in self.declarations.constructors
        ):
            return self._local(argument.name)
        return None

    # ------------------------------------------------------------------
    # Values
    # ------------------------------------------------------------------

    @singledispatchmethod
    def _value(
        self, node: LetExprNode, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        """Read a value, returning its type where the declarations determine it.

        Parameters
        ----------
        node : LetExprNode
            The value.
        expected : QiecTypeExpr | None
            The type its use expects, if the declarations determine it.

        Returns
        -------
        QiecTypeExpr or None
            Its type, or ``None`` where the declarations leave it open.

        Raises
        ------
        TypeError
            If the value is of a kind with no rule.
        """
        raise TypeError(f"no requirement rule for the value {type(node).__name__}")

    @_value.register
    def _(self, node: LetExprVar, expected: QiecTypeExpr | None) -> QiecTypeExpr | None:
        binding = self._local(node.name)
        if binding is not None:
            if expected is not None:
                self._expect(node.name, expected, node.line, node.col)
                binding = self.locals[node.name][-1]
            return self._type_of(binding)
        found = self.constructors.get(node.name)
        if found is not None:
            return self._atom_value(found, node, ())
        if node.name in self.declarations.constructors:
            return self._construct(node.name, (), (), expected)
        # A global value or a computation named as a value: its type is
        # the checker's to read.
        return None

    @_value.register
    def _(
        self, node: LetExprCall, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        found = self.constructors.get(node.func)
        if found is not None and self._local(node.func) is None:
            return self._atom_value(found, node, node.args)
        if (
            self._local(node.func) is None
            and node.func in self.declarations.constructors
        ):
            return self._construct(node.func, (), node.args, expected)
        return self._call(node.func, (), node.args, node.arg_names, expected)

    @_value.register
    def _(
        self, node: QiecConstructorValue, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        found = self.constructors.get(node.constructor)
        if found is not None:
            return self._atom_value(found, node, node.fields)
        return self._construct(
            node.constructor, node.static_arguments, node.fields, expected
        )

    @_value.register
    def _(
        self, node: QiecAnnotatedValue, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        self._value(node.value, node.type_expr)
        return node.type_expr

    @_value.register
    def _(
        self, node: LetExprTuple, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        wanted: tuple[QiecTypeExpr | None, ...] = (
            expected.components
            if isinstance(expected, QiecProductType)
            and len(expected.components) == len(node.items)
            else (None,) * len(node.items)
        )
        components: list[QiecTypeExpr] = []
        for item, component in zip(node.items, wanted, strict=True):
            actual = self._value(item, component)
            if actual is not None:
                components.append(actual)
        if len(components) != len(node.items):
            return None
        return QiecProductType(components=tuple(components))

    @_value.register
    def _(
        self, node: LetExprLiteral, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        return _INT if node.integral else _REAL

    @_value.register
    def _(
        self, node: LetExprBool, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        return _BOOL

    @_value.register
    def _(
        self, node: LetExprString, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        return _STRING

    @_value.register
    def _(
        self, node: LetExprUnit, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        return _UNIT

    @_value.register
    def _(
        self, node: LetExprImaginary, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        return _COMPLEX

    @_value.register
    def _(
        self, node: LetExprBinOp, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        left = self._value(node.left, None)
        right = self._value(node.right, None)
        if node.op in _BOOLEAN_OPERATORS:
            return _BOOL
        if node.op in _INTEGER_OPERATORS and _is_int(left) and _is_int(right):
            return _INT
        # Promotion and broadcasting decide the rest, which no slot reads.
        return None

    @_value.register
    def _(
        self, node: LetExprUnaryOp, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        operand = self._value(node.operand, None)
        if node.op == "not":
            return _BOOL
        return _INT if _is_int(operand) else None

    @_value.register
    def _(
        self, node: LetExprIndex, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        self._value(node.array, None)
        for index in node.indices:
            self._value(index, None)
        # An element's type is the tensor's, which no declaration states.
        return None

    @_value.register
    def _(
        self, node: LetExprList, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        for item in node.items:
            self._value(item, None)
        return None

    @_value.register
    def _(
        self, node: LetExprLambda, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        function = expected if isinstance(expected, QiecFunctionType) else None
        with self._scope():
            self._bind(
                node.param,
                None if function is None else function.parameter,
                node.line,
                node.col,
            )
            self._value(node.body, None if function is None else function.result)
        return function

    @_value.register
    def _(
        self, node: LetExprFactor, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        with self._scope():
            for binder in node.binders:
                self._bind(binder.var, None, binder.line, binder.col)
            if node.body is not None:
                self._value(node.body, None)
            for case in node.cases:
                self._value(case.value, None)
        return None

    @_value.register
    def _(
        self, node: LetExprMethodCall, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        self._value(node.receiver, None)
        for argument in node.args:
            self._value(argument, None)
        # A method dispatches on its receiver's runtime type.
        return None

    @_value.register
    def _(
        self, node: LetExprRecord, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        if node.base is not None:
            self._value(node.base, None)
        for field in node.fields:
            self._value(field.value, None)
        return None

    @_value.register
    def _(
        self, node: LetExprProjection, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        self._value(node.record, None)
        return None

    @_value.register
    def _(
        self, node: LetExprInjection, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        if node.payload is not None:
            self._value(node.payload, None)
        return None

    @_value.register
    def _(
        self, node: LetExprCaseValue, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        for branch in node.branches:
            with self._scope():
                if branch.binder is not None:
                    self._bind(branch.binder, None, branch.line, branch.col)
                self._value(branch.body, None)
        return None

    @_value.register
    def _(
        self, node: LetExprTabulation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        with self._scope():
            for binder in node.binders:
                self._bind(binder.name, binder.axis, binder.line, binder.col)
            self._value(node.body, None)
        return None

    @_value.register
    def _(
        self, node: LetExprReduction, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        with self._scope():
            for binder in node.binders:
                self._bind(binder.name, binder.axis, binder.line, binder.col)
            self._value(node.body, None)
        return None

    @_value.register
    def _(
        self, node: LetExprHole, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        return node.type_expr

    @_value.register
    def _(
        self, node: QiecQuotation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        for antiquote in _antiquotes(node.items):
            self._value(_spliced(antiquote), None)
        # The checker elaborates the quotation at the type its context
        # expects; a splice's sort is the notation's to fix.
        return None

    # ------------------------------------------------------------------
    # Patterns
    # ------------------------------------------------------------------

    @singledispatchmethod
    def _pattern(
        self,
        node: QiecPattern,
        scrutinee: QiecTypeExpr | None,
        source: LetExprNode | None = None,
    ) -> None:
        """Read a pattern, binding its variables in the innermost scope.

        Parameters
        ----------
        node : QiecPattern
            The pattern.
        scrutinee : QiecTypeExpr | None
            The type of the value it matches, if the declarations
            determine it.
        source : LetExprNode | None
            The value it matches, where the code names one.

        Raises
        ------
        TypeError
            If the pattern is of a kind with no rule.
        """
        raise TypeError(f"no requirement rule for the pattern {type(node).__name__}")

    @_pattern.register
    def _(
        self,
        node: QiecWildcardPattern,
        scrutinee: QiecTypeExpr | None,
        source: LetExprNode | None = None,
    ) -> None:
        return

    @_pattern.register
    def _(
        self,
        node: QiecNamePattern,
        scrutinee: QiecTypeExpr | None,
        source: LetExprNode | None = None,
    ) -> None:
        found = self.constructors.get(node.name)
        if found is not None:
            self._atom_pattern(found, node, ())
            return
        if node.name in self.declarations.constructors:
            return
        self._bind(node.name, node.type_expr or scrutinee, node.line, node.col, source)

    @_pattern.register
    def _(
        self,
        node: QiecConstructorPattern,
        scrutinee: QiecTypeExpr | None,
        source: LetExprNode | None = None,
    ) -> None:
        found = self.constructors.get(node.constructor)
        if found is not None:
            self._atom_pattern(found, node, node.arguments)
            return
        declared = self.declarations.constructor(node.constructor)
        if declared is None:
            for argument in node.arguments:
                self._pattern(argument, None)
            return
        family, constructor = declared
        binders = frozenset(
            (
                *_binder_names(family.parameters),
                *_binder_names(family.indices),
                *_binder_names(constructor.binders),
            )
        )
        solution: _Solution = {}
        if scrutinee is not None:
            _solve(constructor.result, scrutinee, binders, solution)
        # The constructor's own binders are rigid in the branch, so a
        # field mentioning one has no type the declarations name.
        fields = (*constructor.arguments, *((None,) * len(node.arguments)))
        for argument, field in zip(
            node.arguments, fields[: len(node.arguments)], strict=True
        ):
            self._pattern(
                argument,
                None if field is None else _instantiate(field, binders, solution),
            )

    @_pattern.register
    def _(
        self,
        node: QiecBinderPattern,
        scrutinee: QiecTypeExpr | None,
        source: LetExprNode | None = None,
    ) -> None:
        for name in node.binders:
            self._bind(name, None, node.line, node.col)
        self._pattern(node.body, scrutinee, source)

    @_pattern.register
    def _(
        self,
        node: QiecLiteralPattern,
        scrutinee: QiecTypeExpr | None,
        source: LetExprNode | None = None,
    ) -> None:
        self._value(node.value, scrutinee)

    @_pattern.register
    def _(
        self,
        node: QiecTuplePattern,
        scrutinee: QiecTypeExpr | None,
        source: LetExprNode | None = None,
    ) -> None:
        components: tuple[QiecTypeExpr | None, ...] = (
            scrutinee.components
            if isinstance(scrutinee, QiecProductType)
            and len(scrutinee.components) == len(node.items)
            else (None,) * len(node.items)
        )
        sources: tuple[LetExprNode | None, ...] = (
            source.items
            if isinstance(source, LetExprTuple) and len(source.items) == len(node.items)
            else (None,) * len(node.items)
        )
        for item, component, value in zip(node.items, components, sources, strict=True):
            self._pattern(item, component, value)

    @_pattern.register
    def _(
        self,
        node: QiecRecordPattern,
        scrutinee: QiecTypeExpr | None,
        source: LetExprNode | None = None,
    ) -> None:
        for field in node.fields:
            if field.pattern is None:
                self._bind(field.label, None, field.line, field.col)
            else:
                self._pattern(field.pattern, None)

    @_pattern.register
    def _(
        self,
        node: QiecOrPattern,
        scrutinee: QiecTypeExpr | None,
        source: LetExprNode | None = None,
    ) -> None:
        if not node.alternatives:
            return
        frame = self.frames[-1]
        start = len(frame)
        self._pattern(node.alternatives[0], scrutinee, source)
        joined = dict(self.joining or {})
        for namespace, name in frame[start:]:
            if namespace == "value":
                joined[name] = self.locals[name][-1]
        enclosing = self.joining
        self.joining = joined
        try:
            for alternative in node.alternatives[1:]:
                self._pattern(alternative, scrutinee, source)
        finally:
            self.joining = enclosing

    @_pattern.register
    def _(
        self,
        node: QiecQuotationPattern,
        scrutinee: QiecTypeExpr | None,
        source: LetExprNode | None = None,
    ) -> None:
        for antiquote in _antiquotes(node.items):
            if antiquote.name is not None:
                self._bind(antiquote.name, None, antiquote.line, antiquote.col)
            else:
                self._value(_spliced(antiquote), None)

    @_pattern.register
    def _(
        self,
        node: QiecAsPattern,
        scrutinee: QiecTypeExpr | None,
        source: LetExprNode | None = None,
    ) -> None:
        self._pattern(node.pattern, scrutinee, source)
        self._bind(node.name, scrutinee, node.line, node.col, source)

    # ------------------------------------------------------------------
    # Computations
    # ------------------------------------------------------------------

    @singledispatchmethod
    def _computation(
        self, node: QiecComputation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        """Read a computation, returning its result type where determined.

        Parameters
        ----------
        node : QiecComputation
            The computation.
        expected : QiecTypeExpr | None
            The result type its context expects, if the declarations
            determine it.

        Returns
        -------
        QiecTypeExpr or None
            Its result type, or ``None`` where the declarations leave it
            open.

        Raises
        ------
        TypeError
            If the computation is of a kind with no rule.
        """
        raise TypeError(
            f"no requirement rule for the computation {type(node).__name__}"
        )

    @_computation.register
    def _(
        self, node: QiecReturnComputation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        actual = self._value(node.value, expected)
        return expected or actual

    @_computation.register
    def _(
        self, node: QiecBindComputation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        binder = node.binder
        first = self._computation(node.first, binder.type_expr)
        with self._scope():
            self._bind(binder.name, binder.type_expr or first, binder.line, binder.col)
            return self._computation(node.then, expected)

    @_computation.register
    def _(
        self, node: QiecSequenceComputation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        self._computation(node.first, None)
        return self._computation(node.then, expected)

    @_computation.register
    def _(
        self, node: QiecPureBinding, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        binder = node.binder
        actual = self._value(node.value, binder.type_expr)
        with self._scope():
            self._bind(
                binder.name,
                binder.type_expr or actual,
                binder.line,
                binder.col,
                node.value,
            )
            return self._computation(node.then, expected)

    @_computation.register
    def _(
        self, node: QiecPatternBinding, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        actual = self._value(node.value, None)
        with self._scope():
            self._pattern(node.pattern, actual, node.value)
            return self._computation(node.then, expected)

    @_computation.register
    def _(
        self, node: QiecPatternBind, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        actual = self._computation(node.first, None)
        with self._scope():
            self._pattern(node.pattern, actual)
            return self._computation(node.then, expected)

    @_computation.register
    def _(
        self, node: QiecCaseComputation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        scrutinee = self._value(node.scrutinee, None)
        wanted = expected if node.motive is None else node.motive.result_type
        found: QiecTypeExpr | None = None
        for branch in node.branches:
            with self._scope():
                self._pattern(branch.pattern, scrutinee, node.scrutinee)
                if branch.guard is not None:
                    self._value(branch.guard, _BOOL)
                actual = self._computation(branch.body, wanted)
            found = found or actual
        return wanted or found

    @_computation.register
    def _(
        self, node: QiecIfComputation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        self._value(node.condition, _BOOL)
        then = self._computation(node.then, expected)
        otherwise = self._computation(node.otherwise, expected)
        return expected or then or otherwise

    @_computation.register
    def _(
        self, node: QiecCallComputation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        return self._call(
            node.callee, node.static_arguments, node.arguments, (), expected
        )

    @_computation.register
    def _(
        self, node: QiecPerformComputation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        return self._perform(node, expected)

    @_computation.register
    def _(
        self, node: QiecHandleComputation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        handler = self.declarations.handlers.get(node.handler.name)
        if handler is None:
            for value in node.handler.values:
                self._value(value, None)
            with self._scope():
                self._computation(node.body, None)
            return None
        binders = frozenset(_binder_names(handler.binders))
        solution = (
            self._telescope(handler.binders, node.handler.static_arguments)
            if node.handler.static_arguments
            else {}
        )
        for value, parameter in zip(
            node.handler.values, handler.parameters, strict=False
        ):
            wanted = _instantiate(parameter.type_expr, binders, solution)
            actual = self._value(value, wanted)
            if actual is not None:
                _solve(parameter.type_expr, actual, binders, solution)
        for value in node.handler.values[len(handler.parameters) :]:
            self._value(value, None)
        rebuilt = _substitute(handler.effect, binders, solution)
        # An effect argument left unsolved leaves the operations' types open.
        effect = (
            rebuilt
            if isinstance(rebuilt, QiecEffectRef)
            else handler.effect.with_(arguments=())
        )
        with self._scope():
            self._bind_instance(node.instance, effect)
            body = self._computation(
                node.body, _instantiate(handler.input_type, binders, solution)
            )
        if body is not None:
            _solve(handler.input_type, body, binders, solution)
        return _instantiate(handler.output_type, binders, solution)

    @_computation.register
    def _(
        self, node: QiecResumeComputation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        resumption = self.resumptions[-1] if self.resumptions else _Resumption()
        if node.value is not None:
            self._value(node.value, resumption.value)
        parameters = (
            *resumption.parameters,
            *((None,) * len(node.parameters)),
        )
        for value, declared in zip(
            node.parameters, parameters[: len(node.parameters)], strict=True
        ):
            self._value(value, declared)
        return resumption.result

    @_computation.register
    def _(
        self, node: QiecWeightedTotal, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        resumption = self.resumptions[-1] if self.resumptions else _Resumption()
        for response in node.responses:
            self._value(response, resumption.value)
        return resumption.result

    @_computation.register
    def _(
        self, node: QiecInstanceComputation, expected: QiecTypeExpr | None
    ) -> QiecTypeExpr | None:
        with self._scope():
            self._bind_instance(node.name, node.effect)
            return self._computation(node.body, expected)

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def requirements(
        self,
    ) -> dict[ParameterModule, dict[str, DeductionRequirement]]:
        """Each parameter's requirements on its open atoms.

        Returns
        -------
        dict[ParameterModule, dict[str, DeductionRequirement]]
            Per parameter, the requirement on each open atom its uses name.
        """
        labels: dict[ParameterModule, dict[int, str]] = {}
        out: dict[ParameterModule, dict[str, DeductionRequirement]] = {}
        for (parameter, symbol), (arity, where) in self.uses.items():
            own = labels.setdefault(parameter, {})
            sorts: list[str] = []
            fixes: list[SourceLocation] = []
            for position in range(arity):
                sorts.append(
                    self.classes.sort(self.slots[(parameter, symbol, position)], own)
                )
                fixes.append(self.fixes.get((parameter, symbol, position), where))
            out.setdefault(parameter, {})[symbol] = DeductionRequirement(
                atom=symbol, sorts=tuple(sorts), use=where, fixes=tuple(fixes)
            )
        return out


def _registered(rule: str, base: type[dx.Model]) -> frozenset[type[dx.Model]]:
    """The kinds one of the scan's dispatching rules has a case for.

    Parameters
    ----------
    rule : str
        The rule's attribute name on the scan.
    base : type[dx.Model]
        The base class of the kinds it dispatches on.

    Returns
    -------
    frozenset[type[dx.Model]]
        Each registered proper subclass of ``base``.
    """
    dispatcher = vars(_Scan)[rule]
    assert isinstance(dispatcher, singledispatchmethod)
    return frozenset(
        kind
        for kind in dispatcher.dispatcher.registry
        if isinstance(kind, type) and issubclass(kind, base) and kind is not base
    )


def handled_kinds() -> dict[str, frozenset[type[dx.Model]]]:
    """The value, pattern, and computation kinds requirement inference reads.

    Any other kind of node raises `TypeError` when the scan meets it, so a
    new kind needs a rule before generic code using it checks.

    Returns
    -------
    dict[str, frozenset[type[dx.Model]]]
        Under ``"value"``, ``"pattern"``, and ``"computation"``, the kinds
        with a rule.
    """
    return {
        "value": _registered("_value", LetExprNode),
        "pattern": _registered("_pattern", QiecPattern),
        "computation": _registered("_computation", QiecComputation),
    }


def infer_requirements(
    declarations: Iterable[dx.Model],
    parameters: Mapping[ParameterModule, DeductionSymbols],
    locate: Locate,
) -> dict[ParameterModule, dict[str, DeductionRequirement]]:
    """What generic code requires of the open atoms of its deduction parameters.

    Parameters
    ----------
    declarations : Iterable[dx.Model]
        The checking program's declarations.
    parameters : Mapping[ParameterModule, DeductionSymbols]
        Each ``Deduction extends S`` parameter, with the constructors and
        declared sorts of ``S`` (`quivers.dsl.deduction_symbols`).
    locate : Locate
        Where a flat-program line and column come from.

    Returns
    -------
    dict[ParameterModule, dict[str, DeductionRequirement]]
        Per parameter, the requirement on each open atom its generic code
        names, by atom.

    Raises
    ------
    ModuleError
        With code ``module-abstraction``, at the second use, when generic
        code applies one open atom to two numbers of arguments, or uses
        one slot as an ``Int`` and as an item.
    TypeError
        If the checking program holds a value, pattern, computation, or
        handler clause kind with no rule (`handled_kinds`).
    """
    # The requirements are read from the declarations, not from the
    # checker's typing of the program: they fix the declared field types of
    # each parameter's item family (`Elaborator._deduction_skolem`), and the
    # checker types generic code against those fields, so its types exist
    # only once the requirements do.
    if not parameters:
        # No generic code over a deduction: nothing is required.
        return {}
    roots = tuple(declarations)
    scan = _Scan(
        tuple(
            _Parameter(parameter, stated) for parameter, stated in parameters.items()
        ),
        _Declarations(roots),
        locate,
    )
    for root in roots:
        scan.statement(root)
    return scan.requirements()


__all__ = [
    "DeductionRequirement",
    "Locate",
    "handled_kinds",
    "infer_requirements",
    "render_slots",
]
