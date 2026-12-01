"""Principal types of pure expressions over records, variants, and functions.

Inference over the expression sublanguage of records, variants, ``case``
functions, lambdas, and applications follows the qualified types of Rose
[Morris and McKinna 2019](https://doi.org/10.1145/3290325): types are
solved by unification, rows by Rémy-style row unification with absence
constraints [Rémy 1989](https://doi.org/10.1145/75277.75284), and a
concatenation of two rows whose tails are both unknown records the
combination predicate ``r ++ s ~ t`` instead of guessing a result. What is
left unsolved is generalized, so the result is the principal type: every
other type of the expression is an instance of it.

The elaborator uses the inference to type a function whose parameter type
is written nowhere; :func:`principal_type` exposes it directly.
"""

from __future__ import annotations

from collections.abc import Mapping

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.dsl import ast_nodes as surface
from quivers.dsl.parser import parse
from quivers.dsl.ast_nodes.rows import (
    LetExprCaseValue,
    LetExprInjection,
    LetExprProjection,
    LetExprRecord,
)
from quivers.qiec._models import QiecModel
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.identifiers import StaticVariableId
from quivers.qiec.kinds import DATA_ROW, TYPE, Telescope, TypeBinder
from quivers.qiec.rows import (
    RowCombination,
    RowPredicate,
    render_predicate,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    UNIT,
    FunctionType,
    RecordType,
    RowField,
    TypeApplication,
    TypeExpr,
    TypeRow,
    TypeVariable,
    VariantType,
    product_type,
    render_static,
)


class InferenceError(ValueError):
    """An expression has no type, or one inference cannot find.

    Parameters
    ----------
    message : str
        What failed.
    node : object
        The source node, read for its line and column.
    """

    def __init__(self, message: str, node: object) -> None:
        super().__init__(message)
        self.line = int(getattr(node, "line", 0))
        self.col = int(getattr(node, "col", 0))


class TypeScheme(QiecModel):
    """A principal type: a type over variables and the predicates they meet.

    Parameters
    ----------
    binders : Telescope
        The type and row variables, in order of first occurrence.
    predicates : tuple[RowPredicate, ...]
        The row predicates every instance must meet.
    type : TypeExpr
        The type.
    """

    binders: Telescope = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    predicates: tuple[RowPredicate, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def render(self) -> str:
        """Write the scheme in source spelling.

        Returns
        -------
        str
            ``forall a r. P => T``, or the bare type when nothing is
            generalized.
        """
        rendered = render_static(self.type)
        if self.predicates:
            constraints = ", ".join(render_predicate(item) for item in self.predicates)
            rendered = f"{constraints} => {rendered}"
        if self.binders:
            rendered = (
                f"forall {' '.join(binder.name for binder in self.binders)}. {rendered}"
            )
        return rendered


type _Solved = TypeExpr | TypeRow
"""What a metavariable is solved to: a type, or a row."""


class _Inference:
    """One run of inference, holding the metavariables and their solutions."""

    def __init__(self) -> None:
        self.serial = 0
        self.solution: dict[StaticVariableId, _Solved] = {}
        self.lacks: dict[StaticVariableId, set[str]] = {}
        self.predicates: list[RowCombination] = []

    def fresh(self, kind: str) -> TypeVariable:
        """A metavariable of the type or row kind.

        Parameters
        ----------
        kind : str
            ``"type"`` or ``"row"``.

        Returns
        -------
        TypeVariable
            A variable whose identity marks it as solvable.
        """
        self.serial += 1
        identity = StaticVariableId.derive("inference", self.serial)
        if kind == "row":
            self.lacks[identity] = set()
        return TypeVariable(
            name=f"?{self.serial}",
            kind=DATA_ROW if kind == "row" else TYPE,
            identity=identity,
        )

    @staticmethod
    def is_meta(term: object) -> bool:
        """Whether a term is a metavariable.

        Parameters
        ----------
        term : object
            A type or row variable, or anything else.

        Returns
        -------
        bool
            True for a variable minted by :meth:`fresh`.
        """
        return (
            isinstance(term, TypeVariable)
            and term.identity is not None
            and term.name.startswith("?")
        )

    def shallow(self, type_: TypeExpr) -> TypeExpr:
        """Follow a solved type metavariable.

        Parameters
        ----------
        type_ : TypeExpr
            A type.

        Returns
        -------
        TypeExpr
            The type, with a solved metavariable at its head replaced.
        """
        while self.is_meta(type_):
            assert isinstance(type_, TypeVariable) and type_.identity is not None
            solved = self.solution.get(type_.identity)
            if solved is None or isinstance(solved, TypeRow):
                return type_
            type_ = solved
        return type_

    def row(self, row: TypeRow) -> TypeRow:
        """A row with its solved tails expanded.

        Parameters
        ----------
        row : TypeRow
            A row.

        Returns
        -------
        TypeRow
            The row with every solved tail replaced by its entries.
        """
        fields = list(row.fields)
        tail = row.tail
        while tail is not None and self.is_meta(tail):
            assert tail.identity is not None
            solved = self.solution.get(tail.identity)
            if not isinstance(solved, TypeRow):
                break
            fields.extend(solved.fields)
            tail = solved.tail
        return TypeRow(fields=tuple(fields), tail=tail)

    def resolve(self, type_: TypeExpr) -> TypeExpr:
        """Substitute every solved metavariable in a type.

        Parameters
        ----------
        type_ : TypeExpr
            A type.

        Returns
        -------
        TypeExpr
            The type with every solution applied.
        """
        type_ = self.shallow(type_)
        if isinstance(type_, FunctionType):
            return type_.with_(
                parameter=self.resolve(type_.parameter),
                result=self.resolve(type_.result),
            )
        if isinstance(type_, RecordType | VariantType):
            return type_.with_(row=self.resolve_row(type_.row))
        if isinstance(type_, TypeApplication):
            return type_.with_(
                arguments=tuple(
                    self.resolve(argument)
                    if isinstance(
                        argument,
                        TypeVariable
                        | TypeApplication
                        | FunctionType
                        | RecordType
                        | VariantType,
                    )
                    else argument
                    for argument in type_.arguments
                )
            )
        return type_

    def resolve_row(self, row: TypeRow) -> TypeRow:
        """Substitute every solved metavariable in a row.

        Parameters
        ----------
        row : TypeRow
            A row.

        Returns
        -------
        TypeRow
            The row with its tail expanded and its types resolved.
        """
        expanded = self.row(row)
        return TypeRow(
            fields=tuple(
                RowField(label=field.label, type=self.resolve(field.type))
                for field in expanded.fields
            ),
            tail=expanded.tail,
        )

    def occurs(self, identity: StaticVariableId, term: object) -> bool:
        """Whether a metavariable occurs in a term.

        Parameters
        ----------
        identity : StaticVariableId
            The metavariable.
        term : object
            A type or row.

        Returns
        -------
        bool
            True when solving the metavariable to the term would be cyclic.
        """
        if isinstance(term, TypeRow):
            resolved = self.resolve_row(term)
            return (
                resolved.tail is not None and resolved.tail.identity == identity
            ) or any(self.occurs(identity, field.type) for field in resolved.fields)
        resolved_type = self.resolve(term)  # type: ignore[arg-type]
        if isinstance(resolved_type, TypeVariable):
            return resolved_type.identity == identity
        if isinstance(resolved_type, FunctionType):
            return self.occurs(identity, resolved_type.parameter) or self.occurs(
                identity, resolved_type.result
            )
        if isinstance(resolved_type, RecordType | VariantType):
            return self.occurs(identity, resolved_type.row)
        if isinstance(resolved_type, TypeApplication):
            return any(
                self.occurs(identity, argument) for argument in resolved_type.arguments
            )
        return False

    def bind_row(self, tail: TypeVariable, row: TypeRow, node: object) -> None:
        """Solve a row metavariable.

        Parameters
        ----------
        tail : TypeVariable
            The unsolved row metavariable.
        row : TypeRow
            What it stands for.
        node : object
            The source node to blame.

        Raises
        ------
        InferenceError
            If the row has a label the variable lacks, or contains the
            variable.
        """
        assert tail.identity is not None
        absent = self.lacks[tail.identity]
        clash = sorted(absent & set(row.labels))
        if clash:
            raise InferenceError(
                f"a row gains the label(s) {', '.join(clash)} it was known to lack",
                node,
            )
        if self.occurs(tail.identity, row):
            raise InferenceError("a row would contain itself", node)
        if row.tail is not None and self.is_meta(row.tail):
            assert row.tail.identity is not None
            self.lacks[row.tail.identity] |= absent
        self.solution[tail.identity] = row

    def unify(self, left: TypeExpr, right: TypeExpr, node: object) -> None:
        """Make two types equal.

        Parameters
        ----------
        left : TypeExpr
            One type.
        right : TypeExpr
            The other.
        node : object
            The source node to blame.

        Raises
        ------
        InferenceError
            If the types cannot be made equal.
        """
        left, right = self.shallow(left), self.shallow(right)
        if left == right:
            return
        for meta, other in ((left, right), (right, left)):
            if self.is_meta(meta) and meta.kind == TYPE:  # type: ignore[union-attr]
                assert isinstance(meta, TypeVariable) and meta.identity is not None
                if self.occurs(meta.identity, other):
                    raise InferenceError(
                        f"the type {render_static(self.resolve(other))} would contain "
                        "itself",
                        node,
                    )
                self.solution[meta.identity] = other
                return
        if isinstance(left, FunctionType) and isinstance(right, FunctionType):
            self.unify(left.parameter, right.parameter, node)
            self.unify(left.result, right.result, node)
            return
        if isinstance(left, RecordType) and isinstance(right, RecordType):
            self.unify_rows(left.row, right.row, node)
            return
        if isinstance(left, VariantType) and isinstance(right, VariantType):
            self.unify_rows(left.row, right.row, node)
            return
        if (
            isinstance(left, TypeApplication)
            and isinstance(right, TypeApplication)
            and left.constructor == right.constructor
            and len(left.arguments) == len(right.arguments)
        ):
            for first, second in zip(left.arguments, right.arguments, strict=True):
                if isinstance(
                    first,
                    TypeVariable
                    | TypeApplication
                    | FunctionType
                    | RecordType
                    | VariantType,
                ) and isinstance(
                    second,
                    TypeVariable
                    | TypeApplication
                    | FunctionType
                    | RecordType
                    | VariantType,
                ):
                    self.unify(first, second, node)
                elif first != second:
                    break
            else:
                return
        raise InferenceError(
            f"{render_static(self.resolve(left))} and "
            f"{render_static(self.resolve(right))} are not the same type",
            node,
        )

    def unify_rows(self, left: TypeRow, right: TypeRow, node: object) -> None:
        """Make two rows equal, solving their tails.

        Parameters
        ----------
        left : TypeRow
            One row.
        right : TypeRow
            The other.
        node : object
            The source node to blame.

        Raises
        ------
        InferenceError
            If the rows cannot be made equal.
        """
        left, right = self.row(left), self.row(right)
        for field in left.fields:
            other = right.lookup(field.label)
            if other is not None:
                self.unify(field.type, other, node)
        only_left = tuple(
            field for field in left.fields if field.label not in right.labels
        )
        only_right = tuple(
            field for field in right.fields if field.label not in left.labels
        )
        left_tail, right_tail = left.tail, right.tail
        if left_tail == right_tail:
            if only_left or only_right:
                raise InferenceError(
                    f"rows {self.describe(left)} and {self.describe(right)} have "
                    "different labels",
                    node,
                )
            return
        if self.is_meta(left_tail) and self.is_meta(right_tail):
            assert left_tail is not None and right_tail is not None
            assert left_tail.identity is not None and right_tail.identity is not None
            shared = self.fresh("row")
            assert shared.identity is not None
            self.lacks[shared.identity] = (
                self.lacks[left_tail.identity]
                | self.lacks[right_tail.identity]
                | {field.label for field in (*only_left, *only_right)}
            )
            self.bind_row(left_tail, TypeRow(fields=only_right, tail=shared), node)
            self.bind_row(right_tail, TypeRow(fields=only_left, tail=shared), node)
            return
        for tail, extra, other_tail, missing in (
            (left_tail, only_right, right_tail, only_left),
            (right_tail, only_left, left_tail, only_right),
        ):
            if self.is_meta(tail):
                assert isinstance(tail, TypeVariable)
                if missing:
                    raise InferenceError(
                        f"the label(s) {', '.join(field.label for field in missing)} "
                        "are not in the other row",
                        node,
                    )
                self.bind_row(tail, TypeRow(fields=extra, tail=other_tail), node)
                return
        raise InferenceError(
            f"rows {self.describe(left)} and {self.describe(right)} differ",
            node,
        )

    def describe(self, row: TypeRow) -> str:
        """Render a row for a diagnostic.

        Parameters
        ----------
        row : TypeRow
            The row.

        Returns
        -------
        str
            The resolved row in braces.
        """
        return render_static(RecordType(row=self.resolve_row(row)))

    def record_row(self, type_: TypeExpr, node: object) -> TypeRow:
        """The row of a type that must be a record.

        Parameters
        ----------
        type_ : TypeExpr
            The type.
        node : object
            The source node to blame.

        Returns
        -------
        TypeRow
            Its row; an unknown type becomes a record over a fresh row.
        """
        resolved = self.shallow(type_)
        if isinstance(resolved, RecordType):
            return resolved.row
        row = TypeRow(tail=self.fresh("row"))
        self.unify(resolved, RecordType(row=row), node)
        return row

    def combine(self, left: TypeRow, right: TypeRow, node: object) -> TypeRow:
        """The row two disjoint rows combine into.

        Parameters
        ----------
        left : TypeRow
            The first row.
        right : TypeRow
            The second row.
        node : object
            The source node to blame.

        Returns
        -------
        TypeRow
            Their explicit entries over a tail: the open part's tail when
            one part is open, else a fresh tail related to both by a
            combination predicate.

        Raises
        ------
        InferenceError
            If both rows name a label.
        """
        left, right = self.row(left), self.row(right)
        shared = sorted(set(left.labels) & set(right.labels))
        if shared:
            raise InferenceError(
                f"`++` combines rows that both have the label(s) {', '.join(shared)}",
                node,
            )
        for tail, labels in ((left.tail, right.labels), (right.tail, left.labels)):
            if self.is_meta(tail):
                assert tail is not None and tail.identity is not None
                self.lacks[tail.identity] |= set(labels)
        if left.tail is None or right.tail is None:
            return TypeRow(
                fields=(*left.fields, *right.fields), tail=left.tail or right.tail
            )
        combined = self.fresh("row")
        self.predicates.append(
            RowCombination(
                left=TypeRow(tail=left.tail),
                right=TypeRow(tail=right.tail),
                result=TypeRow(tail=combined),
            )
        )
        return TypeRow(fields=(*left.fields, *right.fields), tail=combined)

    def settle(self, node: object) -> list[RowCombination]:
        """Solve the combinations whose parts became closed.

        Parameters
        ----------
        node : object
            The source node to blame.

        Returns
        -------
        list[RowCombination]
            The combinations still relating open rows, resolved.

        Raises
        ------
        InferenceError
            If closed parts of a combination share a label.
        """
        while True:
            open_ones: list[RowCombination] = []
            solved = False
            for predicate in self.predicates:
                left = self.resolve_row(predicate.left)
                right = self.resolve_row(predicate.right)
                result = self.resolve_row(predicate.result)
                if left.closed and right.closed:
                    shared = sorted(set(left.labels) & set(right.labels))
                    if shared:
                        raise InferenceError(
                            f"`++` combines rows that both have the label(s) "
                            f"{', '.join(shared)}",
                            node,
                        )
                    self.unify_rows(
                        result, TypeRow(fields=(*left.fields, *right.fields)), node
                    )
                    solved = True
                    continue
                open_ones.append(RowCombination(left=left, right=right, result=result))
            self.predicates = open_ones
            if not solved:
                return open_ones

    def infer(
        self, expression: surface.LetExprNode, environment: Mapping[str, TypeExpr]
    ) -> TypeExpr:
        """Infer an expression's type.

        Parameters
        ----------
        expression : surface.LetExprNode
            The expression.
        environment : Mapping[str, TypeExpr]
            The types of the names in scope.

        Returns
        -------
        TypeExpr
            Its type, over metavariables.

        Raises
        ------
        InferenceError
            If the expression is ill-typed or of a form inference does not
            cover.
        """
        if isinstance(expression, surface.LetExprVar):
            head, *labels = expression.name.split(".")
            if head not in environment:
                raise InferenceError(f"unbound name {head!r}", expression)
            type_ = environment[head]
            for label in labels:
                type_ = self.project(type_, label, expression)
            return type_
        if isinstance(expression, LetExprProjection):
            return self.project(
                self.infer(expression.record, environment), expression.label, expression
            )
        if isinstance(expression, surface.LetExprLiteral):
            return INT if expression.integral else REAL
        if isinstance(expression, surface.LetExprBool):
            return BOOL
        if isinstance(expression, surface.LetExprString):
            return STRING
        if isinstance(expression, surface.LetExprUnit):
            return UNIT
        if isinstance(expression, surface.LetExprTuple):
            return product_type(
                *(self.infer(item, environment) for item in expression.items)
            )
        if isinstance(expression, surface.LetExprLambda):
            parameter = self.fresh("type")
            body = self.infer(
                expression.body, {**environment, expression.param: parameter}
            )
            return FunctionType(parameter=parameter, result=body, effects=EMPTY_ROW)
        if isinstance(expression, surface.LetExprCall) and not expression.arg_names:
            if expression.func.split(".")[0] not in environment:
                raise InferenceError(
                    f"`{expression.func}` is not a function in scope", expression
                )
            function = self.infer(
                surface.LetExprVar(
                    name=expression.func, line=expression.line, col=expression.col
                ),
                environment,
            )
            arguments = tuple(self.infer(item, environment) for item in expression.args)
            parameter = (
                UNIT
                if not arguments
                else arguments[0]
                if len(arguments) == 1
                else product_type(*arguments)
            )
            result = self.fresh("type")
            self.unify(
                function,
                FunctionType(parameter=parameter, result=result, effects=EMPTY_ROW),
                expression,
            )
            return result
        if isinstance(expression, surface.LetExprBinOp):
            return self.binary(expression, environment)
        if isinstance(expression, surface.LetExprUnaryOp):
            operand = self.infer(expression.operand, environment)
            if expression.op == "not":
                self.unify(operand, BOOL, expression)
            return operand
        if isinstance(expression, LetExprRecord):
            fields = tuple(
                RowField(label=field.label, type=self.infer(field.value, environment))
                for field in expression.fields
            )
            labels = [field.label for field in fields]
            if len(set(labels)) != len(labels):
                raise InferenceError("a record repeats a field", expression)
            added = TypeRow(fields=fields)
            if expression.base is None:
                return RecordType(row=added)
            base = self.record_row(self.infer(expression.base, environment), expression)
            return RecordType(row=self.combine(added, base, expression))
        if isinstance(expression, LetExprInjection):
            payload = (
                UNIT
                if expression.payload is None
                else self.infer(expression.payload, environment)
            )
            tail = self.fresh("row")
            assert tail.identity is not None
            self.lacks[tail.identity].add(expression.label)
            return VariantType(
                row=TypeRow(
                    fields=(RowField(label=expression.label, type=payload),), tail=tail
                )
            )
        if isinstance(expression, LetExprCaseValue):
            result = self.fresh("type")
            fields = []
            for branch in expression.branches:
                payload = self.fresh("type") if branch.binder is not None else UNIT
                scope = (
                    environment
                    if branch.binder is None
                    else {**environment, branch.binder: payload}
                )
                self.unify(self.infer(branch.body, scope), result, branch)
                fields.append(RowField(label=branch.label, type=payload))
            labels = [field.label for field in fields]
            if len(set(labels)) != len(labels):
                raise InferenceError("a `case` repeats an alternative", expression)
            return FunctionType(
                parameter=VariantType(row=TypeRow(fields=tuple(fields))),
                result=result,
                effects=EMPTY_ROW,
            )
        raise InferenceError(
            f"inference does not cover {type(expression).__name__}", expression
        )

    def project(self, type_: TypeExpr, label: str, node: object) -> TypeExpr:
        """The type of a field read.

        Parameters
        ----------
        type_ : TypeExpr
            The record's type.
        label : str
            The field.
        node : object
            The source node to blame.

        Returns
        -------
        TypeExpr
            The field's type; an unknown record gains the field over a
            fresh row that lacks it.
        """
        resolved = self.shallow(type_)
        if isinstance(resolved, RecordType):
            row = self.row(resolved.row)
            found = row.lookup(label)
            if found is not None:
                return found
        field = self.fresh("type")
        tail = self.fresh("row")
        assert tail.identity is not None
        self.lacks[tail.identity].add(label)
        self.unify(
            resolved,
            RecordType(
                row=TypeRow(fields=(RowField(label=label, type=field),), tail=tail)
            ),
            node,
        )
        return field

    def binary(
        self, expression: surface.LetExprBinOp, environment: Mapping[str, TypeExpr]
    ) -> TypeExpr:
        """Infer a binary operation.

        Parameters
        ----------
        expression : surface.LetExprBinOp
            The operation.
        environment : Mapping[str, TypeExpr]
            The types of the names in scope.

        Returns
        -------
        TypeExpr
            Its type.

        Raises
        ------
        InferenceError
            If the operands do not fit the operator.
        """
        left = self.infer(expression.left, environment)
        if expression.op == "\\":
            if not isinstance(expression.right, surface.LetExprVar):
                raise InferenceError(
                    "`\\` removes a field named by a bare label", expression
                )
            label = expression.right.name
            field = self.fresh("type")
            tail = self.fresh("row")
            assert tail.identity is not None
            self.lacks[tail.identity].add(label)
            self.unify(
                left,
                RecordType(
                    row=TypeRow(fields=(RowField(label=label, type=field),), tail=tail)
                ),
                expression,
            )
            return RecordType(row=TypeRow(tail=tail))
        right = self.infer(expression.right, environment)
        if expression.op == "++":
            return self.concatenation(left, right, expression)
        if expression.op in ("&&", "||"):
            self.unify(left, BOOL, expression)
            self.unify(right, BOOL, expression)
            return BOOL
        self.unify(left, right, expression)
        if expression.op in ("==", "!=", "<", "<=", ">", ">="):
            return BOOL
        return left

    def concatenation(
        self, left: TypeExpr, right: TypeExpr, node: surface.LetExprBinOp
    ) -> TypeExpr:
        """Infer ``x ++ y`` on records or on case functions.

        Parameters
        ----------
        left : TypeExpr
            The left operand's type.
        right : TypeExpr
            The right operand's type.
        node : surface.LetExprBinOp
            The operation.

        Returns
        -------
        TypeExpr
            The record of both rows, or the case function on both rows.

        Raises
        ------
        InferenceError
            If neither operand's type says whether records or functions
            are joined, or the rows both name a label.
        """
        left, right = self.shallow(left), self.shallow(right)
        if isinstance(left, RecordType) or isinstance(right, RecordType):
            return RecordType(
                row=self.combine(
                    self.record_row(left, node), self.record_row(right, node), node
                )
            )
        if isinstance(left, FunctionType) or isinstance(right, FunctionType):
            result = self.fresh("type")
            rows = []
            for operand in (left, right):
                row = TypeRow(tail=self.fresh("row"))
                self.unify(
                    operand,
                    FunctionType(
                        parameter=VariantType(row=row), result=result, effects=EMPTY_ROW
                    ),
                    node,
                )
                rows.append(row)
            return FunctionType(
                parameter=VariantType(row=self.combine(rows[0], rows[1], node)),
                result=result,
                effects=EMPTY_ROW,
            )
        raise InferenceError(
            "`++` needs an operand known to be a record or a `case` function", node
        )


def principal_type(
    expression: surface.LetExprNode,
    environment: Mapping[str, TypeExpr] | None = None,
) -> TypeScheme:
    """The principal type of a pure expression.

    Parameters
    ----------
    expression : surface.LetExprNode
        The expression: records, variants, ``case`` functions, lambdas,
        applications of names in scope, field reads, and arithmetic and
        Boolean operators.
    environment : Mapping[str, TypeExpr] or None
        The types of the names it may read.

    Returns
    -------
    TypeScheme
        The type with its unsolved type variables named ``a``, ``b``, ...
        and its unsolved row variables ``r``, ``s``, ..., in order of first
        occurrence, and the combination predicates relating them.

    Raises
    ------
    InferenceError
        If the expression is ill-typed, joins rows that both have a label,
        or is of a form inference does not cover.
    """
    inference = _Inference()
    type_ = inference.infer(expression, environment or {})
    predicates = inference.settle(expression)
    type_ = inference.resolve(type_)
    names: dict[StaticVariableId, TypeVariable] = {}
    binders: list[TypeBinder] = []
    letters = {"type": "abcdefgh", "row": "rstuvwxyz"}
    counts = {"type": 0, "row": 0}

    def name(variable: TypeVariable) -> TypeVariable:
        assert variable.identity is not None
        existing = names.get(variable.identity)
        if existing is not None:
            return existing
        family = "row" if variable.kind == DATA_ROW else "type"
        position = counts[family]
        counts[family] += 1
        pool = letters[family]
        label = pool[position] if position < len(pool) else f"{pool[0]}{position}"
        named = TypeVariable(name=label, kind=variable.kind)
        names[variable.identity] = named
        binders.append(TypeBinder(name=label, kind=variable.kind))
        return named

    def generalize(term: TypeExpr) -> TypeExpr:
        if inference.is_meta(term):
            return name(term)  # type: ignore[arg-type]
        if isinstance(term, FunctionType):
            return term.with_(
                parameter=generalize(term.parameter), result=generalize(term.result)
            )
        if isinstance(term, RecordType | VariantType):
            return term.with_(row=generalize_row(term.row))
        if isinstance(term, TypeApplication):
            return term.with_(
                arguments=tuple(
                    generalize(argument)
                    if isinstance(
                        argument,
                        TypeVariable
                        | TypeApplication
                        | FunctionType
                        | RecordType
                        | VariantType,
                    )
                    else argument
                    for argument in term.arguments
                )
            )
        return term

    def generalize_row(row: TypeRow) -> TypeRow:
        return TypeRow(
            fields=tuple(
                RowField(label=field.label, type=generalize(field.type))
                for field in row.fields
            ),
            tail=None if row.tail is None else name(row.tail),
        )

    general = generalize(type_)
    return TypeScheme(
        binders=tuple(binders),
        predicates=tuple(
            RowCombination(
                left=generalize_row(inference.resolve_row(item.left)),
                right=generalize_row(inference.resolve_row(item.right)),
                result=generalize_row(inference.resolve_row(item.result)),
            )
            for item in predicates
        ),
        type=general,
    )


__all__ = ["InferenceError", "TypeScheme", "expression_of", "principal_type"]


def expression_of(source: str) -> surface.LetExprNode:
    """Parse one pure expression.

    Parameters
    ----------
    source : str
        The expression's source, on one line.

    Returns
    -------
    surface.LetExprNode
        Its syntax.

    Raises
    ------
    ValueError
        If the source is not one expression.
    """
    module = parse(
        f"define __expression() : Unit !{{}} =\n    let __value = {source}\n    return unit\n"
    )
    for statement in module.statements:
        if isinstance(statement, surface.QiecComputationDecl):
            body = statement.body
            if isinstance(body, surface.QiecPureBinding):
                return body.value
    raise ValueError(f"not one expression: {source!r}")
