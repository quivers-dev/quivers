"""Code quotations: quoted QVR, typed by the meta phase's quoted-syntax families.

The meta phase represents quoted code as constructor trees of the
quoted-syntax families of its prelude (``SynDecl``, ``SynComp``,
``SynValue``, ``SynType``, ``SynPattern``, ...), one family per syntactic
category. A quotation annotated with one of these families quotes QVR
itself rather than a term of a binding signature: its contents are read by
the QVR parser as a declaration, a computation, a value, a type, or a
pattern and written as the constructor tree of that category, the
representation the meta phase splices. A quotation may span lines, so a
whole declaration is quoted with its layout:

    ([|
        define $name(x : Int) : Int !{} =
            return x + $offset
    |] : SynDecl)

An antiquotation stands for a value of the family its position takes:
``$offset`` where a value is written is a ``SynValue``, ``$name`` where a
name is written is a ``String``, a spliced type is a ``SynType``, and a
spliced pattern a ``SynPattern``. The meta phase then checks the tree like
any other value, so an antiquotation of the wrong category is refused where
it is written.
"""

from __future__ import annotations

import textwrap

from quivers.dsl.ast_nodes import (
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprIndex,
    LetExprLambda,
    LetExprLiteral,
    LetExprNode,
    LetExprString,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprUnit,
    LetExprVar,
    Module,
    QiecAnnotatedValue,
    QiecBindComputation,
    QiecBinder,
    QiecCallComputation,
    QiecCaseComputation,
    QiecComputation,
    QiecComputationDecl,
    QiecConstructorPattern,
    QiecConstructorValue,
    QiecContextSort,
    QiecEffectBinder,
    QiecEffectRow,
    QiecFamilyDecl,
    QiecFunctionType,
    QiecIfComputation,
    QiecIndexApplication,
    QiecIndexBinder,
    QiecIndexDecl,
    QiecIndexExpr,
    QiecIndexLiteral,
    QiecIndexName,
    QiecIndexSort,
    QiecLiteralPattern,
    QiecNamePattern,
    QiecNatSort,
    QiecPattern,
    QiecPatternSynonymDecl,
    QiecPerformComputation,
    QiecProductType,
    QiecSumType,
    QiecPureBinding,
    QiecReturnComputation,
    QiecShapeIndex,
    QiecShapeSort,
    QiecStaticArgument,
    QiecTypeApplication,
    QiecTypeBinder,
    QiecTypeExpr,
    QiecTypeName,
    QiecUserIndexSort,
    QiecWildcardPattern,
    Statement,
    TestDecl,
    TestExpect,
)
from quivers.dsl.ast_nodes.axes import (
    LetAxisBinder,
    LetExprReduction,
    LetExprTabulation,
    QiecFinType,
    QiecTensorType,
)
from quivers.dsl.ast_nodes.rows import (
    LetExprInjection,
    LetExprProjection,
    LetExprRecord,
    LetExprRecordField,
    QiecRecordType,
    QiecVariantType,
)
from quivers.dsl.ast_nodes.notation import (
    NotationAntiquote,
    NotationGroup,
    NotationItem,
    QiecQuotation,
)
from quivers.dsl.notation.table import fail
from quivers.dsl.parser._registry import ParseError
from quivers.dsl.parser.core import parse

CODE_FAMILIES = frozenset({"SynDecl", "SynComp", "SynValue", "SynType", "SynPattern"})
"""The quoted-syntax families a code quotation may be annotated with."""

_PLACEHOLDER = "__antiquote_"
"""The stem of the names antiquotations stand as while the contents parse."""


def _antiquotes(items: tuple[NotationItem, ...]) -> list[NotationAntiquote]:
    """The antiquotations of a token tree, in source order.

    Parameters
    ----------
    items : tuple[NotationItem, ...]
        The tree.

    Returns
    -------
    list[NotationAntiquote]
        Every antiquotation, groups included.
    """
    found: list[NotationAntiquote] = []
    for item in items:
        if isinstance(item, NotationAntiquote):
            found.append(item)
        elif isinstance(item, NotationGroup):
            found.extend(_antiquotes(item.items))
    return found


def quoted_text(
    quotation: QiecQuotation, *, file: str
) -> tuple[str, list[LetExprNode]]:
    """A code quotation's contents as source text, antiquotations as names.

    Parameters
    ----------
    quotation : QiecQuotation
        The quotation.
    file : str
        The file, for diagnostics.

    Returns
    -------
    tuple[str, list[LetExprNode]]
        The contents, dedented (a multi-line quotation's first line, after
        ``[|``, is empty), and the value each placeholder stands for.

    Raises
    ------
    QiecDiagnosticError
        If a multi-line quotation has content on the line of ``[|``.
    """
    raw = quotation.source.encode("utf-8")
    spliced: list[LetExprNode] = []
    pieces: list[bytes] = []
    cursor = 0
    for antiquote in _antiquotes(quotation.items):
        start = antiquote.start - quotation.start
        end = antiquote.end - quotation.start
        pieces.append(raw[cursor:start])
        if antiquote.value is not None:
            spliced.append(antiquote.value)
        else:
            assert antiquote.name is not None
            spliced.append(
                LetExprVar(name=antiquote.name, line=antiquote.line, col=antiquote.col)
            )
        pieces.append(f"{_PLACEHOLDER}{len(spliced) - 1}".encode())
        cursor = end
    pieces.append(raw[cursor:])
    text = b"".join(pieces).decode("utf-8")
    inner = text.removeprefix("[|").removesuffix("|]")
    if "\n" not in inner:
        return inner.strip(), spliced
    first, rest = inner.split("\n", 1)
    if first.strip():
        raise fail(
            "a multi-line quotation starts on the line after `[|`",
            file=file,
            line=quotation.line,
            col=quotation.col,
        )
    return textwrap.dedent(rest).strip("\n").rstrip(), spliced


class _Writer:
    """Write parsed QVR as quoted-syntax constructor trees."""

    def __init__(
        self, spliced: list[LetExprNode], file: str, line: int, col: int
    ) -> None:
        self.spliced = spliced
        self.file = file
        self.line = line
        self.col = col

    def refuse(self, what: str) -> Exception:
        return fail(
            f"a code quotation cannot quote {what}",
            file=self.file,
            line=self.line,
            col=self.col,
        )

    def node(self, constructor: str, *args: LetExprNode) -> LetExprNode:
        if not args:
            return LetExprVar(name=constructor, line=self.line, col=self.col)
        return LetExprCall(func=constructor, args=args, line=self.line, col=self.col)

    def literal(self, value: int) -> LetExprNode:
        return LetExprLiteral(value=value, integral=True, line=self.line, col=self.col)

    def string(self, name: str) -> LetExprNode:
        splice = self.splice(name)
        if splice is not None:
            return splice
        return LetExprString(value=name, line=self.line, col=self.col)

    def splice(self, name: str) -> LetExprNode | None:
        if not name.startswith(_PLACEHOLDER):
            return None
        return self.spliced[int(name.removeprefix(_PLACEHOLDER))]

    def seq(self, items: tuple[LetExprNode, ...]) -> LetExprNode:
        result = self.node("SeqNil")
        for item in reversed(items):
            result = self.node("SeqCons", item, result)
        return result

    # -- declarations ----------------------------------------------------

    def declaration(self, statement: Statement) -> LetExprNode:
        if isinstance(statement, QiecComputationDecl):
            if statement.locals or statement.module_parameters:
                raise self.refuse("a computation with `where` definitions or modules")
            return self.node(
                "DeclComputation",
                self.string(statement.name),
                self.seq(tuple(self.binder(b) for b in statement.binders)),
                self.seq(
                    tuple(
                        self.node("Param", self.string(p.name), self.type_(p.type_expr))
                        for p in statement.parameters
                    )
                ),
                self.type_(statement.result_type),
                self.row(statement.effects),
                self.computation(statement.body),
            )
        if isinstance(statement, QiecFamilyDecl):
            if statement.deriving:
                raise self.refuse("a family with a deriving clause")
            return self.node(
                "DeclFamily",
                self.string(statement.name),
                self.seq(tuple(self.binder(b) for b in statement.parameters)),
                self.seq(tuple(self.binder(b) for b in statement.indices)),
                self.seq(
                    tuple(
                        self.node(
                            "ConstructorSig",
                            self.string(c.name),
                            self.seq(tuple(self.binder(b) for b in c.binders)),
                            self.seq(tuple(self.type_(a) for a in c.arguments)),
                            self.type_(c.result),
                        )
                        for c in statement.constructors
                    )
                ),
            )
        if isinstance(statement, QiecIndexDecl):
            return self.node(
                "DeclIndex",
                self.string(statement.name),
                self.seq(
                    tuple(
                        self.node(
                            "IndexConstructorSig",
                            self.string(c.name),
                            self.seq(tuple(self.sort(a) for a in c.arguments)),
                        )
                        for c in statement.constructors
                    )
                ),
            )
        if isinstance(statement, QiecPatternSynonymDecl):
            return self.node(
                "DeclPattern",
                self.string(statement.name),
                self.seq(tuple(self.string(b.name) for b in statement.static_binders)),
                self.seq(tuple(self.string(name) for name in statement.parameters)),
                self.pattern(statement.pattern),
            )
        raise self.refuse(f"the declaration form {statement.kind}")

    def property(self, test: TestDecl) -> LetExprNode:
        if test.kind != "property" or len(test.steps) != 1:
            raise self.refuse("a test or example, or a property of several steps")
        (step,) = test.steps
        if not isinstance(step, TestExpect) or step.exact or step.tolerance:
            raise self.refuse("a property whose step is not one `expect`")
        return self.node(
            "DeclProperty",
            self.string(test.name),
            self.seq(
                tuple(
                    self.node("Param", self.string(b.name), self.type_(b.type))
                    for b in test.binders
                )
            ),
            self.value(step.subject),
        )

    def binder(self, binder: QiecBinder) -> LetExprNode:
        if isinstance(binder, QiecTypeBinder):
            return self.node("BindType", self.string(binder.name))
        if isinstance(binder, QiecEffectBinder):
            return self.node("BindEffect", self.string(binder.name))
        assert isinstance(binder, QiecIndexBinder)
        return self.node("BindIndex", self.string(binder.name), self.sort(binder.sort))

    def sort(self, sort: QiecIndexSort) -> LetExprNode:
        if isinstance(sort, QiecNatSort):
            return self.node("SortNat")
        if isinstance(sort, QiecShapeSort):
            if sort.rank is None:
                return self.node("SortShape")
            return self.node("SortShapeOf", self.literal(sort.rank))
        if isinstance(sort, QiecContextSort):
            return self.node("SortContext", self.string(sort.signature))
        if isinstance(sort, QiecUserIndexSort):
            return self.node("SortNamed", self.string(sort.name))
        raise self.refuse(f"the index sort {sort.kind}")

    def index(self, index: QiecIndexExpr) -> LetExprNode:
        if isinstance(index, QiecIndexName):
            return self.node("IndexName", self.string(index.name))
        if isinstance(index, QiecIndexLiteral):
            return self.node("IndexLiteral", self.literal(index.value))
        if isinstance(index, QiecIndexApplication):
            return self.node(
                "IndexApply",
                self.string(index.constructor),
                self.seq(tuple(self.index(a) for a in index.arguments)),
            )
        if isinstance(index, QiecShapeIndex):
            return self.node(
                "IndexShape", self.seq(tuple(self.index(d) for d in index.dimensions))
            )
        raise self.refuse(f"the index form {index.kind}")

    # -- values ----------------------------------------------------------

    def value(self, node: LetExprNode) -> LetExprNode:
        if isinstance(node, LetExprVar):
            splice = self.splice(node.name)
            if splice is not None:
                return splice
            return self.node("ValueVar", self.string(node.name))
        if isinstance(node, LetExprLiteral):
            if node.integral:
                return self.node("ValueInt", node)
            return self.node("ValueReal", node)
        if isinstance(node, LetExprBool):
            return self.node("ValueBool", node)
        if isinstance(node, LetExprString):
            return self.node("ValueString", node)
        if isinstance(node, LetExprUnit):
            return self.node("ValueUnit")
        if isinstance(node, LetExprBinOp):
            return self.node(
                "ValueBinary",
                LetExprString(value=node.op, line=self.line, col=self.col),
                self.value(node.left),
                self.value(node.right),
            )
        if isinstance(node, LetExprUnaryOp):
            return self.node(
                "ValueUnary",
                LetExprString(value=node.op, line=self.line, col=self.col),
                self.value(node.operand),
            )
        if isinstance(node, LetExprCall):
            if node.arg_names:
                raise self.refuse("a call with named arguments")
            return self.node(
                "ValueCall",
                self.string(node.func),
                self.seq(tuple(self.value(a) for a in node.args)),
            )
        if isinstance(node, LetExprTuple):
            return self.node(
                "ValueTuple", self.seq(tuple(self.value(i) for i in node.items))
            )
        if isinstance(node, LetExprIndex):
            match node.indices:
                case (LetExprLiteral(integral=True) as position,):
                    return self.node("ValueProject", self.value(node.array), position)
                case indices:
                    return self.node(
                        "ValueIndex",
                        self.value(node.array),
                        self.seq(tuple(self.value(index) for index in indices)),
                    )
        if isinstance(node, LetExprProjection):
            return self.node(
                "ValueField", self.value(node.record), self.string(node.label)
            )
        if isinstance(node, LetExprReduction):
            return self.node(
                "ValueReduce",
                self.string(node.operator),
                self.axis_binders(node.binders),
                self.value(node.body),
            )
        if isinstance(node, LetExprTabulation):
            return self.node(
                "ValueTabulate",
                self.axis_binders(node.binders),
                self.value(node.body),
            )
        if isinstance(node, QiecAnnotatedValue) and isinstance(
            node.value, QiecConstructorValue
        ):
            constructed = node.value
            return self.node(
                "ValueConstruct",
                self.string(constructed.constructor),
                self.seq(tuple(self.static(s) for s in constructed.static_arguments)),
                self.seq(tuple(self.value(f) for f in constructed.fields)),
                self.type_(node.type_expr),
            )
        if isinstance(node, QiecAnnotatedValue):
            return self.node(
                "ValueAscribe", self.value(node.value), self.type_(node.type_expr)
            )
        if isinstance(node, LetExprLambda):
            return self.node(
                "ValueLambda", self.string(node.param), self.value(node.body)
            )
        if isinstance(node, LetExprRecord):
            fields = self.record_fields(node.fields)
            if node.base is None:
                return self.node("ValueRecord", fields)
            return self.node("ValueExtend", self.value(node.base), fields)
        if isinstance(node, LetExprInjection):
            payload = (
                self.node("ValueUnit")
                if node.payload is None
                else self.value(node.payload)
            )
            return self.node("ValueInject", self.string(node.label), payload)
        raise self.refuse(f"the value form {node.kind}")

    def record_fields(self, fields: tuple[LetExprRecordField, ...]) -> LetExprNode:
        """Quote the fields of a record value.

        Parameters
        ----------
        fields : tuple[LetExprRecordField, ...]
            The fields, in order.

        Returns
        -------
        LetExprNode
            The ``Seq[SynLabeledValue]`` that builds them.
        """
        return self.seq(
            tuple(
                self.node("LabeledValue", self.string(f.label), self.value(f.value))
                for f in fields
            )
        )

    # -- types -----------------------------------------------------------

    def type_(self, node: QiecTypeExpr) -> LetExprNode:
        if isinstance(node, QiecTypeName):
            splice = self.splice(node.name)
            if splice is not None:
                return splice
            return self.node("TypeName", self.string(node.name))
        if isinstance(node, QiecTypeApplication):
            return self.node(
                "TypeApply",
                self.string(node.constructor),
                self.seq(tuple(self.static(s) for s in node.static_arguments)),
                self.seq(tuple(self.index(i) for i in node.indices)),
            )
        if isinstance(node, QiecProductType):
            return self.node(
                "TypeProduct", self.seq(tuple(self.static(c) for c in node.components))
            )
        if isinstance(node, QiecSumType):
            return self.node(
                "TypeSum", self.seq(tuple(self.static(c) for c in node.summands))
            )
        if isinstance(node, QiecFunctionType):
            if node.row is None:
                return self.node(
                    "TypeFunction", self.type_(node.parameter), self.type_(node.result)
                )
            return self.node(
                "TypeEffectful",
                self.type_(node.parameter),
                self.type_(node.result),
                self.row(node.row),
            )
        if isinstance(node, QiecFinType):
            return self.node("TypeFin", self.index(node.extent))
        if isinstance(node, QiecTensorType):
            return self.node(
                "TypeTensor",
                self.type_(node.element),
                self.seq(tuple(self.type_(axis) for axis in node.axes)),
            )
        if isinstance(node, QiecRecordType):
            return self.node("TypeRecord", self.type_row(node))
        if isinstance(node, QiecVariantType):
            return self.node("TypeVariant", self.type_row(node))
        raise self.refuse(f"the type form {node.kind}")

    def type_row(self, node: QiecRecordType | QiecVariantType) -> LetExprNode:
        """Quote the row of a record or variant type as a ``SynTypeRow``.

        Parameters
        ----------
        node : QiecRecordType | QiecVariantType
            The type; a bare label carries ``Unit``.

        Returns
        -------
        LetExprNode
            ``TypeRowClosed(entries)``, or ``TypeRowOpen(entries, tail)``
            for a row open in a row variable.
        """
        entries = self.seq(
            tuple(
                self.node(
                    "LabeledType",
                    self.string(field.label),
                    self.type_(field.type)
                    if field.type is not None
                    else self.node("TypeName", self.string("Unit")),
                )
                for field in node.fields
            )
        )
        if node.tail is None:
            return self.node("TypeRowClosed", entries)
        return self.node("TypeRowOpen", entries, self.string(node.tail))

    def axis_binders(self, binders: tuple[LetAxisBinder, ...]) -> LetExprNode:
        """Quote the binders of a tabulation or a reduction as parameters.

        Parameters
        ----------
        binders : tuple[LetAxisBinder, ...]
            The binders, each named and typed by its axis.

        Returns
        -------
        LetExprNode
            The ``Seq[SynParam]`` value.
        """
        return self.seq(
            tuple(
                self.node("Param", self.string(b.name), self.type_(b.axis))
                for b in binders
            )
        )

    def row(self, row: QiecEffectRow) -> LetExprNode:
        instances = self.seq(
            tuple(self.string(entry.instance) for entry in row.entries)
        )
        if row.lacks:
            raise self.refuse("a row with `lacks` constraints")
        if row.tail is None:
            return self.node("RowClosed", instances)
        return self.node("RowOpen", instances, self.string(row.tail))

    def static(self, node: QiecStaticArgument) -> LetExprNode:
        if isinstance(node, QiecIndexLiteral):
            return self.node(
                "StaticIndex", self.node("IndexLiteral", self.literal(node.value))
            )
        return self.node("StaticType", self.type_(node))

    # -- patterns --------------------------------------------------------

    def pattern(self, node: QiecPattern) -> LetExprNode:
        if isinstance(node, QiecWildcardPattern):
            return self.node("PatternWildcard")
        if isinstance(node, QiecNamePattern):
            splice = self.splice(node.name)
            if splice is not None:
                return splice
            if node.type_expr is not None:
                raise self.refuse("a typed name pattern")
            return self.node("PatternName", self.string(node.name))
        if isinstance(node, QiecConstructorPattern) and node.positions:
            if len(node.positions) != 1 or len(node.arguments) != 1:
                raise self.refuse(
                    "an injection pattern of other than one position and one payload"
                )
            return self.node(
                "PatternInjection",
                LetExprLiteral(
                    value=node.positions[0], integral=True, line=self.line, col=self.col
                ),
                self.pattern(node.arguments[0]),
            )
        if isinstance(node, QiecConstructorPattern):
            return self.node(
                "PatternConstructor",
                self.string(node.constructor),
                self.seq(tuple(self.string(b.name) for b in node.static_binders)),
                self.seq(tuple(self.pattern(a) for a in node.arguments)),
            )
        if isinstance(node, QiecLiteralPattern):
            return self.node("PatternLiteral", self.value(node.value))
        raise self.refuse(f"the pattern form {node.kind}")

    # -- computations ----------------------------------------------------

    def computation(self, node: QiecComputation) -> LetExprNode:
        if isinstance(node, QiecReturnComputation):
            return self.node("CompReturn", self.value(node.value))
        if isinstance(node, QiecCallComputation):
            return self.node(
                "CompCall",
                self.string(node.callee),
                self.seq(tuple(self.static(s) for s in node.static_arguments)),
                self.seq(tuple(self.value(a) for a in node.arguments)),
            )
        if isinstance(node, QiecPerformComputation):
            request = node.request
            return self.node(
                "CompPerform",
                self.string(request.instance),
                self.string(request.operation),
                self.seq(tuple(self.static(s) for s in request.static_arguments)),
                self.seq(tuple(self.value(a) for a in request.arguments)),
            )
        if isinstance(node, QiecPureBinding):
            if node.binder.type_expr is not None:
                raise self.refuse("an annotated `let`")
            return self.node(
                "CompLet",
                self.string(node.binder.name),
                self.value(node.value),
                self.computation(node.then),
            )
        if isinstance(node, QiecBindComputation):
            if node.binder.type_expr is not None:
                raise self.refuse("an annotated `let`")
            return self.node(
                "CompBind",
                self.string(node.binder.name),
                self.computation(node.first),
                self.computation(node.then),
            )
        if isinstance(node, QiecIfComputation):
            return self.node(
                "CompIf",
                self.value(node.condition),
                self.computation(node.then),
                self.computation(node.otherwise),
            )
        if isinstance(node, QiecCaseComputation):
            branches: list[LetExprNode] = []
            for branch in node.branches:
                if branch.guard is not None:
                    raise self.refuse("a guarded branch")
                branches.append(
                    self.node(
                        "Branch",
                        self.pattern(branch.pattern),
                        self.computation(branch.body),
                    )
                )
            if node.motive is None:
                return self.node(
                    "CompMatch", self.value(node.scrutinee), self.seq(tuple(branches))
                )
            motive = self.node(
                "Motive",
                self.seq(tuple(self.binder(b) for b in node.motive.indices)),
                self.type_(node.motive.result_type),
            )
            return self.node(
                "CompCase",
                self.value(node.scrutinee),
                motive,
                self.seq(tuple(branches)),
            )
        raise self.refuse(f"the computation form {node.kind}")


def _parse(source: str, family: str, quotation: QiecQuotation, file: str) -> Module:
    """Parse a code quotation's contents, wrapped as their category needs.

    Parameters
    ----------
    source : str
        The wrapped contents.
    family : str
        The quoted-syntax family.
    quotation : QiecQuotation
        The quotation, for its location.
    file : str
        The file.

    Returns
    -------
    Module
        The parse.

    Raises
    ------
    QiecDiagnosticError
        If the contents are not QVR of that category.
    """
    try:
        return parse(source, file_path=file)
    except (ParseError, ValueError) as error:
        raise fail(
            f"the quotation is not QVR {family.removeprefix('Syn').lower()} syntax: "
            f"{error}",
            file=file,
            line=quotation.line,
            col=quotation.col,
        ) from error


def code_quotation(quotation: QiecQuotation, family: str, *, file: str) -> LetExprNode:
    """The quoted-syntax constructor tree of a code quotation.

    Parameters
    ----------
    quotation : QiecQuotation
        The quotation.
    family : str
        ``SynDecl``, ``SynComp``, ``SynValue``, ``SynType``, or
        ``SynPattern``.
    file : str
        The file, for diagnostics.

    Returns
    -------
    LetExprNode
        The constructor tree, antiquotations in place.

    Raises
    ------
    QiecDiagnosticError
        If the contents do not parse as that category, or use a form the
        quoted-syntax families do not represent.
    """
    text, spliced = quoted_text(quotation, file=file)
    writer = _Writer(spliced, file, quotation.line, quotation.col)
    if family in ("SynValue", "SynType", "SynPattern") and "\n" in text:
        raise fail(
            f"a quoted {family.removeprefix('Syn').lower()} is written on one line",
            file=file,
            line=quotation.line,
            col=quotation.col,
        )
    if family == "SynDecl":
        module = _parse(text + "\n", family, quotation, file)
        if len(module.statements) + len(module.tests) != 1:
            raise fail(
                "a quoted declaration quotes exactly one declaration",
                file=file,
                line=quotation.line,
                col=quotation.col,
            )
        if module.tests:
            return writer.property(module.tests[0])
        return writer.declaration(module.statements[0])
    if family == "SynType":
        source = f"define __quoted(x : {text}) : Unit !{{}} =\n    return unit\n"
    elif family == "SynValue":
        source = f"define __quoted() : Unit !{{}} =\n    return {text}\n"
    elif family == "SynPattern":
        source = (
            "define __quoted(x : Unit) : Unit !{} =\n    case x\n"
            f"        {text} =>\n            return unit\n"
        )
    else:
        source = f"define __quoted() : Unit !{{}} =\n{textwrap.indent(text, '    ')}\n"
    (declaration,) = _parse(source, family, quotation, file).statements
    assert isinstance(declaration, QiecComputationDecl)
    if family == "SynType":
        (parameter,) = declaration.parameters
        return writer.type_(parameter.type_expr)
    if family == "SynValue":
        returned = declaration.body
        assert isinstance(returned, QiecReturnComputation)
        return writer.value(returned.value)
    if family == "SynPattern":
        case = declaration.body
        assert isinstance(case, QiecCaseComputation)
        return writer.pattern(case.branches[0].pattern)
    return writer.computation(declaration.body)


__all__ = ["CODE_FAMILIES", "code_quotation", "quoted_text"]
