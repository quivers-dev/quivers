"""Code quotations: quoted QVR, typed by the meta phase's quoted-syntax families.

The meta phase represents quoted code as constructor trees of the
quoted-syntax families of its prelude (``SynValue``, ``SynType``,
``SynComp``, ``SynDecl``, ...), one family per syntactic category. A
quotation annotated with one of these families,
``([| x + $y |] : SynValue)``, quotes QVR itself rather than a term of a
binding signature: its contents are read by the QVR parser as a value, a
type, or a one-line computation and written as the constructor tree of
that category, the representation ``SynDecl`` values are built from. An
antiquotation stands for a value of the family its position takes: ``$y``
where a value is written is a ``SynValue``, and ``$f(x)`` names its callee
with a ``String``. The meta phase then checks the tree like any other
value, so an antiquotation of the wrong category is refused where it is
written.
"""

from __future__ import annotations

from quivers.dsl.ast_nodes import (
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprIndex,
    LetExprLiteral,
    LetExprNode,
    LetExprString,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprUnit,
    LetExprVar,
    QiecCallComputation,
    QiecComputation,
    QiecComputationDecl,
    QiecEffectRow,
    QiecFunctionType,
    QiecIndexLiteral,
    QiecPerformComputation,
    QiecProductType,
    QiecReturnComputation,
    QiecStaticArgument,
    QiecTypeApplication,
    QiecTypeExpr,
    QiecTypeName,
)
from quivers.dsl.ast_nodes.notation import (
    NotationAntiquote,
    NotationAtom,
    NotationGroup,
    NotationItem,
    QiecQuotation,
)
from quivers.dsl.notation.table import fail
from quivers.dsl.parser._registry import ParseError
from quivers.dsl.parser.core import parse

CODE_FAMILIES = frozenset({"SynValue", "SynType", "SynComp"})
"""The quoted-syntax families a code quotation may be annotated with."""

_PLACEHOLDER = "__antiquote_"
"""The stem of the names antiquotations stand as while the contents parse."""


def _text(items: tuple[NotationItem, ...], spliced: list[LetExprNode]) -> str:
    """The source text of a token tree, antiquotations as placeholders.

    Parameters
    ----------
    items : tuple[NotationItem, ...]
        The tree.
    spliced : list[LetExprNode]
        Collects each antiquotation's value, in order.

    Returns
    -------
    str
        The text, spaced where the source was.
    """
    text = ""
    previous: int | None = None
    for item in items:
        if isinstance(item, NotationAtom):
            piece = item.text
        elif isinstance(item, NotationGroup):
            closer = {"(": ")", "[": "]", "{": "}"}[item.opener]
            piece = item.opener + _text(item.items, spliced) + closer
        else:
            assert isinstance(item, NotationAntiquote)
            if item.value is not None:
                spliced.append(item.value)
            else:
                assert item.name is not None
                spliced.append(LetExprVar(name=item.name, line=item.line, col=item.col))
            piece = f"{_PLACEHOLDER}{len(spliced) - 1}"
        if text and previous != item.start:
            text += " "
        text += piece
        previous = item.end
    return text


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
            (index,) = node.indices
            if not isinstance(index, LetExprLiteral) or not index.integral:
                raise self.refuse("a projection by a computed position")
            return self.node("ValueProject", self.value(node.array), index)
        raise self.refuse(f"the value form {node.kind}")

    # -- types -----------------------------------------------------------

    def type_(self, node: QiecTypeExpr) -> LetExprNode:
        if isinstance(node, QiecTypeName):
            splice = self.splice(node.name)
            if splice is not None:
                return splice
            return self.node("TypeName", self.string(node.name))
        if isinstance(node, QiecTypeApplication):
            if node.indices:
                raise self.refuse("an indexed type application")
            return self.node(
                "TypeApply",
                self.string(node.constructor),
                self.seq(tuple(self.static(s) for s in node.static_arguments)),
                self.seq(()),
            )
        if isinstance(node, QiecProductType):
            return self.node(
                "TypeProduct", self.seq(tuple(self.type_(c) for c in node.components))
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
        raise self.refuse(f"the type form {node.kind}")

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
                "StaticIndex",
                self.node(
                    "IndexLiteral",
                    LetExprLiteral(
                        value=node.value, integral=True, line=self.line, col=self.col
                    ),
                ),
            )
        return self.node("StaticType", self.type_(node))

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
        raise self.refuse(
            f"the computation form {node.kind} on one line; build it from "
            "quoted values and the SynComp constructors"
        )


def code_quotation(quotation: QiecQuotation, family: str, *, file: str) -> LetExprNode:
    """The quoted-syntax constructor tree of a code quotation.

    Parameters
    ----------
    quotation : QiecQuotation
        The quotation.
    family : str
        ``SynValue``, ``SynType``, or ``SynComp``.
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
    spliced: list[LetExprNode] = []
    text = _text(quotation.items, spliced)
    writer = _Writer(spliced, file, quotation.line, quotation.col)
    if family == "SynType":
        source = f"define __quoted(x : {text}) : Unit !{{}} =\n    return unit\n"
    elif family == "SynValue":
        source = f"define __quoted() : Unit !{{}} =\n    return {text}\n"
    else:
        source = f"define __quoted() : Unit !{{}} =\n    {text}\n"
    try:
        (declaration,) = parse(source, file_path=file).statements
    except (ParseError, ValueError) as error:
        raise fail(
            f"the quotation is not QVR {family.removeprefix('Syn').lower()} syntax: "
            f"{error}",
            file=file,
            line=quotation.line,
            col=quotation.col,
        ) from error
    assert isinstance(declaration, QiecComputationDecl)
    if family == "SynType":
        (parameter,) = declaration.parameters
        return writer.type_(parameter.type_expr)
    if family == "SynValue":
        body = declaration.body
        assert isinstance(body, QiecReturnComputation)
        return writer.value(body.value)
    return writer.computation(declaration.body)


__all__ = ["CODE_FAMILIES", "code_quotation"]
