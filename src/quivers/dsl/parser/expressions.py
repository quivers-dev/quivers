"""Walkers for type expressions, morphism expressions, and let-arith
expressions ().

The ``_walk_type`` handles every type expression, including
discrete_constructor (``FinSet(N)``) and continuous_constructor
(``Real(64)``, ``Simplex(K)``, ...).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from quivers.dsl.ast_nodes import (
    ContinuousConstructor,
    DiscreteConstructor,
    Expr,
    ExprCap,
    ExprChangeBase,
    ExprChartFold,
    ExprCompose,
    ExprCup,
    ExprCurry,
    ExprDagger,
    ExprFan,
    ExprFreeze,
    ExprFromData,
    ExprIdent,
    ExprIdentity,
    ExprMarginalize,
    ExprMorphismCall,
    ExprParser,
    ExprRepeat,
    ExprScan,
    ExprStack,
    ExprTensorProduct,
    ExprTrace,
    ExprTransCompose,
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprFactor,
    LetExprIndex,
    LetExprLambda,
    LetExprList,
    LetExprLiteral,
    LetExprImaginary,
    LetExprMethodCall,
    LetExprNode,
    LetExprProjection,
    LetExprString,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprUnit,
    LetExprVar,
    LetFactorBinder,
    LetFactorCase,
    ObjectCoproduct,
    ObjectEffectApply,
    ObjectExpr,
    TypeName,
    ObjectProduct,
    ObjectSlash,
)
from quivers.dsl.ast_nodes.declarations import ObjectOfType
from quivers.dsl.ast_nodes.qiec import (
    QiecIndexLiteral,
    QiecProductType,
    QiecStaticArgument,
    QiecSumType,
    QiecTypeApplication,
    QiecTypeName,
)
from quivers.dsl.parser._helpers import _required_field, _required_text
from quivers.dsl.ast_nodes.objects import (
    ObjectFeatures,
    ObjectNegated,
    ObjectOffset,
    ObjectScope,
    ObjectText,
)
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.names import split_member_path
from quivers.dsl.spaces import SPACE_NAMES
from quivers.qiec.names import quoted_member_name, unquote_member

# ---------------------------------------------------------------------------
# type expressions
# ---------------------------------------------------------------------------


def _walk_type(t: _Tree, vid: str) -> ObjectExpr:
    """Walk a tree-sitter type-expr vertex into the unified ObjectExpr AST."""
    k = t.kind(vid)
    line, col = t.line_col(vid)
    if k == "integer":
        return TypeName(name=t.text(vid), line=line, col=col)
    if k == "string":
        # A string keeps its inner text verbatim, escapes included, as a
        # program's string literal does, so the two denote one value.
        return ObjectText(value=t.text(vid)[1:-1], line=line, col=col)
    if k == "object_atom":
        # `Real` and `Complex` as type arguments are atoms of one keyword.
        kids = t.positional(vid)
        return TypeName(name=t.text(kids[0] if kids else vid), line=line, col=col)
    if k in ("object_sum", "object_difference"):
        return ObjectCoproduct(components=tuple(_sum_terms(t, vid)), line=line, col=col)
    if k == "object_negative":
        return ObjectNegated(
            value=_walk_type(t, t.positional(vid)[0]), line=line, col=col
        )
    if k in ("object_paren", "object_number_paren"):
        return _walk_type(t, t.positional(vid)[0])
    if k == "object_product":
        return ObjectProduct(
            components=tuple(_flatten_type(t, vid, "object_product")),
            line=line,
            col=col,
        )
    if k == "object_coproduct":
        return ObjectCoproduct(
            components=tuple(_flatten_type(t, vid, "object_coproduct")),
            line=line,
            col=col,
        )
    if k == "object_slash":
        result_vid = t.field(vid, "result")
        argument_vid = t.field(vid, "argument")
        if result_vid is None or argument_vid is None:
            raise ParseError(f"object_slash missing result/argument at {vid}")
        raw_direction = t.consts(vid).get("field:direction")
        if raw_direction not in ("/", "\\"):
            raise ParseError(
                f"object_slash has no direction field at {vid}",
            )
        direction: Literal["/", "\\"] = raw_direction  # type: ignore[assignment]
        return ObjectSlash(
            result=_walk_type(t, result_vid),
            argument=_walk_type(t, argument_vid),
            direction=direction,
            line=line,
            col=col,
        )
    if k == "object_effect_apply":
        effect_vid = t.field(vid, "effect")
        if effect_vid is None:
            raise ParseError(f"object_effect_apply missing effect at {vid}")
        arg_vids = t.fields(vid, "args")
        return ObjectEffectApply(
            effect=t.text(effect_vid),
            args=tuple(_walk_type(t, av) for av in arg_vids),
            line=line,
            col=col,
        )
    if k == "object_features":
        atom_vid = t.field(vid, "atom")
        if atom_vid is None:
            raise ParseError(f"object_features missing atom at {vid}")
        return ObjectFeatures(
            atom=t.text(atom_vid),
            features=tuple(_walk_type(t, fv) for fv in t.fields(vid, "features")),
            line=line,
            col=col,
        )
    if k == "object_offset":
        base_vid = t.field(vid, "base")
        offset_vid = t.field(vid, "offset")
        if base_vid is None or offset_vid is None:
            raise ParseError(f"object_offset missing base/offset at {vid}")
        base = _walk_type(t, base_vid)
        if not isinstance(base, TypeName):
            return ObjectCoproduct(
                components=tuple(_sum_terms(t, vid)), line=line, col=col
            )
        return ObjectOffset(
            variable=base.name, offset=int(t.text(offset_vid)), line=line, col=col
        )
    if k == "object_scope":
        body_vid = t.field(vid, "body")
        if body_vid is None:
            raise ParseError(f"object_scope missing body at {vid}")
        return ObjectScope(
            names=tuple(t.text(name) for name in t.fields(vid, "names")),
            body=_walk_type(t, body_vid),
            line=line,
            col=col,
        )
    if k == "object_spine":
        raise ParseError(
            f"line {line}, col {col}: a slash spine `Y |e Z ... n` is a sequence "
            "pattern of a rule schema; write it only in the premises and the "
            "conclusion of a rule with parameters"
        )
    if k == "object_sequence":
        raise ParseError(
            f"line {line}, col {col}: a name sequence `z ... n` is a sequence "
            "pattern of a rule schema; write it only as an argument of an "
            "application in the premises and the conclusion of a rule with "
            "parameters"
        )
    if k == "discrete_constructor":
        ctor = _constructor_name(t, vid)
        args, kwargs = _walk_constructor_args(t, vid)
        return DiscreteConstructor(
            constructor=ctor,  # type: ignore[arg-type]
            args=tuple(args),
            kwargs=kwargs,
            line=line,
            col=col,
        )
    if k == "continuous_constructor":
        ctor = _constructor_name(t, vid)
        if ctor not in SPACE_NAMES:
            raise ParseError(f"unknown space constructor {ctor!r} at {vid}")
        args, kwargs = _walk_constructor_args(t, vid)
        return ContinuousConstructor(
            constructor=ctor,  # type: ignore[arg-type]
            args=tuple(args),
            kwargs=kwargs,
            line=line,
            col=col,
        )
    raise ParseError(f"unexpected type-expression kind: {k}")


def _walk_object_position(t: _Tree, vid: str) -> ObjectExpr:
    """Walk a domain or codomain, whose applied names are types.

    ``P[R, 3]`` is an atom at features in a deduction's rules; where an
    object stands it is the type ``P`` at its static arguments, naming the
    object of that type's values.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The object expression.

    Returns
    -------
    ObjectExpr
        The expression, an `ObjectOfType` for each applied name.

    Raises
    ------
    ParseError
        If an argument is no type and no index.
    """
    return _objects_of_types(_walk_type(t, vid))


def _objects_of_types(expr: ObjectExpr) -> ObjectExpr:
    """Read the applied names of an object expression as types.

    Parameters
    ----------
    expr : ObjectExpr
        The expression.

    Returns
    -------
    ObjectExpr
        The expression with each applied name an `ObjectOfType`.

    Raises
    ------
    ParseError
        If an argument is no type and no index.
    """
    if isinstance(expr, ObjectProduct | ObjectCoproduct):
        return expr.with_(
            components=tuple(_objects_of_types(item) for item in expr.components)
        )
    if isinstance(expr, ObjectFeatures):
        return ObjectOfType(type_expr=_applied_type(expr), line=expr.line, col=expr.col)
    return expr


def _applied_type(expr: ObjectFeatures) -> QiecTypeApplication:
    """The type application an applied name writes.

    Parameters
    ----------
    expr : ObjectFeatures
        The name at its arguments.

    Returns
    -------
    QiecTypeApplication
        The application.

    Raises
    ------
    ParseError
        If an argument is no type and no index.
    """
    return QiecTypeApplication(
        constructor=expr.atom,
        static_arguments=tuple(_applied_argument(item) for item in expr.features),
        line=expr.line,
        col=expr.col,
    )


def _applied_argument(expr: ObjectExpr) -> QiecStaticArgument:
    """The static argument an object expression writes in an applied type.

    Parameters
    ----------
    expr : ObjectExpr
        The argument.

    Returns
    -------
    QiecStaticArgument
        An index literal for a numeral, a type for a name, an applied
        name, or a product or sum of types.

    Raises
    ------
    ParseError
        If the expression is another form, such as a constructor call.
    """
    if isinstance(expr, TypeName):
        if expr.name.isdigit():
            return QiecIndexLiteral(value=int(expr.name), line=expr.line, col=expr.col)
        return QiecTypeName(name=expr.name, line=expr.line, col=expr.col)
    if isinstance(expr, ObjectFeatures):
        return _applied_type(expr)
    if isinstance(expr, ObjectProduct):
        return QiecProductType(
            components=tuple(_applied_argument(item) for item in expr.components),
            line=expr.line,
            col=expr.col,
        )
    if isinstance(expr, ObjectCoproduct):
        return QiecSumType(
            summands=tuple(_applied_argument(item) for item in expr.components),
            line=expr.line,
            col=expr.col,
        )
    raise ParseError(
        f"line {expr.line}, col {expr.col}: an argument of a type in a domain or "
        "codomain is a type or an index: a name, a numeral, an applied type, or a "
        "product or sum of these; for another argument, declare the type as "
        "`family T : Type = ...` and name `T`"
    )


def _constructor_name(t: _Tree, vid: str) -> str:
    """Return the constructor name from a discrete/continuous
    constructor vertex.

    Tree-sitter stores ``field('constructor', choice('Real',
    'Simplex', ...))`` as a string constant on the parent vertex
    (the literal-string alternatives don't materialise as their
    own child vertices). The panproto schema lifts that constant
    onto the vertex as ``field:constructor``; we read it back
    from there rather than chasing a child reference that does
    not exist.
    """
    name = t.consts(vid).get("field:constructor")
    if name is None:
        raise ParseError(
            f"constructor vertex at {vid} is missing the "
            "``field:constructor`` constant (malformed parse)",
        )
    return name


def _walk_constructor_args(
    t: _Tree, vid: str
) -> tuple[list[str], dict[str, float | int | str]]:
    """Return a constructor vertex's positional args (from
    ``field('args', ...)`` edges) and keyword args (from its trailing
    brace-delimited ``constructor_options``).
    ``Real 28 28 {low=-1.0, high=1.0}`` yields
    ``(["28", "28"], {"low": -1.0, "high": 1.0})``.
    """
    args: list[str] = []
    # ``cardinality`` covers FinSet's single-arg shape; ``args``
    # covers the multi-positional continuous-constructor shape.
    cardinality_vid = t.field(vid, "cardinality")
    if cardinality_vid is not None:
        args.append(t.text(cardinality_vid))
    for arg_vid in t.fields(vid, "args"):
        if t.kind(arg_vid) in ("integer", "float", "identifier"):
            args.append(t.text(arg_vid))
    kwargs: dict[str, float | int | str] = {}
    options_vid = t.field(vid, "options")
    if options_vid is not None:
        for kwarg_vid in t.positional(options_vid):
            if t.kind(kwarg_vid) != "constructor_kwarg":
                continue
            key_vid = t.field(kwarg_vid, "key")
            val_vid = t.field(kwarg_vid, "value")
            if key_vid is None or val_vid is None:
                raise ParseError(f"constructor_kwarg missing key/value at {kwarg_vid}")
            kwargs[t.text(key_vid)] = _constructor_kwarg_value(t, val_vid)
    return args, kwargs


def _constructor_kwarg_value(t: _Tree, vid: str) -> float | int | str:
    """Type a constructor kwarg's value.

    Identifiers stay strings; a ``signed_number`` becomes an ``int``
    when its inner literal is an integer (a leading ``-`` keeps the
    value integral) and a ``float`` when the inner literal carries a
    decimal point or exponent.
    """
    k = t.kind(vid)
    if k == "identifier":
        return t.text(vid)
    if k == "signed_number":
        kids = t.positional(vid)
        if not kids:
            raise ParseError(f"signed_number without a literal child at {vid}")
        inner_kind = t.kind(kids[0])
        text = t.text(vid)
        if inner_kind == "integer":
            return int(text)
        if inner_kind == "float":
            return float(text)
        raise ParseError(f"unexpected signed_number child kind {inner_kind!r} at {vid}")
    raise ParseError(f"unexpected constructor kwarg value kind: {k}")


def _sum_terms(t: _Tree, vid: str) -> list[ObjectExpr]:
    """The terms of a sum of numbers or strings, in the order written.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A sum, a difference, or one term.

    Returns
    -------
    list[ObjectExpr]
        The terms its left-associative spine adds, a subtracted one an
        `ObjectNegated`; a parenthesized sum is one term.

    Raises
    ------
    ParseError
        If a sum lacks an operand.
    """
    k = t.kind(vid)
    if k not in (
        "object_offset",
        "object_coproduct",
        "object_sum",
        "object_difference",
    ):
        return [_walk_type(t, vid)]
    first, last = ("base", "offset") if k == "object_offset" else ("left", "right")
    left_vid = t.field(vid, first)
    right_vid = t.field(vid, last)
    if left_vid is None or right_vid is None:
        raise ParseError(f"{k} missing {first}/{last} at {vid}")
    right = _walk_type(t, right_vid)
    if k == "object_difference":
        line, col = t.line_col(right_vid)
        right = ObjectNegated(value=right, line=line, col=col)
    return [*_sum_terms(t, left_vid), right]


def _flatten_type(t: _Tree, vid: str, op_kind: str) -> list[ObjectExpr]:
    """Flatten a left-associative binary type operator into a tuple."""
    out: list[ObjectExpr] = []
    left_vid = t.field(vid, "left")
    right_vid = t.field(vid, "right")
    if left_vid is None or right_vid is None:
        raise ParseError(f"{op_kind} missing left/right at {vid}")
    if t.kind(left_vid) == op_kind:
        out.extend(_flatten_type(t, left_vid, op_kind))
    else:
        out.append(_walk_type(t, left_vid))
    if t.kind(right_vid) == op_kind:
        out.extend(_flatten_type(t, right_vid, op_kind))
    else:
        out.append(_walk_type(t, right_vid))
    return out


# ---------------------------------------------------------------------------
# morphism expressions
# ---------------------------------------------------------------------------


def _walk_expr(t: _Tree, vid: str) -> Expr:
    """Walk a tree-sitter expr vertex into the Expr AST family."""
    k = t.kind(vid)
    line, col = t.line_col(vid)
    if k == "expr_paren":
        return _walk_expr(t, t.positional(vid)[0])
    if k == "expr_ident":
        kids = t.positional(vid)
        if not kids:
            raise ParseError(f"expr_ident has no child at {vid}")
        reference, members = split_member_path(t, kids[0])
        inner: Expr = ExprIdent(name=reference, line=line, col=col)
        for member in members:
            inner = _postfix(inner, member, (), line, col)
        return inner
    if k == "identity_expr":
        obj_vid = t.field(vid, "object")
        return ExprIdentity(
            object_name=_required_text(t, obj_vid, vid, "object"),
            line=line,
            col=col,
        )
    if k == "cup_expr":
        return ExprCup(
            object_name=_required_text(t, t.field(vid, "object"), vid, "object"),
            line=line,
            col=col,
        )
    if k == "cap_expr":
        return ExprCap(
            object_name=_required_text(t, t.field(vid, "object"), vid, "object"),
            line=line,
            col=col,
        )
    if k == "from_data_expr":
        key_vid = t.field(vid, "key")
        if key_vid is None:
            raise ParseError(f"from_data missing key at {vid}")
        key_text = t.text(key_vid)
        # Strip surrounding quotes if present.
        if key_text.startswith('"') and key_text.endswith('"'):
            key_text = key_text[1:-1]
        return ExprFromData(key=key_text, line=line, col=col)
    if k == "fan_expr":
        arg_vids = t.fields(vid, "args")
        return ExprFan(
            exprs=tuple(_walk_expr(t, av) for av in arg_vids),
            line=line,
            col=col,
        )
    if k == "repeat_expr":
        inner_vid = t.field(vid, "inner")
        count_vid = t.field(vid, "count")
        return ExprRepeat(
            expr=_walk_expr(t, inner_vid) if inner_vid else _err_expr(t, vid, "inner"),
            count=int(t.text(count_vid)) if count_vid else None,
            line=line,
            col=col,
        )
    if k == "stack_expr":
        inner_vid = t.field(vid, "inner")
        count_vid = t.field(vid, "count")
        if inner_vid is None or count_vid is None:
            raise ParseError(f"stack_expr missing inner/count at {vid}")
        return ExprStack(
            expr=_walk_expr(t, inner_vid),
            count=int(t.text(count_vid)),
            line=line,
            col=col,
        )
    if k == "scan_expr":
        return _walk_scan_expr(t, vid, line, col)
    if k == "parser_expr":
        return _walk_parser_expr(t, vid, line, col)
    if k == "chart_fold_expr":
        return _walk_chart_fold_expr(t, vid, line, col)
    if k == "morphism_call":
        callee_vid = t.field(vid, "callee")
        if callee_vid is None:
            raise ParseError(f"morphism_call missing callee at {vid}")
        reference, members = split_member_path(t, callee_vid)
        arg_vids = tuple(t.fields(vid, "args"))
        static_args = tuple(
            _QIEC_STATIC_WALKERS[t.kind(av)](t, av)
            for av in t.fields(vid, "static_args")
        )
        if members:
            if static_args:
                raise ParseError(
                    f"`{reference}.{'.'.join(members)}[...]` at line {line}, col "
                    f"{col}: a postfix form takes no static arguments"
                )
            inner: Expr = ExprIdent(name=reference, line=line, col=col)
            for member in members[:-1]:
                inner = _postfix(inner, member, (), line, col)
            return _postfix(
                inner,
                members[-1],
                tuple((t, av) for av in arg_vids),
                line,
                col,
            )
        for av in arg_vids:
            if t.kind(av) != "identifier":
                arg_line, arg_col = t.line_col(av)
                raise ParseError(
                    f"argument of `{reference}(...)` at line {arg_line}, col "
                    f"{arg_col}: a morphism call's arguments are names"
                )
        return ExprMorphismCall(
            callee=reference,
            args=tuple(t.text(av) for av in arg_vids),
            static_args=static_args,
            line=line,
            col=col,
        )
    if k == "trans_compose":
        left_vid = t.field(vid, "left")
        right_vid = t.field(vid, "right")
        if left_vid is None or right_vid is None:
            raise ParseError(f"trans_compose missing operands at {vid}")
        return ExprTransCompose(
            left=_walk_expr(t, left_vid),
            right=_walk_expr(t, right_vid),
            line=line,
            col=col,
        )
    if k == "compose_expr":
        left_vid = t.field(vid, "left")
        right_vid = t.field(vid, "right")
        if left_vid is None or right_vid is None:
            raise ParseError(f"compose_expr missing operands at {vid}")
        # ``field('op', choice('>>', '<<'))`` binds an anonymous token,
        # so the operator rides the vertex as a ``field:op`` constant
        # rather than a child vertex (same mechanism as
        # ``field:constructor``).
        op_text = t.consts(vid).get("field:op")
        if op_text is None:
            raise ParseError(f"compose_expr missing field:op constant at {vid}")
        if op_text not in (">>", "<<"):
            raise ParseError(f"unexpected compose operator {op_text!r} at {vid}")
        return ExprCompose(
            left=_walk_expr(t, left_vid),
            right=_walk_expr(t, right_vid),
            op=op_text,
            line=line,
            col=col,
        )
    if k == "tensor_expr":
        left_vid = t.field(vid, "left")
        right_vid = t.field(vid, "right")
        if left_vid is None or right_vid is None:
            raise ParseError(f"tensor_expr missing operands at {vid}")
        return ExprTensorProduct(
            left=_walk_expr(t, left_vid),
            right=_walk_expr(t, right_vid),
            line=line,
            col=col,
        )
    if k == "postfix_expr":
        inner_vid = t.field(vid, "inner")
        method_vid = t.field(vid, "method")
        if inner_vid is None or method_vid is None:
            raise ParseError(f"postfix_expr missing inner/method at {vid}")
        inner = _walk_expr(t, inner_vid)
        method_name_vid = t.field(method_vid, "name")
        if method_name_vid is not None:
            method_name = t.text(method_name_vid)
        else:
            method_name = t.consts(method_vid).get("field:name", "")
        if method_name == "marginalize":
            names = tuple(t.text(av) for av in t.fields(method_vid, "args"))
            return ExprMarginalize(inner=inner, names=names, line=line, col=col)
        if method_name == "freeze":
            return ExprFreeze(inner=inner, line=line, col=col)
        if method_name == "dagger":
            return ExprDagger(inner=inner, line=line, col=col)
        if method_name == "trace":
            args_vid = t.field(method_vid, "args")
            if args_vid is None:
                raise ParseError(f"trace() missing arg at {method_vid}")
            return ExprTrace(
                inner=inner,
                object_name=t.text(args_vid),
                line=line,
                col=col,
            )
        if method_name == "change_base":
            phi_vid = t.field(method_vid, "arg")
            if phi_vid is None:
                raise ParseError(f"change_base() missing arg at {method_vid}")
            return ExprChangeBase(
                inner=inner,
                phi=_walk_expr(t, phi_vid),
                line=line,
                col=col,
            )
        if method_name in ("curry_right", "curry_left"):
            return ExprCurry(
                inner=inner,
                direction="right" if method_name == "curry_right" else "left",
                line=line,
                col=col,
            )
        raise ParseError(f"unknown postfix method {method_name!r} at {vid}")
    raise ParseError(f"unexpected expression kind: {k}")


_POSTFIX_FORMS = (
    "dagger",
    "freeze",
    "curry_right",
    "curry_left",
    "marginalize",
    "trace",
    "change_base",
)
"""The postfix forms of a morphism, in the order the grammar lists them."""


def _postfix(
    inner: Expr,
    member: str,
    arguments: tuple[tuple[_Tree, str], ...],
    line: int,
    col: int,
) -> Expr:
    """Apply one postfix form written after a dotted morphism name.

    ``f.dagger`` and ``f.change_base(phi)`` lex as one dotted name; the
    trailing segment that resolution marks as a member of the morphism is
    the postfix form, and a following argument list belongs to it.

    Parameters
    ----------
    inner : Expr
        The morphism the form applies to.
    member : str
        The postfix form's name.
    arguments : tuple[tuple[_Tree, str], ...]
        The argument vertices, each with its tree, when the form was
        written with an argument list.
    line, col : int
        The location of the dotted name.

    Returns
    -------
    Expr
        The postfix expression.

    Raises
    ------
    ParseError
        If ``member`` is not a postfix form, or the form's arguments do not
        match what it takes.
    """
    if member in ("dagger", "freeze", "curry_right", "curry_left"):
        if arguments:
            raise ParseError(
                f"`.{member}` at line {line}, col {col} takes no arguments"
            )
        if member == "dagger":
            return ExprDagger(inner=inner, line=line, col=col)
        if member == "freeze":
            return ExprFreeze(inner=inner, line=line, col=col)
        return ExprCurry(
            inner=inner,
            direction="right" if member == "curry_right" else "left",
            line=line,
            col=col,
        )
    if member in ("marginalize", "trace", "change_base"):
        if not arguments:
            raise ParseError(
                f"`.{member}` at line {line}, col {col} needs an argument list"
            )
        if member == "change_base":
            if len(arguments) != 1:
                raise ParseError(
                    f"`.change_base` at line {line}, col {col} takes one argument"
                )
            tree, vid = arguments[0]
            phi = (
                ExprIdent(name=tree.text(vid), line=line, col=col)
                if tree.kind(vid) == "identifier"
                else _walk_expr(tree, vid)
            )
            return ExprChangeBase(inner=inner, phi=phi, line=line, col=col)
        names: list[str] = []
        for tree, vid in arguments:
            if tree.kind(vid) != "identifier":
                raise ParseError(
                    f"`.{member}` at line {line}, col {col} takes object names"
                )
            names.append(tree.text(vid))
        if member == "marginalize":
            return ExprMarginalize(inner=inner, names=tuple(names), line=line, col=col)
        if len(names) != 1:
            raise ParseError(f"`.trace` at line {line}, col {col} takes one object")
        return ExprTrace(inner=inner, object_name=names[0], line=line, col=col)
    raise ParseError(
        f"`.{member}` at line {line}, col {col}: a morphism has no member "
        f"{member!r}; its postfix forms are " + ", ".join(_POSTFIX_FORMS)
    )


def _err_expr(t: _Tree, vid: str, field: str) -> Expr:
    raise ParseError(f"expression node {vid} missing {field}")


def _walk_scan_expr(t: _Tree, vid: str, line: int, col: int) -> ExprScan:
    """Walk ``scan(cell, ...)`` and its options.

    Parameters
    ----------
    t : _Tree
        The parsed tree.
    vid : str
        The ``scan_expr`` vertex.
    line : int
        The expression's 1-based line.
    col : int
        The expression's column.

    Returns
    -------
    ExprScan
        The scan, with ``init`` defaulting to ``zeros``, ``outputs`` to
        ``last``, and ``reverse`` to false.

    Raises
    ------
    ParseError
        If the cell is missing, an option is given more than once, or
        ``outputs`` names neither ``all`` nor ``last``.
    """
    inner_vid = t.field(vid, "inner")
    if inner_vid is None:
        raise ParseError(f"scan_expr missing inner at {vid}")
    values: dict[str, str] = {}
    for option in ("init", "outputs", "reverse"):
        given = t.fields(vid, option)
        if len(given) > 1:
            option_line, option_col = t.line_col(given[1])
            raise ParseError(
                f"scan option {option!r} given twice at line {option_line}, "
                f"col {option_col}; a scan takes each option at most once"
            )
        if given:
            values[option] = t.text(given[0])
    outputs = values.get("outputs", "last")
    if outputs not in ("last", "all"):
        (outputs_vid,) = t.fields(vid, "outputs")
        option_line, option_col = t.line_col(outputs_vid)
        raise ParseError(
            f"scan option outputs={outputs} at line {option_line}, col "
            f"{option_col}: a scan's outputs are 'last' (its final state) or "
            f"'all' (its state after every position)"
        )
    return ExprScan(
        expr=_walk_expr(t, inner_vid),
        init=values.get("init", "zeros"),
        outputs="all" if outputs == "all" else "last",
        reverse=values.get("reverse", "false") == "true",
        line=line,
        col=col,
    )


def _walk_parser_expr(t: _Tree, vid: str, line: int, col: int) -> ExprParser:
    args = t.fields(vid, "args")
    rules: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    terminal: str | None = None
    start: str | int = "S"
    depth = 1
    constructors: tuple[str, ...] | None = None
    for arg_vid in args:
        # The grammar binds each argument's keyword as a field on an
        # anonymous token; panproto surfaces those as ``field:<name>``
        # constraints on the argument vertex rather than as edges.
        key = t.consts(arg_vid).get("field:key")
        val_vid = t.field(arg_vid, "value")
        if key is None or val_vid is None:
            raise ParseError(f"parser_arg missing key/value at {arg_vid}")
        if key == "rules":
            rules = _ident_list_to_tuple(t, val_vid)
        elif key == "categories":
            categories = _ident_list_to_tuple(t, val_vid)
        elif key == "constructors":
            constructors = _ident_list_to_tuple(t, val_vid)
        elif key == "terminal":
            terminal = t.text(val_vid)
        elif key == "start":
            start_text = t.text(val_vid)
            try:
                start = int(start_text)
            except ValueError:
                start = start_text
        elif key == "depth":
            depth = int(t.text(val_vid))
    return ExprParser(
        rules=rules,
        categories=categories,
        terminal=terminal,
        start=start,
        depth=depth,
        constructors=constructors,
        line=line,
        col=col,
    )


def _walk_chart_fold_expr(t: _Tree, vid: str, line: int, col: int) -> ExprChartFold:
    args = t.fields(vid, "args")
    lex: Expr | None = None
    binary: Expr | None = None
    unary: Expr | None = None
    start: str | int = "S"
    depth = 1
    effect_depth = 0
    for arg_vid in args:
        # As in ``_walk_parser_expr``: the keyword rides a
        # ``field:key`` constraint, not an edge.
        key = t.consts(arg_vid).get("field:key")
        val_vid = t.field(arg_vid, "value")
        if key is None or val_vid is None:
            raise ParseError(f"chart_fold_arg missing key/value at {arg_vid}")
        if key == "lex":
            lex = _walk_expr(t, val_vid)
        elif key == "binary":
            binary = _walk_expr(t, val_vid)
        elif key == "unary":
            unary = _walk_expr(t, val_vid)
        elif key == "start":
            start_text = t.text(val_vid)
            try:
                start = int(start_text)
            except ValueError:
                start = start_text
        elif key == "depth":
            depth = int(t.text(val_vid))
        elif key == "effect_depth":
            effect_depth = int(t.text(val_vid))
    if lex is None:
        raise ParseError(f"chart_fold missing lex= at {vid}")
    return ExprChartFold(
        lex=lex,
        binary=binary,
        unary=unary,
        start=start,
        depth=depth,
        effect_depth=effect_depth,
        line=line,
        col=col,
    )


def _ident_list_to_tuple(t: _Tree, vid: str) -> tuple[str, ...]:
    if t.kind(vid) == "ident_list":
        return tuple(t.text(c) for c in t.positional(vid))
    return (t.text(vid),)


# ---------------------------------------------------------------------------
# let-arithmetic
# ---------------------------------------------------------------------------


_BINARY_OPERATORS = frozenset(
    (
        "+",
        "-",
        "*",
        "/",
        "%",
        "==",
        "!=",
        "<",
        "<=",
        ">",
        ">=",
        ">>",
        "<<",
        "@",
        "&&",
        "||",
        "++",
        "\\",
    )
)


_QIEC_STATIC_WALKERS: dict[str, Callable[[_Tree, str], QiecStaticArgument]] = {}
"""The walker of a ``qiec_static_argument`` wrapper, registered by the QIEC
parser module on import for the same reason as `_QIEC_VALUE_WALKERS`."""


_QIEC_VALUE_WALKERS: dict[str, Callable[[_Tree, str], LetExprNode]] = {}
"""Walkers for the QIEC value forms that sit inside the expression tree.

The QIEC parser module registers them when it is imported. They are kept
out of this module because they read QIEC type syntax, whose walkers read
expressions in turn.
"""


def _walk_let_arguments(
    t: _Tree, vid: str, field: str = "args"
) -> tuple[tuple[LetExprNode, ...], tuple[str, ...]]:
    """Walk the arguments of an application, positional or named.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The application vertex.
    field : str
        The field its arguments sit under.

    Returns
    -------
    tuple[tuple[LetExprNode, ...], tuple[str, ...]]
        The argument values in written order, and their parallel names
        with an empty name for a positional argument; the names are empty
        when every argument is positional.
    """
    args: list[LetExprNode] = []
    names: list[str] = []
    for argument in t.fields(vid, field):
        if t.kind(argument) == "let_named_argument":
            names.append(t.text(_required_field(t, argument, "name")))
            args.append(_walk_let_arith(t, _required_field(t, argument, "value")))
        else:
            names.append("")
            args.append(_walk_let_arith(t, argument))
    return tuple(args), tuple(names) if any(names) else ()


def _symbol_reference(text: str) -> str:
    """The name a ``symbol_name`` token denotes.

    ``Sigma."tʃ"`` names the member ``tʃ`` of ``Sigma``, spelled as
    `quoted_member_name` spells it, so ``Sigma."a"`` and ``Sigma.a`` are one
    name.

    Parameters
    ----------
    text : str
        The token as written.

    Returns
    -------
    str
        The member name.

    Raises
    ------
    ParseError
        If the quoted member is empty.
    """
    start = text.index('."')
    member = unquote_member(text[start + 1 :])
    if not member:
        raise ParseError(f"{text!r} names an empty member")
    return quoted_member_name(text[:start], member)


def _walk_let_members(
    receiver: LetExprNode,
    members: tuple[str, ...],
    args: tuple[LetExprNode, ...] | None,
    names: tuple[str, ...],
    line: int,
    col: int,
) -> LetExprNode:
    if names:
        raise ParseError(
            f"`.{members[-1]}(...)` at line {line}, col {col}: "
            "a method call takes positional arguments"
        )
    for label in members if args is None else members[:-1]:
        receiver = LetExprProjection(record=receiver, label=label, line=line, col=col)
    if args is None:
        return receiver
    return LetExprMethodCall(
        receiver=receiver, method=members[-1], args=args, line=line, col=col
    )


def _walk_let_arith(t: _Tree, vid: str) -> LetExprNode:
    """Walk a pure-expression vertex into the shared expression tree.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The expression vertex.

    Returns
    -------
    LetExprNode
        The expression node, carrying the vertex's line and column.

    Raises
    ------
    ParseError
        If a required field is absent, an operator is outside the
        grammar's set, or the vertex is not an expression form.
    """
    k = t.kind(vid)
    line, col = t.line_col(vid)
    qiec_walker = _QIEC_VALUE_WALKERS.get(k)
    if qiec_walker is not None:
        return qiec_walker(t, vid)
    if k == "let_paren":
        return _walk_let_arith(t, t.positional(vid)[0])
    if k == "let_var":
        return LetExprVar(name=t.text(vid), line=line, col=col)
    if k == "let_symbol":
        name = _symbol_reference(t.text(_required_field(t, vid, "name")))
        return LetExprVar(name=name, line=line, col=col)
    if k in ("integer", "float", "signed_number", "let_literal"):
        text = t.text(vid)
        integral = not any(character in text for character in ".eE")
        return LetExprLiteral(
            value=int(text) if integral else float(text),
            integral=integral,
            line=line,
            col=col,
        )
    if k == "let_imaginary":
        return LetExprImaginary(value=float(t.text(vid)[:-1]), line=line, col=col)
    if k == "let_bool":
        return LetExprBool(value=t.text(vid) == "true", line=line, col=col)
    if k == "let_unit":
        return LetExprUnit(line=line, col=col)
    if k == "let_tuple":
        return LetExprTuple(
            items=tuple(_walk_let_arith(t, iv) for iv in t.fields(vid, "items")),
            line=line,
            col=col,
        )
    if k in ("let_string", "string"):
        text = t.text(vid)
        if text.startswith('"') and text.endswith('"'):
            text = text[1:-1]
        return LetExprString(value=text, line=line, col=col)
    if k == "let_unary":
        operand_vid = t.field(vid, "operand")
        if operand_vid is None:
            raise ParseError(f"let_unary missing operand at {vid}")
        op = t.consts(vid).get("field:op", "-")
        if op not in ("-", "not"):
            raise ParseError(f"unexpected let_unary op {op!r} at {vid}")
        return LetExprUnaryOp(
            operand=_walk_let_arith(t, operand_vid),
            op=op,  # type: ignore[arg-type]
            line=line,
            col=col,
        )
    if k in ("let_binop", "arrow_compose_expr"):
        left_vid = t.field(vid, "left")
        right_vid = t.field(vid, "right")
        if left_vid is None or right_vid is None:
            raise ParseError(f"let_binop missing field at {vid}")
        op = t.consts(vid).get("field:op")
        if op is None:
            raise ParseError(f"let_binop at {vid} missing field:op constant")
        if op not in _BINARY_OPERATORS:
            raise ParseError(f"unexpected let_binop op {op!r} at {vid}")
        return LetExprBinOp(
            op=op,  # type: ignore[arg-type]
            left=_walk_let_arith(t, left_vid),
            right=_walk_let_arith(t, right_vid),
            line=line,
            col=col,
        )
    if k == "let_call":
        func_vid = _required_field(t, vid, "func")
        args, names = _walk_let_arguments(t, vid)
        reference, members = split_member_path(t, func_vid)
        if members:
            return _walk_let_members(
                LetExprVar(name=reference, line=line, col=col),
                members,
                args,
                names,
                line,
                col,
            )
        return LetExprCall(
            func=reference, args=args, arg_names=names, line=line, col=col
        )
    if k == "let_postfix":
        receiver = _walk_let_arith(t, _required_field(t, vid, "receiver"))
        members = tuple(t.text(_required_field(t, vid, "member")).split("."))
        if t.text(vid).rstrip().endswith(")"):
            args, names = _walk_let_arguments(t, vid)
            return _walk_let_members(receiver, members, args, names, line, col)
        return _walk_let_members(receiver, members, None, (), line, col)
    if k == "let_index":
        array_vid = t.field(vid, "array")
        if array_vid is None:
            raise ParseError(f"let_index missing array at {vid}")
        return LetExprIndex(
            array=_walk_let_arith(t, array_vid),
            indices=tuple(_walk_let_arith(t, iv) for iv in t.fields(vid, "indices")),
            line=line,
            col=col,
        )
    if k == "let_list":
        kids = t.positional(vid)
        return LetExprList(
            items=tuple(_walk_let_arith(t, c) for c in kids), line=line, col=col
        )
    if k == "let_lambda":
        param_vid = t.field(vid, "param")
        body_vid = t.field(vid, "body")
        if param_vid is None or body_vid is None:
            raise ParseError(f"let_lambda missing field at {vid}")
        return LetExprLambda(
            param=t.text(param_vid),
            body=_walk_let_arith(t, body_vid),
            line=line,
            col=col,
        )
    if k == "let_factor":
        binders = tuple(
            LetFactorBinder(
                var=_required_text(t, t.field(bv, "var"), bv, "var"),
                index=_walk_type(t, _required_field(t, bv, "index")),
            )
            for bv in t.fields(vid, "binders")
        )
        cases = tuple(
            LetFactorCase(
                label=int(_required_text(t, t.field(cv, "label"), cv, "label")),
                value=_walk_let_arith(t, _required_field(t, cv, "value")),
            )
            for cv in t.fields(vid, "cases")
        )
        body_vid = t.field(vid, "body")
        body = _walk_let_arith(t, body_vid) if body_vid else None
        return LetExprFactor(
            binders=binders, body=body, cases=cases, line=line, col=col
        )
    raise ParseError(f"unexpected let-expression kind: {k}")


__all__ = []
