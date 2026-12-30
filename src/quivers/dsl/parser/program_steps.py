"""Walkers for program-block steps and program parameters."""

from __future__ import annotations

from typing import Literal, cast

from quivers.dsl.ast_nodes import (
    AxisSpec,
    CallStep,
    DrawArg,
    DrawArgDist,
    DrawArgIndex,
    DrawArgList,
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
    DrawArgValue,
    LetExprBool,
    LetExprCall,
    LetExprIndex,
    LetExprLiteral,
    LetExprNode,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprUnit,
    LetExprVar,
    LetStep,
    MarginalizeStep,
    MorphismParam,
    ObjectParam,
    ObserveStep,
    OptionList,
    OptionName,
    ProgramParam,
    ProgramStep,
    QiecAnnotatedValue,
    ReturnStep,
    SampleStep,
    ScalarParam,
    ReportStep,
    ScoreStep,
)
from quivers.dsl.ast_nodes.program_steps import MODEL_BIND_OPERATIONS, ApplyBinding
from quivers.dsl.parser._helpers import _required_field
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.expressions import _walk_let_arith, _walk_type
from quivers.dsl.parser.options import _walk_option_block
from quivers.dsl.parser.qiec import (
    _walk_binding_head,
    _walk_call_computation,
    _walk_static_arguments,
    _walk_value,
)
from quivers.dsl.parser.qiec import _walk_type as _walk_qiec_type

# ---------------------------------------------------------------------------
# program step dispatch
# ---------------------------------------------------------------------------


def _walk_draw_arg(t: _Tree, vid: str) -> DrawArg:
    """Walk an argument of a draw step into a `DrawArg`.

    An argument is a value expression, positional or named. A name, a
    number, a list, an entry of a named table and a call each have a form of
    their own, whose parts are walked in turn: the call may be of a
    distribution, which the parse does not tell from any other call. Any
    other expression walks to a `DrawArgValue`, and parentheses group.

    Parameters
    ----------
    t : _Tree
        The parse.
    vid : str
        The argument's vertex.

    Returns
    -------
    DrawArg
        The argument.

    Raises
    ------
    ParseError
        If the vertex is no value expression, or lacks a field the grammar
        requires.
    """
    k = t.kind(vid)
    line, col = t.line_col(vid)
    if k == "let_named_argument":
        return DrawArgNamed(
            parameter=t.text(_required_field(t, vid, "name")),
            value=_walk_draw_arg(t, _required_field(t, vid, "value")),
            line=line,
            col=col,
        )
    if k == "let_paren":
        return _walk_draw_arg(t, t.positional(vid)[0])
    if k == "let_list":
        return DrawArgList(
            items=tuple(_walk_draw_arg(t, item) for item in t.positional(vid)),
            line=line,
            col=col,
        )
    expression = _walk_let_arith(t, vid)
    match expression:
        case LetExprVar():
            return DrawArgName(text=expression.name)
        case LetExprBool():
            return DrawArgName(text="true" if expression.value else "false")
        case LetExprUnit():
            return DrawArgName(text="unit")
        case LetExprLiteral():
            return DrawArgScalar(value=expression.value)
        case LetExprUnaryOp(op="-", operand=LetExprLiteral() as literal):
            return DrawArgScalar(value=-literal.value)
        case LetExprIndex(array=LetExprVar() as table):
            return DrawArgIndex(
                name=table.name, indices=expression.indices, line=line, col=col
            )
        case LetExprCall():
            return DrawArgDist(
                family=expression.func,
                args=tuple(_walk_draw_arg(t, item) for item in t.fields(vid, "args")),
            )
    return DrawArgValue(value=expression, line=line, col=col)


def _walk_initializer_arg(t: _Tree, vid: str) -> DrawArg:
    """Walk an argument of a morphism's initializer into a `DrawArg`.

    An identifier walks to a `DrawArgName`, a numeric literal to a
    `DrawArgScalar`, a list literal to a `DrawArgList` and a nested
    ``Family(...)`` to a `DrawArgDist`, each over its walked parts. An
    indexed name walks to a `DrawArgIndex` over the let expressions of its
    indices, and a named argument to a `DrawArgNamed` around its value.

    Parameters
    ----------
    t : _Tree
        The parse.
    vid : str
        The argument's vertex.

    Returns
    -------
    DrawArg
        The argument.

    Raises
    ------
    ParseError
        If the vertex is no argument, or lacks a field the grammar requires.
    """
    k = t.kind(vid)
    if k == "named_draw_arg":
        pv = t.field(vid, "parameter")
        vv = t.field(vid, "value")
        if pv is None or vv is None:
            raise ParseError(f"named_draw_arg malformed at {vid}")
        line, col = t.line_col(vid)
        return DrawArgNamed(
            parameter=t.text(pv),
            value=_walk_initializer_arg(t, vv),
            line=line,
            col=col,
        )
    if k == "identifier":
        return DrawArgName(text=t.text(vid))
    if k in ("signed_number", "integer", "float"):
        text = t.text(vid)
        value = float(text) if any(char in text for char in ".eE") else int(text)
        return DrawArgScalar(value=value)
    if k == "bracket_index_arg":
        nv = t.field(vid, "name")
        if nv is None:
            raise ParseError(f"bracket_index_arg malformed at {vid}")
        line, col = t.line_col(vid)
        return DrawArgIndex(
            name=t.text(nv),
            indices=tuple(_walk_let_arith(t, iv) for iv in t.fields(vid, "indices")),
            line=line,
            col=col,
        )
    if k == "family_call_arg":
        fv = t.field(vid, "family")
        if fv is None:
            raise ParseError(f"family_call_arg malformed at {vid}")
        family = t.text(fv)
        args = tuple(_walk_initializer_arg(t, av) for av in t.fields(vid, "args"))
        return DrawArgDist(family=family, args=args)
    if k == "list_arg":
        items = tuple(
            _walk_initializer_arg(t, cv)
            for cv in t.positional(vid)
            if t.kind(cv) not in ("[", "]", ",")
        )
        line, col = t.line_col(vid)
        return DrawArgList(items=items, line=line, col=col)
    raise ParseError(f"unexpected initializer argument kind: {k}")


def _walk_program_step(t: _Tree, vid: str) -> ProgramStep:
    k = t.kind(vid)
    if k == "sample_step":
        return _walk_sample_step(t, vid)
    if k == "observe_step":
        return _walk_observe_step(t, vid)
    if k == "marginalize_step":
        return _walk_marginalize_step(t, vid)
    if k == "let_step":
        return _walk_let_step(t, vid)
    if k == "report_step":
        return _walk_report_step(t, vid)
    if k == "call_step":
        return _walk_call_step(t, vid)
    if k == "score_step":
        return _walk_score_step(t, vid)
    if k == "return_step":
        return _walk_return_step(t, vid)
    raise ParseError(f"unexpected program step kind: {k}")


def _walk_sample_step(t: _Tree, vid: str) -> SampleStep:
    line, col = t.line_col(vid)
    vars_vid = t.field(vid, "vars")
    if vars_vid is None:
        raise ParseError(f"sample_step missing vars at {vid}")
    vars_t = _walk_var_pattern(t, vars_vid)
    operation_vid = t.field(vid, "operation")
    operation = t.text(operation_vid) if operation_vid is not None else None
    if operation not in MODEL_BIND_OPERATIONS:
        raise ParseError(
            f"line {line}, column {col}: a program step binds with sample, "
            f"program, or apply, not with {operation!r}"
        )
    morph_vid = t.field(vid, "morphism")
    if morph_vid is None:
        raise ParseError(f"sample_step missing morphism at {vid}")
    index_vid = t.field(vid, "index")
    index = _walk_type(t, index_vid) if index_vid else None
    args_vids = t.fields(vid, "args")
    args = tuple(_walk_draw_arg(t, av) for av in args_vids) if args_vids else None
    options_vid = t.field(vid, "options")
    if operation in ("apply", "program"):
        # The bracket block of an apply step or of a draw from a program
        # binds the input labels of the definition or the program; it
        # carries no draw options.
        bindings = _walk_apply_bindings(t, options_vid) if options_vid else ()
        options: tuple = ()
    else:
        bindings = ()
        options = _walk_option_block(t, options_vid) if options_vid else ()
    axes = _extract_axes(options)
    return SampleStep(
        vars=vars_t,
        morphism=t.text(morph_vid),
        operation=cast(Literal["sample", "program", "apply"], operation),
        args=args,
        static_args=_walk_static_arguments(t, vid, "static_args"),
        index=index,
        axes=axes,
        options=options,
        bindings=bindings,
        line=line,
        col=col,
    )


def _walk_apply_bindings(t: _Tree, vid: str) -> tuple[ApplyBinding, ...]:
    """Walk the bracket block of an apply step, a program draw, or a call.

    Each entry ``label = value`` binds an input label of the applied
    definition or the program to a name or a number; a bare ``label``
    is the pun ``label = label``. The label is read as written, and the
    value through the name view, so a pun whose name resolution renames
    the name it reads keeps its label.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``option_block`` vertex.

    Returns
    -------
    tuple[ApplyBinding, ...]
        The bindings, in source order.

    Raises
    ------
    ParseError
        If a label is bound twice, or an entry's value is neither a name
        nor a number.
    """
    bindings: list[ApplyBinding] = []
    for entry in t.positional(vid):
        if t.kind(entry) != "option_entry":
            continue
        key = t.field(entry, "key")
        if key is None:
            raise ParseError(f"option_entry missing key at {entry}")
        consts = t.consts(key)
        label = t.source[int(consts["start-byte"]) : int(consts["end-byte"])].decode(
            "utf-8"
        )
        line, col = t.line_col(entry)
        if any(binding.label == label for binding in bindings):
            raise ParseError(
                f"line {line}, column {col}: the step binds {label!r} twice"
            )
        value_vid = t.field(entry, "value")
        value: LetExprNode
        if value_vid is None:
            value = LetExprVar(name=t.text(key), line=line, col=col)
        elif t.kind(value_vid) == "identifier":
            value = LetExprVar(name=t.text(value_vid), line=line, col=col)
        elif t.kind(value_vid) == "signed_number":
            text = t.text(value_vid)
            integral = all(character in "-0123456789" for character in text)
            value = LetExprLiteral(
                value=int(text) if integral else float(text),
                integral=integral,
                line=line,
                col=col,
            )
        else:
            raise ParseError(
                f"line {line}, column {col}: the binding {label!r} is "
                f"bound to {t.text(value_vid)!r}; bind a name or a number, and "
                f"compute any other value with a `let` before the step"
            )
        bindings.append(ApplyBinding(label=label, value=value, line=line, col=col))
    return tuple(bindings)


def _extract_axes(options: tuple):
    """Lift ``over=...`` / ``iid_over=...`` options into an `AxisSpec`.

    ``over`` and ``iid_over`` may each be a single identifier
    (``over=Topic``) or a list of identifiers (``over=[Doc, Topic]``).
    """
    over_names: tuple[str, ...] = ()
    iid_names: tuple[str, ...] = ()
    line = col = 0
    for entry in options:
        v = entry.value
        if entry.key == "over":
            if isinstance(v, OptionName):
                over_names = (v.value,)
            elif isinstance(v, OptionList):
                over_names = tuple(
                    it.value for it in v.items if isinstance(it, OptionName)
                )
            line, col = entry.line, entry.col
        elif entry.key == "iid_over":
            if isinstance(v, OptionName):
                iid_names = (v.value,)
            elif isinstance(v, OptionList):
                iid_names = tuple(
                    it.value for it in v.items if isinstance(it, OptionName)
                )
    if not over_names and not iid_names:
        return None
    return AxisSpec(over=over_names, iid_over=iid_names, line=line, col=col)


def _walk_observe_step(t: _Tree, vid: str) -> ObserveStep:
    line, col = t.line_col(vid)
    vars_vid = t.field(vid, "vars")
    morph_vid = t.field(vid, "morphism")
    if vars_vid is None or morph_vid is None:
        raise ParseError(f"observe_step missing vars/morphism at {vid}")
    vars_t = _walk_var_pattern(t, vars_vid)
    index_vid = t.field(vid, "index")
    index = _walk_type(t, index_vid) if index_vid else None
    args_vids = t.fields(vid, "args")
    args = tuple(_walk_draw_arg(t, av) for av in args_vids) if args_vids else None
    options_vid = t.field(vid, "options")
    options = _walk_option_block(t, options_vid) if options_vid else ()
    via, via_axes = _extract_via(options)
    return ObserveStep(
        vars=vars_t,
        morphism=t.text(morph_vid),
        args=args,
        static_args=_walk_static_arguments(t, vid, "static_args"),
        index=index,
        via=via,
        via_axes=via_axes,
        options=options,
        line=line,
        col=col,
    )


def _extract_via(
    options: tuple,
) -> tuple[str | None, tuple[str, ...] | None]:
    """Lift the ``via=`` option key into dedicated ``via`` / ``via_axes``
    AST fields. ``via=idx`` -> ``via='idx'``; ``via=[a, b]`` ->
    ``via_axes=('a', 'b')``."""
    for entry in options:
        if entry.key != "via":
            continue
        v = entry.value
        if isinstance(v, OptionName):
            return v.value, None
        if isinstance(v, OptionList):
            axes = []
            for item in v.items:
                if isinstance(item, OptionName):
                    axes.append(item.value)
            if axes:
                return None, tuple(axes)
    return None, None


def _walk_marginalize_step(t: _Tree, vid: str) -> MarginalizeStep:
    line, col = t.line_col(vid)
    var_vid = t.field(vid, "var")
    morph_vid = t.field(vid, "morphism")
    if var_vid is None or morph_vid is None:
        raise ParseError(f"marginalize_step missing var/morphism at {vid}")
    index_vid = t.field(vid, "index")
    index = _walk_type(t, index_vid) if index_vid else None
    args_vids = t.fields(vid, "args")
    args = tuple(_walk_draw_arg(t, av) for av in args_vids) if args_vids else None
    options_vid = t.field(vid, "options")
    options = _walk_option_block(t, options_vid) if options_vid else ()
    over, over_objs, reduction = _extract_marginalize_options(options)
    scope = tuple(_walk_program_step(t, sv) for sv in t.fields(vid, "scope"))
    return MarginalizeStep(
        var=t.text(var_vid),
        morphism=t.text(morph_vid),
        args=args,
        static_args=_walk_static_arguments(t, vid, "static_args"),
        index=index,
        over=over,
        over_objs=over_objs,
        reduction=reduction,
        options=options,
        scope=scope,
        line=line,
        col=col,
    )


def _extract_marginalize_options(
    options: tuple,
) -> tuple[str | None, tuple[str, ...] | None, str | None]:
    """Pull ``over=...`` / ``over=[...]`` / ``reduction=...`` keys out of
    a parsed option block into the dedicated AST fields. ``over=A``
    becomes ``over='A'``; ``over=[A, B]`` becomes
    ``over_objs=('A','B')``; ``reduction=logsumexp`` becomes
    ``reduction='logsumexp'``."""
    over: str | None = None
    over_objs: tuple[str, ...] | None = None
    reduction: str | None = None
    for entry in options:
        v = entry.value
        if entry.key == "over":
            if isinstance(v, OptionName):
                over = v.value
            elif isinstance(v, OptionList):
                names: list[str] = []
                for item in v.items:
                    if isinstance(item, OptionName):
                        names.append(item.value)
                if names:
                    over_objs = tuple(names)
        elif entry.key == "reduction":
            if isinstance(v, OptionName):
                reduction = v.value
    return over, over_objs, reduction


def _walk_let_step(t: _Tree, vid: str) -> LetStep:
    """Walk ``let s = v``, or ``let s : T = v``, which binds ``(v : T)``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``let_step`` vertex.

    Returns
    -------
    LetStep
        The step; a stated type wraps the value in a ``QiecAnnotatedValue``
        and marks the step annotated.

    Raises
    ------
    ParseError
        If the bound value is not a model value.
    """
    line, col = t.line_col(vid)
    binder, value_vid = _walk_binding_head(t, vid, "value")
    value = _walk_value(t, value_vid)
    if not isinstance(value, LetExprNode):
        raise ParseError(f"let_step binds a non-model value at {vid}")
    type_vid = t.field(vid, "type")
    if type_vid is not None:
        value_line, value_col = t.line_col(value_vid)
        value = QiecAnnotatedValue(
            value=value,
            type_expr=_walk_qiec_type(t, type_vid),
            line=value_line,
            col=value_col,
        )
    return LetStep(
        name=binder.name,
        value=value,
        line=line,
        col=col,
        annotated=type_vid is not None,
    )


def _walk_report_step(t: _Tree, vid: str) -> ReportStep:
    line, col = t.line_col(vid)
    name_vid = t.field(vid, "name")
    value_vid = t.field(vid, "value")
    if name_vid is None or value_vid is None:
        raise ParseError(f"report_step missing name/value at {vid}")
    return ReportStep(
        name=t.text(name_vid),
        value=_walk_let_arith(t, value_vid),
        line=line,
        col=col,
    )


def _walk_call_step(t: _Tree, vid: str) -> CallStep:
    line, col = t.line_col(vid)
    binder, call_vid = _walk_binding_head(t, vid, "call")
    if t.kind(call_vid) != "qiec_call_computation":
        raise ParseError(f"call_step binds a non-call at {vid}")
    call = _walk_call_computation(t, call_vid)
    # The call's bracket block binds the called program's input labels.
    bindings_vid = t.field(call_vid, "bindings")
    bindings = _walk_apply_bindings(t, bindings_vid) if bindings_vid else ()
    return CallStep(name=binder.name, call=call, bindings=bindings, line=line, col=col)


def _walk_score_step(t: _Tree, vid: str) -> ScoreStep:
    line, col = t.line_col(vid)
    name_vid = t.field(vid, "name")
    value_vid = t.field(vid, "value")
    if name_vid is None or value_vid is None:
        raise ParseError(f"score_step missing name/value at {vid}")
    return ScoreStep(
        name=t.text(name_vid),
        value=_walk_let_arith(t, value_vid),
        line=line,
        col=col,
    )


def _walk_return_step(t: _Tree, vid: str) -> ReturnStep:
    """Walk ``return e``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``return_step`` vertex.

    Returns
    -------
    ReturnStep
        The step: the variables of a returned name or tuple of names, the
        labelled outputs of ``(a: x, b: y)``, or any other returned value.

    Raises
    ------
    ParseError
        If the step has no returned value.
    """
    line, col = t.line_col(vid)
    return_vid = t.field(vid, "return")
    if return_vid is None:
        raise ParseError(f"return_step missing return at {vid}")
    if t.kind(return_vid) == "return_labeled_tuple":
        labels: list[str] = []
        names: list[str] = []
        for entry in t.positional(return_vid):
            if t.kind(entry) != "return_label_entry":
                continue
            labels.append(t.text(_required_field(t, entry, "label")))
            names.append(t.text(_required_field(t, entry, "var")))
        return ReturnStep(vars=tuple(names), labels=tuple(labels), line=line, col=col)
    value = _walk_value(t, return_vid)
    if isinstance(value, LetExprVar):
        return ReturnStep(vars=(value.name,), line=line, col=col)
    if isinstance(value, LetExprTuple) and all(
        isinstance(item, LetExprVar) for item in value.items
    ):
        return ReturnStep(
            vars=tuple(cast(LetExprVar, item).name for item in value.items),
            line=line,
            col=col,
        )
    return ReturnStep(value=value, line=line, col=col)


# ---------------------------------------------------------------------------
# patterns
# ---------------------------------------------------------------------------


def _walk_var_pattern(t: _Tree, vid: str) -> tuple[str, ...]:
    k = t.kind(vid)
    if k == "identifier":
        return (t.text(vid),)
    if k == "var_tuple":
        return tuple(t.text(c) for c in t.positional(vid) if t.kind(c) == "identifier")
    raise ParseError(f"unexpected var pattern kind: {k}")


# ---------------------------------------------------------------------------
# program params (parametric programs)
# ---------------------------------------------------------------------------


def _walk_program_param(t: _Tree, vid: str) -> ProgramParam:
    k = t.kind(vid)
    line, col = t.line_col(vid)
    if k == "identifier":
        # Concrete program: bare-identifier parameter naming a domain
        # factor. Treated as an ObjectParam over the FinSet/Space/Object
        # universe; the compiler refines based on context.
        return ObjectParam(
            name=t.text(vid),
            universe="Object",
            line=line,
            col=col,
        )
    if k == "typed_program_param":
        name_vid = t.field(vid, "name")
        kind_vid = t.field(vid, "kind")
        if name_vid is None or kind_vid is None:
            raise ParseError(f"typed_program_param missing name/kind at {vid}")
        name = t.text(name_vid)
        kk = t.kind(kind_vid)
        if kk == "object_kind":
            kids = t.positional(kind_vid)
            universe_text = t.text(kids[0]) if kids else t.text(kind_vid)
            return ObjectParam(
                name=name,
                universe=cast('Literal["FinSet", "Space", "Object"]', universe_text),
                line=line,
                col=col,
            )
        if kk == "scalar_kind":
            kids = t.positional(kind_vid)
            scalar_text = t.text(kids[0]) if kids else t.text(kind_vid)
            return ScalarParam(
                name=name,
                scalar_kind=cast('Literal["Real", "Nat"]', scalar_text),
                line=line,
                col=col,
            )
        if kk == "morphism_kind":
            dom_vid = t.field(kind_vid, "domain")
            cod_vid = t.field(kind_vid, "codomain")
            if dom_vid is None or cod_vid is None:
                raise ParseError(f"morphism_kind missing domain/codomain at {kind_vid}")
            return MorphismParam(
                name=name,
                domain=_walk_type(t, dom_vid),
                codomain=_walk_type(t, cod_vid),
                line=line,
                col=col,
            )
        raise ParseError(f"unexpected param kind: {kk}")
    raise ParseError(f"unexpected _program_param kind: {k}")


__all__ = []
