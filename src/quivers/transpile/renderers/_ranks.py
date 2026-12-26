"""The array rank of a let expression in a rendered program.

A let builtin that reduces (``sum``, ``mean``, ``prod``, ``max``, ``min``,
``logsumexp``) collapses the last axis of its argument, and a rowwise one
(``softmax``, ``log_softmax``, ``cumsum``, ``sort``, ``normalize``) acts
along it; the checked elaboration, the reference machine, and the
compiled runtime all read them so. A renderer has to know how many axes
the argument carries to spell that reduction in the target: a vector
reduces to a number under any target's whole-array reduction, while an
argument of two or more axes needs the target's reduction along its last
axis. This module computes the argument's rank from the plates the plan
records for every bound name, which the plan reads off the checked types.
"""

from __future__ import annotations

from quivers.dsl.ast_nodes.objects import DiscreteConstructor, ObjectExpr, TypeName
from quivers.dsl.let_expr_traversal import let_expr_children
from quivers.qiec.families import FAMILIES
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile._builtin_spellings import kernel_native, require_kernel_ranks
from quivers.transpile.ir import ConstraintSpec, IRDataInput, event_dim_of

from collections.abc import Mapping

from quivers.dsl.ast_nodes import (
    LetExprBinOp,
    LetExprCall,
    LetExprFactor,
    LetExprIndex,
    LetExprList,
    LetExprLiteral,
    LetExprString,
    LetExprNode,
    LetExprUnaryOp,
    LetExprVar,
)
from quivers.transpile.ir import (
    Dim,
    IRArg,
    IRArgRef,
    IRDeterministic,
    IRMarginalize,
    IRNode,
    IRObserve,
    IRProgram,
    IRQiecValueExpr,
    IRSample,
    IRScore,
    LetExprAffineMap,
    Plate,
)

#: Let calls that collapse their argument's last axis.
LAST_AXIS_REDUCTIONS: frozenset[str] = frozenset(
    {"sum", "mean", "prod", "max", "min", "logsumexp", "_qvr_logsumexp_last"}
)


def _plate_rank(plate: Plate) -> int:
    """The number of axes a value bound over a plate carries.

    Parameters
    ----------
    plate : Plate
        The binding's plate.

    Returns
    -------
    int
        Its batch axes and its event axes together.
    """
    return len(plate.batch_dims) + len(plate.event_dims)


def name_rank_map(ir: IRProgram) -> dict[str, int]:
    """Map every name the plan binds to the rank of its value.

    Parameters
    ----------
    ir : IRProgram
        The plan.

    Returns
    -------
    dict[str, int]
        Each input's, site's, and deterministic's batch and event axes
        together; a score's value is a number.
    """
    ranks: dict[str, int] = {item.name: _plate_rank(item.plate) for item in ir.inputs}
    _walk_ranks(ir.body, ranks)
    return ranks


def name_plate_map(ir: IRProgram) -> dict[str, Plate]:
    """Map every IR-bound name to the [`Plate`][quivers.transpile.ir.Plate]
    its binding site declares.

    The marginalize lowering reads both halves: the batch dims decide
    whether a weight tensor is grouped over the marginalize grouping
    axis (and so needs the observe's `via` index to reach the
    observation axis), and the trailing event extent supplies the
    class count of a `class_index` atom set.

    Parameters
    ----------
    ir : IRProgram
        The plan.

    Returns
    -------
    dict[str, Plate]
        Each input's, site's, deterministic's and marginalized latent's
        plate, by name.
    """
    out: dict[str, Plate] = {}
    for inp in ir.inputs:
        out[inp.name] = inp.plate
    _walk_for_name_plates(ir.body, out)
    return out


def _walk_for_name_plates(body: tuple[IRNode, ...], out: dict[str, Plate]) -> None:
    for node in body:
        if isinstance(node, (IRSample, IRObserve, IRDeterministic)):
            out[node.name] = node.plate
        elif isinstance(node, IRMarginalize):
            out[node.latent] = node.plate
            _walk_for_name_plates(node.scope, out)


def carried_dims(arg: IRArg, name_plates: Mapping[str, Plate]) -> tuple[Dim, ...]:
    """The axes a family argument's value carries, outermost first.

    A reference carries every axis of the name it reads, batch then
    event. A gather ``mu[z]`` reads ``mu`` at one index per indexed
    axis, so each gathered element carries the axes of ``mu`` after
    those: none for an entry of a vector, the columns for a row of a
    matrix. The index's own axes lead the gathered value and are the
    plate the site iterates, so they are not among the carried axes.
    Any other argument (a literal, a list, an expression) carries none
    a plate states.

    Parameters
    ----------
    arg : IRArg
        The argument.
    name_plates : Mapping[str, Plate]
        The plate of each name the plan binds.

    Returns
    -------
    tuple[Dim, ...]
        The axes the argument's value carries beyond the plate the site
        iterates.
    """
    if not isinstance(arg, IRArgRef):
        return ()
    plate = name_plates.get(arg.name)
    if plate is None:
        return ()
    axes = (*plate.batch_dims, *plate.event_dims)
    return axes[len(arg.indices) :] if arg.indices else axes


def carries_event_dims(
    args: tuple[IRArg, ...],
    event_dims: tuple[Dim, ...],
    name_plates: Mapping[str, Plate],
) -> bool:
    """Whether some argument's value already ends in a site's event axes.

    A family whose argument carries the site's event axes draws those
    axes from the argument itself, so the site lifts them into its event
    with no broadcast of the family to their extents.

    Parameters
    ----------
    args : tuple[IRArg, ...]
        The family's arguments.
    event_dims : tuple[Dim, ...]
        The event axes the site lifts.
    name_plates : Mapping[str, Plate]
        The plate of each name the plan binds.

    Returns
    -------
    bool
        Whether an argument's carried axes end in ``event_dims``.
    """
    if not event_dims:
        return False
    names = tuple(str(dim.name) for dim in event_dims)
    for arg in args:
        carried = tuple(str(dim.name) for dim in carried_dims(arg, name_plates))
        if len(carried) >= len(names) and carried[len(carried) - len(names) :] == names:
            return True
    return False


def _walk_ranks(body: tuple[IRNode, ...], ranks: dict[str, int]) -> None:
    """Record the ranks of the names a body binds.

    Parameters
    ----------
    body : tuple[IRNode, ...]
        The nodes.
    ranks : dict[str, int]
        The map, extended in place.
    """
    for node in body:
        if isinstance(node, IRSample | IRObserve | IRDeterministic):
            ranks[node.name] = _plate_rank(node.plate)
        elif isinstance(node, IRMarginalize):
            ranks[node.latent] = 0
            _walk_ranks(node.scope, ranks)
        elif isinstance(node, IRScore):
            ranks[node.name] = 0


def let_expr_rank(expr: LetExprNode, ranks: Mapping[str, int]) -> int:
    """The number of axes a let expression's value carries.

    Parameters
    ----------
    expr : LetExprNode
        The expression.
    ranks : Mapping[str, int]
        The rank of each name it may read; a name absent from it (a
        factor binder, a loop index, a number) is rank zero.

    Returns
    -------
    int
        The rank: a name's own; the wider operand's under a binary
        operator; one fewer than the argument's under a one-argument
        reduction; the argument's under any other call; the array's
        less one per index, plus each index's own rank, under a
        subscript; one more than the widest item for a list; and one
        axis per binder over the body's for a factor.
    """
    if isinstance(expr, LetExprVar):
        return ranks.get(expr.name, 0)
    if isinstance(expr, LetExprBinOp):
        return max(let_expr_rank(expr.left, ranks), let_expr_rank(expr.right, ranks))
    if isinstance(expr, LetExprUnaryOp):
        return let_expr_rank(expr.operand, ranks)
    if isinstance(expr, LetExprCall):
        inner = max((let_expr_rank(arg, ranks) for arg in expr.args), default=0)
        if expr.func in LAST_AXIS_REDUCTIONS and len(expr.args) == 1:
            return max(0, inner - 1)
        return inner
    if isinstance(expr, LetExprIndex):
        rank = let_expr_rank(expr.array, ranks)
        for index in expr.indices:
            rank = max(0, rank - 1) + let_expr_rank(index, ranks)
        return rank
    if isinstance(expr, LetExprList):
        return 1 + max((let_expr_rank(item, ranks) for item in expr.items), default=0)
    if isinstance(expr, LetExprFactor):
        if expr.body is not None:
            return len(expr.binders) + let_expr_rank(expr.body, ranks)
        return len(expr.binders) + max(
            (let_expr_rank(case.value, ranks) for case in expr.cases), default=0
        )
    if isinstance(expr, LetExprAffineMap):
        return 1
    return 0


def reduces_last_of_several_axes(expr: LetExprCall, ranks: Mapping[str, int]) -> bool:
    """Whether a reduction must name the last axis of its argument.

    Parameters
    ----------
    expr : LetExprCall
        The call.
    ranks : Mapping[str, int]
        The rank of each name the argument may read.

    Returns
    -------
    bool
        True for a one-argument reduction whose argument has two or
        more axes, where a target's whole-array reduction would collapse
        more than the last one.
    """
    return (
        expr.func in LAST_AXIS_REDUCTIONS
        and len(expr.args) == 1
        and let_expr_rank(expr.args[0], ranks) >= 2
    )


def several_axis_reductions(
    expr: LetExprNode, ranks: Mapping[str, int]
) -> tuple[LetExprCall, ...]:
    """Every reduction in an expression whose argument has several axes.

    Parameters
    ----------
    expr : LetExprNode
        The expression.
    ranks : Mapping[str, int]
        The rank of each name it may read.

    Returns
    -------
    tuple[LetExprCall, ...]
        The reductions that must name their argument's last axis, in
        preorder.
    """
    found: list[LetExprCall] = []
    if isinstance(expr, LetExprCall):
        if reduces_last_of_several_axes(expr, ranks):
            found.append(expr)
        children: tuple[LetExprNode, ...] = expr.args
    elif isinstance(expr, LetExprBinOp):
        children = (expr.left, expr.right)
    elif isinstance(expr, LetExprUnaryOp):
        children = (expr.operand,)
    elif isinstance(expr, LetExprIndex):
        children = (expr.array, *expr.indices)
    elif isinstance(expr, LetExprList):
        children = expr.items
    elif isinstance(expr, LetExprFactor):
        children = (
            (expr.body,)
            if expr.body is not None
            else tuple(case.value for case in expr.cases)
        )
    else:
        children = ()
    for child in children:
        found.extend(several_axis_reductions(child, ranks))
    return tuple(found)


def classify_bindings(
    ir: IRProgram,
) -> tuple[frozenset[str], frozenset[str]]:
    """Classify every bindable name in an IR program as scalar and / or bound.

    Returns ``(scalar_refs, bound_refs)``. A name is *bound* when the
    program introduces it (a data input, sample, observe, deterministic
    let, or marginalize latent). A bound name is *scalar* when it is
    rank-0: an empty plate plus a scalar-support constraint for the
    stochastic / input bindings, and an empty plate whose let-expression
    is not a vector-producing list / factor construct for the
    deterministic ones. A let-bound scalar literal thus lands in
    `scalar_refs` exactly like a free scalar input. Renderers can thus
    apply their broadcast policy to both.

    Parameters
    ----------
    ir : IRProgram
        Checked renderer plan, including nested marginal scopes.

    Returns
    -------
    tuple[frozenset[str], frozenset[str]]
        Scalar references and all bound references, respectively.
    """
    scalar: set[str] = set()
    bound: set[str] = set()

    def _record_stochastic(name: str, plate: Plate, constraint: ConstraintSpec) -> None:
        bound.add(name)
        if (not plate.batch_dims and not plate.event_dims) and (
            event_dim_of(constraint.to_constraint()) == 0
        ):
            scalar.add(name)

    def _visit(nodes: tuple[IRNode, ...]) -> None:
        for node in nodes:
            if isinstance(node, (IRDataInput, IRSample, IRObserve)):
                _record_stochastic(node.name, node.plate, node.constraint)
            elif isinstance(node, IRDeterministic):
                bound.add(node.name)
                if (
                    not node.plate.batch_dims and not node.plate.event_dims
                ) and not isinstance(node.expr, (LetExprList, LetExprFactor)):
                    scalar.add(node.name)
            elif isinstance(node, IRMarginalize):
                _record_stochastic(node.latent, node.plate, node.constraint)
                _visit(node.scope)

    _visit(ir.inputs)
    _visit(ir.body)
    return frozenset(scalar), frozenset(bound)


_EVENT_REDUCTIONS = frozenset({"sum", "mean", "prod", "max", "min"})


def let_event_rank(expr: LetExprNode, ranks: Mapping[str, int]) -> int:
    """Infer the event rank of a let-expression at emit time.

    Leaf variables read their rank from the supplied event-rank map;
    compound expressions share one structural walk across targets: binary operators broadcast to the wider
    operand, unary minus and elementwise math preserve the rank, a
    reducing primitive collapses to 0, and each index a subscript
    supplies consumes one axis.

    Parameters
    ----------
    expr : LetExprNode
        Renderer expression.
    ranks : Mapping[str, int]
        Event-rank hints from checked bindings.

    Returns
    -------
    int
        Conservative event-rank hint used when selecting reduction syntax.
    """
    if isinstance(expr, (LetExprLiteral, LetExprString)):
        return 0
    if isinstance(expr, LetExprVar):
        return ranks.get(expr.name, 0)
    if isinstance(expr, LetExprBinOp):
        return max(
            let_event_rank(expr.left, ranks),
            let_event_rank(expr.right, ranks),
        )
    if isinstance(expr, LetExprUnaryOp):
        return let_event_rank(expr.operand, ranks)
    if isinstance(expr, LetExprCall):
        if expr.func in _EVENT_REDUCTIONS and len(expr.args) == 1:
            return 0
        return max((let_event_rank(a, ranks) for a in expr.args), default=0)
    if isinstance(expr, LetExprIndex):
        arr_rank = let_event_rank(expr.array, ranks)
        return max(0, arr_rank - len(expr.indices))
    if isinstance(expr, LetExprList):
        return max(
            (let_event_rank(item, ranks) for item in expr.items),
            default=0,
        )
    return 0


def factor_axis_name(obj: ObjectExpr, *, target: str) -> str:
    """Resolve an `ObjectExpr` to the axis name a `cards` lookup wants.

    Handles `TypeName` directly and
    `DiscreteConstructor("FinSet", N)` as a literal anonymous axis
    (the size is the integer arg).

    Parameters
    ----------
    obj : ObjectExpr
        Factor binder axis.
    target : str
        Backend name retained in capability diagnostics.

    Returns
    -------
    str
        Named axis or anonymous finite cardinality.

    Raises
    ------
    UnsupportedConstruct
        If the axis has no supported static name or literal extent.
    """
    if isinstance(obj, TypeName):
        return obj.name
    if isinstance(obj, DiscreteConstructor) and obj.constructor == "FinSet":
        if len(obj.args) == 1 and obj.args[0].isdigit():
            return obj.args[0]
        raise UnsupportedConstruct(
            f"qvr-{target}-helper",
            [
                f"let-expr:LetExprFactor:{target}: "
                f"non-literal FinSet binder {obj.args!r}"
            ],
        )
    raise UnsupportedConstruct(
        f"qvr-{target}-helper",
        [
            f"let-expr:LetExprFactor:{target}: binder "
            f"index {type(obj).__name__} not supported"
        ],
    )


def _bound_expressions(body: tuple[IRNode, ...]) -> list[LetExprNode]:
    """The expressions a body's deterministics and scores compute.

    Parameters
    ----------
    body : tuple[IRNode, ...]
        The nodes, marginalize scopes included.

    Returns
    -------
    list[LetExprNode]
        Each deterministic's and each score's expression.
    """
    found: list[LetExprNode] = []
    for node in body:
        if isinstance(node, IRDeterministic | IRScore):
            found.append(node.expr)
        elif isinstance(node, IRMarginalize):
            found.extend(_bound_expressions(node.scope))
    return found


def _iter_nodes(body: tuple[IRNode, ...]) -> list[IRNode]:
    """Flatten a body, descending into every marginalize scope.

    Parameters
    ----------
    body : tuple[IRNode, ...]
        The nodes.

    Returns
    -------
    list[IRNode]
        Each node, a scope's nodes after the scope.
    """
    out: list[IRNode] = []
    for node in body:
        out.append(node)
        if isinstance(node, IRMarginalize):
            out.extend(_iter_nodes(node.scope))
    return out


def record_kernel_field(expression: LetExprNode) -> tuple[LetExprCall, int] | None:
    """Read an expression as one field of a record kernel's application.

    Parameters
    ----------
    expression : LetExprNode
        The expression.

    Returns
    -------
    tuple[LetExprCall, int] | None
        The kernel call and the field's position in label order, when the
        expression subscripts a record kernel's call by a literal position;
        ``None`` otherwise.
    """
    if not isinstance(expression, LetExprIndex) or len(expression.indices) != 1:
        return None
    call, (position,) = expression.array, expression.indices
    if (
        isinstance(call, LetExprCall)
        and call.func in TENSOR_KERNELS
        and TENSOR_KERNELS[call.func].outputs
        and isinstance(position, LetExprLiteral)
        and isinstance(position.value, int)
    ):
        return call, position.value
    return None


def kernel_value(expression: LetExprNode) -> LetExprCall | None:
    """The kernel call an expression computes whole, if it is one.

    Parameters
    ----------
    expression : LetExprNode
        A binding's right-hand side.

    Returns
    -------
    LetExprCall | None
        The call, when the expression is a kernel call or one field of a
        record kernel's call; ``None`` otherwise.
    """
    if isinstance(expression, LetExprCall) and expression.func in TENSOR_KERNELS:
        return expression
    field = record_kernel_field(expression)
    return None if field is None else field[0]


def kernel_call_inside_an_expression(ir: IRProgram) -> str | None:
    """Find a tensor-kernel call that is not a binding's whole value.

    A target that renders an elementwise expression one entry at a time,
    or by broadcasting its calls, would apply a kernel to each entry of
    its operands, where the kernel reads them whole; the plan binds each
    kernel application to a name of its own on such a target, except one
    that reads a name its enclosing expression binds, which this finds.

    Parameters
    ----------
    ir : IRProgram
        The plan.

    Returns
    -------
    str | None
        The kernel of the first such call, or ``None``.
    """
    pending: list[LetExprNode] = []
    for node in _iter_nodes(ir.body):
        if isinstance(node, IRDeterministic | IRScore):
            whole = (
                kernel_value(node.expr) if isinstance(node, IRDeterministic) else None
            )
            pending.extend(whole.args if whole is not None else (node.expr,))
    while pending:
        expression = pending.pop()
        if isinstance(expression, IRQiecValueExpr):
            continue
        if isinstance(expression, LetExprCall) and expression.func in TENSOR_KERNELS:
            return expression.func
        pending.extend(let_expr_children(expression))
    return None


def tensor_kernels_called(ir: IRProgram) -> frozenset[str]:
    """The tensor kernels a plan's expressions call.

    Parameters
    ----------
    ir : IRProgram
        The plan.

    Returns
    -------
    frozenset[str]
        The kernel of each call, at any depth.
    """
    found: set[str] = set()
    pending = _bound_expressions(ir.body)
    while pending:
        expression = pending.pop()
        if isinstance(expression, IRQiecValueExpr):
            continue
        if isinstance(expression, LetExprCall) and expression.func in TENSOR_KERNELS:
            found.add(expression.func)
        pending.extend(let_expr_children(expression))
    return frozenset(found)


def _own_ranks(node: IRSample | IRObserve | IRMarginalize) -> tuple[list[int], int]:
    """The rank of each parameter of a site's law, and of one of its samples.

    Parameters
    ----------
    node : IRSample | IRObserve | IRMarginalize
        The site.

    Returns
    -------
    tuple[list[int], int]
        The rank of each argument's parameter, in the site's order, and the
        law's event rank.
    """
    if not isinstance(node, IRMarginalize) and node.native_law is not None:
        return list(node.native_law.parameter_ranks), node.native_law.event_rank
    record = FAMILIES[node.family]
    # A plan that writes a law as another, a process at its points as a
    # normal, names that law's location, which has the axes of a sample.
    return [
        record.parameter(name).rank
        if name in record.parameter_names
        else record.event_rank
        for name in node.arg_names
    ], record.event_rank


def refuse_unaligned_arguments(ir: IRProgram, target: str) -> None:
    """Refuse a site whose argument has an axis the site does not.

    A site draws one value per position of its plate, and each position
    reads one value of every parameter. So the axes an argument carries are
    at most the site's own, with the parameter's axes in place of the
    sample's: a location read by a site with no plate is one number, and a
    vector there names no position to read.

    Parameters
    ----------
    ir : IRProgram
        The plan.
    target : str
        The transpile target.

    Raises
    ------
    UnsupportedConstruct
        With one ``program:argument-axes:<program>:<site>:<parameter>`` for
        each argument that carries more axes than its site gives it.
    """
    plates = name_plate_map(ir)
    kinds: list[str] = []
    for node in _iter_nodes(ir.body):
        if not isinstance(node, IRSample | IRObserve | IRMarginalize):
            continue
        site = node.latent if isinstance(node, IRMarginalize) else node.name
        ranks, event_rank = _own_ranks(node)
        axes = len(node.plate.batch_dims) + len(node.plate.event_dims)
        for argument, name, rank in zip(node.args, node.arg_names, ranks, strict=True):
            if len(carried_dims(argument, plates)) > axes + max(0, rank - event_rank):
                kinds.append(f"program:argument-axes:{ir.name}:{site}:{name}")
    if kinds:
        raise UnsupportedConstruct(f"qvr-{target}", kinds)


def refuse_unbatched_kernel_calls(ir: IRProgram, target: str) -> None:
    """Refuse kernel calls a target's unbatched functions cannot take.

    A target function that takes no leading batch axes states the rank of
    each operand (`KernelNative.ranks`). Each value a plan binds is read
    whole by a kernel call, so an operand's rank is the axes its value
    carries, batch and event together; an operand that is itself a kernel
    call has a rank its arguments do not state, so it is refused there,
    and binding it to a name first states it.

    Parameters
    ----------
    ir : IRProgram
        The plan.
    target : str
        The transpile target.

    Raises
    ------
    UnsupportedConstruct
        If a kernel call passes an operand whose rank differs from the one
        the target's function takes, or whose rank is not known.
    """
    ranks = name_rank_map(ir)
    pending = _bound_expressions(ir.body)
    while pending:
        expression = pending.pop()
        if isinstance(expression, LetExprCall) and expression.func in TENSOR_KERNELS:
            spelling = kernel_native(target, expression.func)
            if spelling.ranks:
                nested = next(
                    (
                        argument.func
                        for argument in expression.args
                        if isinstance(argument, LetExprCall)
                        and argument.func in TENSOR_KERNELS
                    ),
                    None,
                )
                if nested is not None:
                    raise UnsupportedConstruct(
                        f"qvr-{target}",
                        [
                            f"let-expr:builtin:{expression.func}: "
                            f"{'.'.join(spelling.path)} takes operands of stated "
                            f"ranks, and the call passes the result of "
                            f"{nested!r}, whose rank it does not state; bind that "
                            f"result to a name and pass the name"
                        ],
                    )
                require_kernel_ranks(
                    target,
                    expression.func,
                    spelling,
                    tuple(
                        let_expr_rank(argument, ranks) for argument in expression.args
                    ),
                )
        if isinstance(expression, IRQiecValueExpr):
            continue
        pending.extend(let_expr_children(expression))


__all__ = [
    "LAST_AXIS_REDUCTIONS",
    "classify_bindings",
    "factor_axis_name",
    "kernel_call_inside_an_expression",
    "kernel_value",
    "let_event_rank",
    "let_expr_rank",
    "name_rank_map",
    "record_kernel_field",
    "reduces_last_of_several_axes",
    "refuse_unaligned_arguments",
    "refuse_unbatched_kernel_calls",
    "several_axis_reductions",
    "tensor_kernels_called",
]
