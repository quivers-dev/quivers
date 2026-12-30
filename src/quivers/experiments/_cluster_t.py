"""Recognize a one-sample t statistic followed by a cluster-mass maximum.

The rewrite is private to resampling's checked numerical execution. It
matches the computation bodies reached by their stable identities and
proves the operands, axis order and effect rows before replacing a term.
The original module still evaluates the observed statistic and handles
null tiles the native numerical implementation declines.
"""

from __future__ import annotations

from collections.abc import Mapping

from quivers._instances import InstanceTable
from quivers.qiec._tensor_operands import _gather_chain
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.terms import (
    Bind,
    Call,
    Comprehension,
    Computation,
    KernelOption,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Reduction,
    Return,
    TensorKernel,
    Value,
    Var,
)
from quivers.qiec.types import INT, REAL, IndexTerm


def _bindings(body: Computation) -> tuple[list[tuple[Local, Value]], Computation]:
    """Read a prefix that binds pure return values.

    Parameters
    ----------
    body : Computation
        The checked body being matched.

    Returns
    -------
    tuple
        The locals and values in order, followed by the remaining computation.
    """
    bindings = []
    while isinstance(body, Bind) and isinstance(body.first, Return):
        bindings.append((body.binder, body.first.value))
        body = body.then
    return bindings, body


def _arguments(value: Value, primitive: str) -> tuple[Value, ...]:
    """Read the operands of a particular checked primitive.

    Parameters
    ----------
    value : Value
        An operand or the candidate primitive application.
    primitive : str
        The primitive's registry name.

    Returns
    -------
    tuple of Value
        The operands, or an empty tuple for a different value.
    """
    if (
        isinstance(value, PrimitiveApplication)
        and value.primitive == PRIMITIVES[primitive].id
        and value.name == primitive
    ):
        return value.arguments
    return ()


def _count(value: Value, subjects: IndexTerm) -> bool:
    """Match the real length of the one-sample t statistic's subject axis.

    Parameters
    ----------
    value : Value
        The proposed count.
    subjects : IndexTerm
        The subject axis carried by the sign vector.

    Returns
    -------
    bool
        Whether the term converts the sum of one per subject to a real.
    """
    match _arguments(value, "int_to_real"):
        case (
            Reduction(
                operator="sum",
                value=Comprehension(
                    extent=extent, body=LiteralValue(value=1, type=type_)
                ),
            ),
        ):
            return extent == subjects and type_ == INT
    return False


def _signed_product(
    value: Value, x: Var, signs: Var, subjects: IndexTerm, positions: IndexTerm
) -> bool:
    """Match a complete subject contraction at every spatial position.

    Parameters
    ----------
    value : Value
        The proposed signed sum.
    x : Var
        The subject-by-position data.
    signs : Var
        The sign vector.
    subjects, positions : IndexTerm
        The full subject and position axes.

    Returns
    -------
    bool
        Whether the term is the checked vector–matrix multiplication.
    """
    match value:
        case Comprehension(
            binder=column,
            extent=width,
            body=Reduction(
                operator="sum",
                value=Comprehension(binder=row, extent=depth, body=product),
            ),
        ):
            args = _arguments(product, "mul_real")
            return (
                width == positions
                and depth == subjects
                and len(args) == 2
                and _gather_chain(args[0]) == (signs, (Var(local=row),))
                and _gather_chain(args[1]) == (x, (Var(local=row), Var(local=column)))
            )
    return False


def _variance(value: Value, x: Var, count: Var, mean: Var) -> bool:
    """Match the one-sample variance computed from the mean and squares.

    Parameters
    ----------
    value : Value
        The proposed variance.
    x : Var
        The subject-by-position data.
    count, mean : Var
        The already matched subject count and signed mean.

    Returns
    -------
    bool
        Whether the variance uses the checked sequence of operations.
    """
    match _arguments(value, "div_real"):
        case (numerator, denominator):
            if _arguments(denominator, "sub_real") != (
                count,
                LiteralValue(value=1.0, type=REAL),
            ):
                return False
            match _arguments(numerator, "sub_real"):
                case (
                    TensorKernel(
                        kernel="sum_axis", arguments=(squares,), options=options
                    ),
                    weighted,
                ):
                    return (
                        options == (KernelOption(name="axis", value=-2),)
                        and _arguments(squares, "square") == (x,)
                        and len(factors := _arguments(weighted, "mul_real")) == 2
                        and factors[0] == count
                        and _arguments(factors[1], "square") == (mean,)
                    )
    return False


def _statistic(value: Value, count: Var, mean: Var, variance: Var) -> bool:
    """Match the signed mean divided by its standard error.

    Parameters
    ----------
    value : Value
        The proposed t statistic.
    count, mean, variance : Var
        The already matched terms.

    Returns
    -------
    bool
        Whether the term computes the expected t statistic.
    """
    match _arguments(value, "div_real"):
        case (left, scale) if left == mean:
            match _arguments(scale, "sqrt"):
                case (scaled,):
                    return _arguments(scaled, "div_real") == (variance, count)
    return False


def _mass(computation: NamedComputation) -> bool:
    """Prove the checked helper scatters only selected values into zeros.

    Parameters
    ----------
    computation : NamedComputation
        The declaration linked by the call to the mass helper.

    Returns
    -------
    bool
        Whether the helper has the required effect-free body and axis.
    """
    if computation.type.effects != EMPTY_ROW or len(computation.parameters) != 3:
        return False
    stat, mask, labels = (Var(local=local) for local in computation.parameters)
    extent = tensor_shape(stat.local.type)
    bindings, tail = _bindings(computation.body)
    match bindings, tail, extent:
        case (
            [
                (
                    zeros,
                    Comprehension(
                        extent=width, body=LiteralValue(value=0.0, type=type_)
                    ),
                )
            ],
            Return(
                value=TensorKernel(
                    kernel="scatter_add",
                    arguments=(target, index, values),
                    options=options,
                )
            ),
            (element, (axis,)),
        ):
            return (
                element == type_ == REAL
                and width == axis
                and options == (KernelOption(name="axis", value=-1),)
                and target == Var(local=zeros)
                and index == labels
                and _arguments(values, "select_real")
                == (mask, stat, LiteralValue(value=0.0, type=REAL))
            )
    return False


def _maximum(
    computation: NamedComputation, definitions: Mapping[ComputationId, NamedComputation]
) -> bool:
    """Prove thresholding, component labeling, mass calculation and maximum.

    Parameters
    ----------
    computation : NamedComputation
        The declaration linked by the call to the cluster maximum.
    definitions : Mapping
        The checked definitions, keyed by computation identity.

    Returns
    -------
    bool
        Whether the exact effect-free cluster maximum is linked.
    """
    if computation.type.effects != EMPTY_ROW or len(computation.parameters) != 4:
        return False
    stat, threshold, source, target = (
        Var(local=local) for local in computation.parameters
    )
    bindings, tail = _bindings(computation.body)
    match bindings, tail:
        case (
            [
                (mask, test),
                (
                    labels,
                    TensorKernel(
                        kernel="connected_components", arguments=operands, options=()
                    ),
                ),
            ],
            Bind(
                binder=mass,
                first=Call(callee=callee, arguments=arguments, effects=effects),
                then=Return(value=Reduction(operator="max", value=maximum)),
            ),
        ):
            implementation = definitions.get(callee)
            return (
                implementation is not None
                and effects == EMPTY_ROW
                and _arguments(test, "gt_real") == (stat, threshold)
                and operands == (Var(local=mask), source, target)
                and arguments == (stat, Var(local=mask), Var(local=labels))
                and maximum == Var(local=mass)
                and _mass(implementation)
            )
    return False


def _cluster_statistic(
    computation: NamedComputation, definitions: Mapping[ComputationId, NamedComputation]
) -> Return | None:
    """Replace a complete checked cluster t statistic with the internal kernel.

    Parameters
    ----------
    computation : NamedComputation
        The declaration called by a null entry.
    definitions : Mapping
        The checked definitions, keyed by computation identity.

    Returns
    -------
    Return or None
        The fused body for a full match.
    """
    if computation.type.effects != EMPTY_ROW or len(computation.parameters) != 5:
        return None
    x, signs, threshold, source, target = (
        Var(local=local) for local in computation.parameters
    )
    x_type = tensor_shape(x.local.type)
    s_type = tensor_shape(signs.local.type)
    if (
        x_type is None
        or len(x_type[1]) != 2
        or x_type[0] != REAL
        or s_type != (REAL, x_type[1][:1])
    ):
        return None
    subjects, positions = x_type[1]
    bindings, tail = _bindings(computation.body)
    match bindings, tail:
        case (
            [(count, n), (mean, m), (variance, v), (stat, t)],
            Bind(binder=maximum, first=Call() as call, then=Return(value=result)),
        ) if result == Var(local=maximum):
            count_arg = Var(local=count)
            mean_arg = Var(local=mean)
            maximum_definition = definitions.get(call.callee)
            args = _arguments(m, "div_real")
            if (
                maximum_definition is not None
                and call.effects == EMPTY_ROW
                and call.arguments == (Var(local=stat), threshold, source, target)
                and _maximum(maximum_definition, definitions)
                and _count(n, subjects)
                and len(args) == 2
                and args[1] == count_arg
                and _signed_product(args[0], x, signs, subjects, positions)
                and _variance(v, x, count_arg, mean_arg)
                and _statistic(t, count_arg, mean_arg, Var(local=variance))
            ):
                return Return(
                    value=TensorKernel(
                        kernel="cluster_t_maximum",
                        arguments=(x, signs, threshold, source, target),
                        result_type=REAL,
                    )
                )
    return None


def fused_cluster_null(module: QiecModule, entry: str) -> QiecModule | None:
    """Replace the effect-free null entry's final cluster statistic call.

    The final call's result must be the result of the whole null entry.
    This prevents a caller from consuming or discarding a declined native
    evaluation before the null can retry it through the checked module.

    Parameters
    ----------
    module : QiecModule
        The original checked experiment module.
    entry : str
        The entry that evaluates the statistic at one null position.

    Returns
    -------
    QiecModule or None
        A copy with the final call specialized, or no candidate. Built
        once per module and entry.
    """
    built = _FUSED.setdefault(module, {})
    if entry not in built:
        built[entry] = _fuse_cluster_null(module, entry)
    return built[entry]


_FUSED: InstanceTable[QiecModule, dict[str, QiecModule | None]] = InstanceTable()
"""The specialized copy of each module seen, or ``None``, by null entry."""


def _fuse_cluster_null(module: QiecModule, entry: str) -> QiecModule | None:
    """Build the copy of [`fused_cluster_null`][quivers.experiments._cluster_t.fused_cluster_null].

    Parameters
    ----------
    module : QiecModule
        The original checked experiment module.
    entry : str
        The entry that evaluates the statistic at one null position.

    Returns
    -------
    QiecModule or None
        A copy with the final call specialized, or no candidate.
    """
    definitions = {computation.id: computation for computation in module.computations}
    selected = next(
        (
            computation
            for computation in definitions.values()
            if computation.name == entry
        ),
        None,
    )
    if selected is None or selected.type.effects != EMPTY_ROW:
        return None

    prefix = []
    tail = selected.body
    while isinstance(tail, Bind):
        if isinstance(tail.first, Call) and tail.then == Return(
            value=Var(local=tail.binder)
        ):
            tail = tail.first
            break
        prefix.append(tail)
        tail = tail.then
    if (
        not isinstance(tail, Call)
        or tail.effects != EMPTY_ROW
        or tail.result_type != REAL
    ):
        return None

    callee = definitions.get(tail.callee)
    if callee is None:
        return None
    kernel = _cluster_statistic(callee, definitions)
    if kernel is None or not isinstance(kernel.value, TensorKernel):
        return None
    body: Computation = Return(value=kernel.value.with_(arguments=tail.arguments))
    for binding in reversed(prefix):
        body = binding.with_(then=body)
    return module.with_(
        computations=tuple(
            computation.with_(body=body)
            if computation.id == selected.id
            else computation
            for computation in module.computations
        )
    )
