"""Select Torch kernels and emit a positional FX function for a verified plan."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable

import torch
from torch import fx
from torch.nn import functional as F

from quivers.qiec.evaluator import RuntimeRecord
from quivers.qiec.numbers import NumberDomain
from quivers.qiec._tensor_plan import (
    Instruction,
    TensorCompileError,
    TensorPlan,
    TRANSCENDENTAL,
    ACTIVATIONS,
    ELEMENTARY,
    COMPARISONS,
)
from quivers.qiec.primitives import _real_sqrt, _refuse_zero_divisor, _refuse_new_nan


def _gather_row(x: torch.Tensor, i: torch.Tensor | int) -> torch.Tensor:
    """Read a checked leading-axis slice.

    Parameters
    ----------
    x, i
        Tensor and signed scalar index.

    Returns
    -------
    torch.Tensor
        Selected row with the leading axis removed.
    """
    index = torch.as_tensor(i, dtype=torch.long, device=x.device)
    return x.index_select(0, index.reshape(1)).squeeze(0)


def _log_weights(p: torch.Tensor) -> torch.Tensor:
    """Take logarithms of nonnegative categorical weights.

    Parameters
    ----------
    p
        Unnormalized category weights.

    Returns
    -------
    torch.Tensor
        Logarithms, including negative infinity at zero.

    Raises
    ------
    ValueError
        A weight is negative or nonfinite, or an entire row has zero mass.
    """
    if not torch.all((p >= 0) & torch.isfinite(p)) or not torch.all(
        (p > 0).any(dim=-1)
    ):
        raise ValueError("invalid categorical weights")
    return p.log()


def _bernoulli_log_prob(y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Evaluate the selected Bernoulli mass, including impossible outcomes.

    Parameters
    ----------
    y, p
        Boolean observation and probability of success.

    Returns
    -------
    torch.Tensor
        Log probability per observation.

    Raises
    ------
    ValueError
        A probability falls outside the closed unit interval.
    """
    if not torch.all((p >= 0) & (p <= 1)):
        raise ValueError("invalid probability")
    return torch.where(
        y, torch.where(y, p, 1.0).log(), torch.log1p(-torch.where(y, 0.0, p))
    )


def _positive_log(x: torch.Tensor) -> torch.Tensor:
    """Check a distribution parameter before taking its logarithm.

    Parameters
    ----------
    x
        Scale tensor.

    Returns
    -------
    torch.Tensor
        Elementwise natural logarithm.

    Raises
    ------
    ValueError
        A scale is outside the positive half-line.
    """
    if not bool(torch.all(x > 0)):
        raise ValueError("expected positive argument")
    return torch.log(x)


def _sqrt(value: torch.Tensor) -> torch.Tensor:
    """Keep the domain check on a square root outside a fused normalization.

    Parameters
    ----------
    value
        Tensor of radicands.

    Returns
    -------
    torch.Tensor
        Elementwise square roots.
    """
    return _real_sqrt(NumberDomain.of(value), value)


def _divide(left: torch.Tensor | float, right: torch.Tensor) -> torch.Tensor:
    """Check a tensor divisor before evaluating a quotient.

    Parameters
    ----------
    left
        Numerator.
    right
        Divisor.

    Returns
    -------
    torch.Tensor
        Elementwise quotients.
    """
    _refuse_zero_divisor("div_real", right)
    return left / right


def _invert(value, *, root=False):
    """Preserve the primitive domain checks for reciprocal operations.

    Parameters
    ----------
    value
        Tensor to invert.
    root
        Take the square root before inversion.

    Returns
    -------
    torch.Tensor
        The reciprocal or reciprocal square root of each element.
    """
    _refuse_zero_divisor("rsqrt" if root else "reciprocal", value)
    if root:
        return _refuse_new_nan("rsqrt", torch.rsqrt(value), value)
    return torch.reciprocal(value)


def _minimum(a, b):
    """Select the first operand at a tie, including its derivative.

    Parameters
    ----------
    a
        Left operand.
    b
        Right operand.

    Returns
    -------
    torch.Tensor
        The smaller value at each broadcast position.
    """
    return torch.where(a <= b, a, b)


def _maximum(a, b):
    """Select the first operand at a tie, including its derivative.

    Parameters
    ----------
    a
        Left operand.
    b
        Right operand.

    Returns
    -------
    torch.Tensor
        The larger value at each broadcast position.
    """
    return torch.where(a >= b, a, b)


_POINTWISE = {
    "min_real": _minimum,
    "max_real": _maximum,
    **{op: getattr(torch, op) for op in TRANSCENDENTAL | ELEMENTARY},
    **{op: getattr(F, op) for op in ACTIVATIONS},
    **{op: getattr(operator, op.split("_")[0]) for op in COMPARISONS},
    "abs_real": torch.abs,
    "reciprocal": _invert,
    "rsqrt": _invert,
    "mul_real": operator.mul,
    "div_real": operator.truediv,
    "add_real": operator.add,
    "sub_real": operator.sub,
    "select_real": torch.where,
    "sqrt": _sqrt,
    "exp": torch.exp,
    "log": torch.log,
    "log1p": torch.log1p,
    "softplus": F.softplus,
    "sigmoid": torch.sigmoid,
    "relu": torch.relu,
    "neg_real": operator.neg,
}


def _rms(x: torch.Tensor, eps: float, gain: torch.Tensor | None = None) -> torch.Tensor:
    """Keep the written quotient, including its zero-divisor check.

    Parameters
    ----------
    x
        Rows to normalize.
    eps
        Regularizer added to each mean square.
    gain
        Optional last-axis weight.

    Returns
    -------
    torch.Tensor
        Normalized rows.
    """
    scale = torch.sqrt((x * x).mean(-1, keepdim=True) + eps)
    # The mean square is nonnegative or NaN. A positive normal epsilon
    # in the working dtype prevents a zero divisor even with denormal
    # flushing. A NaN already passes the nonzero check and propagates.
    # Keep the check when a positive source literal can round to zero.
    if x.dtype in (torch.float32, torch.float64) and eps >= 2.0**-126:
        y = x / scale
    else:
        y = _divide(x, scale)
    return y if gain is None else y * gain


def _attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Batch the original masked normalization without changing its arithmetic.

    PyTorch's fused implementations may reassociate the scaling, handle
    nonfinite scores differently, or lack a second derivative. A later
    effect can inspect the result, including a comparison at a boundary.

    Parameters
    ----------
    q, k, v
        Queries, keys and values, possibly with a leading head axis.
    mask
        Visibility matrix shared by the heads.

    Returns
    -------
    torch.Tensor
        The weighted values.
    """
    # The source traverses heads. A single batched product can round
    # differently from those separate matrix products, even on CPU.
    # Stack only complete contiguous score planes. All reductions still
    # operate on the original last axis. Keep an incomplete vector tail
    # or a higher-rank mapping on the per-head path.
    together = (
        q.ndim == 3
        and mask is not None
        and mask.is_contiguous()
        and mask.numel() % 32 == 0
        and torch.get_num_threads() == 1
    )
    if q.ndim > 2 and not together:
        return torch.stack(
            [_attention(a, b, c, mask) for a, b, c in zip(q, k, v, strict=True)]
        )
    dots = (
        torch.stack([a @ b.mT for a, b in zip(q.unbind(), k.unbind(), strict=True)])
        if together
        else q @ k.mT
    )
    scores = dots / math.sqrt(q.shape[-1])
    if mask is None:
        return scores.softmax(-1) @ v
    low = scores.amin(-1, keepdim=True)
    peak = torch.where(mask, scores, low).amax(-1, keepdim=True)
    delta = torch.where(mask, scores, peak) - peak
    mass = torch.where(mask, delta.exp(), 0.0)
    total = mass.sum(-1, keepdim=True)
    probabilities = mass / torch.where(total > 0, total, 1.0)
    if together:
        return torch.stack(
            [a @ b for a, b in zip(probabilities.unbind(), v.unbind(), strict=True)]
        )
    return probabilities @ v


def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Normalize visible finite scores and return zero on an empty row.

    Parameters
    ----------
    scores
        A matrix with vocabulary or key positions on its last axis.
    mask
        A boolean matrix of the same shape, true at visible positions.

    Returns
    -------
    torch.Tensor
        Probabilities with a zero derivative at hidden positions.
    """
    hidden = ~mask
    # Even the smallest finite score must beat an excluded position.
    # The second fill erases empty rows, the first cuts off their adjoints.
    # Anomaly detection also observes the intermediate softmax backward.
    masked = scores.masked_fill(hidden, -math.inf)
    if torch.is_anomaly_enabled():
        masked = masked.masked_fill(hidden.all(-1, keepdim=True), 0.0)
    return masked.softmax(-1).masked_fill(hidden, 0.0)


def _write(
    x: torch.Tensor, slot: int, value: torch.Tensor | int | bool, axis: int
) -> torch.Tensor:
    """Copy the selected source slice into a new tensor.

    Parameters
    ----------
    x, slot, value, axis
        Original tensor, index, replacement and indexed axis.

    Returns
    -------
    torch.Tensor
        An independent tensor, unchanged for an index outside the axis.
    """
    result = x.clone()
    if 0 <= slot < x.shape[axis]:
        if axis == 0:
            result[slot] = value
        else:
            result[:, slot : slot + 1, :] = value
    elif axis == 1 and isinstance(value, torch.Tensor):
        # The original select evaluates both branches. An empty copy keeps
        # its zero derivative for an unselected row, even if only the row
        # requires gradients. Multiplying by zero could alter the result.
        result[:, :0, :] = value[:, :0, :]
    return result


def emit_structure(
    graph: fx.Graph, x: Instruction, args: tuple[fx.Node | float | int, ...]
) -> fx.Node:
    """Emit a product, host operation or immutable slice replacement.

    Parameters
    ----------
    graph, x, args
        Destination, checked expression and its emitted operands.

    Returns
    -------
    fx.Node
        The value in the generated function.

    Raises
    ------
    TensorCompileError
        An operation is outside the supported product fragment.
    """
    if x.op == "record":
        return graph.call_function(
            RuntimeRecord, (), {"labels": x.labels, "values": args}
        )
    if x.op == "structure:write":
        return graph.call_function(_write, (*args, x.number))
    if x.op == "structure:fill":
        return graph.call_method("new_full", (args[0], x.shape, x.number))
    if x.op == "structure:mask":
        return graph.call_method("new_tensor", args, {"dtype": torch.bool})
    if x.op == "structure:row":
        return graph.call_method("unsqueeze", (args[0], 0))
    if x.op.startswith("host:"):
        from quivers.qiec._tensor_records import _HOST

        name = x.op[5:]
        if name == "sub_int" and not x.host:
            return graph.call_function(operator.sub, args)
        if name == "add_int" and not x.host:
            return graph.call_function(operator.add, args)
        if name == "not" and not x.host:
            return graph.call_function(torch.logical_not, args)
        if name == "select_int" and not x.host:
            # A zero-dimensional tensor still requires a device read to
            # decide a host choice, even though its shape is empty.
            raise TensorCompileError("expected a host integer choice")
        return graph.call_function(_HOST[name], args)
    raise TensorCompileError("unsupported structured operation")


def emit(
    plan: TensorPlan, *, reference: bool, real_input: int
) -> Callable[..., torch.Tensor]:
    """Generate one FX graph for the selected arithmetic policy.

    Parameters
    ----------
    plan
        Verified numerical instructions.
    reference
        Preserve evaluator arithmetic and higher derivatives.
    real_input
        Floating operand used to allocate scalar tensors.

    Returns
    -------
    Callable
        A generated forward method with native autograd.

    Raises
    ------
    TensorCompileError
        An instruction cannot run under the requested policy.
    """
    if not 0 <= real_input < plan.input_count or plan.nodes[real_input].kind != "real":
        raise TensorCompileError("expected a real tensor for scalar allocation")
    graph = fx.Graph()
    nodes: dict[int, fx.Node | float | int] = {
        i: graph.placeholder(f"arg{i}") for i in range(plan.input_count)
    }
    batches: dict[tuple[int, int], fx.Node] = {}
    for index, operands in plan.schedule(reference):
        x = plan.nodes[index]
        args = tuple(nodes[a] for a in operands)
        if x.op == "literal":
            nodes[index] = x.number
            continue
        if x.op == "range":
            device = graph.call_function(getattr, (nodes[real_input], "device"))
            node = graph.call_function(torch.arange, (x.shape[0],), {"device": device})
        elif x.op == "fill_metadata":
            dtype = torch.bool if x.kind == "truth" else torch.int64
            node = graph.call_method(
                "new_full", (nodes[real_input], x.shape, args[0]), {"dtype": dtype}
            )
        elif x.op == "slice_first":
            part = graph.call_function(torch.narrow, (args[0], 0, x.number, x.shape[0]))
            node = graph.call_function(
                torch.clone, (part,), {"memory_format": torch.contiguous_format}
            )
        elif x.op == "concat_first":
            node = graph.call_function(torch.cat, (args, 0))
        elif x.op == "literal_sqrt":
            scalar = graph.call_method("new_tensor", (nodes[real_input], x.number))
            node = graph.call_function(_sqrt, (scalar,))
        elif x.op in _POINTWISE:
            target = _POINTWISE[x.op]
            if x.op == "div_real":
                if isinstance(args[1], fx.Node):
                    target = _divide
                elif args[1] == 0:
                    raise TensorCompileError("division by a literal zero")
                elif abs(args[1]) < 2**-14:
                    # A nonzero literal can round to zero in a narrow dtype.
                    divisor = graph.call_method(
                        "new_tensor", (nodes[real_input], args[1])
                    )
                    args = (args[0], divisor)
                    target = _divide
            if len(args) == 1 and not isinstance(args[0], fx.Node):
                args = (graph.call_method("new_tensor", (nodes[real_input], args[0])),)
            if not any(isinstance(arg, fx.Node) for arg in args):
                raise TensorCompileError("unsupported constant expression")
            if x.op == "select_real":
                assert len(args) == 3
                if not isinstance(args[0], fx.Node):
                    raise TensorCompileError("expected a tensor mask")
                if not any(isinstance(arg, fx.Node) for arg in args[1:]):
                    # Two Python scalars alone would select the default dtype.
                    first = graph.call_method(
                        "new_tensor", (nodes[real_input], args[1])
                    )
                    args = (args[0], first, args[2])
            if not reference and x.op == "relu" and x.shape[:-1] == (1,):
                # Single-token decoding is sensitive to Python dispatch.
                node = graph.call_method("relu", args)
            else:
                node = graph.call_function(
                    target, args, {"root": True} if x.op == "rsqrt" else {}
                )
                if x.op in (
                    "log",
                    "log1p",
                    "log2",
                    "log10",
                    "digamma",
                    "asin",
                    "acos",
                    "acosh",
                    "atanh",
                    "sin",
                    "cos",
                    "tan",
                ):
                    node = graph.call_function(_refuse_new_nan, (x.op, node, args[0]))
        elif reference and (x.op.startswith("mapped_") or x.op == "expand_bank"):
            # Batching independent contractions can change rounding.
            raise TensorCompileError("mapped operation needs prepared execution")
        elif x.op == "reshape":
            node = graph.call_method("reshape", (args[0], x.shape))
        elif x.op == "expand_bank":
            node = graph.call_method("unsqueeze", (args[0], 1))
        elif x.op == "mapped_matmul":
            node = graph.call_function(operator.matmul, args)
        elif x.op == "mapped_select":
            node = graph.call_method("index_select", (args[0], 1, args[1]))
        elif x.op == "mapped_sum":
            node = graph.call_method("sum", (args[0], 1))
        elif x.op == "matmul":
            # A shared left matrix can be expanded once for all projections
            # with this batch size. bmm avoids reshape/expand work in matmul
            # and gives one reduction of the shared view in reverse mode.
            a, b = (plan.nodes[i] for i in x.args)
            # For (m, k) @ (h, k, n), reverse mode can materialize
            # h*m*k input adjoints before summing over h. When this
            # exceeds the h*k*n weights, or the expanded gradient is
            # large in its own right, let matmul fold the right operand
            # into a matrix. Cap forced expansion at 8192 elements
            # (64 KiB in float64). At 4 x 64 x 256, the pullback through
            # eight decoder transitions exceeded the timing budget even
            # though a single isolated product was competitive.
            # Equal, explicit batch axes need no broadcasting or folding.
            # Keep a rank-two operand on matmul in reference mode, since
            # folding the other operand can change the reduction order.
            if len(a.shape) == len(b.shape) == 3 and a.shape[0] == b.shape[0]:
                node = graph.call_function(torch.bmm, args)
            elif reference:
                node = graph.call_function(operator.matmul, args)
            elif a.shape[:-1] == (1,) and len(b.shape) == 2:
                # A single-row projection needs neither rank dispatch nor
                # broadcasting. Keep the row dimension for its pullback.
                node = graph.call_function(torch.mm, args)
            elif (
                len(b.shape) == 3
                and len(a.shape) == 2
                and a.shape[0] <= b.shape[2]
                and b.shape[0] * a.shape[0] * a.shape[1] <= 8192
            ):
                key = (x.args[0], b.shape[0])
                if key not in batches:
                    batches[key] = graph.call_method(
                        "expand", (args[0], b.shape[0], -1, -1)
                    )
                node = graph.call_function(torch.bmm, (batches[key], args[1]))
            else:
                node = graph.call_function(operator.matmul, args)
        elif x.op == "copy":
            node = graph.call_function(
                torch.clone, args, {"memory_format": torch.contiguous_format}
            )
        elif x.op == "transpose":
            node = graph.call_function(torch.transpose, (args[0], -2, -1))
        elif x.op == "column":
            node = graph.call_function(torch.unsqueeze, (args[0], -1))
        elif x.op == "fixed_column":
            # A tabulation owns its storage, even if the view is contiguous.
            view = graph.call_function(torch.select, (args[0], 1, x.number))
            node = graph.call_function(
                torch.clone, (view,), {"memory_format": torch.contiguous_format}
            )
        elif x.op == "gather":
            node = graph.call_function(_gather_row, args)
        elif x.op in ("abs", "bernoulli_log_prob"):
            node = graph.call_function(
                {
                    "abs": torch.abs,
                    "bernoulli_log_prob": _bernoulli_log_prob,
                }[x.op],
                args,
            )
        elif x.op == "trigamma":
            node = graph.call_function(torch.polygamma, (1, args[0]))
        elif x.op == "positive_log":
            node = graph.call_function(_positive_log, args)
        elif x.op == "log_weights":
            node = graph.call_function(_log_weights, args)
        elif x.op == "scatter_columns":
            zeros = graph.call_function(torch.zeros_like, (args[0],))
            columns = graph.call_method("unsqueeze", (args[1], 1))
            updates = graph.call_method("unsqueeze", (args[2], 1))
            node = graph.call_method("scatter", (zeros, 1, columns, updates))
        elif x.op == "scatter_rows":
            zeros = graph.call_function(torch.zeros_like, (args[0],))
            indices, updates = args[1:]
            if not plan.nodes[x.args[1]].shape:
                device = graph.call_function(getattr, (args[0], "device"))
                indices = graph.call_method(
                    "reshape",
                    (
                        graph.call_function(
                            torch.as_tensor, (indices,), {"device": device}
                        ),
                        (1,),
                    ),
                )
                updates = graph.call_method("unsqueeze", (updates, 0))
            node = graph.call_method("index_add", (zeros, 0, indices, updates))
        elif x.op == "select_rows":
            node = graph.call_method("index_select", (args[0], 0, args[1]))
        elif x.op == "select_columns":
            columns = graph.call_method("unsqueeze", (args[1], 1))
            selected = graph.call_method("gather", (args[0], 1, columns))
            node = graph.call_method("squeeze", (selected, 1))
        elif x.op in ("prefix_exclusive", "suffix_exclusive"):
            value = args[0]
            if x.op == "suffix_exclusive":
                value = graph.call_method("flip", (value, (-1,)))
            shifted = graph.call_method("narrow", (value, -1, 0, x.shape[-1] - 1))
            padded = graph.call_function(F.pad, (shifted, (1, 0)))
            node = graph.call_method("cumsum", (padded, -1))
            if x.op == "suffix_exclusive":
                node = graph.call_method("flip", (node, (-1,)))
        elif x.op == "sum_first":
            node = graph.call_method("sum", (args[0], 0))
        elif x.op in ("mean", "sum_axis", "amin", "amax"):
            node = graph.call_method(
                "sum" if x.op == "sum_axis" else x.op, (args[0], -1)
            )
        elif x.op == "masked_softmax":
            node = graph.call_function(
                operator.truediv if reference else _masked_softmax, args
            )
        elif x.op == "softmax_axis":
            node = graph.call_function(torch.softmax, (args[0], -1))
        elif x.op == "log_softmax_axis":
            node = graph.call_function(torch.log_softmax, (args[0], -1))
        elif x.op == "attention" and reference:
            node = graph.call_function(_attention, args)
        elif x.op == "attention":
            node = graph.call_function(
                F.scaled_dot_product_attention,
                args[:3],
                {"attn_mask": args[3] if len(args) == 4 else None},
            )
        elif x.op == "rms" and reference:
            node = graph.call_function(_rms, (args[0], x.number, *args[1:]))
        elif x.op in ("rms", "mapped_rms"):
            gain = args[1] if len(args) == 2 else None
            node = graph.call_function(
                F.rms_norm, (args[0], x.shape[-1:], gain, x.number)
            )
        elif x.op == "record" or x.op.startswith(("host:", "structure:")):
            node = emit_structure(graph, x, args)
        else:
            raise TensorCompileError(f"cannot emit {x.op}")
        nodes[index] = node

    output = nodes[plan.result]
    if not isinstance(output, fx.Node):
        raise TensorCompileError("expected a tensor result")
    graph.output(output)
    return fx.GraphModule({}, graph).forward
