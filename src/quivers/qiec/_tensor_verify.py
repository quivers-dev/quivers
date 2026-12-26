"""Check the contracts of closed numerical instructions before emission."""

from __future__ import annotations

from math import prod

from quivers.qiec._tensor_plan import (
    BINARY_REAL,
    COMPARISONS,
    UNARY_REAL,
    Instruction,
    Kind,
    Shape,
    TensorCompileError,
    TensorPlan,
)


def infer(
    op: str, number: int | float, args: tuple[Instruction, ...]
) -> tuple[Kind, bool]:
    """Infer element kind and distinguish host scalars from rank-zero tensors.

    Parameters
    ----------
    op, number, args
        Operation, scalar option and previously typed operands.

    Returns
    -------
    tuple
        Element kind and host residence.
    """
    if op in ("range", "category_draw"):
        return "integer", False
    if op == "literal":
        return (
            "truth"
            if isinstance(number, bool)
            else "integer"
            if isinstance(number, int)
            else "real"
        ), True
    if op == "record":
        return "record", False
    if op.startswith("host:"):
        kind: Kind = (
            "integer"
            if op in ("host:add_int", "host:sub_int", "host:select_int")
            else "truth"
        )
        return kind, all(a.host for a in args)
    if op in COMPARISONS or op == "structure:mask":
        return "truth", False
    if args and op in (
        "slice_first",
        "concat_first",
        "fill_metadata",
        "fixed_column",
        "select_columns",
        "select_rows",
        "gather",
        "mapped_select",
        "copy",
        "column",
        "structure:write",
        "structure:row",
        "transpose",
    ):
        return args[0].kind, False
    return "real", False


def _broadcast(*shapes: Shape) -> Shape:
    """Align trailing dimensions for elementwise arithmetic.

    Parameters
    ----------
    *shapes
        Operand extents.

    Returns
    -------
    Shape
        Extents after singleton expansion.

    Raises
    ------
    TensorCompileError
        Two aligned nonsingleton dimensions disagree.
    """
    dims: list[int] = []
    for shape in shapes:
        for i, n in enumerate(reversed(shape)):
            if i == len(dims):
                dims.append(n)
            elif dims[i] == 1:
                dims[i] = n
            elif n not in (1, dims[i]):
                raise TensorCompileError("incompatible broadcast dimensions")
    return tuple(reversed(dims))


def _shape(x: Instruction, args: tuple[Instruction, ...]) -> Shape:
    """Derive the result shape only for well-kinded operands.

    Parameters
    ----------
    x, args
        Definition and its resolved operands.

    Returns
    -------
    Shape
        Required result extents.

    Raises
    ------
    TensorCompileError
        An operation has no signature for the given operands.
    """
    kinds = tuple(a.kind for a in args)
    shapes = tuple(a.shape for a in args)
    if x.op != "record" and "record" in kinds:
        raise TensorCompileError("a numerical operand cannot be a product")
    real = all(k == "real" for k in kinds)
    match x.op, args:
        case "record", _ if len(x.labels) == len(args) == len(set(x.labels)):
            return ()
        case (("literal" | "literal_sqrt"), ()):
            return ()
        case "range", () if len(x.shape) == 1:
            return x.shape
        case "fill_metadata", (a,) if (
            a.op == "literal" and a.kind in ("integer", "truth") and x.shape
        ):
            return x.shape
        case "slice_first", (a,) if (
            a.shape
            and x.shape
            and type(x.number) is int
            and 0 <= x.number <= a.shape[0] - x.shape[0]
        ):
            return (x.shape[0], *a.shape[1:])
        case "concat_first", (a, b) if (
            a.kind == b.kind and a.shape and b.shape and a.shape[1:] == b.shape[1:]
        ):
            return (a.shape[0] + b.shape[0], *a.shape[1:])
        case "structure:fill", (a,) if real:
            return x.shape
        case "structure:mask", (a, b) if kinds == ("real", "truth") and b.host:
            return ()
        case "structure:row", (a,):
            return (1, *a.shape)
        case "structure:write", (a, index, value) if (
            index.host and index.kind == "integer" and a.kind == value.kind
        ):
            if x.number == 0 and len(a.shape) == 1 and value.host:
                return a.shape
            if (
                x.number == 1
                and len(a.shape) == 3
                and value.shape == (a.shape[0], 1, a.shape[2])
            ):
                return a.shape
        case (
            (
                "host:eq_int"
                | "host:ne_int"
                | "host:lt_int"
                | "host:le_int"
                | "host:gt_int"
                | "host:ge_int"
                | "host:add_int"
                | "host:sub_int"
            ),
            (_, _),
        ) if kinds == ("integer", "integer"):
            return _broadcast(*shapes)
        case (("host:and" | "host:or"), (_, _)) if kinds == ("truth", "truth"):
            return _broadcast(*shapes)
        case "host:not", (a,) if kinds == ("truth",):
            return a.shape
        case "host:select_int", (_, _, _) if kinds == ("truth", "integer", "integer"):
            return _broadcast(*shapes)
        case op, (_, _) if op in BINARY_REAL and real:
            return _broadcast(*shapes)
        case "select_real", (_, _, _) if kinds == ("truth", "real", "real"):
            return _broadcast(*shapes)
        case op, (a,) if op in UNARY_REAL and real:
            return a.shape
        case (
            (
                "prefix_exclusive"
                | "suffix_exclusive"
                | "softmax_axis"
                | "log_softmax_axis"
            ),
            (a,),
        ) if real and a.shape:
            return a.shape
        case "masked_softmax", (scores, mask, mass, denom) if (
            kinds == ("real", "truth", "real", "real") and scores.shape
        ):
            if scores.shape == mask.shape == mass.shape and denom.shape == (
                *mass.shape[:-1],
                1,
            ):
                return mass.shape
        case (("rms" | "mapped_rms"), (a, *gain)) if real and a.shape and x.number > 0:
            if not gain or len(gain) == 1 and gain[0].shape == a.shape[-1:]:
                return a.shape
        case (("matmul" | "mapped_matmul"), (a, b)) if (
            real
            and len(a.shape) >= 2
            and len(b.shape) >= 2
            and a.shape[-1] == b.shape[-2]
        ):
            return (*_broadcast(a.shape[:-2], b.shape[:-2]), a.shape[-2], b.shape[-1])
        case "attention", (q, k, v, *mask) if kinds in (
            ("real",) * 3,
            ("real",) * 3 + ("truth",),
        ):
            if (
                len(q.shape) >= 2
                and q.shape[:-2] == k.shape[:-2] == v.shape[:-2]
                and len(k.shape) == len(v.shape) == len(q.shape)
                and q.shape[-1] == k.shape[-1]
                and k.shape[-2] == v.shape[-2]
            ):
                scores = (*q.shape[:-1], k.shape[-2])
                if not mask or _broadcast(scores, mask[0].shape) == scores:
                    return (*q.shape[:-1], v.shape[-1])
        case "fixed_column", (a,) if (
            len(a.shape) == 2 and type(x.number) is int and 0 <= x.number < a.shape[1]
        ):
            return a.shape[:1]
        case "select_columns", (a, i) if (
            len(a.shape) == 2 and i.kind == "integer" and i.shape == a.shape[:1]
        ):
            return i.shape
        case "gather", (a, i) if a.shape and i.kind == "integer" and not i.shape:
            return a.shape[1:]
        case "category_draw", (a, b) if (
            real and a.shape and _broadcast(a.shape[:-1], b.shape) == b.shape
        ):
            return b.shape
        case "log_odds", (a,) if real:
            return a.shape
        case "bernoulli_log_prob", (a, b) if kinds == ("truth", "real"):
            return _broadcast(a.shape, b.shape)
        case (("positive_log" | "abs" | "log_weights" | "trigamma"), (a,)) if real:
            return a.shape
        case "scatter_columns", (a, i, g) if (
            kinds == ("real", "integer", "real")
            and len(a.shape) == 2
            and i.shape == g.shape == a.shape[:1]
        ):
            return a.shape
        case "scatter_rows", (a, i, g) if (
            a.kind == g.kind == "real"
            and a.shape
            and i.kind == "integer"
            and len(i.shape) <= 1
            and g.shape == (*i.shape, *a.shape[1:])
        ):
            return a.shape
        case "select_rows", (a, i) if (
            a.shape and i.kind == "integer" and len(i.shape) == 1
        ):
            return (*i.shape, *a.shape[1:])
        case "mapped_select", (a, i) if (
            len(a.shape) >= 2 and i.kind == "integer" and len(i.shape) == 1
        ):
            return (a.shape[0], *i.shape, *a.shape[2:])
        case "reshape", (a,) if real and not a.host and prod(x.shape) == prod(a.shape):
            return x.shape
        case "copy", (a,):
            return a.shape
        case "transpose", (a,) if len(a.shape) >= 2:
            return (*a.shape[:-2], a.shape[-1], a.shape[-2])
        case "column", (a,):
            return (*a.shape, 1)
        case "expand_bank", (a,) if real and len(a.shape) == 3:
            return (a.shape[0], 1, *a.shape[1:])
        case "mapped_sum", (a,) if real and len(a.shape) >= 2:
            return (a.shape[0], *a.shape[2:])
        case "sum_first", (a,) if real and a.shape:
            return a.shape[1:]
        case (("sum_axis" | "amin" | "amax" | "mean"), (a,)) if real and a.shape:
            return a.shape[:-1]
    raise TensorCompileError(f"invalid {x.op} operands {kinds} {shapes}")


def verify(plan: TensorPlan) -> None:
    """Check dominance, operation signatures and result references.

    Parameters
    ----------
    plan
        Candidate numerical region.

    Raises
    ------
    TensorCompileError
        The region violates a local typing or ordering constraint.
    """
    size = len(plan.nodes)
    if type(plan.input_count) is not int or not 0 <= plan.input_count <= size:
        raise TensorCompileError("invalid parameter count")
    if any(
        type(r) is not int or not 0 <= r < size for r in (*plan.strict, plan.result)
    ):
        raise TensorCompileError("invalid root")
    for i, x in enumerate(plan.nodes):
        if any(type(n) is not int or n < 1 for n in x.shape):
            raise TensorCompileError(f"invalid dimensions at {i}")
        if any(type(r) is not int or not 0 <= r < i for r in x.args):
            raise TensorCompileError(f"invalid operand reference at {i}")
        if type(x.number) not in (int, float, bool) or (
            type(x.number) is bool and x.op != "literal"
        ):
            raise TensorCompileError(f"invalid scalar option at {i}")
        if x.op == "structure:write" and type(x.number) is not int:
            raise TensorCompileError(f"invalid update axis at {i}")
        if x.labels and (
            x.op != "record" or any(type(label) is not str for label in x.labels)
        ):
            raise TensorCompileError(f"unexpected labels at {i}")
        if (
            x.op
            not in (
                "literal",
                "literal_sqrt",
                "fixed_column",
                "slice_first",
                "structure:write",
                "structure:fill",
                "rms",
                "mapped_rms",
            )
            and x.number != 0
        ):
            raise TensorCompileError(f"unexpected option at {i}")
        if i < plan.input_count:
            if not x.args and (
                x.op == "parameter"
                and (x.shape or x.kind == "real")
                and not x.host
                and x.kind in ("integer", "truth", "real")
                or x.op == "metadata"
                and not x.shape
                and x.host
                and x.kind in ("integer", "truth")
            ):
                continue
            raise TensorCompileError(f"invalid input at {i}")
        args = tuple(plan.nodes[j] for j in x.args)
        if (x.kind, x.host) != infer(x.op, x.number, args) or x.shape != _shape(
            x, args
        ):
            raise TensorCompileError(f"invalid result type for {x.op} at {i}")
