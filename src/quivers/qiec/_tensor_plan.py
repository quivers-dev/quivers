"""Number a specialized tensor graph before selecting any backend kernels.

The lowerer uses binding identity and symbolic indices. Only closed operations
survive into the plan. An instruction's index is its local value number.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Literal


class TensorCompileError(ValueError):
    """A checked computation lies outside the dense tensor fragment."""


type Element = Literal["integer", "truth", "real"]
type Kind = Element | Literal["record"]
type Shape = tuple[int, ...]

TRANSCENDENTAL = frozenset(
    {
        "expm1",
        "log2",
        "log10",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
    }
)
ACTIVATIONS = frozenset(
    {
        "relu6",
        "silu",
        "mish",
        "softsign",
        "logsigmoid",
        "elu",
        "selu",
        "gelu",
    }
)
ELEMENTARY = frozenset(
    {
        "floor",
        "ceil",
        "round",
        "trunc",
        "square",
        "sign",
        "erf",
        "erfc",
        "lgamma",
        "digamma",
    }
)
COMPARISONS = frozenset(
    {"eq_real", "ne_real", "lt_real", "le_real", "gt_real", "ge_real"}
)
UNARY_REAL = (
    TRANSCENDENTAL
    | ACTIVATIONS
    | ELEMENTARY
    | frozenset(
        {
            "sqrt",
            "exp",
            "log",
            "log1p",
            "softplus",
            "sigmoid",
            "relu",
            "neg_real",
            "abs_real",
            "reciprocal",
            "rsqrt",
        }
    )
)
BINARY_REAL = COMPARISONS | frozenset(
    {"add_real", "mul_real", "min_real", "max_real", "sub_real", "div_real"}
)
POINTWISE = UNARY_REAL | BINARY_REAL | {"select_real"}


@dataclass(frozen=True, slots=True, eq=False)
class _Expr:
    """Represent a tensor operation, sharing terms by binding identity.

    Parameters
    ----------
    op
        Operation name.
    shape
        Specialized extents.
    args
        Operand nodes in evaluation order.
    number
        Literal value, axis size or normalization epsilon.
    labels
        Field names for a closed record of tensor parameters.
    kind
        Element kind of a formal parameter.
    """

    op: str
    shape: Shape
    args: tuple[_Expr, ...] = ()
    number: int | float = 0
    labels: tuple[str, ...] = ()
    kind: Element = "real"

    def uses(self, axis: _Expr) -> bool:
        """Check dependence without revisiting shared subexpressions.

        Parameters
        ----------
        axis
            Symbolic index bound by a surrounding map.

        Returns
        -------
        bool
            Whether the index occurs in this graph.
        """
        pending: list[_Expr] = [self]
        seen = set()
        while pending:
            item = pending.pop()
            if item is axis:
                return True
            if item not in seen:
                seen.add(item)
                pending.extend(item.args)
        return False


@dataclass(frozen=True, slots=True)
class Instruction:
    """Define one value from earlier instructions in a region.

    Parameters
    ----------
    op, kind, shape
        Operation, element kind and specialized dimensions.
    args
        Operand indices, including both expansions for masked softmax.
    number, labels
        Static scalar option and ordered product labels.
    host
        Whether evaluation yields a scalar in the host language.
    """

    op: str
    kind: Kind
    shape: Shape
    args: tuple[int, ...] = ()
    number: int | float = 0
    labels: tuple[str, ...] = ()
    host: bool = False


@dataclass(frozen=True, slots=True)
class TensorPlan:
    """Represent one closed numerical region.

    Parameters
    ----------
    nodes
        Ordered definitions beginning with all formal parameters.
    input_count
        Length of the parameter prefix.
    result
        Returned value, possibly a parameter or a product.
    strict
        Additional required values in evaluation order.
    """

    nodes: tuple[Instruction, ...]
    input_count: int
    result: int
    strict: tuple[int, ...]

    def __post_init__(self) -> None:
        """Reject ill-typed plans at construction, including replacements."""
        from quivers.qiec._tensor_verify import verify

        verify(self)

    def dump(self) -> str:
        """Show local value numbers implicitly by position.

        Returns
        -------
        str
            Deterministic diagnostic text for this plan.
        """
        return json.dumps(asdict(self), sort_keys=True, indent=2)

    def schedule(self, reference: bool) -> tuple[tuple[int, tuple[int, ...]], ...]:
        """Select live instructions without reordering required evaluations.

        Parameters
        ----------
        reference
            Use the original mass and denominator for masked softmax.

        Returns
        -------
        tuple
            Instruction indices paired with the selected operand indices.
        """
        live = {self.result, *self.strict}
        steps = []
        for i in range(len(self.nodes) - 1, self.input_count - 1, -1):
            if i in live:
                x = self.nodes[i]
                args = x.args
                if x.op == "masked_softmax":
                    args = args[2:] if reference else args[:2]
                live.update(args)
                steps.append((i, args))
        return tuple(reversed(steps))


def build_plan(
    inputs: tuple[_Expr, ...],
    result: _Expr,
    strict: tuple[_Expr, ...] = (),
    bindings: tuple[_Expr, ...] = (),
) -> TensorPlan:
    """Number shared expressions once, preserving strict source order.

    Parameters
    ----------
    inputs, result
        Formal parameters and result of the specialized region.
    strict
        Evaluations required independently of the result.
    bindings
        Source order for bindings still reachable after lifting and fusion.

    Returns
    -------
    TensorPlan
        Verified instructions independent of runtime inputs.

    Raises
    ------
    TensorCompileError
        A parameter is missing or a surviving instruction is ill-typed.
    """
    from quivers.qiec._tensor_verify import infer

    nodes: list[Instruction] = []
    ids: dict[_Expr, int] = {}
    for x in inputs:
        if x in ids or x.args or x.op not in ("parameter", "metadata"):
            raise TensorCompileError("invalid parameter list")
        ids[x] = len(nodes)
        nodes.append(Instruction(x.op, x.kind, x.shape, host=x.op == "metadata"))

    # A lifted map may have replaced every use of an inner binding. Forcing
    # those old bindings here would reintroduce symbolic axes or split a fusion.
    pending = [result, *strict]
    reachable: set[_Expr] = set()
    while pending:
        x = pending.pop()
        if x not in reachable:
            reachable.add(x)
            pending.extend(x.args)

    def visit(x: _Expr) -> int:
        """Assign one value number per binding.

        Parameters
        ----------
        x
            An expression reachable from the return or a strict root.

        Returns
        -------
        int
            Local instruction index.

        Raises
        ------
        TensorCompileError
            A free variable was omitted from the interface.
        """
        if x not in ids:
            if x.op in ("parameter", "metadata"):
                raise TensorCompileError("unbound parameter")
            args = tuple(visit(a) for a in x.args)
            operands = tuple(nodes[a] for a in args)
            kind, host = infer(x.op, x.number, operands)
            ids[x] = len(nodes)
            nodes.append(
                Instruction(x.op, kind, x.shape, args, x.number, x.labels, host)
            )
        return ids[x]

    for x in bindings:
        if x in reachable:
            visit(x)
    roots = tuple(visit(x) for x in strict)
    output = visit(result)
    return TensorPlan(tuple(nodes), len(inputs), output, roots)
