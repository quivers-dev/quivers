"""Compile vector-Jacobian products into the same verified numerical language."""

from __future__ import annotations

from math import log, pi, prod, sqrt
from dataclasses import replace
from quivers.qiec._tensor_plan import (
    ACTIVATIONS,
    TRANSCENDENTAL,
    TensorCompileError,
    _Expr,
    build_plan,
    TensorPlan,
)
from quivers.qiec._tensor_verify import _broadcast
from quivers.qiec._tensor_lower import _literal
from quivers.qiec._tensor_records import Decision
from ._prepare import Prepared, outputs


def _record(fields: dict[str, _Expr]) -> _Expr:
    return _Expr("record", (), tuple(fields.values()), labels=tuple(fields))


def _op(name: str, a: _Expr, b: _Expr) -> _Expr:
    return _Expr(name, _broadcast(a.shape, b.shape), (a, b))


def _add(a: _Expr, b: _Expr) -> _Expr:
    return _op("add_real", a, b)


def _mul(a: _Expr, b: _Expr) -> _Expr:
    return _op("mul_real", a, b)


def tr(x):
    return _Expr("transpose", (*x.shape[:-2], x.shape[-1], x.shape[-2]), (x,))


def mm(a, b):
    return _Expr(
        "matmul",
        (*_broadcast(a.shape[:-2], b.shape[:-2]), a.shape[-2], b.shape[-1]),
        (a, b),
    )


def choose(mask, a, b):
    return _Expr("select_real", _broadcast(mask.shape, a.shape, b.shape), (mask, a, b))


def row(x, op="sum_axis"):
    reduced = _Expr(op, x.shape[:-1], (x,))
    return _Expr("column", (*reduced.shape, 1), (reduced,))


def soft(g, p):
    return _mul(p, _op("sub_real", g, row(_mul(g, p))))


def _reshape(x, shape):
    return x if shape == x.shape else _Expr("reshape", shape, (x,))


def _unbroadcast(g, target):
    """Collapse expanded dimensions, retaining singleton axes in their original positions."""
    if _broadcast(g.shape, target) != g.shape:
        raise TensorCompileError("incompatible adjoint dimensions")
    while len(g.shape) > len(target):
        g = _Expr("sum_first", g.shape[1:], (g,))
    for axis, n in enumerate(target):
        if g.shape[axis] == n:
            continue
        before, after = g.shape[:axis], g.shape[axis + 1 :]
        outer, width, inner = prod(before), g.shape[axis], prod(after)
        # Use the existing reduction over axis one for interior axes too.
        block = _reshape(g, (outer, width, inner))
        g = _reshape(
            _Expr("mapped_sum", (outer, inner), (block,)), (*before, 1, *after)
        )
    return g


def _swap_leading(x):
    """Move a mapped selection's index axis to the front for scatter_rows."""
    m, n, *rest = x.shape
    stride = prod(rest)
    blocks = tr(_reshape(x, (m, n, stride)))
    return _reshape(tr(_reshape(blocks, (m * stride, n))), (n, m, *rest))


def _pad_first(g, target, start):
    def zeros(n):
        return _Expr("structure:fill", (n, *target[1:]), (g,), 0.0)

    if start:
        g = _Expr("concat_first", (start + g.shape[0], *target[1:]), (zeros(start), g))
    if g.shape[0] < target[0]:
        g = _Expr("concat_first", target, (g, zeros(target[0] - g.shape[0])))
    return g


_DIFFERENTIABLE = (
    TRANSCENDENTAL
    | ACTIVATIONS
    | {"square", "rsqrt", "reciprocal", "erf", "erfc", "lgamma", "digamma"}
)


def _slope(op, a, x):
    """Differentiate an elementwise operation in the same numerical IR."""
    one, zero = _literal(1.0), _literal(0.0)

    def apply(name, value=a):
        return _Expr(name, value.shape, (value,))

    def scale(k, v):
        return _mul(_literal(k), v)

    def sub(u, v):
        return _op("sub_real", u, v)

    def inv(v):
        return apply("reciprocal", v)

    def sq(v):
        return apply("square", v)

    def neg(v):
        return apply("neg_real", v)

    if op == "lgamma":
        return apply("digamma")
    if op == "digamma":
        return apply("trigamma")
    if op == "square":
        return scale(2.0, a)
    if op == "rsqrt":
        return scale(-0.5, _mul(x, sq(x)))
    if op == "reciprocal":
        return neg(sq(x))
    if op == "expm1":
        return _add(x, one)
    if op in ("log2", "log10"):
        return inv(scale(log(2 if op == "log2" else 10), a))
    if op == "sin":
        return apply("cos")
    if op == "cos":
        return neg(apply("sin"))
    if op == "tan":
        return _add(one, sq(x))
    if op in ("asin", "acos"):
        d = apply("rsqrt", sub(one, sq(a)))
        return d if op == "asin" else neg(d)
    if op == "atan":
        return inv(_add(one, sq(a)))
    if op in ("sinh", "cosh"):
        return apply("cosh" if op == "sinh" else "sinh")
    if op == "tanh":
        return sub(one, sq(x))
    if op in ("asinh", "acosh"):
        return apply("rsqrt", _add(sq(a), _literal(1.0 if op == "asinh" else -1.0)))
    if op == "atanh":
        return inv(sub(one, sq(a)))
    if op in ("erf", "erfc"):
        return scale(
            (2.0 if op == "erf" else -2.0) / sqrt(pi), apply("exp", neg(sq(a)))
        )
    if op == "gelu":
        cdf = scale(0.5, apply("erfc", scale(-1 / sqrt(2), a)))
        pdf = scale(1 / sqrt(2 * pi), apply("exp", scale(-0.5, sq(a))))
        return _add(cdf, _mul(a, pdf))
    if op == "relu6":
        return choose(
            _op("gt_real", a, zero),
            choose(_op("lt_real", a, _literal(6.0)), one, zero),
            zero,
        )
    if op in ("elu", "selu"):
        alpha, gain = (
            (1.6732632423543772, 1.0507009873554805) if op == "selu" else (1.0, 1.0)
        )
        return choose(
            _op("gt_real", a, zero), _literal(gain), _add(x, _literal(alpha * gain))
        )
    if op == "logsigmoid":
        return apply("sigmoid", neg(a))
    if op == "silu":
        s = apply("sigmoid")
        return _mul(s, _add(one, _mul(a, sub(one, s))))
    if op == "mish":
        t = apply("tanh", apply("softplus"))
        return _add(t, _mul(_mul(a, apply("sigmoid")), sub(one, sq(t))))
    assert op == "softsign"
    return inv(sq(_add(one, apply("abs_real"))))


def _gradient(
    loss: _Expr, sites: dict[str, _Expr], seed: _Expr | None = None
) -> dict[str, _Expr]:
    """Accumulate adjoints at shared uses and collapse broadcast axes."""
    return _gradients([(loss, seed if seed is not None else _literal(1.0))], sites)


def _gradients(results, sites):
    """Accumulate all output cotangents in one reverse sweep of the shared DAG."""
    order = []
    seen = set()
    active = set(sites.values())
    pending = [(x, False) for x, _ in results]
    while pending:
        x, ready = pending.pop()
        if x in seen:
            continue
        if ready:
            seen.add(x)
            if any(a in active for a in x.args):
                active.add(x)
            order.append(x)
        else:
            pending.append((x, True))
            pending.extend((a, False) for a in x.args)
    adj = {}

    def give(x, g):
        if x not in active:
            return
        if g.shape != x.shape:
            g = _unbroadcast(g, x.shape)
        adj[x] = _add(adj[x], g) if x in adj else g

    for x, seed in results:
        give(x, seed)

    def neg(x):
        return _Expr("neg_real", x.shape, (x,))

    for x in reversed(order):
        if x not in adj or x.op in ("parameter", "literal"):
            continue
        g = adj[x]
        match x.op, x.args:
            case (("matmul" | "mapped_matmul"), (a, b)):
                give(a, mm(g, tr(b)))
                give(b, mm(tr(a), g))
            case "transpose", (a,):
                give(a, tr(g))
            case (
                ("copy" | "column" | "structure:row" | "expand_bank" | "reshape"),
                (a,),
            ):
                give(a, _reshape(g, a.shape))
            case "mapped_select", (a, i):
                bank = _swap_leading(a)
                give(
                    a,
                    _swap_leading(
                        _Expr("scatter_rows", bank.shape, (bank, i, _swap_leading(g)))
                    ),
                )
            case "mapped_sum", (a,):
                col = _reshape(g, (g.shape[0], 1, *g.shape[1:]))
                give(a, _mul(col, _Expr("structure:fill", a.shape, (a,), 1.0)))
            case "fixed_column", (a,):
                give(
                    a,
                    tr(
                        _pad_first(
                            _reshape(g, (1, *g.shape)), tr(a).shape, int(x.number)
                        )
                    ),
                )
            case (("prefix_exclusive" | "suffix_exclusive"), (a,)):
                reverse = (
                    "suffix_exclusive"
                    if x.op == "prefix_exclusive"
                    else "prefix_exclusive"
                )
                give(a, _Expr(reverse, a.shape, (g,)))
            case "slice_first", (a,):
                give(a, _pad_first(g, a.shape, int(x.number)))
            case "concat_first", (a, b):
                give(a, _Expr("slice_first", a.shape, (g,), 0))
                give(b, _Expr("slice_first", b.shape, (g,), a.shape[0]))
            case "structure:write", (a, slot, item) if x.number == 1:
                zeros = _Expr("structure:fill", item.shape, (item,), 0.0)
                give(a, _Expr("structure:write", a.shape, (g, slot, zeros), 1))
                # A write outside the cache is a no-op. Its item receives zero.
                indicator = _Expr(
                    "structure:write",
                    a.shape,
                    (
                        _Expr("structure:fill", a.shape, (a,), 0.0),
                        slot,
                        _Expr("structure:fill", item.shape, (item,), 1.0),
                    ),
                    1,
                )
                selected = _Expr(
                    "mapped_sum", (a.shape[0], a.shape[2]), (_mul(indicator, g),)
                )
                give(item, _reshape(selected, item.shape))
            case "softmax_axis", (a,):
                give(a, soft(g, x))
            case "log_softmax_axis", (a,):
                give(a, _op("sub_real", g, _mul(_Expr("exp", x.shape, (x,)), row(g))))
            case "masked_softmax", (scores, _, _, _):
                give(scores, soft(g, x))
            case "select_columns", (a, i):
                give(a, _Expr("scatter_columns", a.shape, (a, i, g)))
            case (("select_rows" | "gather"), (a, i)):
                give(a, _Expr("scatter_rows", a.shape, (a, i, g)))
            case "sum_first", (a,):
                give(a, _mul(g, _Expr("structure:fill", a.shape, (a,), 1.0)))
            case "relu", (a,):
                give(a, choose(_op("gt_real", a, _literal(0.0)), g, _literal(0.0)))
            case "select_real", (mask, a, b):
                give(a, choose(mask, g, _literal(0.0)))
                give(b, choose(mask, _literal(0.0), g))
            case "structure:fill", _:
                pass
            case "sqrt", (a,):
                give(a, _op("div_real", g, _mul(_literal(2.0), x)))
            case (("rms" | "mapped_rms"), (a, *scale)):
                normal = _Expr("rms", a.shape, (a,), x.number)
                if scale:
                    give(scale[0], _mul(normal, g))
                    g = _mul(g, scale[0])
                norm = _add(row(_mul(a, a), "mean"), _literal(float(x.number)))
                radius = _Expr("sqrt", norm.shape, (norm,))
                radial = _mul(normal, row(_mul(g, normal), "mean"))
                give(a, _op("div_real", _op("sub_real", g, radial), radius))
            case "softmax_axis", (a,):
                give(a, soft(g, x))
            case "log_softmax_axis", (a,):
                give(a, _op("sub_real", g, _mul(_Expr("exp", x.shape, (x,)), row(g))))
            case "attention", (q, k, v, *masks):
                divisor = _literal(float(q.shape[-1]) ** 0.5)
                scores = _op("div_real", mm(q, tr(k)), divisor)
                if masks:
                    mask = masks[0]
                    valid = choose(mask, scores, row(scores, "amin"))
                    peak = row(valid, "amax")
                    centered = _op("sub_real", valid, peak)
                    mass = choose(
                        mask, _Expr("exp", scores.shape, (centered,)), _literal(0.0)
                    )
                    denom = row(mass)
                    w = _op(
                        "div_real",
                        mass,
                        choose(
                            _op("gt_real", denom, _literal(0.0)), denom, _literal(1.0)
                        ),
                    )
                else:
                    w = _Expr("softmax_axis", scores.shape, (scores,))
                ds = _op("div_real", soft(mm(g, tr(v)), w), divisor)
                give(q, mm(ds, k))
                give(k, mm(tr(ds), q))
                give(v, mm(tr(w), g))
            case "add_real", (a, b):
                give(a, g)
                give(b, g)
            case "sub_real", (a, b):
                give(a, g)
                give(b, neg(g))
            case "mul_real", (a, b):
                give(a, _mul(g, b))
                give(b, _mul(g, a))
            case "div_real", (a, b):
                first = _op("div_real", g, b)
                give(a, first)
                give(b, neg(_mul(first, x)))
            case "bernoulli_log_prob", (mask, p):
                den = choose(mask, p, _op("sub_real", p, _literal(1.0)))
                give(p, _op("div_real", g, den))
            case (("min_real" | "max_real"), (a, b)):
                mask = _op("le_real" if x.op == "min_real" else "ge_real", a, b)
                give(a, choose(mask, g, _literal(0.0)))
                give(b, choose(mask, _literal(0.0), g))
            case (("abs" | "abs_real"), (a,)):
                zero = _literal(0.0)
                give(
                    a,
                    choose(
                        _op("gt_real", a, zero),
                        g,
                        choose(_op("gt_real", zero, a), neg(g), zero),
                    ),
                )
            case "log1p", (a,):
                give(a, _op("div_real", g, _add(a, _literal(1.0))))
            case (("positive_log" | "log_weights" | "log"), (a,)):
                give(a, _op("div_real", g, a))
            case "neg_real", (a,):
                give(a, neg(g))
            case (("floor" | "round" | "ceil" | "trunc" | "sign"), (a,)):
                pass
            case op, (a,) if op in _DIFFERENTIABLE:
                give(a, _mul(g, _slope(op, a, x)))
            case "exp", (a,):
                give(a, _mul(g, x))
            case "sigmoid", (a,):
                give(a, _mul(g, _mul(x, _op("sub_real", _literal(1.0), x))))
            case "softplus", (a,):
                slope = _Expr(
                    "select_real",
                    x.shape,
                    (
                        _op("gt_real", a, _literal(20.0)),
                        _literal(1.0),
                        _Expr("sigmoid", a.shape, (a,)),
                    ),
                )
                give(a, _mul(g, slope))
            case (("sum_axis" | "mean" | "amin" | "amax"), (a,)):
                if x.op == "mean":
                    g = _op("div_real", g, _literal(float(a.shape[-1])))
                if x.op in ("amin", "amax"):
                    # PyTorch shares a reduction's derivative among all ties.
                    bound = _reshape(x, (*x.shape, 1))
                    lhs, rhs = (a, bound) if x.op == "amin" else (bound, a)
                    selected = choose(
                        _op("gt_real", lhs, rhs),
                        _literal(0.0),
                        _Expr("structure:fill", a.shape, (a,), 1.0),
                    )
                    g = _op("div_real", g, _Expr("sum_axis", x.shape, (selected,)))
                    give(a, _mul(selected, _reshape(g, (*g.shape, 1))))
                    continue
                col = _Expr("column", (*g.shape, 1), (g,)) if g.shape else g
                give(a, _mul(col, _Expr("structure:fill", a.shape, (a,), 1.0)))
            case _:
                raise TensorCompileError(f"missing numerical pullback for {x.op}")
    return {
        k: adj.get(v, _Expr("structure:fill", v.shape, (v,), 0.0))
        for k, v in sites.items()
    }


def expressions(plan: TensorPlan, inputs) -> list[_Expr]:
    """Reconstruct the shared expression DAG for an existing verified plan."""
    exprs = list(inputs)
    for n in plan.nodes[plan.input_count :]:
        exprs.append(
            _Expr(n.op, n.shape, tuple(exprs[j] for j in n.args), n.number, n.labels)
        )
    return exprs


def pullback(kernel: Prepared, *, potential: bool = False) -> Prepared:
    """Rebuild a verified tensor plan with one explicit output cotangent."""
    roots = dict(kernel.roots)
    if not potential and "cotangent" in roots:
        raise TensorCompileError("vjp reserves cotangent")
    real = {str(i): x for i, x in enumerate(kernel.inputs) if x.kind == "real"}
    if potential:
        pos = roots.get("position")
        if pos is None or pos.op != "record":
            raise TensorCompileError("expected a position record")
        real = {k: v for k, v in real.items() if pos.uses(v)}
    if not real:
        raise TensorCompileError("no real input to differentiate")
    example = kernel.tree
    while isinstance(example, Decision):
        example = example.yes
    if potential and (
        example.nodes[example.result].kind != "real"
        or example.nodes[example.result].shape
    ):
        raise TensorCompileError("expected a scalar log density")

    def output_shapes(plan):
        return {
            p: plan.nodes[i].shape
            for p, i in outputs(plan)
            if plan.nodes[i].kind == "real"
        }

    shapes = output_shapes(example)
    if not shapes:
        raise TensorCompileError("vjp expects a real output leaf")
    seeds = {
        p: _literal(1.0) if potential else _Expr("parameter", s)
        for p, s in shapes.items()
    }
    inputs = kernel.inputs if potential else (*kernel.inputs, *seeds.values())

    def cotangent(i, path):
        x = example.nodes[i]
        if x.kind != "record":
            return seeds.get(path)
        fields = {}
        for name, child in zip(x.labels, x.args, strict=True):
            field = cotangent(child, (*path, name))
            if field is not None:
                fields[name] = field
        return _record(fields) if fields else None

    seed = cotangent(example.result, ())
    assert seed is not None

    def transform(tree):
        if isinstance(tree, Decision):
            return Decision(
                expand(tree.test, False), transform(tree.yes), transform(tree.no)
            )
        return expand(tree, True)

    def expand(plan: TensorPlan, back: bool) -> TensorPlan:
        exprs = expressions(plan, kernel.inputs)
        y = exprs[plan.result]
        value = y
        if back:
            if output_shapes(plan) != shapes:
                raise TensorCompileError("incompatible branch cotangents")
            flat = _gradients(
                [(exprs[i], seeds[p]) for p, i in outputs(plan) if p in seeds], real
            )
            by_leaf = {real[k]: v for k, v in flat.items()}

            def rebuild(fields):
                result = {}
                for label, x in fields:
                    if x.op == "record":
                        nested = rebuild(zip(x.labels, x.args, strict=True))
                        if nested:
                            result[label] = _record(nested)
                    elif x in by_leaf:
                        result[label] = by_leaf[x]
                return result

            gradient = rebuild(kernel.roots)
            value = _record(
                {"log_joint": y, "gradient": gradient["position"]}
                if potential
                else {"value": y, "gradient": _record(gradient)}
            )
        return build_plan(inputs, value, strict=tuple(exprs[i] for i in plan.strict))

    return replace(
        kernel,
        roots=kernel.roots if potential else (*kernel.roots, ("cotangent", seed)),
        inputs=inputs,
        tree=transform(kernel.tree),
        mode="vjp",
    )
