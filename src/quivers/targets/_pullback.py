"""Compile vector-Jacobian products into the same verified numerical language."""

from __future__ import annotations
from dataclasses import replace
from quivers.qiec._tensor_plan import TensorCompileError, _Expr, build_plan, TensorPlan
from quivers.qiec._tensor_verify import _broadcast
from quivers.qiec._tensor_lower import _literal
from quivers.qiec._tensor_records import Decision
from ._prepare import Prepared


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


def _gradient(
    loss: _Expr, sites: dict[str, _Expr], seed: _Expr | None = None
) -> dict[str, _Expr]:
    """Accumulate adjoints at shared uses and collapse broadcast axes."""
    order = []
    seen = set()

    def visit(x):
        if x not in seen:
            seen.add(x)
            for arg in x.args:
                visit(arg)
            order.append(x)

    visit(loss)
    adj = {loss: seed if seed is not None else _literal(1.0)}

    def give(x, g):
        if not any(x.uses(v) for v in sites.values()):
            return
        while len(g.shape) > len(x.shape):
            g = _Expr("sum_first", g.shape[1:], (g,))
        if g.shape != x.shape:
            raise TensorCompileError("unsupported singleton gradient broadcast")
        adj[x] = _add(adj[x], g) if x in adj else g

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
            case "copy", (a,):
                give(a, g)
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
            case "abs", (a,):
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
            case "sum_axis", (a,):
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
    output = example.nodes[example.result]
    if output.kind != "real":
        raise TensorCompileError("vjp expects one real result")
    if potential and output.shape:
        raise TensorCompileError("expected a scalar log density")
    seed = _literal(1.0) if potential else _Expr("parameter", output.shape)
    inputs = kernel.inputs if potential else (*kernel.inputs, seed)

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
            if y.shape != seed.shape or plan.nodes[plan.result].kind != "real":
                raise TensorCompileError("incompatible branch cotangents")
            flat = _gradient(y, real, seed)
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
