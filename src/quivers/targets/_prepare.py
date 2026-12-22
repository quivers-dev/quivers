"""Specialize QIEC entries for value-only numerical targets."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from quivers.qiec._tensor_lower import _literal
from quivers.qiec._tensor_plan import TensorCompileError, TensorPlan, _Expr
from quivers.qiec._tensor_records import Decision, flatten_inputs, lower_product
from quivers.qiec.discharge import discharge_module
from quivers.qiec.evaluator import _instantiate_computation
from quivers.qiec.execution import parse_static_arguments
from quivers.qiec.identifiers import SourceOrigin
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec.serialization import fingerprint

from .artifact import Export


MAX_NODES = 65536


def outputs(plan: TensorPlan) -> Iterator[tuple[tuple[str, ...], int]]:
    """Visit returned leaves, including repeated uses of a shared result.

    Parameters
    ----------
    plan
        Verified numerical region.

    Yields
    ------
    tuple
        Field path and value number.

    Raises
    ------
    TensorCompileError
        A returned product is empty or too large.
    """
    pending: list[tuple[tuple[str, ...], int]] = [((), plan.result)]
    count = 0
    while pending:
        path, i = pending.pop()
        count += 1
        if count > MAX_NODES:
            raise TensorCompileError("excessive result tree")
        x = plan.nodes[i]
        if x.op == "record":
            if not x.labels:
                raise TensorCompileError("empty result record")
            pending.extend(
                ((*path, k), a)
                for k, a in reversed(sorted(zip(x.labels, x.args, strict=True)))
            )
        else:
            yield path, i


@dataclass(frozen=True)
class Prepared:
    """Keep the original interface alongside specialized branches.

    Parameters
    ----------
    name, static, origin
        Original computation, assignments and declaration site.
    roots, inputs, tree
        Formal parameter names and trees, flattened operands and verified plans.
    mode
        Evaluation or differentiation of the numerical plan.
    """

    name: str
    static: tuple[str, ...]
    origin: SourceOrigin
    roots: tuple[tuple[str, _Expr], ...]
    inputs: tuple[_Expr, ...]
    tree: TensorPlan | Decision
    mode: str = "numerical"


def prepare(
    module: QiecModule, requests: Sequence[Export]
) -> tuple[Prepared | Export, ...]:
    """Reuse a single specialization and discharge projection across aliases.

    Parameters
    ----------
    module, requests
        QIEC source and requested numerical entries.

    Returns
    -------
    tuple
        Numerical entries and residual requests in their original order.

    Raises
    ------
    TensorCompileError
        A required computation cannot be reduced to a closed numerical plan.
    """
    validate_module(module)
    transformed = None
    functions = {c.name: c for c in module.computations}
    cache: dict[tuple[str, str], Prepared] = {}
    results = []
    for spec in requests:
        c = functions.get(spec.name)
        if c is None:
            raise TensorCompileError(f"unknown computation {spec.name!r}")
        if spec.mode not in ("auto", "vjp"):
            results.append(spec)
            continue
        try:
            if c.type.effects.entries or c.type.effects.tail is not None:
                raise TensorCompileError("residual effect row needs a runtime")
            static = parse_static_arguments(module, spec.name, spec.static_arguments)
            key = (spec.name, fingerprint(static))
            if key in cache:
                results.append(cache[key])
                continue
            ps, body = _instantiate_computation(c, static)
            env, inputs, _, _ = flatten_inputs(ps, scalar_reals=True)
            # The profile fixes Real even when no input determines a dtype.
            like = next((v for v in inputs if v.kind == "real"), _literal(0.0))
            # First-order elimination can erase record interfaces. Prefer
            # the original specialization and never change the caller's ABI.
            try:
                tree = lower_product(module, body, env, inputs, like, values_only=True)
            except TensorCompileError:
                if transformed is None:
                    transformed = discharge_module(module)
                obstacle = transformed.obstacle(spec.name)
                if obstacle:
                    raise TensorCompileError(
                        f"{obstacle.kind}: {obstacle.reason}"
                    ) from None
                lowered = next(
                    (f for f in transformed.module.computations if f.name == spec.name),
                    None,
                )
                if (
                    lowered is None
                    or lowered.type != c.type
                    or lowered.telescope != c.telescope
                ):
                    raise
                params, rewritten = _instantiate_computation(lowered, static)
                if params != ps:
                    raise
                tree = lower_product(
                    transformed.module, rewritten, env, inputs, like, values_only=True
                )
            roots = tuple((p.name, v) for p, v in env.items())
            cache[key] = Prepared(
                c.name,
                tuple(sorted(spec.static_arguments)),
                c.origin,
                roots,
                inputs,
                tree,
            )
            results.append(cache[key])
        except TensorCompileError as exc:
            if spec.mode == "auto":
                results.append(spec)
                continue
            where = f"{c.origin.module}:{c.origin.line or '?'}"
            raise TensorCompileError(
                f"{spec.alias or spec.name} ({spec.name}, {where}): {exc}"
            ) from exc
    return tuple(results)
