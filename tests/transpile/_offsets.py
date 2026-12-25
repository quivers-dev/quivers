"""The additive constant a target's log-density owes the reference.

A target whose program denotes the reference's measure still scores a
known constant away from it in four cases. Stan scores a folded family
by its symmetric base on a parameter or datum bounded below by zero, one
`log 2` low per scalar site. JAGS and BUGS add an arithmetic log-density
through `zeros ~ dpois(C - term)`, `C` low per relation. JAGS declares a
drawn Bernoulli with a logit parameter through a uniform carrier,
`log(1/2)` per scalar site. BUGS observes an input that holds a position
of a type with `n` elements from a uniform law of width `n`, `log n` low
per entry. Every other target owes nothing.

[`owed_offset`][tests.transpile._offsets.owed_offset] computes the
constant from the program's plan and the emitted text, and
[`assert_log_density_match`][tests.transpile._equivalence.assert_log_density_match]
requires it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from typing import cast

from quivers.dsl.ast_nodes import LetExprCall, LetExprLiteral, Module
from quivers.transpile._entry import _prepare_target
from quivers.transpile.ir import (
    DimStatic,
    IRCall,
    IRDeterministic,
    IRMarginalize,
    IRNode,
    IRObserve,
    IRSample,
    Plate,
)
from quivers.transpile.renderers._bugs_helpers import is_position_check

LOG_2 = math.log(2.0)

HALF_FAMILIES: frozenset[str] = frozenset({"HalfCauchy", "HalfNormal", "HalfStudentT"})
"""The families whose density is a symmetric base folded onto the half line."""

SYMMETRIC_BASE_TARGETS: frozenset[str] = frozenset({"stan"})
"""The targets that score a folded family by its unfolded base."""

_LIFTING_TARGETS: frozenset[str] = frozenset({"bugs", "jags"})

_BLOCK = re.compile(
    r"for\s*\(\s*\w+\s+in\s+(?P<low>[\w.]+)\s*:\s*(?P<high>[\w.]+)\s*\)\s*\{"
    r"|(?P<open>\{)|(?P<close>\})"
    r"|(?:phi_\w+(?:\[[^\]]*\])?|C_\w+)\s*<-\s*"
    r"(?P<lift>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*-"
)
"""A loop head, a brace, or a relation subtracting its term from a constant."""


def _nodes(body: tuple[IRNode, ...]) -> Iterator[IRNode]:
    """Every node of a plan, those inside marginal scopes included."""
    for node in body:
        yield node
        if isinstance(node, IRMarginalize):
            yield from _nodes(node.scope)


def _extent(plate: Plate, sizes: Mapping[str, int]) -> int:
    """The number of scalar cells a plate spans."""
    cells = 1
    for dim in (*plate.batch_dims, *plate.event_dims):
        if isinstance(dim, DimStatic):
            cells *= dim.size
        elif dim.size_name in sizes:
            cells *= sizes[dim.size_name]
        else:
            raise KeyError(
                f"the size of axis {dim.name!r} ({dim.size_name}) is unknown"
            )
    return cells


def lifted_constants(emitted: str, sizes: Mapping[str, int]) -> list[tuple[float, int]]:
    """Read the lifted relations off an emitted BUGS or JAGS program.

    Parameters
    ----------
    emitted : str
        The program text.
    sizes : Mapping[str, int]
        The value of each name a loop bound uses.

    Returns
    -------
    list[tuple[float, int]]
        Each relation's constant with the number of rows its enclosing
        loops give it.

    Raises
    ------
    KeyError
        If a loop around a lifted relation has a bound no size gives.
    """

    def bound(text: str) -> int:
        return int(text) if text.isdigit() else sizes[text]

    loops: list[tuple[str, str] | None] = []
    found: list[tuple[float, int]] = []
    for match in _BLOCK.finditer(emitted):
        if match["high"] is not None:
            loops.append((match["low"], match["high"]))
        elif match["open"]:
            loops.append(None)
        elif match["close"]:
            loops.pop()
        else:
            rows = 1
            for loop in loops:
                if loop is not None:
                    rows *= bound(loop[1]) - bound(loop[0]) + 1
            found.append((float(match["lift"]), rows))
    return found


def owed_offset(
    target: str,
    module: Module,
    emitted: bytes,
    *,
    sizes: Mapping[str, int] | None = None,
) -> float:
    """The target's log-density minus the reference's, at every point.

    Parameters
    ----------
    target : str
        The target key.
    module : Module
        The parsed module the target's program was emitted from.
    emitted : bytes
        The emitted program.
    sizes : Mapping[str, int] | None
        Sizes of axes the source leaves to the data, by name.

    Returns
    -------
    float
        The constant, zero for a target that scores normalized densities.

    Raises
    ------
    AssertionError
        If the program calls a computation on a target that owes a
        constant per site, since the callee's sites are not counted here.
    KeyError
        If an axis has no known size.
    """
    if target not in SYMMETRIC_BASE_TARGETS | _LIFTING_TARGETS:
        return 0.0
    plan = _prepare_target(module, target)
    known = {**plan.cards, **(sizes or {})}
    offset = 0.0
    for node in _nodes(plan.body):
        if isinstance(node, IRCall):
            raise AssertionError(
                f"{node.callee!r} is called on {target!r}; its sites are not counted"
            )
        if target == "bugs" and isinstance(node, IRDeterministic):
            if is_position_check(node):
                _, lower, upper = cast(LetExprCall, node.expr).args
                width = (
                    cast(LetExprLiteral, upper).value
                    - cast(LetExprLiteral, lower).value
                    + 1.0
                )
                offset -= math.log(width) * _extent(node.plate, known)
            continue
        if not isinstance(node, IRSample | IRObserve):
            continue
        if target in SYMMETRIC_BASE_TARGETS and node.family in HALF_FAMILIES:
            offset -= LOG_2 * _extent(node.plate, known)
        if (
            target == "jags"
            and isinstance(node, IRSample)
            and node.family == "Bernoulli"
            and "logits" in node.arg_names
        ):
            offset -= LOG_2 * _extent(node.plate, known)
    if target in _LIFTING_TARGETS:
        offset -= sum(
            constant * rows
            for constant, rows in lifted_constants(emitted.decode(), known)
        )
    return offset


def lift_rounding(
    target: str,
    module: Module,
    emitted: bytes,
    *,
    sizes: Mapping[str, int] | None = None,
) -> float:
    """The float64 rounding a target's lifted relations add to its joint.

    Forming `C - term` rounds by at most half a unit in the last place of
    `C`, and adding `n` such rows to a sum no larger than `n C` rounds by at
    most half a unit in the last place of `n C` each time. For `n` rows the
    bound is `n (ulp(C) + ulp(n C)) / 2`, summed over the relations with
    `n C` replaced by the whole joint's constant.

    Parameters
    ----------
    target : str
        The target key.
    module : Module
        The parsed module.
    emitted : bytes
        The emitted program.
    sizes : Mapping[str, int] | None
        Sizes of axes the source leaves to the data, by name.

    Returns
    -------
    float
        The bound, zero for a program with no lifted relation.
    """
    if target not in _LIFTING_TARGETS:
        return 0.0
    known = {**_prepare_target(module, target).cards, **(sizes or {})}
    lifts = lifted_constants(emitted.decode(), known)
    total = sum(constant * rows for constant, rows in lifts)
    return sum(
        rows * (math.ulp(constant) + math.ulp(total)) / 2 for constant, rows in lifts
    )
