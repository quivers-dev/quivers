"""Cold lowering of one, five or eight deductions over a shared core (#580).

Run each size in a fresh interpreter with
``python -m tests.benchmarks.deduction_extensions COUNT``. The source has
four extensions, three views and one generic certificate search. Each
deduction also requests a fact chart so the compiler must check its rules.

The cores cannot simply reuse one checked rule body. Each deduction
declares its own Item type and constructor IDs and the views change the
matching of premises. A body mentioning D0.Item would fail to check in a
D1 chart. The case default shares the negative branches of a rule, and
the recheck cache shares bodies whose dependencies actually agree.

Peak RSS includes Python and the imported numerical runtime. CPU and wall
times cover only the call to ``loads``. Count the calls that infer named
bodies as a separate measure of the work the kernel performs.

On arm64 macOS, Python 3.14.2, at revision 1799384a4 the one, five and
eight deduction cases took 2.28, 7.02 and 10.29 wall seconds with peaks
of 454, 500 and 546 MiB. The kernel inferred 120, 546 and 862 bodies.
The regression checks the growth of this last count independently of
machine speed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from quivers.dsl import loads
from quivers.qiec.module import _infer_named_body
from tests.evidence.counters import CallCounter


_CORE = """import std.semiring

object Domain : FinSet 1

theory A
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        associate : fork(fork(x, y), z) = fork(x, fork(y, z))

theory C
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        exchange : fork(x, y) = fork(y, x)

theory AC
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        associate : fork(fork(x, y), z) = fork(x, fork(y, z))
        exchange : fork(x, y) = fork(y, x)

deduction signature Core
    atoms p, q, nil
    constructor with : Item, Item -> Item
    constructor hyp : Item -> Item
    constructor imp : Item, Item -> Item
    constructor proves : Item, Item -> Item
    rule identity : hyp(X) |- proves(hyp(X), X)

deduction signature Cut
    extends Core
    rule cut : proves(G, X), proves(with(D, hyp(X)), Y) |- proves(with(D, G), Y)

deduction signature Arrow
    extends Core
    rule elim : proves(G, imp(X, Y)), proves(D, X) |- proves(with(G, D), Y)

deduction signature Unit
    extends Core
    rule drop : proves(with(G, nil), X) |- proves(G, X)

deduction signature Intro
    extends Core
    rule intro : proves(with(G, hyp(X)), Y) |- proves(G, imp(X, Y))

view assoc : A -> Core
    Structure => Item
    fork(x, y) => with(x, y)

view comm : C -> Core
    Structure => Item
    fork(x, y) => with(x, y)

view both : AC -> Core
    Structure => Item
    fork(x, y) => with(x, y)

define solved(module K : Deduction[W = std.semiring.Boolean] extends Core, facts : K.WeightedItems, goal : K.Item) : Bool !{} =
    let result <- K.Certificate.search(facts, goal, 10, 100, K.SearchOrder.Earliest)
    case result
        K.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false
"""


def _source(count: int) -> str:
    """Request the same goal query and certificate search under each view."""
    pieces = [_CORE]
    views = (", both", ", assoc", ", comm", "")
    for i in range(count):
        pieces.append(
            f"""
deduction D{i}[W = std.semiring.Boolean] : Domain -> Domain [start=q]
    extends Cut, Arrow, Unit, Intro{views[i % len(views)]}

define goals{i}(facts : D{i}.WeightedItems) : D{i}.WeightedItems !{{}} =
    D{i}.goals(facts)

define check{i}(facts : D{i}.WeightedItems, goal : D{i}.Item) : Bool !{{}} =
    solved(D{i}, facts, goal)
"""
        )
    return "".join(pieces)


def _peak_mib() -> float | None:
    """Read peak resident size in MiB on Linux and macOS."""
    if sys.platform not in {"darwin", "linux"}:
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 2**10)


def measure(count: int) -> dict[str, float | None]:
    """Check the shared source in memory, without a project lowering store.

    Parameters
    ----------
    count : int
        Number of deductions that extend the signatures.

    Returns
    -------
    dict
        Timings, peak memory and the numbers of computations and body checks.
    """
    source = _source(count)
    with CallCounter({"checks": _infer_named_body}) as calls:
        wall = time.perf_counter()
        cpu = time.process_time()
        module = loads(source).qiec
        cpu = time.process_time() - cpu
        wall = time.perf_counter() - wall
    assert module is not None
    return {
        "deductions": count,
        "computations": len(module.computations),
        "body_checks": calls.counts["checks"],
        "wall_seconds": wall,
        "cpu_seconds": cpu,
        "peak_rss_mib": _peak_mib(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", type=int, choices=(1, 5, 8))
    print(json.dumps(measure(parser.parse_args().count), sort_keys=True))
