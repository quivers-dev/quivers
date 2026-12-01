"""Evidence-passing compilation of tail-resumptive handlers.

A world model answers lookups with a tail-resumptive handler, and the code
that reads it recurses on a formula known only at run time, so ordinary
discharge cannot place the handler's clauses. Evidence passing compiles it
anyway: the compiled module installs no handler and captures no
continuation, and it agrees with the reference machine on values and on
the addresses of every outward request. Handlers that are not
tail-resumptive are refused with the property that fails.
"""

from __future__ import annotations

from itertools import product

import pytest
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    RANDOM_SAMPLE,
    SCORE_ADD,
    Call,
    Handle,
    NamedComputation,
    QiecModule,
    Resume,
    RuntimeConfiguration,
    RuntimeSelection,
    discharge_computation,
    discharge_module,
    run_named,
    validate_module,
)
from quivers.qiec.discharge import DischargeObstacle
from quivers.qiec.evidence_passing import (
    continuation_captures,
    evidence_obstacle,
    pass_evidence,
)
from quivers.qiec.module import _children
from quivers.qiec.serialization import dumps, loads

_WORLD = """
family Formula : Type
    constructor Atom : Int -> Formula
    constructor Neg : Formula -> Formula
    constructor Conj : Formula * Formula -> Formula

effect World
    holds : Int -> Bool

instance world : World

handler threshold for World : Bool -> Bool with (cut : Int) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    holds(n : Int) resumes 1 =>
        if n > cut then
            resume(true)
        else
            let parity = n - 2 * (n / 2)
            resume(parity == 0)

handler counted for World : Bool -> Int [coverage=total, forwards=none, implementation=authored]
    return x =>
        if x then
            return 1
        else
            return 0
    holds(n : Int) resumes 1 =>
        resume(n > 1)

define truth(p : Formula) : Bool !{world} =
    case p motive => Bool
        Atom(n) =>
            let b <- perform world.holds(n)
            return b
        Neg(q) =>
            let b <- truth(q)
            return not b
        Conj(q, r) =>
            let a <- truth(q)
            let b <- truth(r)
            return a && b

define sentence(a : Int, b : Int, c : Int) : Formula !{} =
    return Conj(Atom(a), Neg(Conj(Atom(b), Neg(Atom(c)))))

define judge(a : Int, b : Int, c : Int, cut : Int) : Bool !{} =
    let p <- sentence(a, b, c)
    handle world with threshold(cut) in
        let t <- truth(p)
        return t

define count(a : Int, b : Int, c : Int) : Int !{} =
    let p <- sentence(a, b, c)
    handle world with counted in
        let t <- truth(p)
        return t
"""


def _module(source: str) -> QiecModule:
    """A source's checked module."""
    compiler = Compiler(parse(source), module_name="evidence", file_path="e.qvr")
    compiler.compile()
    assert compiler.qiec_module is not None
    return compiler.qiec_module


def _computation(module: QiecModule, name: str) -> NamedComputation:
    """A module's computation of a name."""
    return next(item for item in module.computations if item.name == name)


def _nodes(root: object) -> list[object]:
    """Every node reachable from a term."""
    found: list[object] = []
    pending = [root]
    while pending:
        item = pending.pop()
        found.append(item)
        pending.extend(_children(item))
    return found


@pytest.fixture(scope="module")
def world() -> QiecModule:
    """The checked world-model module."""
    return _module(_WORLD)


def test_ordinary_discharge_refuses_the_recursive_lookup(world: QiecModule) -> None:
    obstacle = discharge_computation(_computation(world, "judge"), world)
    assert isinstance(obstacle, DischargeObstacle)
    assert obstacle.kind == "recursion"


def test_world_lookups_compile_to_direct_code(world: QiecModule) -> None:
    passed = pass_evidence(world)
    assert passed.obstacles == ()
    rewritten = {row.computation for row in passed.rewrites}
    assert rewritten == {
        _computation(world, "judge").id,
        _computation(world, "count").id,
    }
    validate_module(passed.module)
    # Neither entry point nor any specialized callee captures a continuation.
    companions = {
        item.name
        for item in passed.module.computations
        if any(item.id in row.companions for row in passed.rewrites)
    }
    assert companions == {"truth.under.threshold", "truth.under.counted"}
    captures = continuation_captures(passed.module)
    assert not [
        item for item in captures if item.computation in {"judge", "count", *companions}
    ]
    for name in ("judge", "count", *companions):
        body = _computation(passed.module, name).body
        assert not any(isinstance(node, Handle | Resume) for node in _nodes(body))


def test_the_discharged_module_contains_no_continuation_capture(
    world: QiecModule,
) -> None:
    discharged = discharge_module(world)
    assert discharged.obstacles == ()
    assert {row.method for row in discharged.rewrites} == {"evidence-passing"}
    # The whole discharged module captures no continuation: every handler
    # the source installs was tail-resumptive.
    assert continuation_captures(discharged.module) == ()
    round_trip = loads(dumps(discharged.module))
    assert isinstance(round_trip, QiecModule)
    assert continuation_captures(round_trip) == ()


_CUTS = (0, 2, 4)
_ATOMS = (1, 2, 3, 5)


def test_compiled_lookups_agree_with_the_reference_machine(world: QiecModule) -> None:
    compiled = discharge_module(world).module
    checked = 0
    for a, b, c in product(_ATOMS, repeat=3):
        for cut in _CUTS:
            source = run_named(world, "judge", (a, b, c, cut))
            target = run_named(compiled, "judge", (a, b, c, cut))
            assert bool(target.value) == bool(source.value)
            checked += 1
        source = run_named(world, "count", (a, b, c))
        target = run_named(compiled, "count", (a, b, c))
        assert int(target.value) == int(source.value)
        # The reference run handles requests; the compiled run makes none.
        assert any(event.event == "handler.entered" for event in source.trace)
        assert not any(event.event.startswith("handler") for event in target.trace)
        assert not any(event.event == "operation.requested" for event in target.trace)
    assert checked == len(_ATOMS) ** 3 * len(_CUTS)


_REJECTED = {
    "a resumption before the tail": (
        """
handler late for World : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    holds(n : Int) resumes 1 =>
        let r <- resume(n > 2)
        return not r
""",
        "does not end every path in one tail resumption",
    ),
    "a parameter update": (
        """
handler drifting for World : Bool -> Bool with (cut : Int) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    holds(n : Int) resumes 1 =>
        resume(n > cut) with (cut + 1)
""",
        "keeps its parameters",
    ),
    "a multi-shot clause": (
        """
handler both for World : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    holds(n : Int) resumes omega =>
        let first <- resume(true)
        let second <- resume(false)
        return first || second
""",
        "has grade omega, not 1",
    ),
    "a clause that performs": (
        """
instance noise : Score

handler noisy for World : Bool -> Bool [coverage=total, forwards=none, introduces=!{noise}, implementation=authored]
    return x =>
        return x
    holds(n : Int) resumes 1 =>
        perform noise.add(weight(1.0))
        resume(n > 2)
""",
        "performs effects in its clauses",
    ),
    "a return clause that requests": (
        """
instance noise : Score

handler reporting for World : Bool -> Bool [coverage=total, forwards=none, introduces=!{noise}, implementation=authored]
    return x =>
        perform noise.add(weight(1.0))
        return x
    holds(n : Int) resumes 1 =>
        resume(n > 2)
""",
        "performs effects in its clauses",
    ),
}


@pytest.mark.parametrize("case", sorted(_REJECTED))
def test_a_handler_that_needs_its_continuation_is_not_evidence(case: str) -> None:
    source, reason = _REJECTED[case]
    module = _module(_WORLD + source)
    handler = module.handlers[-1]
    obstacle = evidence_obstacle(handler)
    assert obstacle is not None and reason in obstacle
    assert f"`{handler.name}`" in obstacle


def test_a_rejected_handler_keeps_its_installation() -> None:
    module = _module(
        _WORLD
        + """
handler late for World : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    holds(n : Int) resumes 1 =>
        let r <- resume(n > 2)
        return not r

define late_judge(a : Int, b : Int, c : Int) : Bool !{} =
    let p <- sentence(a, b, c)
    handle world with late in
        let t <- truth(p)
        return t
"""
    )
    passed = pass_evidence(module)
    late = _computation(module, "late_judge")
    assert late.id not in {row.computation for row in passed.rewrites}
    assert _computation(passed.module, "late_judge") == late


_ADDRESSES = """
effect Relay
    pass : Real -> Real

instance relay : Relay
instance random : Random
instance score : Score

handler identity for Relay : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    pass(v : Real) resumes 1 =>
        resume(v)

handler draw for Random : Real -> Real [coverage=total, implementation=foreign]
    sample[A : Type] resumes 1

handler accumulate for Score : Real -> (Real * LogWeight) [coverage=total, implementation=foreign]
    add resumes 1

define relay_down(n : Int, x : Real) : Real !{relay} =
    if n > 0 then
        let y <- perform relay.pass(x)
        relay_down(n - 1, y + 1.0)
    else
        return x

define relayed(n : Int, x : Real) : Real !{random, score} =
    handle relay with identity in
        let z <- relay_down(n, x)
        let w <- perform random.sample[Real](site("w"), Normal(loc=z, scale=1.0))
        perform score.add(weight(w))
        let v <- relay_down(n, w)
        return v

define relayed_run(n : Int, x : Real) : Real * LogWeight !{} =
    handle score with accumulate in
        handle random with draw in
            relayed(n, x)
"""


def _outward(module: QiecModule, arguments: tuple[object, ...]) -> tuple[object, ...]:
    """The addresses of the outward requests of one seeded run."""
    runtime = RuntimeConfiguration(
        selections=(
            RuntimeSelection(
                provider="core",
                options={
                    "handlers": {
                        "draw": {"kind": "draw"},
                        "accumulate": {"kind": "score"},
                    }
                },
            ),
        )
    )
    result = run_named(module, "relayed_run", arguments, runtime=runtime)
    return tuple(
        (event.detail["operation"], event.detail["address"])
        for event in result.trace
        if event.event == "operation.requested"
        and event.detail["operation"] in (str(RANDOM_SAMPLE), str(SCORE_ADD))
    )


def test_outward_requests_keep_their_addresses() -> None:
    module = _module(_ADDRESSES)
    discharged = discharge_module(module)
    relayed = _computation(module, "relayed")
    (rewrite,) = (row for row in discharged.rewrites if row.computation == relayed.id)
    assert rewrite.method == "evidence-passing"
    assert continuation_captures(discharged.module) == tuple(
        item
        for item in continuation_captures(discharged.module)
        if item.computation == "relayed_run"
    )
    for n in (0, 1, 3):
        source_addresses = _outward(module, (n, 0.25))
        target_addresses = _outward(discharged.module, (n, 0.25))
        assert len(source_addresses) == 2
        assert target_addresses == source_addresses


def test_a_callee_with_outward_requests_is_not_specialized() -> None:
    module = _module(
        _ADDRESSES
        + """
define noisy_down(n : Int, x : Real) : Real !{relay, random} =
    if n > 0 then
        let y <- perform relay.pass(x)
        let z <- perform random.sample[Real](site("z"), Normal(loc=y, scale=1.0))
        noisy_down(n - 1, z)
    else
        return x

define noisy(n : Int, x : Real) : Real !{random} =
    handle relay with identity in
        noisy_down(n, x)
"""
    )
    passed = pass_evidence(module)
    (obstacle,) = (item for item in passed.obstacles if item.computation == "noisy")
    assert "specializes `noisy_down`" in obstacle.reason
    assert "new call frame" in obstacle.reason


def test_evidence_agrees_with_ordinary_discharge() -> None:
    """Where ordinary discharge succeeds, the two compilations agree."""
    module = _module(
        _WORLD
        + """
define flat(a : Int, cut : Int) : Bool !{} =
    handle world with threshold(cut) in
        let first <- perform world.holds(a)
        let second <- perform world.holds(a + 1)
        if first then
            return second
        else
            let third <- perform world.holds(a + 2)
            return third
"""
    )
    flat = _computation(module, "flat")
    ordinary = discharge_computation(flat, module)
    assert not isinstance(ordinary, DischargeObstacle)
    ordinary_module = module.with_(
        computations=tuple(
            ordinary if item.id == flat.id else item for item in module.computations
        )
    )
    evidence_module = pass_evidence(module).module
    for a, cut in product(range(-1, 6), _CUTS):
        source = bool(run_named(module, "flat", (a, cut)).value)
        assert bool(run_named(ordinary_module, "flat", (a, cut)).value) == source
        assert bool(run_named(evidence_module, "flat", (a, cut)).value) == source


def test_a_specialized_callee_receives_the_parameters_as_arguments(
    world: QiecModule,
) -> None:
    passed = pass_evidence(world)
    companion = _computation(passed.module, "truth.under.threshold")
    original = _computation(world, "truth")
    assert companion.parameters[: len(original.parameters)] == original.parameters
    assert [item.type for item in companion.parameters[len(original.parameters) :]] == [
        _computation(world, "judge").parameters[-1].type
    ]
    assert companion.type.effects.entries == ()
    recursive = [
        node
        for node in _nodes(companion.body)
        if isinstance(node, Call) and node.callee == companion.id
    ]
    assert len(recursive) == 3
