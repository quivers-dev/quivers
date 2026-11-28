"""A shared multi-shot token assigns ordinals across its enclosing copies."""

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    SCORE_ADD,
    RuntimeConfiguration,
    RuntimeSelection,
    discharge_module,
    run_named,
)


_SOURCE = """\
effect Inner
    enter : Real -> Real

effect Relay
    ask : Real -> Real

instance inner : Inner
instance relay : Relay
instance score : Score

handler consume for Inner : Real -> Real [coverage=total, forwards=none, introduces=!{relay}, implementation=authored]
    return value =>
        return value * 2.0
    enter(x : Real) resumes omega =>
        let forwarded <- perform relay.ask(x)
        let resumed <- resume(forwarded + 3.0)
        return 2.0 * resumed

handler transport for Relay : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value + 1000.0
    ask(value : Real) resumes omega =>
        let left <- resume(value + 2.0)
        let right <- resume(value + 3.0)
        return left + right

define run(x : Real) : Real !{score} =
    handle relay with transport in
        handle inner with consume in
            let value <- perform inner.enter(x)
            perform score.add(weight(value))
            return value * 3.0
"""
_SETTLE = """

handler accumulate for Score : Real -> (Real * LogWeight) [coverage=total, implementation=foreign]
    add resumes 1

define settle(x : Real) : Real * LogWeight !{} =
    handle score with accumulate in
        run(x)
"""
_RUNTIME = RuntimeConfiguration(
    selections=(
        RuntimeSelection(
            provider="core",
            options={"handlers": {"accumulate": {"kind": "score"}}},
        ),
    ),
)


def _module(source):
    return Compiler(parse(source), module_name="shared_shot_addresses").qiec_module


def _observed(module):
    result = run_named(module, "settle", (4.0,), runtime=_RUNTIME)
    addresses = tuple(
        event.detail["address"]
        for event in result.trace
        if event.event == "operation.requested"
        and event.detail["operation"] == str(SCORE_ADD)
    )
    return tuple(float(value) for value in result.value), addresses


def test_shared_omega_uses_one_counter_across_distinct_outer_shots():
    module = _module(_SOURCE + _SETTLE)
    selected = discharge_module(module)
    obstacle = selected.obstacle("run")
    assert obstacle is not None and obstacle.kind == "address"
    assert "shared multi-shot resumption" in obstacle.reason
    assert obstacle.origin is not None
    assert selected.module is module
    observed, addresses = _observed(module)
    assert observed == (2228.0, 19.0)
    assert [address[2] for address in addresses] == [(0,), (1,)]
    assert addresses[0][:2] == addresses[1][:2]
    assert _observed(selected.module) == (observed, addresses)


def test_closed_shared_omega_keeps_its_pure_discharge():
    source = _SOURCE.replace(" : Real !{score} =", " : Real !{} =").replace(
        "            perform score.add(weight(value))\n", ""
    )
    module = _module(source)
    selected = discharge_module(module)
    assert selected.obstacle("run") is None and selected.rewrites
    for candidate in (module, selected.module):
        assert float(run_named(candidate, "run", (4.0,)).value) == 2228.0


def test_shared_omega_postlude_without_another_resume_keeps_its_addresses():
    source = _SOURCE.replace(
        """        let forwarded <- perform relay.ask(x)
        let resumed <- resume(forwarded + 3.0)
        return 2.0 * resumed
""",
        """        let resumed <- resume(x + 3.0)
        let forwarded <- perform relay.ask(resumed)
        return 2.0 * forwarded
""",
    )
    module = _module(source + _SETTLE)
    selected = discharge_module(module)
    assert selected.obstacle("run") is None
    observed, addresses = _observed(module)
    # The inner shot scores 7 and returns 42 to the later relay.
    # The relay postlude doubles 44 and 45, and each arm adds 1000.
    assert observed == pytest.approx((2178.0, 7.0))
    assert [address[2] for address in addresses] == [(0,)]
    assert _observed(selected.module) == (observed, addresses)
