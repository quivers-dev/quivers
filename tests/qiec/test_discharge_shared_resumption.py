"""Discharge must preserve the count of a shared pending resumption token."""

from hashlib import sha256
from textwrap import indent

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EffectStageRecord,
    EffectTargetEvidence,
    KernelError,
    discharge_module,
    dumps,
    loads,
    run_named,
)
from quivers.transpile import transpile


_SOURCE = """\
effect Inner
    enter : Real -> Real

effect Relay
    ask : Real -> Real

instance inner : Inner
instance relay : Relay

handler transport for Relay : Real -> Real [coverage=total, forwards=none, implementation=authored]
    ask(x : Real) resumes OUTER =>
OUTER_BODY

handler consume for Inner : Real -> Real [coverage=total, forwards=none, introduces=!{relay}, implementation=authored]
    enter(x : Real) resumes INNER =>
        let forwarded <- perform relay.ask(x)
        resume(forwarded)

define run(x : Real) : Real !{} =
    handle relay with transport in
        handle inner with consume in
            let value <- perform inner.enter(x)
            return 2.0 * value
"""

_FORK = """\
let first <- resume(x)
let second <- resume(x + STEP)
return first + second
"""


def _source(inner="1", outer="omega", body=_FORK.replace("STEP", "1.0")):
    return (
        _SOURCE.replace("OUTER_BODY", indent(body.rstrip(), "        "))
        .replace("resumes INNER", f"resumes {inner}")
        .replace("resumes OUTER", f"resumes {outer}")
    )


@pytest.mark.parametrize("inner", ("1", "aff"))
@pytest.mark.parametrize("step", ("0.0", "1.0"))
def test_copies_cannot_split_the_pending_tokens_usage(inner, step):
    """Both shots of `transport` resume the pending one-shot clause, so the
    kernel's control-flow linearity rule refuses the module."""
    source = _source(inner, body=_FORK.replace("STEP", step))
    with pytest.raises(KernelError) as error:
        _ = Compiler(parse(source)).qiec_module
    assert error.value.code == "qiec-linearity"
    assert "'transport'" in str(error.value) and "'consume'" in str(error.value)


_ESCAPING = """\
effect Inner
    enter : Real -> Real

effect Relay
    ask : Real -> Real

effect Escape
    stop : Real -> Real

instance inner : Inner
instance relay : Relay
instance escape : Escape

handler transport for Relay : Real -> Real [coverage=total, forwards=none, implementation=authored]
    ask(x : Real) resumes omega =>
        let first <- resume(0.0 - 1.0)
        let second <- resume(x + 1.0)
        return first + second

handler cut for Escape : Real -> Real [coverage=total, forwards=none, implementation=authored]
    stop(value : Real) resumes 0 =>
        return 10.0

handler consume for Inner : Real -> Real [coverage=total, forwards=none, introduces=!{relay, escape}, implementation=authored]
    enter(x : Real) resumes 1 =>
        let forwarded <- perform relay.ask(x)
        if forwarded < 0.0 then
            let unreached <- perform escape.stop(forwarded)
            resume(unreached)
        else
            resume(forwarded)

define run(x : Real) : Real !{} =
    handle relay with transport in
        handle escape with cut in
            handle inner with consume in
                let value <- perform inner.enter(x)
                return 2.0 * value
"""


@pytest.mark.parametrize(
    ("outer", "body", "expected"),
    [("1", "resume(x + 2.0)", 10.0), ("0", "return x + 3.0", 6.0)],
)
def test_relay_and_abandon_do_not_copy_the_pending_token(outer, body, expected):
    module = Compiler(parse(_source(outer=outer, body=body))).qiec_module
    selected = discharge_module(module)
    assert not selected.obstacles and selected.rewrites
    for candidate in (module, selected.module):
        assert float(run_named(candidate, "run", (3.0,)).value) == expected


@pytest.mark.parametrize("inner", ("1", "aff"))
def test_copying_the_postlude_of_an_already_spent_token_is_admitted(inner):
    source = (
        _source(inner)
        .replace(", introduces=!{relay}", "")
        .replace(
            """        let forwarded <- perform relay.ask(x)
        resume(forwarded)
""",
            """        let answer <- resume(x)
        return answer + 10.0
""",
        )
        .replace(
            """            return 2.0 * value
""",
            """            let forwarded <- perform relay.ask(2.0 * value)
            return forwarded
""",
        )
    )
    module = Compiler(parse(source)).qiec_module
    selected = discharge_module(module)
    assert not selected.obstacles and selected.rewrites
    # The one-shot clause resumes once. The outer copies each add ten on exit.
    for candidate in (module, selected.module):
        assert float(run_named(candidate, "run", (3.0,)).value) == 33.0


def test_omega_inside_an_older_clause_owns_only_its_delimited_capture():
    source = (
        _source()
        .replace(", introduces=!{relay}", "")
        .replace(
            """        let forwarded <- perform relay.ask(x)
        resume(forwarded)
""",
            """        let outside <- resume(x)
        handle relay with transport in
            let local <- perform relay.ask(outside)
            return local + 5.0
""",
        )
        .replace(
            """    handle relay with transport in
        handle inner with consume in
            let value <- perform inner.enter(x)
            return 2.0 * value
""",
            """    handle inner with consume in
        let value <- perform inner.enter(x)
        return 2.0 * value
""",
        )
    )
    module = Compiler(parse(source)).qiec_module
    selected = discharge_module(module)
    assert not selected.obstacles and selected.rewrites
    # The linear shot yields 6. The local shots return 6+5 and 7+5.
    for candidate in (module, selected.module):
        assert float(run_named(candidate, "run", (3.0,)).value) == 23.0


def test_retained_reference_obstacle_and_public_target_receipt_round_trip():
    # The first shot aborts through `cut` before it resumes, so the module
    # is linear; discharge still keeps the shared token on the reference.
    source = _ESCAPING
    parsed = parse(source)
    plan = Compiler(parsed).effect_plan("run")
    (stage,) = plan.stages
    assert stage.stage == "reference"
    obstacle = stage.obstacle
    assert obstacle is not None and obstacle.kind == "resumption-grade"
    record = EffectStageRecord(
        computation=stage.computation, stage=stage.stage, obstacle=obstacle.kind
    )
    assert loads(dumps(record)) == record

    receipt = plan.target_evidence("pyro")
    restored = loads(dumps(receipt))
    assert isinstance(restored, EffectTargetEvidence)
    assert restored.projection == "source"
    assert restored.stages[0].stage == "source-handler"
    emitted = transpile(parsed, target="pyro")
    assert restored.artifact_digest == sha256(emitted).hexdigest()
    independent = Compiler(parse(source)).effect_plan("run")
    assert independent.verify_target_evidence(restored) == receipt
    namespace = {}
    exec(emitted, namespace)
    expected = float(
        run_named(Compiler(parse(source)).qiec_module, "run", (3.0,)).value
    )
    assert expected == 18.0
    assert float(namespace["qiec_run"](3.0)) == expected
