"""Retire captures only when the single native multi-shot owner returns."""

from textwrap import indent

import pytest

from quivers.qiec import (
    EvaluationError,
    Forward,
    Resumption,
    RuntimeClause,
    RuntimeHandler,
    TailResume,
)
from tests.qiec.test_abandoned_clause_lifecycle import _FORK, _SOURCE, _checked, _run

_BOTH_DROP = """\
let left <- resume(-1.0)
let right <- resume(-2.0)
return left + right
"""
_ONE_USE = """\
let first <- resume(-1.0)
let second <- resume(2.0)
let third <- resume(-2.0)
return first + second + third
"""
_NESTED = (
    _SOURCE.replace(
        "effect Escape", "effect OtherFork\n    another : Real -> Real\n\neffect Escape"
    )
    .replace(
        "instance escape : Escape",
        "instance other : OtherFork\ninstance escape : Escape",
    )
    .replace("introduces=!{relay, escape}", "introduces=!{relay, other, escape}")
    .replace(
        "            let unreached <- perform escape.stop(reply)\n            resume(unreached)",
        """\
            let decision <- perform other.another(reply)
            if decision < 0.0 then
                let unreached <- perform escape.stop(decision)
                resume(unreached)
            else
                resume(decision)""",
    )
    .replace(
        "handler cut for Escape",
        """\
handler twice_more for OtherFork : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return body =>
        return body + 100.0
    another(value : Real) resumes omega =>
        let left <- resume(-3.0)
        let right <- resume(-4.0)
        return left + right

handler cut for Escape""",
    )
)
_ESCAPE_INSTALLATION = "        handle escape with cut in"
_RELAY_INSTALLATION = "    handle relay with transport in"


def _inside(source, installation, wrapper):
    declarations, protected = source.split(installation, 1)
    return declarations + wrapper + indent(installation + protected, "    ")


def _foreign(module, name, callback):
    (definition,) = (item for item in module.handlers if item.name == name)
    (clause,) = definition.clauses
    return RuntimeHandler(
        definition=definition,
        clauses={
            clause.operation: RuntimeClause(
                invoke=callback, result_validator=lambda _: True
            )
        },
        duplicable_context=True,
    )


def test_terminal_owner_reclaims_after_both_shots_abandon():
    # Each shot answers Escape with 10 and then applies the owner's +1000 return map.
    events = []
    assert _run(_checked("omega", _BOTH_DROP), events) == 2020
    assert events == [(1, "enter"), (1, "drop")]


def test_shot_consumption_precludes_an_extra_terminal_drop():
    events = []
    assert _run(_checked("omega", _ONE_USE), events) == 3032
    assert events == [(1, "enter"), (1, "open", 2.0), (1, "exit")]


def test_owner_postlude_precedes_terminal_reclamation():
    source = _inside(
        _SOURCE, _RELAY_INSTALLATION, "    handle audit with record in\n"
    ).replace(
        "handler transport for Relay : Real -> Real [coverage=total, forwards=none, implementation=authored]",
        "handler transport for Relay : Real -> Real [coverage=total, forwards=none, introduces=!{audit}, implementation=authored]",
    )
    source = (
        """\
effect Audit
    stamp : Unit -> Unit
instance audit : Audit
handler record for Audit : Real -> Real [coverage=total, implementation=foreign]
    stamp resumes 1

"""
        + source
    )
    body = _BOTH_DROP.replace(
        "return left + right", "perform audit.stamp()\nreturn left + right"
    )
    module = _checked("omega", body, source)
    events = []

    def stamp(request, resume, context):
        events.append((0, "postlude"))
        return TailResume(value=None)

    assert _run(module, events, foreign=(_foreign(module, "record", stamp),)) == 2020
    assert events == [(1, "enter"), (0, "postlude"), (1, "drop")]


def test_competing_owner_cannot_close_a_later_owners_live_resource(monkeypatch):
    source = _inside(
        _NESTED, _ESCAPE_INSTALLATION, "        handle other with twice_more in\n"
    )
    module = _checked("omega", _FORK, source)
    events = []
    # The inner fork returns 2 * (10 + 100), then the outer return adds 1000.
    # The outer second shot returns 2 * 3 * 2 + 100 + 1000.
    assert _run(module, events) == 2332
    assert events == [(1, "enter"), (1, "open", 2.0), (1, "exit")]

    take = Resumption._take_abandoned_capture

    def pretend_to_own(token, owner=None):
        if owner is not None:
            token._sharing_owner = owner
        return take(token, owner)

    events.clear()
    monkeypatch.setattr(Resumption, "_take_abandoned_capture", pretend_to_own)
    with pytest.raises(RuntimeError, match="observed a previously dropped resource"):
        _run(module, events)
    assert events == [(1, "enter"), (1, "drop")]


def test_failed_outer_clause_does_not_reach_the_terminal_return_boundary():
    body = "let abandoned <- resume(-1.0)\nreturn 1.0 / 0.0"
    events = []
    with pytest.raises(EvaluationError, match="div_real divides by zero"):
        _run(_checked("omega", body), events)
    assert events == [(1, "enter")]


def test_temporary_foreign_seed_prevents_a_unique_owner_claim():
    source = _inside(
        _SOURCE, _ESCAPE_INSTALLATION, "        handle relay with passthrough in\n"
    ).replace(
        "handler cut for Escape",
        """\
handler passthrough for Relay : Real -> Real [coverage=partial, implementation=foreign]
    ask resumes omega

handler cut for Escape""",
    )
    module = _checked("omega", _BOTH_DROP, source)
    forwarded = []

    def relay(request, resume, context):
        forwarded.append(float(request.arguments[0]))
        return Forward()

    events = []
    assert (
        _run(module, events, foreign=(_foreign(module, "passthrough", relay),)) == 2020
    )
    assert forwarded == [4.0]
    assert events == [(1, "enter")]


def test_foreign_resume_delimiter_prevents_a_terminal_owner_claim():
    source = _inside(
        _SOURCE,
        _RELAY_INSTALLATION,
        "    handle host with bridge_host in\n        perform host.enter()\n",
    )
    source = (
        """\
effect Host
    enter : Unit -> Unit
instance host : Host
handler bridge_host for Host : Real -> Real [coverage=total, implementation=foreign]
    enter resumes 1

"""
        + source
    )
    module = _checked("omega", _BOTH_DROP, source)
    hosting = []

    def run_shot(request, resume, context):
        hosting.append("enter")
        result = resume(None)
        hosting.append("exit")
        return result

    events = []
    assert (
        _run(module, events, foreign=(_foreign(module, "bridge_host", run_shot),))
        == 2020
    )
    assert hosting == ["enter", "exit"]
    assert events == [(1, "enter")]
