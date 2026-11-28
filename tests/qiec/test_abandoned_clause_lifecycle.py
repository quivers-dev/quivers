"""Check ownership of resources suspended inside authored handler clauses."""

from textwrap import indent

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Evaluator,
    Resumption,
    RuntimeAttachments,
    RuntimeClause,
    RuntimeHandler,
    validate_module,
)

_SOURCE = """\
effect Inner
    enter : Real -> Real
effect Relay
    ask : Real -> Real
effect Escape
    stop : Real -> Real
effect Resource
    opened : Real -> Real

instance inner : Inner
instance relay : Relay
instance escape : Escape
instance resource : Resource

handler consume for Inner : Real -> Real [coverage=total, forwards=none, introduces=!{relay, escape}, implementation=authored]
    return body =>
        return body * 2.0
    enter(x : Real) resumes 1 =>
        let reply <- perform relay.ask(x)
        if reply < 0.0 then
            let unreached <- perform escape.stop(reply)
            resume(unreached)
        else
            resume(reply)

handler transport for Relay : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return body =>
        return body + 1000.0
    ask(value : Real) resumes GRADE =>
OUTER

handler cut for Escape : Real -> Real [coverage=total, forwards=none, implementation=authored]
    stop(value : Real) resumes 0 =>
        return 10.0

handler tracked for Resource : Real -> Real [coverage=total, forwards=none, implementation=foreign]
    opened resumes 1

define solve(x : Real) : Real !{} =
    handle relay with transport in
        handle escape with cut in
            handle inner with consume in
                handle resource with tracked in
                    let value <- perform inner.enter(x)
                    let current <- perform resource.opened(value)
                    return current * 3.0
"""
_SUCCESS = "resume(2.0)"
_ABORT = "return 99.0"
_FORK = """\
let left <- resume(-1.0)
let right <- resume(2.0)
return left + right
"""


def _checked(grade, body, source=_SOURCE):
    authored = source.replace("GRADE", grade).replace("OUTER", indent(body, "        "))
    module = Compiler(parse(authored)).qiec_module
    assert module is not None
    return module


def _run(module, events, *, failing_drop=None, foreign=()):
    (definition,) = (item for item in module.handlers if item.name == "tracked")
    (clause,) = definition.clauses
    life_count = 0

    def resource():
        nonlocal life_count
        life_count += 1
        instance = life_count
        live = False

        def enter():
            nonlocal live
            assert not live
            live = True
            events.append((instance, "enter"))

        def close(reason):
            def finish():
                nonlocal live
                assert live
                live = False
                events.append((instance, reason))
                if reason == "drop" and instance == failing_drop:
                    raise RuntimeError(f"drop failed for resource {instance}")

            return finish

        def opened(request, resume, context):
            if not live:
                raise RuntimeError("operation observed a previously dropped resource")
            value = request.arguments[0]
            events.append((instance, "open", float(value)))
            return resume(value)

        return RuntimeHandler(
            definition=definition,
            clauses={
                clause.operation: RuntimeClause(
                    invoke=opened, result_validator=lambda _: True
                )
            },
            on_enter=enter,
            on_exit=close("exit"),
            on_drop=close("drop"),
        )

    attachments = RuntimeAttachments()
    attachments.bind_handler(resource().with_(context_factory=resource))
    for handler in foreign:
        attachments.bind_handler(handler)
    life_count = 0
    (entry,) = (item for item in module.computations if item.name == "solve")
    return Evaluator(attachments, module=module).evaluate_validated(
        entry.body, validate_module(module), {entry.parameters[0]: 4.0}
    )


@pytest.mark.parametrize(
    ("grade", "body", "expected", "wanted"),
    (
        ("1", _SUCCESS, 1012, [(1, "enter"), (1, "open", 2.0), (1, "exit")]),
        ("0", _ABORT, 99, [(1, "enter"), (1, "drop")]),
        ("omega", _FORK, 2022, [(1, "enter"), (1, "open", 2.0), (1, "exit")]),
    ),
)
def test_abandonment_releases_only_the_terminal_owner(grade, body, expected, wanted):
    # Resume with 2 and the protected arithmetic contributes 2 * 3 * 2.
    # The first omega shot takes Escape's 10. Both shots add the relay's 1000.
    events = []
    assert _run(_checked(grade, body), events) == expected
    assert events == wanted


def test_omitted_and_eager_copied_cleanup_are_distinct_mutations(monkeypatch):
    terminal = _checked("0", _ABORT)
    copied = _checked("omega", _FORK)
    events = []
    with monkeypatch.context() as patch:
        patch.setattr(
            Resumption, "_take_abandoned_capture", lambda self, owner=None: ()
        )
        assert _run(terminal, events) == 99
        assert events == [(1, "enter")]

    events.clear()
    take = Resumption._take_abandoned_capture

    def forget_alias(token, owner=None):
        token._sharing_owner = owner
        return take(token, owner)

    monkeypatch.setattr(Resumption, "_take_abandoned_capture", forget_alias)
    with pytest.raises(RuntimeError, match="observed a previously dropped resource"):
        _run(copied, events)
    assert events == [(1, "enter"), (1, "drop")]


def test_terminal_drop_is_inner_first_and_finishes_after_a_callback_error():
    source = _SOURCE.replace(
        "instance resource : Resource",
        "instance resource : Resource\ninstance reserve : Resource",
    ).replace(
        "                    let value <- perform inner.enter(x)\n"
        "                    let current <- perform resource.opened(value)\n"
        "                    return current * 3.0",
        "                    handle reserve with tracked in\n"
        "                        let value <- perform inner.enter(x)\n"
        "                        let current <- perform reserve.opened(value)\n"
        "                        let observed <- perform resource.opened(current)\n"
        "                        return observed * 3.0",
    )
    events = []
    with pytest.raises(RuntimeError, match="drop failed for resource 2"):
        _run(_checked("0", _ABORT, source), events, failing_drop=2)
    assert events == [(1, "enter"), (2, "enter"), (2, "drop"), (1, "drop")]


def test_owned_cleanup_follows_two_suspended_clause_captures():
    source = (
        _SOURCE.replace(
            "effect Escape", "effect Middle\n    cross : Real -> Real\n\neffect Escape"
        )
        .replace(
            "instance escape : Escape",
            "instance middle : Middle\ninstance escape : Escape",
        )
        .replace("introduces=!{relay, escape}", "introduces=!{middle, escape}")
        .replace(
            "let reply <- perform relay.ask(x)", "let reply <- perform middle.cross(x)"
        )
        .replace(
            "handler cut for Escape",
            """\
handler bridge for Middle : Real -> Real [coverage=total, forwards=none, introduces=!{relay}, implementation=authored]
    cross(value : Real) resumes 1 =>
        let choice <- perform relay.ask(value)
        resume(choice)

handler cut for Escape""",
        )
    )
    declarations, body = source.split("        handle escape with cut in", 1)
    source = declarations + "        handle middle with bridge in\n"
    source += indent("        handle escape with cut in" + body, "    ")
    events = []
    assert _run(_checked("0", _ABORT, source), events) == 99
    assert events == [(1, "enter"), (1, "drop")]
