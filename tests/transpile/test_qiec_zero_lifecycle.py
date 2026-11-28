"""Keep Python authored zero-grade resources live through their postlude."""

from textwrap import indent

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Evaluator,
    RuntimeAttachments,
    RuntimeClause,
    RuntimeHandler,
    TailResume,
    validate_module,
)
from quivers.transpile import transpile

_SOURCE = """\
effect Cut
    stop : Real -> Real
effect Audit
    mark : Unit -> Real
effect Resource
    touch : Real -> Real

instance cut : Cut
instance audit : Audit
instance resource : Resource
instance newer : Resource

handler tracked for Resource : Real -> Real [coverage=total, forwards=none, implementation=foreign]
    touch resumes 1

handler abort for Cut : Real -> Real [coverage=total, forwards=none, introduces=!{audit}, implementation=authored]
    stop(value : Real) resumes 0 =>
        perform audit.mark()

handler observer for Audit : Real -> Real [coverage=total, forwards=none, implementation=foreign]
    mark resumes 1

define sense() : Real !{} =
    handle audit with observer in
        handle cut with abort in
            handle resource with tracked in
                let ignored <- perform cut.stop(7.0)
                perform resource.touch(ignored)
"""
_FOREIGN_OBSERVER = """\
handler observer for Audit : Real -> Real [coverage=total, forwards=none, implementation=foreign]
    mark resumes 1
"""
_AUTHORED_OBSERVER = """\
handler observer for Audit : Real -> Real [coverage=total, forwards=none, implementation=authored]
    mark resumes GRADE =>
"""
_ABORT = _AUTHORED_OBSERVER.replace("GRADE", "0") + "        return 99.0\n"
_FORK = (
    _AUTHORED_OBSERVER.replace("GRADE", "omega")
    + """\
        let first <- resume(1.0)
        let second <- resume(2.0)
        return first + second
"""
)
_FORWARDED = _SOURCE.replace(
    "        perform audit.mark()",
    """\
        handle newer with tracked in
            let observed <- perform audit.mark()
            perform newer.touch(observed)""",
)


def _compile(source=_SOURCE, observer=_FOREIGN_OBSERVER):
    parsed = parse(source.replace(_FOREIGN_OBSERVER, observer))
    module = Compiler(parsed).qiec_module
    assert module is not None
    namespace = {}
    exec(transpile(parsed, target="pyro"), namespace)
    return module, namespace


def _events(module, *, emitted):
    records = []
    live = set()
    bindings = {} if emitted else RuntimeAttachments()
    signatures = {handler.name: handler for handler in module.handlers}

    def hooks(index):
        def enter():
            assert index not in live
            live.add(index)
            records.append((index, "enter"))

        def release(event):
            def close():
                assert index in live
                live.remove(index)
                records.append((index, event))

            return close

        return {
            "on_enter": enter,
            "on_exit": release("exit"),
            "on_drop": release("drop"),
        }

    def observer():
        active = 1 in live
        records.append(("observe", active))
        return 1.0 if active else -1.0

    tracked = signatures["tracked"]
    tracking_operation = tracked.clauses[0].operation
    previous = 0

    if emitted:

        def make():
            nonlocal previous
            previous += 1

            def fork(parent):
                records.append(("fork",))
                return make()

            return {
                "operations": {
                    str(tracking_operation): lambda request, resume, ctx: resume(
                        request["arguments"][0]
                    )
                },
                "duplicable_context": True,
                "fork_context": fork,
                **hooks(previous),
            }

        bindings[str(tracked.id)] = {**make(), "context_factory": make}
    else:

        def make():
            nonlocal previous
            previous += 1
            return RuntimeHandler(
                definition=tracked,
                clauses={
                    tracking_operation: RuntimeClause(
                        invoke=lambda request, resume, ctx: TailResume(
                            value=request.arguments[0]
                        ),
                        result_validator=lambda _: True,
                    )
                },
                **hooks(previous),
            )

        bindings.bind_handler(make().with_(context_factory=make))
    previous = 0

    audit = signatures["observer"]
    if audit.implementation == "foreign":
        operation = audit.clauses[0].operation
        if emitted:
            bindings[str(audit.id)] = {
                "operations": {
                    str(operation): lambda request, resume, ctx: resume(observer())
                }
            }
        else:
            bindings.bind_handler(
                RuntimeHandler(
                    definition=audit,
                    clauses={
                        operation: RuntimeClause(
                            invoke=lambda request, resume, ctx: TailResume(
                                value=observer()
                            ),
                            result_validator=lambda _: True,
                        )
                    },
                )
            )
    return bindings, records


def _native(module):
    bindings, events = _events(module, emitted=False)
    (entry,) = module.computations
    result = Evaluator(bindings, module=module).evaluate_validated(
        entry.body, validate_module(module)
    )
    return result, events


def _emitted(module, namespace):
    bindings, events = _events(module, emitted=True)
    return namespace["qiec_sense"](qiec_handlers=bindings), events


def test_grade_zero_completes_with_captured_observer_still_live():
    module, namespace = _compile()
    expected = 1, [(1, "enter"), ("observe", True), (1, "drop")]
    assert _native(module) == _emitted(module, namespace) == expected

    def early(computation, original, pending=None):
        namespace["_qvr_qiec_drop_request"](original, abandon_authored_zero=True)
        return computation

    namespace["_qvr_qiec_complete_zero"] = early
    assert _emitted(module, namespace) == (
        -1,
        [(1, "enter"), (1, "drop"), ("observe", False)],
    )


def test_enclosing_zero_abandons_the_independent_ownership_token():
    module, namespace = _compile(observer=_ABORT)
    assert (
        _native(module)
        == _emitted(module, namespace)
        == (
            99,
            [(1, "enter"), (1, "drop")],
        )
    )

    def hook_only(computation, original, pending=None):
        def complete(value):
            namespace["_qvr_qiec_drop_request"](original, abandon_authored_zero=True)
            return namespace["_qvr_qiec_pure"](value)

        return namespace["_qvr_qiec_bind"](computation, complete)

    namespace["_qvr_qiec_complete_zero"] = hook_only
    assert _emitted(module, namespace) == (99, [(1, "enter")])


def test_forwarding_preserves_cleanup_order_inside_a_suspended_clause():
    module, namespace = _compile(_FORWARDED, _ABORT)
    assert (
        _native(module)
        == _emitted(module, namespace)
        == (
            99,
            [(1, "enter"), (2, "enter"), (2, "drop"), (1, "drop")],
        )
    )


def test_omega_refuses_the_owned_token_before_any_capture_fork():
    module, namespace = _compile(_FORWARDED, _FORK)
    bindings, events = _events(module, emitted=True)
    validate_capture = namespace["_qvr_qiec_validate_capture"]

    def record_validation(*args):
        events.append(("snapshot",))
        return validate_capture(*args)

    namespace["_qvr_qiec_validate_capture"] = record_validation
    with pytest.raises(
        RuntimeError,
        match="pending authored grade-zero capture needs terminal ownership",
    ):
        namespace["qiec_sense"](qiec_handlers=bindings)
    assert events == [(1, "enter"), (2, "enter"), (2, "drop"), (1, "drop")]


def test_foreign_override_cannot_dispose_the_owned_authored_capture():
    observer = _FOREIGN_OBSERVER.replace("resumes 1", "resumes 0")
    module, namespace = _compile(observer=observer)
    bindings, events = _events(module, emitted=True)
    signature = next(item for item in module.handlers if item.name == "observer")
    operation = signature.clauses[0].operation

    def opaque_abort(request, resume, context):
        events.append(("foreign",))
        return 99.0

    bindings[str(signature.id)] = {"operations": {str(operation): opaque_abort}}
    with pytest.raises(
        RuntimeError,
        match="pending authored grade-zero capture needs terminal ownership",
    ):
        namespace["qiec_sense"](qiec_handlers=bindings)
    assert events == [(1, "enter"), (1, "drop")]


def test_foreign_resume_cannot_return_an_unsettled_authored_capture():
    source = _SOURCE.replace(
        "introduces=!{audit}", "introduces=!{audit, later}"
    ).replace(
        "        perform audit.mark()",
        "        let outcome <- perform audit.mark()\n        perform later.step(outcome)",
    )
    declarations, protected = source.split("    handle audit with observer in", 1)
    source = (
        """\
effect Later
    step : Real -> Real
instance later : Later
handler advance for Later : Real -> Real [coverage=total, implementation=foreign]
    step resumes 1

"""
        + declarations
        + "    handle later with advance in\n"
    )
    source += indent("    handle audit with observer in" + protected, "    ")
    module, namespace = _compile(source)
    bindings, events = _events(module, emitted=True)
    signatures = {handler.name: handler for handler in module.handlers}

    def mark(request, resume, context):
        events.append(("foreign before",))
        try:
            return resume(1.0)
        except RuntimeError:
            events.append(("foreign caught refusal",))
            return 8.0

    def later(request, resume, context):
        events.append(("outer operation",))
        return resume(request["arguments"][0])

    for name, operation in (("observer", mark), ("advance", later)):
        signature = signatures[name]
        bindings[str(signature.id)] = {
            "operations": {str(signature.clauses[0].operation): operation}
        }
    with pytest.raises(
        RuntimeError, match="foreign resume needs synchronous completion"
    ):
        namespace["qiec_sense"](qiec_handlers=bindings)
    assert events == [
        (1, "enter"),
        ("foreign before",),
        (1, "drop"),
        ("foreign caught refusal",),
    ]
