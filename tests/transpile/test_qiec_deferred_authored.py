"""Exercise emitted grade checks at actual authored clause completion."""

import json
import subprocess
from textwrap import indent

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Evaluator,
    ResumptionUsageError,
    RuntimeAttachments,
    RuntimeClause,
    RuntimeHandler,
    validate_module,
)
from quivers.transpile import transpile
from tests.transpile._tools import require_scheme, require_tool

_SOURCE = """\
effect Inner
    enter : Real -> Real

effect Relay
    ask : Real -> Real

instance inner : Inner
instance relay : Relay

handler consume for Inner : Real -> Real [coverage=total, forwards=none, introduces=!{relay}, implementation=authored]
    return value =>
        return value * 2.0
    enter(x : Real) resumes 1 =>
        let first <- perform relay.ask(x)
        let second <- perform relay.ask(first + 1.0)
        let resumed <- resume(second + 3.0)
        return 2.0 * resumed

handler transport for Relay : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value + 1000.0
    ask(value : Real) resumes GRADE =>
OUTER

define run(x : Real) : Real !{} =
    handle relay with transport in
        handle inner with consume in
            let value <- perform inner.enter(x)
            return value * 3.0
"""
_RELAY = "resume(value + 2.0)"
_ABORT = "return 99.0"
_FORK = """\
let left <- resume(value + 2.0)
let right <- resume(value + 3.0)
return left + right
"""
_ADDRESSED = """\
effect Select
    choose : Real -> Real
effect Probe
    see : Real -> Real

instance choice : Select
instance probe : Probe

handler choose for Select : Real -> Real [coverage=total, implementation=authored]
    choose(value : Real) resumes GRADE =>
OUTER

handler observer for Probe : Real -> Real [coverage=total, implementation=foreign]
    see resumes 1

define run(x : Real) : Real !{} =
    handle probe with observer in
        handle choice with choose in
            let selected <- perform choice.choose(x)
            perform probe.see(selected)
"""
_RESOURCE_DECLARATIONS = """\
effect Resource
    opened : Real -> Real

instance resource : Resource

handler tracked for Resource : Real -> Real [coverage=total, forwards=none, implementation=foreign]
    opened resumes 1

"""
_WITH_RESOURCE = _SOURCE.replace(
    "instance inner : Inner", _RESOURCE_DECLARATIONS + "instance inner : Inner"
).replace(
    "            let value <- perform inner.enter(x)\n            return value * 3.0",
    """\
            handle resource with tracked in
                let value <- perform inner.enter(x)
                let current <- perform resource.opened(value)
                return current * 3.0""",
)


def _checked(grade, outer, source=_SOURCE):
    parsed = parse(
        source.replace("GRADE", grade).replace("OUTER", indent(outer, "        "))
    )
    module = Compiler(parsed).qiec_module
    assert module is not None
    namespace = {}
    exec(transpile(parsed, target="pyro"), namespace)
    return module, namespace


def _native(module, attachments=None, trace_hook=None, argument=4.0):
    (entry,) = (item for item in module.computations if item.name == "run")
    return Evaluator(
        attachments, module=module, trace_hook=trace_hook
    ).evaluate_validated(
        entry.body, validate_module(module), {entry.parameters[0]: argument}
    )


def _handler(module, name):
    return next(item for item in module.handlers if item.name == name)


def _watch_relay(module, namespace):
    signature = _handler(module, "transport")
    authored = namespace["_qvr_qiec_authored"][str(signature.id)]
    callback = authored["operations"][str(signature.clauses[0].operation)]
    invoke = callback["invoke"]
    received = []

    def relay(request, resume, context):
        received.append((request["address"][0], request["arguments"][0]))
        return invoke(request, resume, context)

    callback["invoke"] = relay
    return received


@pytest.mark.parametrize(
    ("grade", "clause", "expected", "questions"),
    (("1", _RELAY, 1144, [4, 7]), ("0", _ABORT, 99, [4])),
)
def test_normal_completion_and_distinct_outer_abort(grade, clause, expected, questions):
    module, namespace = _checked(grade, clause)
    received = _watch_relay(module, namespace)
    operation = str(_handler(module, "transport").clauses[0].operation)
    native_sites = []

    def observe(event, detail):
        if event == "operation.requested" and detail["operation"] == operation:
            native_sites.append(detail["address"][0])

    assert _native(module, trace_hook=observe) == expected
    assert namespace["qiec_run"](4.0) == expected
    # Ask(4) returns 6, then Ask(7) returns 9. Using the resulting 12
    # gives 2 * (3 * 12) at inner return, then the clause doubles it.
    # Only normal outer return adds 1000. An outer abort asks only once.
    assert [question for _, question in received] == questions
    assert [site for site, _ in received] == native_sites
    assert len({site for site, _ in received}) == len(questions)


def test_outer_multishot_keeps_one_inner_linear_token():
    module, namespace = _checked("omega", _FORK)
    with pytest.raises(ResumptionUsageError, match="invoked more than once"):
        _native(module)
    with pytest.raises(RuntimeError, match="resumption exceeds grade 1"):
        namespace["qiec_run"](4.0)


def test_forwarded_prefix_keeps_the_native_directional_action():
    module, namespace = _checked("1", _RELAY)
    for route in (lambda x: _native(module, argument=x), namespace["qiec_run"]):
        argument = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
        answer = route(argument)
        (gradient,) = torch.autograd.grad(answer, argument)
        assert (answer.item(), gradient.item()) == (1144, 12)


def test_omitted_resumption_fails_at_completion_but_a_foreign_override_stays_eager():
    module, namespace = _checked("1", _RELAY)
    received = _watch_relay(module, namespace)
    consume = _handler(module, "consume")
    identity = str(consume.id)
    operation = str(consume.clauses[0].operation)
    callback = namespace["_qvr_qiec_authored"][identity]["operations"][operation]
    invoke = callback["invoke"]

    def omitted(request, resume, context):
        return invoke(request, lambda value, state: value, context)

    callback["invoke"] = omitted
    with pytest.raises(RuntimeError, match="linear clause must resume exactly once"):
        namespace["qiec_run"](4.0)
    assert [question for _, question in received] == [4, 7]
    received.clear()
    with pytest.raises(RuntimeError, match="linear clause must resume exactly once"):
        namespace["qiec_run"](
            4.0, qiec_handlers={identity: {"operations": {operation: invoke}}}
        )
    assert received == []


def _resource(module, events):
    definition = _handler(module, "tracked")
    (clause,) = definition.clauses

    def open_(request, resume, context):
        events.append("operation")
        return resume(request.arguments[0])

    attachments = RuntimeAttachments()
    attachments.bind_handler(
        RuntimeHandler(
            definition=definition,
            clauses={
                clause.operation: RuntimeClause(
                    invoke=open_, result_validator=lambda _: True
                )
            },
            on_enter=lambda: events.append("enter"),
            on_exit=lambda: events.append("exit"),
            on_drop=lambda: events.append("drop"),
        )
    )

    def emitted_open(request, resume, context):
        events.append("operation")
        return resume(request["arguments"][0])

    emitted = {
        str(definition.id): {
            "operations": {str(clause.operation): emitted_open},
            "on_enter": lambda: events.append("enter"),
            "on_exit": lambda: events.append("exit"),
            "on_drop": lambda: events.append("drop"),
        }
    }
    return attachments, emitted


def test_forwarding_with_owned_observer_refuses_before_forwarding():
    module, namespace = _checked("0", _ABORT, _WITH_RESOURCE)
    received = _watch_relay(module, namespace)
    events = []
    _, emitted = _resource(module, events)
    with pytest.raises(RuntimeError, match="captures an owned observer lifecycle"):
        namespace["qiec_run"](4.0, qiec_handlers=emitted)
    assert received == []
    assert events == ["enter", "drop"]


def test_outer_observer_remains_live_after_the_inner_clause_is_abandoned():
    source = _RESOURCE_DECLARATIONS + _SOURCE.replace(
        "define run(", "define relay_run("
    )
    source += """
define run(x : Real) : Real !{} =
    handle resource with tracked in
        let answer <- relay_run(x)
        perform resource.opened(answer)
"""
    module, namespace = _checked("0", _ABORT, source)
    events = []
    native, emitted = _resource(module, events)
    assert _native(module, native) == 99
    assert events == ["enter", "operation", "exit"]
    events.clear()
    assert namespace["qiec_run"](4.0, qiec_handlers=emitted) == 99
    assert events == ["enter", "operation", "exit"]


def test_closed_deferred_prefix_can_resume_with_owned_observer():
    source = (
        _WITH_RESOURCE.replace(
            "    enter(x : Real) resumes 1 =>\n        let first <- perform relay.ask(x)\n"
            "        let second <- perform relay.ask(first + 1.0)",
            "    enter(x : Real) resumes 1 =>\n        let first <- increase(x)\n"
            "        let second <- increase(first + 1.0)",
        )
        + "\ndefine increase(x : Real) : Real !{} =\n    return x + 2.0\n"
    )
    module, namespace = _checked("1", _RELAY, source)
    events = []
    native, emitted = _resource(module, events)
    assert _native(module, native) == 1144
    assert events == ["enter", "operation", "exit"]
    events.clear()
    assert namespace["qiec_run"](4.0, qiec_handlers=emitted) == 1144
    assert events == ["enter", "operation", "exit"]


@pytest.mark.parametrize(
    ("grade", "clause", "answers"),
    (("1", _RELAY, [1144, 1156]), ("0", _ABORT, [99, 99])),
)
def test_webppl_checks_authored_resumptions_when_the_clause_completes(
    tmp_path, grade, clause, answers
):
    from tests.transpile._webppl import run_webppl

    module, _ = _checked(grade, clause)
    assert [_native(module, argument=argument) for argument in (4.0, 5.0)] == answers
    source = _SOURCE.replace("GRADE", grade).replace(
        "OUTER", indent(clause, "        ")
    )
    script = tmp_path / "authored-completion.wppl"
    script.write_bytes(
        transpile(parse(source), target="webppl")
        + b"\ndisplay(JSON.stringify([qiec_run(4), qiec_run(5)]));\n"
    )
    assert json.loads(run_webppl(script).stdout) == answers


def test_webppl_multishot_outer_clause_cannot_duplicate_the_linear_token(tmp_path):
    from tests.transpile._webppl import run_webppl

    module, _ = _checked("omega", _FORK)
    with pytest.raises(ResumptionUsageError, match="invoked more than once"):
        _native(module)
    source = _SOURCE.replace("GRADE", "omega").replace(
        "OUTER", indent(_FORK, "        ")
    )
    script = tmp_path / "authored-duplicate.wppl"
    script.write_bytes(
        transpile(parse(source), target="webppl") + b"\ndisplay(qiec_run(4));\n"
    )
    completed = run_webppl(script, check=False)
    assert completed.returncode != 0
    assert "QIEC resumption exceeds grade 1" in completed.stdout + completed.stderr


def test_webppl_refuses_to_defer_a_live_owned_lifecycle(tmp_path):
    from tests.transpile._webppl import run_webppl

    module, _ = _checked("0", _ABORT, _WITH_RESOURCE)
    tracked = _handler(module, "tracked")
    (clause,) = tracked.clauses
    source = _WITH_RESOURCE.replace("GRADE", "0").replace(
        "OUTER", indent(_ABORT, "        ")
    )
    script = tmp_path / "authored-owned-resource.wppl"
    script.write_bytes(
        transpile(parse(source), target="webppl")
        + (
            "\nvar resourceOperations = _.zipObject("
            f"[{json.dumps(str(clause.operation))}], [function(request, resume) {{ "
            'display("resource operation"); return resume(request["arguments"][0]); }]);\n'
            "var resourceHandler = { operations: resourceOperations, "
            'on_enter: function() { display("resource enter"); }, '
            'on_drop: function() { display("resource drop"); } };\n'
            f"var handlers = _.zipObject([{json.dumps(str(tracked.id))}], "
            "[resourceHandler]);\n"
            "display(qiec_run(4, null, {}, handlers, {}));\n"
        ).encode()
    )
    completed = run_webppl(script, check=False)
    assert completed.returncode != 0
    assert "QIEC deferred linear clause captures an owned observer lifecycle" in (
        completed.stdout + completed.stderr
    )
    assert completed.stdout.splitlines()[:2] == ["resource enter", "resource drop"]
    assert "\nresource operation\n" not in completed.stdout


_ADDRESS_CASES = (
    ("aff", "resume(value)", 4, ((),)),
    ("1", "resume(value)", 4, ((),)),
    ("omega", _FORK, 13, ((0,), (1,))),
)


def _addressed_observer(grade, clause, value, shots):
    source = _ADDRESSED.replace("GRADE", grade).replace(
        "OUTER", indent(clause, "        ")
    )
    parsed = parse(source)
    module = Compiler(parsed).qiec_module
    assert module is not None
    observer = _handler(module, "observer")
    (operation,) = observer.clauses
    native = []

    def observe(request, resume, _context):
        assert not request.address[1]
        native.append((str(request.address[0]), tuple(request.resumption_path)))
        return resume(request.arguments[0])

    attachments = RuntimeAttachments()
    attachments.bind_handler(
        RuntimeHandler(
            definition=observer,
            clauses={
                operation.operation: RuntimeClause(
                    invoke=observe, result_validator=lambda _: True
                )
            },
            duplicable_context=True,
        )
    )
    assert _native(module, attachments) == value
    assert tuple(shot for _, shot in native) == shots
    assert len({site for site, _ in native}) == 1
    return parsed, str(observer.id), str(operation.operation), native


@pytest.mark.parametrize(("grade", "clause", "value", "shots"), _ADDRESS_CASES)
def test_webppl_matches_native_resumption_ordinals(
    tmp_path, grade, clause, value, shots
):
    from tests.transpile._webppl import run_webppl

    parsed, handler_id, operation_id, native = _addressed_observer(
        grade, clause, value, shots
    )

    script = tmp_path / "resumption-addresses.wppl"
    script.write_bytes(
        transpile(parsed, target="webppl")
        + (
            "\nglobalStore.addresses = [];\n"
            "var observe = function(request, resume) { "
            "globalStore.addresses = globalStore.addresses.concat([request.address]); "
            'return resume(request["arguments"][0]); };\n'
            f"var operations = _.zipObject([{json.dumps(operation_id)}], "
            "[observe]);\n"
            "var observer = { operations: operations, duplicable_context: true };\n"
            f"var handlers = _.zipObject([{json.dumps(handler_id)}], [observer]);\n"
            "var answer = qiec_run(4, null, {}, handlers, {});\n"
            "display(JSON.stringify([answer, globalStore.addresses]));\n"
        ).encode()
    )
    actual, addresses = json.loads(run_webppl(script).stdout)
    assert actual == value
    assert [(address[0], tuple(address[2])) for address in addresses] == native


@pytest.mark.parametrize(("grade", "clause", "value", "shots"), _ADDRESS_CASES)
def test_church_matches_native_resumption_ordinals(
    tmp_path, grade, clause, value, shots
):
    parsed, handler_id, operation_id, native = _addressed_observer(
        grade, clause, value, shots
    )
    expected = " ".join(
        f"({json.dumps(site)} () ({' '.join(map(str, path))}))" for site, path in native
    )
    script = tmp_path / "resumption-addresses.scm"
    script.write_bytes(
        transpile(parsed, target="church")
        + f"""
(define observed '())
(define (observe request resume context)
  (set! observed (cons (_qvr-qiec-get request "address") observed))
  (resume (car (_qvr-qiec-get request "arguments"))))
(define handlers
  (list (cons {json.dumps(handler_id)}
              (list (cons "operations" (list (cons {json.dumps(operation_id)} observe)))
                    (cons "duplicable_context" #t)))))
(define result (qiec_run 4 #f '() handlers '()))
(unless (equal? (reverse observed) '({expected}))
  (error 'qiec "unexpected residual addresses" (reverse observed)))
(write result)
(newline)
""".encode()
    )
    completed = subprocess.run(
        [require_scheme(), "--script", str(script)], capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr
    assert float(completed.stdout) == value


@pytest.mark.parametrize(("target", "macro"), (("turing", "model"), ("gen", "gen")))
@pytest.mark.parametrize(("grade", "clause", "value", "shots"), _ADDRESS_CASES)
def test_julia_targets_match_native_resumption_ordinals(
    tmp_path, target, macro, grade, clause, value, shots
):
    parsed, handler_id, operation_id, native = _addressed_observer(
        grade, clause, value, shots
    )
    emitted = transpile(parsed, target=target).decode()
    # The no-op host macro applies only to the unused empty model declaration.
    assert emitted.startswith(f"@{macro} function model()\nend\n")
    assert emitted.count(f"@{macro}") == 1
    expected = ", ".join(
        f"Any[{json.dumps(site)}, Any[], Any[{', '.join(map(str, path))}]]"
        for site, path in native
    )
    script = tmp_path / "resumption-addresses.jl"
    script.write_text(
        f"macro {macro}(definition)\n    esc(definition)\nend\n"
        + emitted
        + f"""
observed = Any[]
function observe(request, resume, context)
    push!(observed, request["address"])
    return resume(first(request["arguments"]))
end
handlers = Dict({json.dumps(handler_id)} => Dict(
    "operations" => Dict({json.dumps(operation_id)} => observe),
    "duplicable_context" => true))
result = qiec_run(4; qiec_handlers=handlers)
@assert observed == Any[{expected}] observed
println(result)
"""
    )
    completed = subprocess.run(
        [require_tool("julia"), "--startup-file=no", str(script)],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert float(completed.stdout) == value
