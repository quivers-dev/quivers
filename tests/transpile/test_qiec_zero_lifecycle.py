"""Keep authored zero-grade resources live through their postlude."""

import json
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
from tests.transpile.test_qiec_deferred_authored import _run_plain_target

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


def _foreign_chain_source():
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
    return source


def test_foreign_resume_cannot_return_an_unsettled_authored_capture():
    module, namespace = _compile(_foreign_chain_source())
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


def _zero_clause_ids(module, name):
    handler = next(item for item in module.handlers if item.name == name)
    (clause,) = handler.clauses
    return json.dumps(str(handler.id)), json.dumps(str(clause.operation))


def _zero_observer_scheme(module, case):
    tracked, touch = _zero_clause_ids(module, "tracked")
    audit, mark = _zero_clause_ids(module, "observer")
    script = f"""
(define live '())
(define serial 0)
(define (record event value) (display event) (display " ") (display value) (newline))
(define (make-tracked)
  (set! serial (+ serial 1))
  (let ((owner serial))
    (define (release event)
      (unless (memv owner live) (error 'probe "duplicate release" owner))
      (set! live (remv owner live))
      (record event owner))
    (list
      (cons "operations" (list (cons {touch} (lambda (request resume context)
        (unless (memv owner live) (error 'probe "released resource touched" owner))
        (record "touch" owner)
        (resume (car (_qvr-qiec-get request "arguments")))))))
      (cons "duplicable_context" #t)
      (cons "fork_context" (lambda (seed) (display "fork") (newline) (make-tracked)))
      (cons "on_enter" (lambda () (set! live (cons owner live)) (record "enter" owner)))
      (cons "on_exit" (lambda () (release "exit")))
      (cons "on_drop" (lambda () (release "drop"))))))
(define prototype (_qvr-qiec-set (make-tracked) "context_factory" make-tracked))
(set! serial 0)
(define handlers (list (cons {tracked} prototype)))
"""
    if case in {"normal", "early"}:
        invoke = """(let ((active (memv 1 live)))
    (record "observe" (if active "true" "false"))
    (resume (if active 1 -1)))"""
    elif case == "foreign-zero":
        invoke = '(display "foreign invoked") (newline) 99'
    elif case == "foreign-chain":
        invoke = """(display "foreign before") (newline)
  (guard (err (else (display "foreign caught") (newline) 8))
    (let ((result (resume 1)))
      (display "foreign after") (newline) result))"""
        later, advance = _zero_clause_ids(module, "advance")
        script += f"""
(define (later request resume context)
  (display "later invoked") (newline)
  (resume (car (_qvr-qiec-get request "arguments"))))
(set! handlers (cons (cons {later} (list (cons "operations" (list (cons {advance} later))))) handlers))
"""
    else:
        invoke = None
    if invoke is not None:
        script += f"""
(define (observe request resume context) {invoke})
(set! handlers (cons (cons {audit} (list (cons "operations" (list (cons {mark} observe))))) handlers))
"""
    if case == "early":
        script += """
(set! _qvr-qiec-complete-zero
  (lambda (computation original . rest) (_qvr-qiec-drop-request original #t) computation))
"""
    elif case == "completion-only":
        script += """
(set! _qvr-qiec-complete-zero
  (lambda (computation original . rest)
    (_qvr-qiec-bind computation
      (lambda (value) (_qvr-qiec-drop-request original #t) (_qvr-qiec-pure value)))))
"""
    return script + "\n(record \"answer\" (qiec_sense #f '() handlers '()))\n"


def _zero_observer_julia(module, case):
    tracked, touch = _zero_clause_ids(module, "tracked")
    audit, mark = _zero_clause_ids(module, "observer")
    script = f"""
live = Set{{Int}}()
serial = Ref(0)
function make_tracked()
    serial[] += 1
    owner = serial[]
    function release(event)
        @assert owner in live "duplicate release"
        delete!(live, owner)
        println(event, " ", owner)
    end
    Dict{{String,Any}}(
        "operations" => Dict({touch} => ((request, resume, context) -> begin
            @assert owner in live "released resource touched"
            println("touch ", owner)
            resume(first(request["arguments"]))
        end)),
        "duplicable_context" => true,
        "fork_context" => (_ -> begin println("fork"); make_tracked() end),
        "on_enter" => (() -> begin push!(live, owner); println("enter ", owner) end),
        "on_exit" => (() -> release("exit")),
        "on_drop" => (() -> release("drop")))
end
prototype = make_tracked()
prototype["context_factory"] = make_tracked
serial[] = 0
handlers = Dict{{String,Any}}({tracked} => prototype)
"""
    if case in {"normal", "early"}:
        invoke = """active = 1 in live
    println("observe ", active)
    resume(active ? 1 : -1)"""
    elif case == "foreign-zero":
        invoke = 'println("foreign invoked")\n    99'
    elif case == "foreign-chain":
        invoke = """println("foreign before")
    try
        result = resume(1)
        println("foreign after")
        result
    catch
        println("foreign caught")
        8
    end"""
        later, advance = _zero_clause_ids(module, "advance")
        script += f"""
function later(request, resume, context)
    println("later invoked")
    resume(first(request["arguments"]))
end
handlers[{later}] = Dict("operations" => Dict({advance} => later))
"""
    else:
        invoke = None
    if invoke is not None:
        script += f"""
function observe(request, resume, context)
    {invoke}
end
handlers[{audit}] = Dict("operations" => Dict({mark} => observe))
"""
    if case == "early":
        script += """
function _qvr_qiec_complete_zero(comp, original, pending=nothing)
    _qvr_qiec_drop_request(original; abandon_authored_zero=true)
    comp
end
"""
    elif case == "completion-only":
        script += """
function _qvr_qiec_complete_zero(comp, original, pending=nothing)
    _qvr_qiec_bind(comp, value -> begin
        _qvr_qiec_drop_request(original; abandon_authored_zero=true)
        _qvr_qiec_pure(value)
    end)
end
"""
    return script + '\nprintln("answer ", qiec_sense(qiec_handlers=handlers))\n'


def _zero_observer_webppl(module, case):
    tracked, touch = _zero_clause_ids(module, "tracked")
    audit, mark = _zero_clause_ids(module, "observer")
    script = f"""
globalStore.live = [];
globalStore.serial = 0;
var makeTracked = function() {{
  var owner = globalStore.serial + 1;
  globalStore.serial = owner;
  var release = function(event) {{
    if (!_.includes(globalStore.live, owner)) {{ error("duplicate release"); }}
    globalStore.live = _.without(globalStore.live, owner);
    display(event + " " + owner);
  }};
  var touch = function(request, resume, context) {{
    if (!_.includes(globalStore.live, owner)) {{ error("released resource touched"); }}
    display("touch " + owner);
    return resume(request["arguments"][0]);
  }};
  return {{
    operations: _.zipObject([{touch}], [touch]),
    duplicable_context: true,
    fork_context: function(seed) {{ display("fork"); return makeTracked(); }},
    on_enter: function() {{
      globalStore.live = globalStore.live.concat([owner]);
      display("enter " + owner);
    }},
    on_exit: function() {{ return release("exit"); }},
    on_drop: function() {{ return release("drop"); }}
  }};
}};
var prototype = Object.assign({{}}, makeTracked(), {{context_factory: makeTracked}});
globalStore.serial = 0;
var resources = _.zipObject([{tracked}], [prototype]);
"""
    if case in {"normal", "early"}:
        invoke = """var active = _.includes(globalStore.live, 1);
  display("observe " + active);
  return resume(active ? 1 : -1);"""
    elif case == "foreign-zero":
        invoke = 'display("foreign invoked"); return 99;'
    elif case == "foreign-chain":
        invoke = """if (!_.includes(globalStore.live, 1)) { error("early resource release"); }
  display("foreign before");
  var result = resume(1);
  display("foreign after");
  return result;"""
    else:
        invoke = None
    if invoke is not None:
        script += f"""
var observe = function(request, resume, context) {{ {invoke} }};
var observed = Object.assign({{}}, resources,
  _.zipObject([{audit}], [{{operations: _.zipObject([{mark}], [observe])}}]));
"""
    else:
        script += "var observed = resources;\n"
    if case == "foreign-chain":
        later, advance = _zero_clause_ids(module, "advance")
        script += f"""
var advance = function(request, resume, context) {{
  display("later invoked");
  return resume(request["arguments"][0]);
}};
var handlers = Object.assign({{}}, observed,
  _.zipObject([{later}], [{{operations: _.zipObject([{advance}], [advance])}}]));
"""
    else:
        script += "var handlers = observed;\n"
    return script + '\ndisplay("answer " + qiec_sense(null, {}, handlers, {}));\n'


def _run_zero_webppl(tmp_path, parsed, module, case):
    from tests.transpile._webppl import run_webppl

    emitted = transpile(parsed, target="webppl").decode()
    if case in {"early", "completion-only"}:
        anchor = "var _qvr_qiec_complete_zero = function(comp, original, pending) {"
        start = emitted.index(anchor)
        end = emitted.index("var _qvr_qiec_finalize", start)
        replacement = {
            "early": "_qvr_qiec_drop_request(original, true); return comp;",
            "completion-only": """return _qvr_qiec_bind(comp, function(value) {
              _qvr_qiec_drop_request(original, true);
              return _qvr_qiec_pure(value);
            });""",
        }[case]
        emitted = emitted[:start] + anchor + replacement + "};\n" + emitted[end:]
    path = tmp_path / "zero-grade.wppl"
    path.write_text(emitted + _zero_observer_webppl(module, case), encoding="utf8")
    return run_webppl(path, check=False)


@pytest.mark.parametrize("target", ("church", "gen", "turing", "webppl"))
@pytest.mark.parametrize(
    ("case", "expected", "events"),
    (
        ("normal", 1, ["enter 1", "observe true", "drop 1"]),
        ("abort", 99, ["enter 1", "drop 1"]),
        ("ordered", 99, ["enter 1", "enter 2", "drop 2", "drop 1"]),
        ("early", -1, ["enter 1", "drop 1", "observe false"]),
        ("completion-only", 99, ["enter 1", "enter 2", "drop 2"]),
        ("fork", None, ["enter 1", "enter 2", "drop 2", "drop 1"]),
        ("affine", None, ["enter 1", "drop 1"]),
        ("foreign-zero", None, ["enter 1", "drop 1"]),
        (
            "foreign-chain",
            None,
            ["enter 1", "foreign before", "drop 1", "foreign caught"],
        ),
    ),
)
def test_plain_targets_preserve_exclusive_zero_grade_lifecycles(
    tmp_path, target, case, expected, events
):
    source = _FORWARDED if case in {"ordered", "fork", "completion-only"} else _SOURCE
    if case == "foreign-chain":
        source = _foreign_chain_source()
    observer = {
        "abort": _ABORT,
        "ordered": _ABORT,
        "completion-only": _ABORT,
        "fork": _FORK,
        "affine": _AUTHORED_OBSERVER.replace("GRADE", "aff") + "        resume(1.0)\n",
        "foreign-zero": _FOREIGN_OBSERVER.replace("resumes 1", "resumes 0"),
    }.get(case, _FOREIGN_OBSERVER)
    parsed = parse(source.replace(_FOREIGN_OBSERVER, observer))
    module = Compiler(parsed).qiec_module
    assert module is not None
    if case in {"normal", "abort", "ordered"}:
        answer, native_events = _native(module)
        assert answer == expected
        assert [
            f"{first} {str(second).lower()}"
            if first == "observe"
            else f"{second} {first}"
            for first, second in native_events
        ] == events
    if target == "webppl":
        completed = _run_zero_webppl(tmp_path, parsed, module, case)
        # WebPPL's CLI prints runtime errors after the observed output and a blank line.
        lines = completed.stdout.split("\n\n", 1)[0].splitlines()
        if case == "foreign-chain":
            # The source-language compiler has no catch construct.
            events = ["enter 1", "foreign before", "drop 1"]
    else:
        tail = (
            _zero_observer_scheme(module, case)
            if target == "church"
            else _zero_observer_julia(module, case)
        )
        completed = _run_plain_target(tmp_path, target, parsed, tail)
        lines = completed.stdout.splitlines()
    if expected is None:
        assert completed.returncode != 0
        diagnosis = (
            "foreign resume needs synchronous completion"
            if case == "foreign-chain"
            else "pending authored grade-zero capture needs terminal ownership"
        )
        assert diagnosis in completed.stdout + completed.stderr
        assert lines == events
    else:
        assert completed.returncode == 0, completed.stderr
        assert lines[:-1] == events
        action, result = lines[-1].split()
        assert action == "answer" and float(result) == expected


def test_webppl_terminal_cleanup_uses_ordered_stack_and_releases_capture(tmp_path):
    from tests.transpile._webppl import run_webppl

    source = _SOURCE.replace(_FOREIGN_OBSERVER, _ABORT)
    path = tmp_path / "deep-terminal.wppl"
    path.write_text(
        transpile(parse(source), target="webppl").decode()
        + """
globalStore.drops = [];
var ordinary = function(number) {
  return _qvr_qiec_lifecycle_enter({on_drop: function() {
    globalStore.drops = globalStore.drops.concat([number]);
  }});
};
var token = function(entries) {
  return _qvr_qiec_cell({pending_zero: {lifecycles: entries}, finalized: false});
};
var nest = function(remaining, inner) {
  return remaining === 0 ? inner : nest(remaining - 1, token([inner]));
};
var bottom = token([ordinary(1)]);
var root = nest(8192, bottom);
_qvr_qiec_drop_request({lifecycles: [root]});
var before = globalStore.drops;
var request = {lifecycles: [root, ordinary(2), root, ordinary(3)]};
_qvr_qiec_drop_request(request, true);
_qvr_qiec_drop_request(request, true);
display(JSON.stringify([before, globalStore.drops,
  _qvr_qiec_cell_get(root).pending_zero, _qvr_qiec_cell_get(bottom).pending_zero]));
""",
        encoding="utf8",
    )
    assert json.loads(run_webppl(path).stdout) == [[], [1, 2, 3], None, None]
