"""Native finite use of one isolated authored resumption token."""

import json

import pytest

from tests.qiec._encoding_digest import encoding_digest
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    HandlerClauseDef,
    OperationId,
    ExecutionFailure,
    QiecModule,
    ResumptionGrade,
    ResumptionInterval,
    RuntimeAttachments,
    RuntimeClause,
    RuntimeConfiguration,
    RuntimeHandler,
    SerializationError,
    discharge_module,
    dumps,
    loads,
    run_named,
)
from quivers.qiec.evaluator import Resumption
from quivers.transpile import UnsupportedConstruct
from quivers.transpile.qiec_ir import (
    analyze_qiec_capabilities,
    outcome_target_scope,
    project_for_target,
)


_SOURCE = """\
effect Branch
    ask : Bool -> Bool

instance branch : Branch

handler bounded for Branch : (Bool * Bool) -> (Bool * Bool) [coverage=total]
    ask(extra : Bool) resumes omega =>
        let first <- resume(false)
        if extra then
            resume(true)
        else
            return first

define example(extra : Bool, flag : Bool) : Bool * Bool !{} =
    handle branch with bounded in
        let observed <- perform branch.ask(extra)
        return (observed, flag)

define alias(extra : Bool, flag : Bool) : Bool * Bool !{} =
    example(extra, flag)

define plain(flag : Bool) : Bool !{} =
    return flag
"""


def _original(source=_SOURCE):
    return Compiler(parse(source), module_name="finite_interval").qiec_module


def _bounded(source=_SOURCE, minimum=1, maximum=2):
    module = _original(source)
    handler = next(item for item in module.handlers if item.name == "bounded")
    (clause,) = handler.clauses
    bounded = clause.with_(grade=ResumptionInterval(minimum=minimum, maximum=maximum))
    return module.with_(
        handlers=tuple(
            item.with_(clauses=(bounded,)) if item.id == handler.id else item
            for item in module.handlers
        )
    )


def _shots(trace):
    return tuple(
        event.detail["shot"] for event in trace if event.event == "resumption.invoked"
    )


def _retirement(trace):
    return sum(event.event == "clause.answered" for event in trace)


@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("flag", [False, True])
def test_interval_roundtrip_retires_after_the_exact_ordered_shots(extra, flag):
    module = _bounded()
    wire = dumps(module)
    restored = loads(wire)
    assert isinstance(restored, QiecModule)
    assert dumps(restored) == wire
    result = run_named(restored, "alias", (extra, flag))
    # The first suffix answers (False, flag). Only the extra branch
    # evaluates the second suffix, which answers (True, flag).
    assert result.value == (extra, flag)
    assert _shots(result.trace) == ((0, 1) if extra else (0,))
    assert _retirement(result.trace) == 1
    assert {
        event.detail["grade"]
        for event in result.trace
        if event.event == "resumption.invoked"
    } == {"[1,2]"}


def test_outer_multishot_calls_create_distinct_owned_interval_tokens():
    source = (
        _SOURCE
        + """
effect Relay
    trigger : Bool -> Bool

instance relay : Relay

handler twice for Relay : (Bool * Bool) -> (Bool * Bool) [coverage=total]
    trigger(flag : Bool) resumes omega =>
        let first <- resume(false)
        resume(true)

define outer(flag : Bool) : Bool * Bool !{} =
    handle relay with twice in
        let extra <- perform relay.trigger(flag)
        alias(extra, flag)
"""
    )
    result = run_named(_bounded(source), "outer", (True,))
    assert result.value == (True, True)
    shots = tuple(
        (event.detail["grade"], event.detail["shot"])
        for event in result.trace
        if event.event == "resumption.invoked"
    )
    assert shots == (
        ("omega", 0),
        ("[1,2]", 0),
        ("omega", 1),
        ("[1,2]", 0),
        ("[1,2]", 1),
    )
    assert _retirement(result.trace) == 3


def test_zero_lower_bound_allows_retirement_without_a_shot():
    source = _SOURCE.replace(
        """        let first <- resume(false)
        if extra then
            resume(true)
        else
            return first""",
        """        if extra then
            let first <- resume(false)
            resume(true)
        else
            return (false, false)""",
    )
    module = _bounded(source, minimum=0)
    zero = run_named(module, "example", (False, True))
    two = run_named(module, "example", (True, True))
    assert zero.value == (False, False)
    assert _shots(zero.trace) == ()
    assert _retirement(zero.trace) == 1
    assert two.value == (True, True)
    assert _shots(two.trace) == (0, 1)


@pytest.mark.parametrize(
    ("source", "minimum", "message"),
    [
        (_SOURCE, 2, "lexical use"),
        (
            _SOURCE.replace(
                "            resume(true)",
                "            let x <- resume(false)\n            resume(true)",
            ),
            1,
            "lexical use",
        ),
        (
            _SOURCE.replace("return (observed, flag)", "package(observed, flag)")
            + "\ndefine package(a : Bool, b : Bool) : Bool * Bool !{} =\n    return (a, b)\n",
            1,
            "transparent control, found Call",
        ),
        (
            _SOURCE.replace(
                "        return (observed, flag)",
                "        let second <- perform branch.ask(observed)\n        return (second, flag)",
            ),
            1,
            "transparent control, found Perform",
        ),
        (
            _SOURCE.replace(
                "    handle branch with bounded in\n"
                "        let observed <- perform branch.ask(extra)\n"
                "        return (observed, flag)",
                "    if flag then\n"
                "        handle branch with bounded in\n"
                "            let observed <- perform branch.ask(extra)\n"
                "            return (observed, flag)\n"
                "    else\n"
                "        return (false, false)",
            ),
            1,
            "isolated named installation with one request",
        ),
        (
            _SOURCE.replace(
                "    ask(extra : Bool) resumes omega =>",
                "    return value =>\n        return value\n    ask(extra : Bool) resumes omega =>",
            ),
            1,
            "single-operation handler with identity return",
        ),
    ],
)
def test_static_guard_refuses_unproved_lower_upper_or_isolation(
    source, minimum, message
):
    with pytest.raises(ExecutionFailure, match=message):
        run_named(_bounded(source, minimum), "example", (False, True))


def test_immutable_domain_rejects_otherwise_valid_named_installer():
    source = _SOURCE.replace(
        "define example(extra : Bool, flag : Bool)",
        "define example(extra : Bool, flag : Bool, ignored : Int)",
    )
    source = source.replace("    example(extra, flag)", "    example(extra, flag, 1)")
    assert run_named(_original(source), "alias", (True, True)).value == (True, True)
    with pytest.raises(ExecutionFailure, match="needs immutable finite values"):
        run_named(_bounded(source), "alias", (True, True))


def test_another_handler_clause_cannot_install_bounded_token():
    source = (
        _SOURCE
        + """
effect Relay
    trigger : Bool -> Bool

instance relay : Relay

handler cross for Relay : (Bool * Bool) -> (Bool * Bool) [coverage=total]
    trigger(flag : Bool) resumes omega =>
        handle branch with bounded in
            let observed <- perform branch.ask(flag)
            return (observed, flag)

define outer(flag : Bool) : Bool * Bool !{} =
    handle relay with cross in
        let observed <- perform relay.trigger(flag)
        return (observed, flag)
"""
    )
    assert run_named(_original(source), "outer", (True,)).value == (True, True)
    with pytest.raises(
        ExecutionFailure, match="cannot be installed inside a handler clause"
    ):
        run_named(_bounded(source), "outer", (True,))


def test_upper_guard_precedes_trace_publication_and_fork(monkeypatch):
    events = []
    forks = []
    fork = Resumption._fork_owned
    begin = Resumption._begin_shot

    def record_fork(self, stack):
        forks.append(len(stack))
        return fork(self, stack)

    def insert_third(self, value, arguments):
        accepted = begin(self, value, arguments)
        if accepted[1] == (1,):
            begin(self, value, arguments)
        return accepted

    monkeypatch.setattr(Resumption, "_fork_owned", record_fork)
    monkeypatch.setattr(Resumption, "_begin_shot", insert_third)
    with pytest.raises(ExecutionFailure, match="exceeds its upper bound"):
        run_named(_bounded(), "example", (True, False), observer=events.append)
    assert _shots(events) == (0, 1)
    assert forks == [2, 2, 2]  # Initial owned seed and exactly two copies.
    assert _retirement(events) == 0


def test_lower_guard_runs_at_the_unique_retiring_clause(monkeypatch):
    events = []
    checks = []
    begin = Resumption._begin_shot
    completion = Resumption._check_completed

    def omit_debit(self, value, arguments):
        accepted = begin(self, value, arguments)
        self._calls = 0
        return accepted

    def record_completion(self):
        checks.append(self._calls)
        completion(self)

    monkeypatch.setattr(Resumption, "_begin_shot", omit_debit)
    monkeypatch.setattr(Resumption, "_check_completed", record_completion)
    with pytest.raises(ExecutionFailure, match="misses its lower bound"):
        run_named(_bounded(), "example", (False, True), observer=events.append)
    assert _shots(events) == (0,)
    assert checks == [0]
    assert _retirement(events) == 0


def test_a_provider_cannot_attach_to_the_isolated_handler():
    touched = []

    class Override:
        name = "interval-override"

        def attach(self, owner, attachments: RuntimeAttachments):
            (definition,) = owner.handlers
            (clause,) = definition.clauses

            def invoke(*_):
                touched.append("clause")
                return (False, False)

            attachments.bind_handler(
                RuntimeHandler(
                    definition=definition,
                    clauses={
                        clause.operation: RuntimeClause(
                            invoke=invoke, result_validator=lambda _: True
                        )
                    },
                    on_enter=lambda: touched.append("enter"),
                )
            )

        def validator_for(self, _):
            return None

    with pytest.raises(ExecutionFailure, match="cannot use a foreign attachment"):
        run_named(
            _bounded(),
            "example",
            (False, True),
            runtime=RuntimeConfiguration(providers=(Override(),)),
        )
    assert touched == []


@pytest.mark.parametrize(
    ("grade", "frozen"),
    [
        (
            ResumptionGrade.ZERO,
            "fc099b455e11f5319d438bad0a5be5bdcd74f00d109ccd6c041d59f5032389ce",
        ),
        (
            ResumptionGrade.AFFINE,
            "3f58073e2022e3cde3786d13714ab2c5e3d6bbea3727be94038b9479f6a28011",
        ),
        (
            ResumptionGrade.LINEAR,
            "ac0d89a8bdc58909882b649ae71c5bc8cfcd0366f2d4f65f5710c77a840ac218",
        ),
        (
            ResumptionGrade.UNRESTRICTED,
            "10f9267152b98d22c663cbc8175aa9b2e00a07cd5509d225b576b2e1db6bf9ce",
        ),
    ],
)
def test_wire_retains_exact_legacy_grade_record(grade, frozen):
    # Canonical signatures recorded before the interval wire extension.
    clause = HandlerClauseDef(
        operation=OperationId.derive("frozen-interval-wire"), grade=grade
    )
    encoded = dumps(clause)
    assert encoding_digest(clause) == frozen
    decoded = loads(encoded)
    assert isinstance(decoded, HandlerClauseDef)
    assert decoded.grade is grade
    assert dumps(decoded) == encoded


def test_wire_refuses_malformed_interval():
    (bounded_handler,) = _bounded().handlers
    (bounded_clause,) = bounded_handler.clauses
    encoded = dumps(bounded_clause)
    for field, value in (("minimum", True), ("minimum", -1), ("maximum", 0)):
        payload = json.loads(encoded)
        cell = next(
            item for item in payload["root"]["fields"] if item["name"] == "grade"
        )["value"]
        next(item for item in cell["fields"] if item["name"] == field)["value"] = value
        with pytest.raises(SerializationError):
            loads(json.dumps(payload))


def test_valid_wire_endpoints_do_not_certify_the_clause_usage():
    # A forged lower endpoint is a valid interval record. Module checking
    # must still prove the actual clause can meet it.
    forged = loads(dumps(_bounded(minimum=2)))
    assert isinstance(forged, QiecModule)
    with pytest.raises(ExecutionFailure, match=r"lexical use \[1,2\]"):
        run_named(forged, "example", (False, True))


def test_target_refusal_is_bound_to_the_installation_and_its_callers():
    module = _bounded()
    discharged = discharge_module(module)
    assert discharged.obstacle("example").kind == "resumption-grade"
    diagnostics = analyze_qiec_capabilities(module, "pyro")
    assert {item.kind for item in diagnostics} == {
        "qiec:capability:resumption-interval:example",
        "qiec:capability:resumption-interval:alias",
    }
    assert {item.computation: item.origin.line for item in diagnostics} == {
        "example": _SOURCE.splitlines().index(
            "        let observed <- perform branch.ask(extra)"
        )
        + 1,
        "alias": _SOURCE.splitlines().index("    example(extra, flag)") + 1,
    }
    with pytest.raises(UnsupportedConstruct, match="resumption-interval"):
        project_for_target(module, discharged, "pyro")

    # A standalone module treats each exported definition as a root.
    # Removing the two affected declarations leaves the unused handler.
    selected = module.with_(
        computations=tuple(item for item in module.computations if item.name == "plain")
    )
    assert not outcome_target_scope(selected).handlers
    assert analyze_qiec_capabilities(selected, "pyro") == ()
    assert bool(run_named(selected, "plain", (True,)).value)


def test_selected_program_can_omit_another_programs_interval():
    source = (
        _SOURCE
        + """
object Start : FinSet 1
object Result : FinSet 1

program interval : Start -> Bool * Bool
    let out <- alias(true, false)
    return out

program ordinary : Start -> Real 1
    let x <- sample Normal(loc=0.0, scale=1.0)
    return x

export interval
export ordinary
"""
    )
    module = _bounded(source)
    selected = outcome_target_scope(module, "ordinary")
    assert {item.name for item in selected.entries} == {"ordinary"}
    assert not selected.handlers
    assert analyze_qiec_capabilities(selected, "pyro") == ()
    project_for_target(selected, discharge_module(selected), "pyro")

    reached = outcome_target_scope(module, "interval")
    assert [item.kind for item in analyze_qiec_capabilities(reached, "pyro")] == [
        "qiec:capability:resumption-interval:interval"
    ]
