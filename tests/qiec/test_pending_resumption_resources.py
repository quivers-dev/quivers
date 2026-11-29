"""Check live resources in pending binds without crossing the handler's boundary."""

from math import log

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ExecutionFailure,
    RuntimeConfiguration,
    discharge_module,
    run_named,
)
from quivers.qiec.canonical import sampleable_type
from quivers.qiec.evaluator import Evaluator, RuntimeConstructor
from quivers.qiec.identifiers import AttachmentId
from quivers.qiec.module import validate_module
from quivers.qiec.structured_sampleables import FiniteSampleable
from quivers.qiec.types import TypeApplication


_SOURCE = """
family Meaning : Type
    constructor word : Meaning
    constructor other : Meaning

effect Fan
    choose : Real -> Real

instance fan : Fan

handler twice for Fan : Real -> Real [coverage=total, forwards=none, implementation=authored]
    choose(v : Real) resumes omega =>
        let first <- resume(v)
        let second <- resume(v + 1.0)
        return first + second

handler once for Fan : Real -> Real [coverage=total, forwards=none, implementation=authored]
    choose(v : Real) resumes 1 =>
        resume(v)

handler carried for Fan : Real -> Real with (law : Sampleable[Meaning]) [coverage=total, forwards=none, implementation=authored]
    choose(v : Real) resumes omega =>
        let first <- resume(v)
        let second <- resume(v + 1.0)
        return first + second

define helper() : Real !{fan} =
    perform fan.choose(0.0)

define nested() : Real !{fan} =
    let chosen <- helper()
    return chosen

define hidden(law : Sampleable[Meaning]) : Real !{} =
    handle fan with twice in
        let choice <- nested()
        let term = construct word() as Meaning
        return choice + weight_value(log_prob(law, term))

define repeated(first : Sampleable[Meaning], second : Sampleable[Meaning]) : Real !{} =
    let first_value <- hidden(first)
    let second_value <- hidden(second)
    return first_value + second_value

define direct(law : Sampleable[Meaning]) : Real !{} =
    handle fan with twice in
        let choice <- perform fan.choose(0.0)
        let term = construct word() as Meaning
        return choice + weight_value(log_prob(law, term))

define installed(law : Sampleable[Meaning]) : Real !{} =
    handle fan with carried(law) in
        nested()

define only_choice() : Real !{} =
    handle fan with twice in
        nested()

define outside(law : Sampleable[Meaning]) : Real !{} =
    let total <- only_choice()
    let term = construct word() as Meaning
    return total + weight_value(log_prob(law, term))

define unused(law : Sampleable[Meaning]) : Real !{} =
    handle fan with twice in
        let choice <- nested()
        return choice + 8.0

define unreachable(law : Sampleable[Meaning]) : Real !{} =
    handle fan with twice in
        let choice <- nested()
        if false then
            let term = construct word() as Meaning
            return choice + weight_value(log_prob(law, term))
        else
            return choice + 8.0

define single(law : Sampleable[Meaning]) : Real !{} =
    handle fan with once in
        let choice <- nested()
        let term = construct word() as Meaning
        return choice + weight_value(log_prob(law, term))
"""


@pytest.fixture
def _model():
    module = Compiler(
        parse(_SOURCE), module_name="pending_resumption_resource"
    ).qiec_module
    family = next(item for item in module.families if item.name == "Meaning")
    element = TypeApplication(constructor=family.type_constructor, arguments=())
    values = tuple(
        RuntimeConstructor(
            constructor=ctor, static_arguments=(), fields=(), result_type=element
        )
        for ctor in family.constructors
    )
    law = FiniteSampleable(
        element=element,
        values=values,
        log_weights=torch.zeros(2, dtype=torch.float64),
        registry=validate_module(module),
    )
    return module, law


@pytest.mark.parametrize(
    ("name", "definition", "message"),
    [
        ("direct", "local 'law'", "nonduplicable local 'law'"),
        ("hidden", "local 'law' in a pending bind", "nonduplicable local 'law'"),
        (
            "installed",
            "parameter 'law' of handler 'carried'",
            "nonduplicable parameter 'law'",
        ),
    ],
)
def test_live_nonduplicable_value_is_refused_before_either_shot(
    _model, name, definition, message
):
    module, law = _model
    selected = discharge_module(module)
    obstacle = selected.obstacle(name)
    assert obstacle is not None and obstacle.kind == "resumption-grade"
    assert "copy permission" in obstacle.reason
    assert definition in obstacle.reason
    original = next(item for item in module.computations if item.name == name)
    retained = next(item for item in selected.module.computations if item.name == name)
    assert retained is original

    events = []
    with pytest.raises(ExecutionFailure, match=message):
        run_named(selected.module, name, (law,), observer=events.append)
    assert sum(event.event == "operation.requested" for event in events) == 1
    assert all(event.event != "resumption.invoked" for event in events)


@pytest.mark.parametrize(
    ("name", "expected", "shots"),
    [
        ("unused", 17.0, (("omega", 0), ("omega", 1))),
        ("unreachable", 17.0, (("omega", 0), ("omega", 1))),
        ("outside", 1 - log(2), (("omega", 0), ("omega", 1))),
        ("single", -log(2), (("1", 0),)),
    ],
)
def test_unused_outer_and_single_shot_resources_are_admitted(
    _model, name, expected, shots
):
    module, law = _model
    selected = discharge_module(module)
    assert selected.obstacle(name) is None
    assert float(run_named(selected.module, name, (law,)).value) == pytest.approx(
        expected
    )
    result = run_named(module, name, (law,))
    assert float(result.value) == pytest.approx(expected)
    assert (
        tuple(
            (event.detail["grade"], event.detail["shot"])
            for event in result.trace
            if event.event == "resumption.invoked"
        )
        == shots
    )


def _runtime_allow_copy(law):
    class DuplicableLaw:
        name = "approved-law"

        def attach(self, owner, attachments):
            attachments.bind_value(
                AttachmentId.derive(owner.module, self.name),
                law,
                sampleable_type(law.element),
                duplicable=True,
            )

        def validator_for(self, type_):
            return None

    return RuntimeConfiguration(providers=(DuplicableLaw(),))


@pytest.mark.parametrize(
    ("name", "expected"),
    [("direct", 1 - 2 * log(2)), ("hidden", 1 - 2 * log(2)), ("installed", 1.0)],
)
def test_resource_with_a_copy_contract_keeps_both_independent_shots(
    _model, name, expected
):
    module, law = _model
    runtime = _runtime_allow_copy(law)
    selected = discharge_module(module)
    assert selected.obstacle(name) is not None
    result = run_named(selected.module, name, (law,), runtime=runtime)
    assert float(result.value) == pytest.approx(expected)
    assert [
        event.detail["shot"]
        for event in result.trace
        if event.event == "resumption.invoked"
    ] == [0, 1]


def test_repeated_suffix_rechecks_its_live_copy_permission(_model, monkeypatch):
    module, opaque = _model
    approved = FiniteSampleable(
        element=opaque.element,
        values=opaque.values,
        log_weights=opaque.log_weights.clone(),
        registry=opaque.registry,
    )
    visited = []
    walk = Evaluator._pending_bind_reads

    def count_walk(suffix):
        visited.append(id(suffix))
        return walk(suffix)

    monkeypatch.setattr(Evaluator, "_pending_bind_reads", staticmethod(count_walk))
    events = []
    with pytest.raises(ExecutionFailure, match="nonduplicable local 'law'"):
        run_named(
            module,
            "repeated",
            (approved, opaque),
            runtime=_runtime_allow_copy(approved),
            observer=events.append,
        )

    assert visited
    assert len(visited) == len(set(visited))
    assert sum(event.event == "operation.requested" for event in events) == 2
    assert [
        event.detail["shot"] for event in events if event.event == "resumption.invoked"
    ] == [0, 1]
