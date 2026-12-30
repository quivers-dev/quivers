"""Check live resources in pending binds without crossing the handler's boundary."""

from math import log

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    REAL,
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
        let term = (word() : Meaning)
        return choice + weight_value(log_prob(law, term))

define repeated(first : Sampleable[Meaning], second : Sampleable[Meaning]) : Real !{} =
    let first_value <- hidden(first)
    let second_value <- hidden(second)
    return first_value + second_value

define direct(law : Sampleable[Meaning]) : Real !{} =
    handle fan with twice in
        let choice <- perform fan.choose(0.0)
        let term = (word() : Meaning)
        return choice + weight_value(log_prob(law, term))

define installed(law : Sampleable[Meaning]) : Real !{} =
    handle fan with carried(law) in
        nested()

define only_choice() : Real !{} =
    handle fan with twice in
        nested()

define outside(law : Sampleable[Meaning]) : Real !{} =
    let total <- only_choice()
    let term = (word() : Meaning)
    return total + weight_value(log_prob(law, term))

define unused(law : Sampleable[Meaning]) : Real !{} =
    handle fan with twice in
        let choice <- nested()
        return choice + 8.0

define unreachable(law : Sampleable[Meaning]) : Real !{} =
    handle fan with twice in
        let choice <- nested()
        if false then
            let term = (word() : Meaning)
            return choice + weight_value(log_prob(law, term))
        else
            return choice + 8.0

define single(law : Sampleable[Meaning]) : Real !{} =
    handle fan with once in
        let choice <- nested()
        let term = (word() : Meaning)
        return choice + weight_value(log_prob(law, term))

family ProductTag[A : Type] : Type
    constructor marker : ProductTag[A]

handler carried_product for Fan : Real -> Real with (bundle : (Real * Sampleable[Meaning])) [coverage=total]
    choose(v : Real) resumes omega =>
        let first <- resume(v)
        let second <- resume(v + 1.0)
        return first + second

define product_hidden(bundle : (Real * Sampleable[Meaning])) : Real !{} =
    handle fan with twice in
        let choice <- nested()
        let term = (word() : Meaning)
        return choice + weight_value(log_prob(bundle[1], term))

define product_direct(bundle : (Real * Sampleable[Meaning])) : Real !{} =
    handle fan with twice in
        let choice <- perform fan.choose(0.0)
        let term = (word() : Meaning)
        return choice + weight_value(log_prob(bundle[1], term))

define product_installed(law : Sampleable[Meaning]) : Real !{} =
    handle fan with carried_product((7.0, law)) in
        nested()

define product_nested(law : Sampleable[Meaning]) : Real !{} =
    let pair = (true, law)
    let bundle = (7.0, pair)
    handle fan with twice in
        let choice <- nested()
        return choice + bundle[0]

define product_borrowed(bundle : (Real * Sampleable[Meaning])) : Real !{} =
    let total <- only_choice()
    let term = (word() : Meaning)
    return total + weight_value(log_prob(bundle[1], term))

define product_dead(bundle : (Real * Sampleable[Meaning])) : Real !{} =
    handle fan with twice in
        let choice <- nested()
        if false then
            let term = (word() : Meaning)
            return choice + weight_value(log_prob(bundle[1], term))
        else
            return choice + 8.0

define product_unused(bundle : (Real * Sampleable[Meaning])) : Real !{} =
    handle fan with twice in
        let choice <- nested()
        return choice + 8.0

define product_single(bundle : (Real * Sampleable[Meaning])) : Real !{} =
    handle fan with once in
        let choice <- nested()
        let term = (word() : Meaning)
        return choice + weight_value(log_prob(bundle[1], term))

define product_plain(bundle : (Real * Bool)) : Real !{} =
    handle fan with twice in
        let choice <- nested()
        return choice + bundle[0]

define product_phantom() : Real !{} =
    let label = (marker[Sampleable[Real]]() : ProductTag[Sampleable[Real]])
    handle fan with twice in
        let choice <- nested()
        let kept = label
        return choice + 8.0
family Box : Type
    constructor packed : Sampleable[Meaning] -> Box
    constructor empty_box : Box

family Parcel[A : Type] : Type
    constructor wrap_parcel : A -> Parcel[A]
    constructor relay_parcel : Parcel[A] -> Parcel[A]

define read_box(box : Box) : Real !{} =
    case box motive => Real
        packed(law) =>
            let word_value = (word() : Meaning)
            return weight_value(log_prob(law, word_value))
        empty_box =>
            return 7.0

define boxed_constructed(law : Sampleable[Meaning]) : Real !{} =
    let box = (packed(law) : Box)
    handle fan with twice in
        let choice <- nested()
        let score <- read_box(box)
        return choice + score

define boxed_argument(box : Box) : Real !{} =
    handle fan with twice in
        let choice <- nested()
        let score <- read_box(box)
        return choice + score

define boxed_empty() : Real !{} =
    let box = (empty_box() : Box)
    handle fan with twice in
        let choice <- nested()
        let score <- read_box(box)
        return choice + score

define parcel_argument(parcel : Parcel[Sampleable[Meaning]]) : Real !{} =
    handle fan with twice in
        let choice <- nested()
        let keep = parcel
        return choice + 8.0

define parcel_plain(parcel : Parcel[Real]) : Real !{} =
    handle fan with twice in
        let choice <- nested()
        let keep = parcel
        return choice + 8.0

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


@pytest.fixture
def _copy_allowed(_model):
    _, law = _model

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
    _model, _copy_allowed, name, expected
):
    module, law = _model
    selected = discharge_module(module)
    assert selected.obstacle(name) is not None
    result = run_named(selected.module, name, (law,), runtime=_copy_allowed)
    assert float(result.value) == pytest.approx(expected)
    assert [
        event.detail["shot"]
        for event in result.trace
        if event.event == "resumption.invoked"
    ] == [0, 1]


def test_a_closure_checks_only_the_bindings_it_uses(_model, _copy_allowed):
    # Additional closures trigger first-order translation. Keep the fixture
    # module unchanged for the identity checks on its retained computations.
    _, law = _model
    module = Compiler(
        parse(
            _SOURCE
            + """
define capture(f : Real -> Real !{}) : Real !{} =
    handle fan with twice in
        let x <- nested()
        f(x)

define through(law : Sampleable[Meaning]) : Real !{} =
    capture(x -> x + weight_value(log_prob(law, word())))

define independent(law : Sampleable[Meaning]) : Real !{} =
    capture(x -> x + 4.0)
"""
        ),
        module_name="pending_resumption_resource",
    ).qiec_module
    events = []
    with pytest.raises(
        ExecutionFailure,
        match="nonduplicable local 'f' in a pending bind closing over local 'law'",
    ):
        run_named(module, "through", (law,), observer=events.append)
    assert not any(event.event == "resumption.invoked" for event in events)
    allowed = run_named(module, "through", (law,), runtime=_copy_allowed)
    assert float(allowed.value) == pytest.approx(1 - 2 * log(2))
    assert float(run_named(module, "independent", (law,)).value) == 9


def test_repeated_suffix_rechecks_its_live_copy_permission(
    _model, _copy_allowed, monkeypatch
):
    module, approved = _model
    opaque = FiniteSampleable(
        element=approved.element,
        values=approved.values,
        log_weights=approved.log_weights.clone(),
        registry=approved.registry,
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
            runtime=_copy_allowed,
            observer=events.append,
        )

    assert visited
    assert len(visited) == len(set(visited))
    assert sum(event.event == "operation.requested" for event in events) == 2
    assert [
        event.detail["shot"] for event in events if event.event == "resumption.invoked"
    ] == [0, 1]


@pytest.mark.parametrize(
    ("name", "argument_is_product", "capture", "expected"),
    [
        ("product_direct", True, "local 'bundle'", 1 - 2 * log(2)),
        ("product_hidden", True, "local 'bundle' in a pending bind", 1 - 2 * log(2)),
        (
            "product_installed",
            False,
            "parameter 'bundle' of handler 'carried_product'",
            1.0,
        ),
        ("product_nested", False, "local 'bundle' in a pending bind", 15.0),
    ],
)
def test_captured_products_preserve_leaf_copy_permission(
    _model, _copy_allowed, name, argument_is_product, capture, expected
):
    module, law = _model
    arguments = ((7.0, law),) if argument_is_product else (law,)
    selected = discharge_module(module)
    obstacle = selected.obstacle(name)
    assert obstacle is not None and obstacle.kind == "resumption-grade"
    assert f"runtime copy permission for captured {capture}" in obstacle.reason
    original = next(item for item in module.computations if item.name == name)
    retained = next(item for item in selected.module.computations if item.name == name)
    assert retained is original

    for owner in (module, selected.module):
        events = []
        with pytest.raises(ExecutionFailure, match="captures nonduplicable"):
            run_named(owner, name, arguments, observer=events.append)
        assert sum(event.event == "operation.requested" for event in events) == 1
        assert all(event.event != "resumption.invoked" for event in events)

        result = run_named(owner, name, arguments, runtime=_copy_allowed)
        assert float(result.value) == pytest.approx(expected)
        assert [
            event.detail["shot"]
            for event in result.trace
            if event.event == "resumption.invoked"
        ] == [0, 1]


@pytest.mark.parametrize(
    ("name", "expected", "expected_shots"),
    [
        ("product_borrowed", 1 - log(2), [0, 1]),
        ("product_dead", 17.0, [0, 1]),
        ("product_unused", 17.0, [0, 1]),
        ("product_single", -log(2), [0]),
        ("product_plain", 15.0, [0, 1]),
    ],
)
def test_product_scan_stays_within_the_existing_owned_live_scope(
    _model, name, expected, expected_shots
):
    module, law = _model
    arguments = ((7.0, False if name == "product_plain" else law),)
    selected = discharge_module(module)
    assert selected.obstacle(name) is None
    result = run_named(module, name, arguments)
    assert float(result.value) == pytest.approx(expected)
    assert [
        event.detail["shot"]
        for event in result.trace
        if event.event == "resumption.invoked"
    ] == expected_shots
    assert float(run_named(selected.module, name, arguments).value) == pytest.approx(
        expected
    )


def test_a_nominal_type_argument_is_not_a_product_field(_model):
    module, _ = _model
    # ProductTag has Sampleable[Real] as a type parameter and no value fields.
    selected = discharge_module(module)
    assert selected.obstacle("product_phantom") is None
    for owner in (module, selected.module):
        assert float(run_named(owner, "product_phantom").value) == 17.0


def _nominal_value(module, family_name, field, arguments=(), depth=0):
    family = next(item for item in module.families if item.name == family_name)
    type_ = TypeApplication(constructor=family.type_constructor, arguments=arguments)
    value = RuntimeConstructor(
        constructor=family.constructors[0],
        static_arguments=arguments,
        fields=(field,),
        result_type=type_,
    )
    for _ in range(depth):
        value = RuntimeConstructor(
            constructor=family.constructors[1],
            static_arguments=arguments,
            fields=(value,),
            result_type=type_,
        )
    return value


def test_nominal_constructor_cannot_hide_a_captured_sampleable(_model, _copy_allowed):
    module, law = _model
    box = _nominal_value(module, "Box", law)
    parcel = _nominal_value(
        module, "Parcel", law, (sampleable_type(law.element),), depth=2
    )
    staged = discharge_module(module)
    for name, value, expected in (
        ("boxed_constructed", law, 1 - 2 * log(2)),
        ("boxed_argument", box, 1 - 2 * log(2)),
        ("parcel_argument", parcel, 17),
    ):
        obstacle = staged.obstacle(name)
        assert obstacle is not None and obstacle.kind == "resumption-grade"
        assert "runtime copy permission for captured" in obstacle.reason
        for owner in (module, staged.module):
            events = []
            with pytest.raises(ExecutionFailure, match="captures nonduplicable"):
                run_named(owner, name, (value,), observer=events.append)
            assert sum(event.event == "operation.requested" for event in events) == 1
            assert all(event.event != "resumption.invoked" for event in events)

            result = run_named(owner, name, (value,), runtime=_copy_allowed)
            assert float(result.value) == pytest.approx(expected)
            assert [
                event.detail["shot"]
                for event in result.trace
                if event.event == "resumption.invoked"
            ] == [0, 1]


def test_known_empty_variant_and_recursive_pure_fields_can_discharge(_model):
    module, _ = _model
    parcel = _nominal_value(module, "Parcel", torch.tensor(7.0), (REAL,), depth=2)
    staged = discharge_module(module)
    for name, arguments, expected in (
        ("boxed_empty", (), 15),
        ("parcel_plain", (parcel,), 17),
    ):
        assert staged.obstacle(name) is None
        for owner in (module, staged.module):
            assert float(run_named(owner, name, arguments).value) == expected
