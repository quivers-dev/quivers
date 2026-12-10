"""Relation instances share structure while giving each weight scope its fields."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.dsl import load, loads, module_to_source, parse
from quivers.dsl._relation_specs import authored_relation_specs, text_relations
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import dumps, loads as load_wire
from quivers.qiec.entries import invoke_entry
from quivers.qiec.relation_cascades import RelationCascadeSpec
from quivers.transpile.qiec_ir import outcome_capability_diagnostics

_OBJECTS = """object Sigma : {a, b}
object Written : {A, B}
"""

_PERCEIVE = """relation perceive [algebra=markov]
    input Sigma
    output Sigma
    state start, end
    initial start [weight=1.0]
    for x in Sigma
        arc start -> end [labels=(x, x), weight=copy[x]]
    final end [weight=scale]
"""

_READER = """relation read [algebra=markov]
    input Written
    output Sigma
    state start, end
    initial start [weight=1.0]
    arc start -> end [labels=(0, 0), weight=0.5]
    arc start -> end [labels=(1, 1), weight=0.5]
    final end [weight=1.0]
"""

_REFERENCE = (
    _OBJECTS
    + _PERCEIVE
    + _READER
    + """relation reference = compose(perceive, invert(read))
"""
)

_INSTANCES = (
    _REFERENCE
    + """relation first = instantiate(reference, "left")
relation joined = join(first, instantiate(reference, "right"), 0, 0, keep_shared=true)
"""
)

_MANUAL = (
    _OBJECTS
    + _READER
    + _PERCEIVE.replace("relation perceive", "relation perceive_left")
    .replace("weight=copy", "weight=left_copy")
    .replace("weight=scale", "weight=left_scale")
    + _PERCEIVE.replace("relation perceive", "relation perceive_right")
    .replace("weight=copy", "weight=right_copy")
    .replace("weight=scale", "weight=right_scale")
    + """relation first = compose(perceive_left, invert(read))
relation second = compose(perceive_right, invert(read))
relation joined = join(first, second, 0, 0, keep_shared=true)
"""
)

_QUERY = """export define mass(p : Real, p2 : Real, q : Real, q2 : Real, r : Real, s : Real) : Real !{} =
    let first_row : Real[Sigma] = [p, p2]
    let second_row : Real[Sigma] = [q, q2]
    joined.weight(joined.tape0("a"), joined.tape1("A"), joined.tape2("A"), {left_copy = first_row, left_scale = r, right_copy = second_row, right_scale = s}, {states = 128, work = 512, closure = 32})
"""


def test_nested_instances_agree_with_distinct_authored_weights() -> None:
    values = tuple(
        torch.tensor(number, requires_grad=True, dtype=torch.float64)
        for number in (0.5, 0.75, 0.25, 0.625, 0.5, 0.75)
    )

    for source in (_INSTANCES, _MANUAL):
        module = loads(source + _QUERY).qiec
        assert module is not None
        actual = invoke_entry(module, "mass", values).value
        assert isinstance(actual, torch.Tensor)
        p, _, q, _, r, s = (float(value.detach()) for value in values)
        assert actual.item() == pytest.approx(p * q * r * s / 4, abs=1e-12)
        gradients = torch.autograd.grad(actual, values)
        assert tuple(value.item() for value in gradients) == pytest.approx(
            (q * r * s / 4, 0, p * r * s / 4, 0, p * q * s / 4, p * q * r / 4),
            abs=1e-12,
        )


def test_weight_scopes_leave_constants_and_nominal_index_axes_unchanged() -> None:
    relations = text_relations(parse(_INSTANCES), "test", "<source>")
    joined = relations["joined"]
    assert set(joined.fields) == {
        "left_copy",
        "left_scale",
        "right_copy",
        "right_scale",
    }
    assert joined.fields["left_copy"].same_layout(relations["reference"].fields["copy"])
    assert joined.fields["right_copy"].shape == (2,)
    assert joined.slots["right_copy[b]"].position == (1,)
    assert joined.slots["=0.5"].constant == 0.5
    assert isinstance(joined.spec, RelationCascadeSpec)
    leaves = tuple(step.primitive for step in joined.spec.steps if step.primitive)
    weighted = [
        leaf for leaf in leaves if any("_copy" in name for name in leaf.weight_names)
    ]
    assert len(weighted) == 2
    left, right = weighted
    assert left.weight_parameters[0] == right.weight_parameters[0]
    assert set(left.weight_parameters[1:]).isdisjoint(right.weight_parameters[1:])


def test_bare_reuse_and_same_namespace_each_tie_fields() -> None:
    text = (
        _REFERENCE
        + """relation original = join(reference, reference, 0, 0)
relation shared = join(instantiate(reference, "same"), instantiate(reference, "same"), 0, 0)
relation outer = instantiate(instantiate(reference, "inner"), "outer")
"""
    )
    relations = text_relations(parse(text), "test", "<source>")
    for name, fields in (
        ("original", {"copy", "scale"}),
        ("shared", {"same_copy", "same_scale"}),
        ("outer", {"outer_inner_copy", "outer_inner_scale"}),
    ):
        assert set(relations[name].fields) == fields

    for name in ("original", "shared"):
        spec = relations[name].spec
        assert isinstance(spec, RelationCascadeSpec)
        left, right = spec.steps[-1].operands
        assert left == right


@pytest.mark.parametrize("namespace", ["", "one.two", "two words", "1start"])
def test_weight_namespace_must_be_an_identifier(namespace: str) -> None:
    syntax = parse(
        _REFERENCE + f'relation bad = instantiate(reference, "{namespace}")\n'
    )
    with pytest.raises(QiecDiagnosticError, match="requires a single identifier"):
        authored_relation_specs(syntax, "test", "<source>")


def test_collisions_between_qualified_and_existing_weights_are_diagnosed() -> None:
    source = _INSTANCES + _PERCEIVE.replace(
        "relation perceive", "relation collision"
    ).replace("weight=copy", "weight=left_copy")
    with pytest.raises(
        QiecDiagnosticError, match="weight namespace collision for 'left_copy'"
    ):
        authored_relation_specs(parse(source), "test", "<source>")


def test_collisions_between_different_scope_paths_are_diagnosed() -> None:
    source = (
        _REFERENCE
        + """relation one = instantiate(reference, "outer_inner")
relation two = instantiate(instantiate(reference, "inner"), "outer")
"""
    )
    with pytest.raises(
        QiecDiagnosticError, match="weight namespace collision for 'outer_inner_copy'"
    ):
        authored_relation_specs(parse(source), "test", "<source>")


def test_instantiate_is_a_contextual_recipe_keyword() -> None:
    source = (
        _OBJECTS
        + _PERCEIVE.replace("relation perceive", "relation instantiate")
        + """relation scoped = instantiate(instantiate, "tag")
relation joined = join(instantiate, scoped, 0, 0)
"""
    )
    tree = parse(source)
    assert module_to_source(parse(module_to_source(tree))) == module_to_source(tree)
    assert set(text_relations(tree, "test", "<source>")["joined"].fields) == {
        "copy",
        "scale",
        "tag_copy",
        "tag_scale",
    }


def test_scoped_recipe_round_trips_as_existing_core_steps() -> None:
    module = loads(_INSTANCES + _QUERY).qiec
    assert module is not None
    assert load_wire(dumps(module)) == module
    for target in (
        "bugs",
        "church",
        "edward2",
        "gen",
        "jags",
        "numpyro",
        "pymc",
        "pyro",
        "stan",
        "turing",
        "webppl",
    ):
        assert any(
            item.computation == "mass" and item.feature == "text-relation-query"
            for item in outcome_capability_diagnostics(module, target)
        ), target


def test_a_named_import_can_be_instanced_with_its_original_weight_axes(
    tmp_path: Path,
) -> None:
    (tmp_path / "transcriber.qvr").write_text(
        _REFERENCE.replace("object Sigma", "export object Sigma").replace(
            "relation reference", "export relation reference"
        )
    )
    consumer = tmp_path / "joined.qvr"
    consumer.write_text(
        "import transcriber as T\n"
        'relation first = instantiate(T.reference, "left")\n'
        'relation joined = join(first, instantiate(T.reference, "right"), 0, 0, keep_shared=true)\n'
        + _QUERY.replace("Real[Sigma]", "Real[T.Sigma]")
    )
    module = load(consumer).qiec
    assert module is not None
    actual = invoke_entry(module, "mass", (0.5, 0.75, 0.25, 0.625, 0.5, 0.75)).value
    assert isinstance(actual, torch.Tensor)
    assert actual.item() == 0.01171875
