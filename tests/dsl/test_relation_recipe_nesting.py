"""Recipes nested as operands of recipes.

``concatenate(closure(concatenate(u, t)), u)`` elaborates exactly as the
same recipe written with every intermediate relation named does: the
tests compare the two specification for specification (the cascade's
steps, its leaves, and their weight slots) and through every generated
query, for every recipe kind nested inside another, and check that the
nested form prints back as itself.
"""

from __future__ import annotations

import re
from functools import cache

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl._relation_specs import authored_relation_specs
from quivers.dsl.emit import module_to_source
from quivers.core.relations.engine.options import engine_options
from quivers.qiec._text_relation import recipe_leaves, relation_layout, weight_fields
from quivers.qiec.entries import invoke_entry
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeRecord
from quivers.qiec.relation_cascades import RelationCascadeSpec

_BASE = """import std.strings as S

object A : {a, b}

relation e [algebra=markov]
    input A
    output A
    state q
    initial q [weight=one]
    for x in A
        arc q -> q [labels=(x, x), weight=copy]
        arc q -> q [labels=(x, eps), weight=drop]
    final q [weight=stop]

relation s [algebra=markov]
    input A
    output A
    state q
    initial q [weight=one]
    for x in A, y in A
        arc q -> q [labels=(x, y), weight=swap[x, y]]
    final q [weight=stop]

relation t [algebra=markov]
    output A
    state q
    initial q [weight=one]
    for x in A
        arc q -> q [labels=(x), weight=emit[x]]
    final q [weight=halt]

relation u [algebra=markov]
    output A
    state p, r
    initial p [weight=one]
    arc p -> r [labels=(a), weight=ua]
    final r [weight=one]
"""
_CASES = {
    "invert": (
        "compose(invert(e), s)",
        [
            "relation n_invert_1 = invert(e)",
            "relation n_invert = compose(n_invert_1, s)",
        ],
    ),
    "trim": (
        "union(trim(e), s)",
        ["relation n_trim_1 = trim(e)", "relation n_trim = union(n_trim_1, s)"],
    ),
    "closure": (
        "concatenate(closure(u), t)",
        [
            "relation n_closure_1 = closure(u)",
            "relation n_closure = concatenate(n_closure_1, t)",
        ],
    ),
    "project": (
        "concatenate(project(s, (1)), t)",
        [
            "relation n_project_1 = project(s, (1))",
            "relation n_project = concatenate(n_project_1, t)",
        ],
    ),
    "condition": (
        "concatenate(condition(s, 0, (0)), t)",
        [
            "relation n_condition_1 = condition(s, 0, (0))",
            "relation n_condition = concatenate(n_condition_1, t)",
        ],
    ),
    "auto_intersect": (
        "trim(auto_intersect(s, 0, 1))",
        [
            "relation n_auto_intersect_1 = auto_intersect(s, 0, 1)",
            "relation n_auto_intersect = trim(n_auto_intersect_1)",
        ],
    ),
    "union": (
        "concatenate(union(t, u), t)",
        [
            "relation n_union_1 = union(t, u)",
            "relation n_union = concatenate(n_union_1, t)",
        ],
    ),
    "concatenate": (
        "concatenate(closure(concatenate(u, t)), u)",
        [
            "relation n_concatenate_1 = concatenate(u, t)",
            "relation n_concatenate_2 = closure(n_concatenate_1)",
            "relation n_concatenate = concatenate(n_concatenate_2, u)",
        ],
    ),
    "intersect": (
        "concatenate(intersect(t, u), t)",
        [
            "relation n_intersect_1 = intersect(t, u)",
            "relation n_intersect = concatenate(n_intersect_1, t)",
        ],
    ),
    "join": (
        "trim(join(e, s, 1, 0))",
        ["relation n_join_1 = join(e, s, 1, 0)", "relation n_join = trim(n_join_1)"],
    ),
    "compose": (
        "compose(compose(e, s), invert(s))",
        [
            "relation n_compose_1 = compose(e, s)",
            "relation n_compose_2 = invert(s)",
            "relation n_compose = compose(n_compose_1, n_compose_2)",
        ],
    ),
}

_WEIGHTS = (
    "{one = 1.0, copy = 0.5, drop = 0.2, stop = 0.3, "
    "swap = [[0.3, 0.1], [0.1, 0.2]], emit = [0.3, 0.2], halt = 0.5, ua = 0.6}"
)
_LIMITS = "{states = 100000, work = 10000000, closure = 64}"
_WORDS = {1: (("aba",), ("aa",)), 2: (("ab", "ab"), ("ab", None))}


def _relations() -> str:
    lines = []
    for kind, (nested, named) in _CASES.items():
        lines.append(f"relation x_{kind} = {nested}")
        lines.extend(named)
    return "\n".join(lines) + "\n"


def _tapes() -> dict[str, tuple[int, bool]]:
    specs = authored_relation_specs(parse(_BASE + _relations()), "m", "<m>")
    shapes = {}
    for name, spec in specs.items():
        layout = relation_layout(spec)
        tapes = layout.tapes
        outputs = len(tapes) > layout.input_tapes
        shapes[name] = (len(tapes), outputs)
    return shapes


def _queries() -> str:
    lines = []
    for name, (count, outputs) in _tapes().items():
        if not name.startswith(("x_", "n_")) or re.search(r"_\d+$", name):
            continue
        parameters = ", ".join(f"w{k} : String" for k in range(count))
        observed = ", ".join(f"{name}.tape{k}(w{k})" for k in range(count))
        hidden = ", ".join(
            f"{name}.tape{k}(w{k})" if k < count - 1 else f"{name}.any{k}"
            for k in range(count)
        )
        members = [("weight", "Real"), ("expected_counts", f"{name}.Counts")]
        members += [("entropy", "Real"), ("best", f"{name}.Path")]
        if outputs:
            members.append(("log_prob", "LogWeight"))
        for member, result in members:
            for label, words in (("obs", observed), ("hid", hidden)):
                lines.append(
                    f"export define {name}__{member}__{label}({parameters}) : "
                    f"{result} !{{}} =\n"
                    f"    {name}.{member}({words}, {_WEIGHTS}, {_LIMITS})\n"
                )
    return "\n".join(lines)


@cache
def _module():
    return loads(_BASE + _relations() + "\n" + _queries()).qiec


def _named_steps(spec: object) -> tuple[object, ...]:
    assert isinstance(spec, RelationCascadeSpec)
    return tuple(step.with_(name="_") for step in spec.steps)


@pytest.mark.parametrize("kind", sorted(_CASES))
def test_a_nested_recipe_has_the_specification_of_its_named_form(kind):
    specs = authored_relation_specs(parse(_BASE + _relations()), "m", "<m>")
    nested, named = specs[f"x_{kind}"], specs[f"n_{kind}"]
    # the same steps in the same order over the same leaves: only the
    # names of the intermediate relations differ
    assert _named_steps(nested) == _named_steps(named)
    assert isinstance(nested, RelationCascadeSpec)
    leaves = [step.primitive for step in nested.steps if step.primitive is not None]
    assert leaves and all(leaf in specs.values() for leaf in leaves)
    # the lifted recipes are not relations of the module
    assert not any("/" in name for name in specs)


def _flatten(value: object) -> list[object]:
    """A query result as plain numbers and words, read field by field.

    The two forms declare distinct word families, so a word compares by
    its symbols, not by its constructor's identity.
    """
    if isinstance(value, torch.Tensor):
        return [float(item) for item in value.detach().reshape(-1)]
    if isinstance(value, RuntimeRecord):
        return [
            item
            for label, entry in sorted(zip(value.labels, value.values, strict=True))
            for item in [label, *_flatten(entry)]
        ]
    if isinstance(value, RuntimeConstructor):
        return [item for entry in value.fields for item in _flatten(entry)]
    if isinstance(value, str | int | float):
        return [value]
    raise TypeError(f"unexpected query result {value!r}")


def _arrays(value: object) -> object:
    """A leaf machine or side table as comparable plain data."""
    import numpy as np

    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tolist())
    if isinstance(value, tuple | list):
        return tuple(_arrays(item) for item in value)
    fields = getattr(value, "__slots__", None) or getattr(
        value, "__dataclass_fields__", None
    )
    if fields:
        return (
            type(value).__name__,
            tuple((name, _arrays(getattr(value, name))) for name in fields),
        )
    return value


@pytest.mark.parametrize("kind", sorted(_CASES))
def test_a_nested_recipe_reaches_the_engine_as_its_named_form(kind):
    specs = authored_relation_specs(parse(_BASE + _relations()), "m", "<m>")
    found = []
    for name in (f"x_{kind}", f"n_{kind}"):
        spec = specs[name]
        owners = tuple(identity for _, identity in weight_fields(spec))
        found.append(recipe_leaves(spec, owners))
    nested, named = found
    # the same recipe tree over the same leaf machines and slot maps, so
    # the engine compiles the same plans for both forms
    assert nested.recipe == named.recipe
    assert _arrays(nested.leaves) == _arrays(named.leaves)
    assert _arrays(nested.tables) == _arrays(named.tables)


@pytest.mark.parametrize("engine", [True, False], ids=["engine", "phase1"])
@pytest.mark.parametrize("kind", sorted(_CASES))
def test_a_nested_recipe_answers_every_query_as_its_named_form(kind, engine):
    with engine_options(enabled=engine):
        _compare_queries(kind)


def _compare_queries(kind: str) -> None:
    module = _module()
    count, outputs = _tapes()[f"x_{kind}"]
    members = ["weight", "expected_counts", "entropy", "best"]
    if outputs:
        members.append("log_prob")
    compared = 0
    for words in _WORDS[count]:
        arguments = tuple(word or "" for word in words)
        label = "hid" if words[-1] is None else "obs"
        for member in members:
            found = [
                _flatten(
                    invoke_entry(
                        module, f"{prefix}_{kind}__{member}__{label}", arguments
                    ).value
                )
                for prefix in ("x", "n")
            ]
            assert found[0] == found[1], (member, words)
            compared += 1
    assert compared == 2 * len(members)
    weights = [
        _flatten(
            invoke_entry(
                module, f"x_{kind}__weight__{label}", tuple(w or "" for w in words)
            ).value
        )[0]
        for words, label in zip(_WORDS[count], ("obs", "hid"), strict=True)
    ]
    # the comparison is not between two zeros
    assert max(weights) > 0.0


def test_nested_recipes_print_back_as_themselves():
    source = _BASE + _relations()
    printed = module_to_source(parse(source))
    for nested, _ in _CASES.values():
        assert f"= {nested}\n" in printed
    assert module_to_source(parse(printed)) == printed
