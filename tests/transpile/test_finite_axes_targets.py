"""Every target renders or refuses a model indexed by a product of finite types.

The model is indexed by ``Subject * Item``: a response tensor over both, a
plate over each, and a computation tabulating over both. Targets receive
positional arrays in the canonical layout, ``Item`` before ``Subject``, so
the entry of subject ``Ann`` (position 0) and item ``I2`` (position 1) is
``y[1, 0]`` on a zero-based target and ``y[2, 1]`` on a one-based one.
"""

from __future__ import annotations

import json
import pytest

from quivers.dsl import Compiler, parse
from quivers.transpile import (
    UnsupportedConstruct,
    available_targets,
    index_map,
    transpile,
)

SOURCE = """index Subject = Ann | Bo | Cy
index Item = I1 | I2

define predict(ability : Real[Subject], difficulty : Real[Item]) : Real[Subject, Item] !{} =
    return for s : Subject, i : Item. ability[s] - difficulty[i]

object Out : Real 1

program irt(y : Real[Subject, Item]) : Subject -> Out
    let ability : Subject <- sample Normal(loc=0.0, scale=1.0)
    let difficulty : Item <- sample Normal(loc=0.0, scale=1.0)
    let eta <- predict(ability, difficulty)
    score fit = sum over s : Subject, i : Item. eta[s, i] * y[s, i]
    return ability

export irt
"""

RENDERED: dict[str, tuple[str, ...]] = {
    "pyro": ('pyro.plate("Subject" ,3)', 'pyro.plate("Item" ,2)', "eta[0,1]*y[0,1]"),
    "numpyro": (
        'numpyro.plate("Subject" ,3)',
        'numpyro.plate("Item" ,2)',
        "eta[0,1]*y[0,1]",
    ),
    "pymc": ('"Subject" :np.arange(3)', 'dims=("Subject" ,)', "eta[0,1]*y[0,1]"),
    "edward2": ("eta[0,1]*y[0,1]", "eta[2,0]*y[2,0]"),
    "webppl": ("eta[0][1]*y[0][1]", "eta[2][0]*y[2][0]"),
    "turing": ("filldist(Normal(0, 1) , 3)", "eta[1,2] .* y[1,2]"),
    "gen": ("for m_Subject in 1:3", "for m_Item in 1:2"),
    "church": ("(iota 3)", "(iota 2)", "(list-ref(list-ref y "),
}
"""Each rendering target, with text its program must contain.

The tensors are laid out in the order their type writes the axes, Subject
then Item, so a cell is read at its Subject position first.
"""

REFUSED: dict[str, str] = {
    "stan": "requires the `comprehension` QIEC capability",
    "bugs": "BUGS is a graph language",
    "jags": "JAGS is a graph language",
}
"""Each refusing target, with the declared capability its refusal names."""


def test_every_target_is_covered() -> None:
    assert set(RENDERED) | set(REFUSED) == set(available_targets())


@pytest.mark.parametrize("target", sorted(RENDERED))
def test_a_target_renders_plates_and_the_written_layout(target: str) -> None:
    rendered = transpile(parse(SOURCE), target=target).decode()
    for fragment in RENDERED[target]:
        assert fragment in rendered


@pytest.mark.parametrize("target", sorted(REFUSED))
def test_a_target_refuses_by_a_declared_capability(target: str) -> None:
    with pytest.raises(UnsupportedConstruct, match=REFUSED[target]):
        transpile(parse(SOURCE), target=target)


def test_the_index_map_gives_the_layout_targets_read() -> None:
    layout = json.loads(index_map(Compiler(parse(SOURCE)).qiec_module).to_json())
    response = next(
        item
        for item in layout["parameters"]
        if item["entry"] == "irt" and item["parameter"] == "y"
    )
    assert response["type"] == "Real[Subject, Item]"
    assert response["axes"] == [
        {
            "name": "Subject",
            "extent": 3,
            "coordinates": ["Ann", "Bo", "Cy"],
            "named": True,
        },
        {"name": "Item", "extent": 2, "coordinates": ["I1", "I2"], "named": True},
    ]
    predict = [item for item in layout["parameters"] if item["entry"] == "predict"]
    assert [item["parameter"] for item in predict] == ["ability", "difficulty"]


DECLARED_AFTER = """family Prior : Type
    constructor Table : Real[Subject, World] -> Prior

record World {linguist : Bool, knows : Bool}

family Subject : Type
    constructor Ann : Subject
    constructor Bo : Subject
    constructor Cy : Subject

define predict(ability : Real[Subject], bias : Real[World]) : Real[Subject, World] !{} =
    return for s : Subject, w : World. ability[s] - bias[w]

object Out : Real 1

program irt(y : Real[Subject, World]) : Subject -> Out
    let ability : Subject <- sample Normal(loc=0.0, scale=1.0)
    let bias : World <- sample Normal(loc=0.0, scale=1.0)
    let eta <- predict(ability, bias)
    score fit = sum over s : Subject, w : World. eta[s, w] * y[s, w]
    return ability

export irt
"""
"""A record axis and a nullary family axis, both declared after a family using them."""


DECLARED_RENDERED: dict[str, tuple[str, ...]] = {
    "pyro": ('pyro.plate("Subject" ,3)', ",4) :", "eta[1,2]*y[1,2]"),
    "numpyro": ('numpyro.plate("Subject" ,3)', ",4) :", "eta[1,2]*y[1,2]"),
    "pymc": ('"Subject" :np.arange(3)', "eta[1,2]*y[1,2]"),
    "edward2": ("eta[1,2]*y[1,2]",),
    "webppl": ("eta[1][2]*y[1][2]",),
    "turing": (
        "filldist(Normal(0, 1) , 3)",
        "filldist(Normal(0, 1) , 4)",
        "eta[2,3] .* y[2,3]",
    ),
    "gen": ("for m_Subject in 1:3", "eta[2,3] .* y[2,3]"),
    "church": ("(iota 3)", "(iota 4)"),
}
"""Each rendering target, with text its program must contain: the entry of
subject ``Bo`` (position 1) and world ``{knows = true, linguist = false}``
(position 2) is ``y[1, 2]`` on a zero-based target and ``y[2, 3]`` on a
one-based one."""


def test_every_target_is_covered_for_declared_axes() -> None:
    assert set(DECLARED_RENDERED) == set(RENDERED)


@pytest.mark.parametrize("target", sorted(DECLARED_RENDERED))
def test_record_and_nullary_family_axes_render(target: str) -> None:
    rendered = transpile(parse(DECLARED_AFTER), target=target).decode()
    for fragment in DECLARED_RENDERED[target]:
        assert fragment in rendered


@pytest.mark.parametrize("target", sorted(REFUSED))
def test_record_and_nullary_family_axes_refuse_by_capability(target: str) -> None:
    with pytest.raises(UnsupportedConstruct, match=REFUSED[target]):
        transpile(parse(DECLARED_AFTER), target=target)


def test_the_index_map_lays_a_record_axis_out_by_label() -> None:
    module = Compiler(parse(DECLARED_AFTER)).qiec_module
    assert module is not None
    layout = json.loads(index_map(module).to_json())
    response = next(
        item
        for item in layout["parameters"]
        if item["entry"] == "irt" and item["parameter"] == "y"
    )
    assert response["type"] == "Real[Subject, {knows : Bool, linguist : Bool}]"
    assert response["axes"] == [
        {
            "name": "Subject",
            "extent": 3,
            "coordinates": ["Ann", "Bo", "Cy"],
            "named": True,
        },
        {
            "name": "World",
            "extent": 4,
            "coordinates": [
                "{knows = false, linguist = false}",
                "{knows = false, linguist = true}",
                "{knows = true, linguist = false}",
                "{knows = true, linguist = true}",
            ],
            "named": True,
        },
    ]
