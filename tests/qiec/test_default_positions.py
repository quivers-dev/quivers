"""The first-order form of a default over a family held as positions."""

from itertools import combinations

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec import Case, QiecModule, run_named, validate_module
from quivers.qiec.elimination import first_order_module, rewrite

SHADES = """family Shade : Type
    constructor Plain : Shade
    constructor Tinted : Fin 3 -> Shade
    constructor Dark : Shade
    constructor Mixed : Fin 2 -> Shade

define weigh(shade : Shade) : Real !{} =
    case shade
        Plain =>
            return 1.0
        Tinted(tint) =>
            return 2.0
        Dark =>
            return 3.0
        Mixed(part) =>
            return 4.0

define rest() : Real !{} =
    return 9.0

"""

ELEMENTS = (
    ("Plain", 0),
    *((f"Tinted(from_int[Fin 3]({tint}))", 1) for tint in range(3)),
    ("Dark", 2),
    *((f"Mixed(from_int[Fin 2]({part}))", 3) for part in range(2)),
)
"""Each element, with the position of its constructor."""

NAMED = tuple(chosen for count in range(4) for chosen in combinations(range(4), count))
"""Every choice of constructors that leaves one for the default."""


@pytest.fixture(scope="module")
def shades() -> QiecModule:
    """The module, with one computation that weighs each element.

    Returns
    -------
    QiecModule
        The checked module.
    """
    source = SHADES + "\n".join(
        f"define element{position}() : Real !{{}} =\n"
        f"    let shade : Shade = {element}\n"
        "    weigh(shade)\n"
        for position, (element, _) in enumerate(ELEMENTS)
    )
    module = loads(source).qiec
    assert isinstance(module, QiecModule)
    return module


def _with_default(module: QiecModule, named: tuple[int, ...]) -> QiecModule:
    """The module whose match names some constructors and defaults the rest.

    Parameters
    ----------
    module
        The module that names each constructor.
    named
        The positions of the constructors to keep.

    Returns
    -------
    QiecModule
        The checked module.
    """
    (rest,) = (item.body for item in module.computations if item.name == "rest")

    def rule(_original, node):
        if not isinstance(node, Case):
            return node
        return node.with_(
            branches=tuple(node.branches[position] for position in named),
            otherwise=rest,
        )

    defaulted = module.with_(
        computations=tuple(
            item.with_(body=rewrite(item.body, rule)) for item in module.computations
        )
    )
    validate_module(defaulted)
    return defaulted


@pytest.mark.parametrize("named", NAMED, ids=str)
def test_a_default_takes_the_positions_of_the_constructors_not_named(
    named, shades
) -> None:
    defaulted = _with_default(shades, named)
    erased = first_order_module(defaulted)
    for position, (_, constructor) in enumerate(ELEMENTS):
        expected = constructor + 1.0 if constructor in named else 9.0
        for module in (defaulted, erased):
            value = run_named(module, f"element{position}", ()).value
            assert isinstance(value, torch.Tensor)
            assert value.item() == expected
