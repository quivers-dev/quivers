"""The axis layout the 0.98.0 hop attributes to v0.97.0 programs."""

from __future__ import annotations

import pytest

from quivers.cli.migrations.v0_97_0_to_v0_98_0._released_layout import (
    released_axis_key,
    released_layout,
)
from quivers.dsl.modules import interpret_source
from quivers.dsl.tensor_sites import tensor_sites

DECLARATIONS = """object Beta : {b0, b1}
object Alpha : {a0, a1, a2}
object Gamma : {g0, g1}
index Hue = Red | Blue
"""


def _layout(axes: str) -> tuple[int, ...]:
    source = (
        f"{DECLARATIONS}\ndefine f(t : Real[{axes}]) : Real !{{}} =\n    return 0.0\n"
    )
    (site,) = tensor_sites(
        interpret_source(source), module_name="layout", file_path="<source>"
    )
    return released_layout(site.dimensions)


@pytest.mark.parametrize(
    ("axes", "layout"),
    [
        ("Alpha, Beta", (0, 1)),
        ("Beta, Alpha", (1, 0)),
        ("Gamma, Fin 2, Alpha, Fin 3", (2, 0, 1, 3)),
        ("Fin 3, Fin 2", (0, 1)),
        ("Beta, Alpha, Beta", (1, 0, 2)),
        ("Hue, Alpha", (1, 0)),
        ("Alpha, Hue, Fin 2", (0, 1, 2)),
        ("Beta, Gamma * Alpha", (1, 0)),
        ("Beta * Alpha, Beta * Gamma", (0, 1)),
    ],
)
def test_named_axes_sort_by_rendering_before_positional_axes_in_written_order(
    axes: str, layout: tuple[int, ...]
) -> None:
    assert _layout(axes) == layout


def test_a_product_axis_keys_on_its_parenthesized_rendering() -> None:
    source = f"{DECLARATIONS}\ndefine f(t : Real[Beta * Alpha, Fin 2]) : Real !{{}} =\n    return 0.0\n"
    (site,) = tensor_sites(
        interpret_source(source), module_name="layout", file_path="<source>"
    )
    assert [released_axis_key(item) for item in site.dimensions] == [
        (0, "(Beta * Alpha)"),
        (1, ""),
    ]
