"""A scalar family drawn at vector-valued parameters.

With no plate annotation and no axis-role clause, a scalar family whose
parameters are vector-valued bindings draws one independent variate per
entry of their broadcast extent: a vector beside a scalar, or two
vectors of the same extent. The site has that extent on the checked
program, on the compiled runtime, and in a scan cell's per-position
layout; two parameters of different extents are refused at the draw.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from quivers.dsl import loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.inference import trace

HEAD = """
object E : Real 2
object H : Real 4
object W : Real 3
morphism gate : E * H -> H ~ LogitNormal
morphism wide : E * H -> W ~ LogitNormal
"""


def _cell(body: str) -> str:
    return HEAD + f"program p(x_in, h_prev) : E * H -> H\n{body}\nexport p\n"


def _checked_extent(program, site: str) -> tuple[int, ...]:  # type: ignore[no-untyped-def]
    entry = next(e for e in program.qiec.entries if e.name == "p")
    found = next(s for s in entry.sites if s.name == site)
    return tuple(int(axis.size.value) for axis in (*found.batch, *found.event))


def _x() -> torch.Tensor:
    return torch.tensor([[0.3, -0.2, 0.1, 0.4, -0.6, 0.9]])


SCALE_SOURCES = {
    "scalar": ("0.5", lambda g, h: torch.tensor(0.5)),
    "vector": ("spread", lambda g, h: torch.exp(h * 0.5)),
}


@pytest.mark.parametrize("scale", sorted(SCALE_SOURCES))
def test_a_scalar_family_at_a_vector_location_draws_its_extent(scale: str) -> None:
    expression, scale_of = SCALE_SOURCES[scale]
    program = loads(
        _cell(
            "    let g <- sample gate(x_in, h_prev)\n"
            "    let centre = g * h_prev\n"
            "    let spread = exp(h_prev * 0.5)\n"
            f"    let w <- sample Normal(loc=centre, scale={expression})\n"
            "    return w"
        )
    )
    assert _checked_extent(program, "w") == (4,)
    x = _x()
    run = trace(program.morphism, x)
    w = run.sites["w"].value
    assert w.numel() == 4
    g = run.sites["g"].value.reshape(4)
    h = x[0, 2:]
    expected = D.Normal(g * h, scale_of(g, h)).log_prob(w.reshape(4)).sum()
    values = {name: site.value for name, site in run.sites.items()}
    joint = program.morphism.log_joint(x, values)
    gate_density = run.sites["g"].log_prob
    torch.testing.assert_close(joint.sum(), (expected + gate_density).sum())


def test_an_observation_at_a_vector_location_has_its_extent() -> None:
    program = loads(
        _cell(
            "    let g <- sample gate(x_in, h_prev)\n"
            "    let centre = g * h_prev\n"
            "    observe w <- Normal(loc=centre, scale=0.5)\n"
            "    return centre"
        )
    )
    assert _checked_extent(program, "w") == (4,)
    draw = trace(program.morphism, _x()).sites["w"].value
    assert draw.numel() == 4


def test_parameters_of_different_extents_are_refused_at_the_draw() -> None:
    source = _cell(
        "    let g <- sample gate(x_in, h_prev)\n"
        "    let v <- sample wide(x_in, h_prev)\n"
        "    let centre = g * h_prev\n"
        "    let w <- sample Normal(loc=centre, scale=v)\n"
        "    return centre"
    )
    message = "Normal draw of 'w' reads parameters of 4 and 3 entries, which do not"
    with pytest.raises(QiecDiagnosticError, match=message) as checked:
        lower_qvr_to_qiec(parse(source), module_name="mismatch")
    assert (
        checked.value.line
        == source.splitlines().index("    let w <- sample Normal(loc=centre, scale=v)")
        + 1
    )
    with pytest.raises(QiecDiagnosticError, match=message) as loaded:
        loads(source)
    assert (loaded.value.code, loaded.value.line, loaded.value.column) == (
        checked.value.code,
        checked.value.line,
        checked.value.column,
    )


SCAN = (
    HEAD
    + """
object Tok : FinSet 5
morphism embed : Tok -> E [role=embed]

program cell(x_in, h_prev) : E * H -> H
    let g <- sample gate(x_in, h_prev)
    let centre = g * h_prev
    let h_cand <- sample Normal(loc=centre, scale=0.5)
    return h_cand

define backbone = embed >> scan(cell)

program p : Tok -> H
    let h <- apply backbone
    return h

export p
"""
)


def test_a_scan_cell_draw_at_a_vector_location_is_laid_out_by_its_extent() -> None:
    program = loads(SCAN)
    x = torch.tensor([[0, 3, 1], [1, 4, 2]])
    run = trace(program.morphism, x)
    cand = run.sites["h_cand"]
    assert cand.value.shape == (2, 3, 4)
    assert set(run.sites) == {"h$x_in", "g", "centre", "h_cand"}
    assert isinstance(run.output, torch.Tensor)
    torch.testing.assert_close(run.output, cand.value[:, -1])

    previous = torch.cat((torch.zeros_like(cand.value[:, :1]), cand.value[:, :-1]), 1)
    expected = D.Normal(run.sites["g"].value * previous, 0.5).log_prob(cand.value)
    torch.testing.assert_close(cand.log_prob, expected.sum(dim=(1, 2)))

    values = {
        name: site.value
        for name, site in run.sites.items()
        if site.morphism is not None
    }
    assert run.log_joint is not None
    torch.testing.assert_close(program.morphism.log_joint(x, values), run.log_joint)
