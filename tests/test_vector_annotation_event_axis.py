"""A vector family's index annotation is its event axis unless an argument fixes the event.

``let w : K <- sample Dirichlet(concentration=2.0)`` is one point of the
``K``-simplex on the checked path and on the compiled runtime; a list
argument makes the annotation a plate whatever its length, and a draw that
means one point over ``K`` with a list argument states ``[over=K]``. A draw
whose event size nothing determines is refused at compile time with its
location, never sized by a default; a simplex family whose scalar
parameters fix no width takes it from the annotation.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.inference import trace

HEAD = """
object A : FinSet 2
object K : FinSet 5
object Item : FinSet 4
object Val : Real 1
program p : A -> Val
    {step}
    return w
export p
"""


def _program(step: str, value: str = "Real 1"):  # type: ignore[no-untyped-def]
    source = HEAD.replace("Val : Real 1", f"Val : {value}")
    return loads(source.format(step=step))


def _checked_shape(program) -> tuple[int, ...]:  # type: ignore[no-untyped-def]
    entry = next(e for e in program.qiec.entries if e.name == "p")
    site = next(s for s in entry.sites if s.name == "w")
    return tuple(int(axis.size.value) for axis in (*site.batch, *site.event))


@pytest.mark.parametrize(
    "step",
    [
        "let w : K <- sample Dirichlet(concentration=2.0)",
        "let w : K <- sample Dirichlet(concentration=[2.0, 2.0, 2.0, 2.0, 2.0]) [over=K]",
    ],
    ids=["scalar", "list-over"],
)
def test_an_annotated_dirichlet_is_one_point_of_the_annotated_simplex(
    step: str,
) -> None:
    program = _program(step)
    assert _checked_shape(program) == (5,)
    w = trace(program.morphism, torch.zeros(1, 1)).sites["w"].value
    assert w.numel() == 5
    torch.testing.assert_close(w.sum(), torch.tensor(1.0))
    point = w.reshape(5)
    expected = D.Dirichlet(torch.full((5,), 2.0)).log_prob(point)
    joint = program.morphism.log_joint(torch.zeros(1, 1), {"w": point})
    torch.testing.assert_close(joint.sum(), expected)


def test_a_list_of_another_length_makes_the_annotation_a_plate() -> None:
    program = _program(
        "let w : Item <- sample Dirichlet(concentration=[1.0, 2.0, 3.0])"
    )
    w = trace(program.morphism, torch.zeros(1, 1)).sites["w"].value
    assert tuple(w.shape) == (4, 3)
    torch.testing.assert_close(w.sum(-1), torch.ones(4))


def test_a_list_of_the_annotations_length_also_makes_it_a_plate() -> None:
    program = _program(
        "let w : K <- sample Dirichlet(concentration=[2.0, 2.0, 2.0, 2.0, 2.0])"
    )
    assert _checked_shape(program) == (5, 5)
    w = trace(program.morphism, torch.zeros(1, 1)).sites["w"].value
    assert tuple(w.shape) == (5, 5)
    torch.testing.assert_close(w.sum(-1), torch.ones(5))
    joint = program.morphism.log_joint(torch.zeros(1, 1), {"w": w})
    expected = D.Dirichlet(torch.full((5,), 2.0)).log_prob(w).sum()
    torch.testing.assert_close(joint.sum(), expected)


def test_an_annotated_one_hot_categorical_is_one_vector_over_the_classes() -> None:
    program = _program(
        "let w : K <- sample OneHotCategorical(probs=[0.1, 0.2, 0.3, 0.2, 0.2]) [over=K]",
        "Int",
    )
    w = trace(program.morphism, torch.zeros(1, 1)).sites["w"].value
    assert w.numel() == 5
    assert float(w.sum()) == 1.0


def test_a_space_of_single_numbers_leaves_the_simplex_unsized() -> None:
    # Real 1 holds a table of any length, so the length is written at the draw.
    with pytest.raises(QiecDiagnosticError, match="nothing fixes how many entries"):
        _program("let w <- sample Dirichlet(concentration=2.0)")
    program = _program("let w <- sample Dirichlet(concentration=[2.0])")
    point = torch.ones(1)
    torch.testing.assert_close(
        program.morphism.log_joint(torch.zeros(1, 1), {"w": point}).sum(),
        D.Dirichlet(torch.tensor([2.0])).log_prob(point),
    )
    checked = program.run("p", data={}, sites={"w": (1.0,)})
    torch.testing.assert_close(
        checked.value, torch.ones(1, dtype=torch.float64), rtol=0, atol=0
    )
    assert checked.log_joint == 0.0


def test_a_simplex_family_whose_event_nothing_sizes_is_refused_at_its_draw() -> None:
    with pytest.raises(QiecDiagnosticError, match="LogisticNormal") as raised:
        _program("let w <- sample LogisticNormal(loc=0.3, scale=0.8)")
    assert ":7:" in str(raised.value)


def test_a_singleton_simplex_family_scores_its_unique_point() -> None:
    program = loads(
        HEAD.replace("FinSet 5", "FinSet 1").format(
            step="let w : K <- sample LogisticNormal(loc=0.3, scale=0.8)"
        )
    )
    point = torch.ones(1, dtype=torch.float64)
    compiled = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=torch.float64), {"w": point}
    )
    assert float(compiled.sum()) == 0.0
    assert float(program.run("p", data={}, sites={"w": (1.0,)}).log_joint) == 0.0


@pytest.mark.parametrize(
    "step",
    [
        "let w : K <- sample LogisticNormal(loc=0.3, scale=0.8)",
        "let w <- sample LogisticNormal(loc=0.3, scale=0.8) [over=K]",
    ],
)
def test_a_simplex_family_with_scalar_parameters_is_sized_by_its_event_axis(
    step: str,
) -> None:
    # LogisticNormal's scalar loc and scale spread over the K - 1
    # stick-breaking coordinates of a point of the K-simplex.
    program = _program(step)
    assert _checked_shape(program) == (5,)
    point = torch.tensor([0.1, 0.2, 0.3, 0.15, 0.25], dtype=torch.float64)
    expected = D.LogisticNormal(
        torch.full((4,), 0.3, dtype=torch.float64),
        torch.full((4,), 0.8, dtype=torch.float64),
    ).log_prob(point)
    compiled = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=torch.float64), {"w": point}
    )
    torch.testing.assert_close(compiled.sum(), expected)
    checked = program.run("p", data={}, sites={"w": tuple(point.tolist())})
    torch.testing.assert_close(
        torch.as_tensor(checked.log_joint, dtype=torch.float64), expected
    )
    drawn = trace(program.morphism, torch.zeros(2, 1, dtype=torch.float64))
    value = drawn.sites["w"].value
    assert tuple(value.shape) == (2, 5)
    torch.testing.assert_close(value.sum(-1), torch.ones(2, dtype=torch.float64))


@pytest.mark.parametrize(
    "step",
    [
        "let w <- sample Dirichlet(concentration=[2.0])",
        "let w : K <- sample Dirichlet(concentration=2.0)",
        "let w <- sample Dirichlet(concentration=2.0) [over=K]",
    ],
)
def test_explicit_singleton_evidence_retains_the_unique_simplex_point(step):
    program = loads(HEAD.replace("FinSet 5", "FinSet 1").format(step=step))
    if "[2.0]" not in step:
        assert _checked_shape(program) == (1,)
    recorded = trace(program.morphism, torch.zeros(1, 1))
    torch.testing.assert_close(recorded.sites["w"].value.reshape(-1), torch.ones(1))
    assert recorded.log_joint.item() == pytest.approx(0.0, abs=1e-6)
