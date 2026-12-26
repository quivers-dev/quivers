"""A deterministic map has a density only against counting measure.

On a finite codomain the law of the map is scored by the indicator of its
image. On a codomain with a continuous part it has no density, so a score
that would read one is refused, and a chain carries the map's value forward.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.distributions as td

from quivers.continuous.deterministic import DeterministicMorphism
from quivers.continuous.families import ConditionalNormal
from quivers.continuous.morphisms import (
    ContinuousMorphism,
    FanOutMorphism,
    ProductContinuousMorphism,
    SampledComposition,
    has_counting_measure,
)
from quivers.continuous.programs import Draw, MonadicProgram, Observe
from quivers.continuous.scan import ScanMorphism
from quivers.continuous.spaces import Euclidean, ProductSpace
from quivers.core.objects import FinSet, ProductSet, ValueSet
from quivers.dsl import loads

_X = Euclidean(name="X", dim=2)
_H = Euclidean(name="H", dim=2)
_CLASSES = FinSet(name="Classes", cardinality=3)


def _double() -> DeterministicMorphism:
    """The map that doubles a real vector.

    Returns
    -------
    DeterministicMorphism
        The map.
    """
    return DeterministicMorphism(_X, _H, lambda x: 2.0 * x, name="double")


def _count_positive() -> DeterministicMorphism:
    """The map from a real vector to its number of positive entries.

    Returns
    -------
    DeterministicMorphism
        The map.
    """
    return DeterministicMorphism(
        _X, _CLASSES, lambda x: (x > 0).sum(dim=-1), name="count_positive"
    )


def _normal(
    kernel: ConditionalNormal, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """The kernel's density, read off its parameter source.

    Parameters
    ----------
    kernel : ConditionalNormal
        The kernel.
    x : torch.Tensor
        Its inputs, one row each.
    y : torch.Tensor
        Its outputs, one row each.

    Returns
    -------
    torch.Tensor
        One log-density per row.
    """
    raw = kernel.param_source(x)
    width = y.shape[1]
    return (
        td.Normal(raw[:, :width], raw[:, width:].exp()).log_prob(y).sum(dim=1).detach()
    )


def test_a_product_is_counted_when_every_part_is() -> None:
    assert has_counting_measure(_CLASSES)
    assert not has_counting_measure(_H)
    assert not has_counting_measure(ProductSpace(components=(_X, _H)))
    integers = ValueSet(name="N", type_name="Int", counted=True)
    proofs = ValueSet(name="Proofs", type_name="Proofs")
    assert has_counting_measure(integers)
    assert has_counting_measure(ProductSet(components=(_CLASSES, integers)))
    assert not has_counting_measure(proofs)
    assert not has_counting_measure(ProductSet(components=(_CLASSES, proofs)))


def test_a_declared_object_of_integers_is_counted() -> None:
    integers = loads(
        "object N : Int\nprogram same(n) : N -> N\n    return n\nexport same\n"
    )
    assert has_counting_measure(integers.morphism.codomain)


def test_an_integer_image_is_scored_by_its_indicator() -> None:
    integers = ValueSet(name="N", type_name="Int", counted=True)
    floor = DeterministicMorphism(
        _X, integers, lambda x: x[:, 0].floor().long(), name="floor"
    )
    x = torch.tensor([[-1.5, 0.0], [40.25, 0.0]])
    assert floor.log_prob(x, torch.tensor([-2, 41])).tolist() == [0.0, -math.inf]


def test_a_finite_image_is_scored_by_its_indicator() -> None:
    count = _count_positive()
    x = torch.tensor([[1.0, -1.0], [1.0, 1.0], [-1.0, -1.0]])
    assert count.has_conditional_density()
    scored = count.log_prob(x, torch.tensor([1, 1, 0]))
    assert scored.tolist() == [0.0, -math.inf, 0.0]


def test_a_finite_intermediate_is_summed_at_the_image_alone() -> None:
    """The chain has the density of its last kernel at the map's value."""
    torch.manual_seed(0)
    kernel = ConditionalNormal(_CLASSES, _H)
    chain = SampledComposition(_count_positive(), kernel)
    x = torch.tensor([[1.0, -1.0], [1.0, 1.0]])
    y = torch.randn(2, 2)
    expected = kernel.log_prob(torch.tensor([1, 2]), y)
    torch.testing.assert_close(chain.log_prob(x, y), expected)


def test_a_real_image_has_no_density() -> None:
    double = _double()
    x = torch.randn(3, 2)
    assert not double.has_conditional_density()
    with pytest.raises(ValueError, match="Read its value with `point_mass_value`"):
        double.log_prob(x, 2.0 * x)


@pytest.mark.parametrize(
    "build",
    [
        lambda: SampledComposition(ConditionalNormal(_X, _X), _double()),
        lambda: ProductContinuousMorphism(ConditionalNormal(_X, _X), _double()),
        lambda: FanOutMorphism([ConditionalNormal(_X, _X), _double()]),
    ],
    ids=["composition", "product", "fan"],
)
def test_a_composite_with_a_real_image_at_its_output_is_refused(build) -> None:
    composite: ContinuousMorphism = build()
    assert not composite.has_conditional_density()
    x = torch.randn(2, 4)[:, : 4 if "Product" in type(composite).__name__ else 2]
    with pytest.raises(ValueError) as failure:
        composite.log_prob(x, composite.rsample(x))
    assert str(failure.value) == (
        f"{type(composite).__name__}.log_prob: no density at the output in "
        f"{composite.codomain!s}, since its part DeterministicMorphism, with values "
        f"in {_H!s}, has no conditional density. It is a deterministic map: compare "
        f"its value, `point_mass_value`, with the output instead."
    )


def test_a_map_before_a_kernel_carries_its_value() -> None:
    torch.manual_seed(1)
    head = ConditionalNormal(_H, _X)
    x, y = torch.randn(4, 2), torch.randn(4, 2)
    chain = SampledComposition(_double(), head)
    assert chain.has_conditional_density()
    torch.testing.assert_close(chain.log_prob(x, y).detach(), _normal(head, 2.0 * x, y))


@pytest.mark.parametrize("combine", ["fan", "product"])
def test_a_map_beside_a_kernel_adds_no_term_to_a_path(combine: str) -> None:
    """At coordinates zero the kernel is scored at its location, the map not."""
    torch.manual_seed(2)
    kernel = ConditionalNormal(_X, _X)
    pair = ProductSpace(components=(_X, _H))
    head = ConditionalNormal(pair, _X)
    x, y = torch.randn(3, 2), torch.randn(3, 2)
    if combine == "fan":
        both: ContinuousMorphism = FanOutMorphism([kernel, _double()])
        given = x
    else:
        both = ProductContinuousMorphism(kernel, _double())
        given = torch.cat([x, x], dim=1)
    location = kernel.param_source(x)[:, :2]
    expected = _normal(kernel, x, location) + _normal(
        head, torch.cat([location, 2.0 * x], dim=1), y
    )
    assert not both.has_conditional_density()
    chain = SampledComposition(both, head)
    assert chain.has_conditional_density()
    torch.testing.assert_close(chain.log_prob(given, y).detach(), expected)


def test_a_chain_scores_the_draws_its_coordinates_select() -> None:
    torch.manual_seed(3)
    first, second = ConditionalNormal(_X, _X), ConditionalNormal(_H, _X)
    chain = SampledComposition(SampledComposition(first, _double()), second)
    x, base = torch.randn(3, 2), torch.randn(3, 4)
    raw = first.param_source(x)
    middle = raw[:, :2] + raw[:, 2:].exp() * base[:, :2]
    value, density = chain.push_base_scored(x, base)
    torch.testing.assert_close(value, chain.push_base(x, base))
    expected = _normal(first, x, middle) + _normal(second, 2.0 * middle, value)
    torch.testing.assert_close(density.detach(), expected)
    side = ConditionalNormal(_X, _H)
    fan = FanOutMorphism([chain, side])
    beside = torch.randn(3, 2)
    raw = side.param_source(x)
    both, density = fan.push_base_scored(x, torch.cat([base, beside], dim=1))
    drawn = raw[:, :2] + raw[:, 2:].exp() * beside
    torch.testing.assert_close(both, torch.cat([value, drawn], dim=1))
    torch.testing.assert_close(density.detach(), expected + _normal(side, x, drawn))


def test_a_deterministic_recurrence_before_a_kernel_carries_its_state() -> None:
    torch.manual_seed(4)
    cell = DeterministicMorphism(
        ProductSpace(components=(_X, _H)),
        _H,
        lambda row: 0.5 * row[:, 2:] + row[:, :2],
        name="decay",
    )
    scan = ScanMorphism(cell)
    head = ConditionalNormal(_H, _X)
    x, y = torch.randn(3, 2, 2), torch.randn(3, 2)
    with pytest.raises(ValueError, match="read its states with `rsample_trajectory`"):
        scan.log_prob(x, scan.rsample_trajectory(x))
    chain = SampledComposition(scan, head)
    final = 0.5 * x[:, 0] + x[:, 1]
    torch.testing.assert_close(chain.log_prob(x, y).detach(), _normal(head, final, y))


@pytest.mark.parametrize("step", [Draw, Observe])
@pytest.mark.parametrize("composed", [False, True])
def test_a_program_draws_from_no_deterministic_map(
    step: type[Draw] | type[Observe], composed: bool
) -> None:
    inner = DeterministicMorphism(_X, _X, lambda x: x + 1.0, name="shift")
    morphism = SampledComposition(inner, _double()) if composed else _double()
    with pytest.raises(ValueError, match="deterministic map.*with a Let step"):
        MonadicProgram(
            _X,
            _H,
            steps=[step(names=("v",), morphism=morphism)],
            return_vars=("v",),
        )


@pytest.mark.parametrize("chain", ["encode", "embed >> encode"])
def test_an_exported_learned_function_is_not_scored(chain: str) -> None:
    """The program's score refuses rather than counting the output as certain."""
    program = loads(f"""
object In : Real 2
object Code : Real 2
morphism embed : In -> In ~ Normal
morphism encode : In -> Code [role=function]
define run = {chain}
export run
""")
    with pytest.raises(ValueError, match="deterministic map"):
        program.log_prob(torch.randn(2, 2), torch.randn(2, 2))
