"""Category probabilities are checked, never renormalized.

A probability vector must be a point of the simplex: invalid signs and
rows whose sum is not one are refused, and derivatives are taken of the
log probability of a point the caller normalized.
"""

import math
import random

import pytest
import torch

from quivers._aten_graph import record_graph
from quivers.continuous._closed_probability import _ValidatedCategorical
from quivers.continuous.family_spec import FAMILY_REGISTRY
from quivers.qiec.distributions import ReferenceBackend
from quivers.qiec.reference_support import DistributionError
from quivers.transpile.family_meta import FAMILY_META


@pytest.mark.parametrize(
    "weights",
    [
        [-1.0, -2.0, -3.0],
        [-0.1, 0.2, 0.3],
        [0.0, 0.0, 0.0],
        [math.nan, 1.0, 2.0],
        [math.inf, 1.0, 2.0],
        [],
    ],
)
@pytest.mark.parametrize("validate_args", [False, True])
def test_native_rejects_raw_invalid_weights_even_when_validation_is_disabled(
    weights, validate_args
):
    with pytest.raises(ValueError, match="Categorical probs"):
        FAMILY_META["Categorical"].distribution_class(
            probs=torch.tensor(weights), validate_args=validate_args
        )


@pytest.mark.parametrize(
    "weights",
    [
        [-1.0, -2.0, -3.0],
        [-0.1, 0.2, 0.3],
        [0.0, 0.0, 0.0],
        [math.nan, 1.0, 2.0],
        [math.inf, 1.0, 2.0],
        [],
    ],
)
def test_reference_rejects_invalid_weights_before_density_or_sampling(weights):
    backend = ReferenceBackend()
    with pytest.raises(DistributionError, match="probs"):
        backend.family_log_prob("Categorical", {"probs": weights}, 0)
    with pytest.raises(DistributionError, match="probs"):
        backend.family_sample("Categorical", {"probs": weights}, random.Random(1))


def test_one_bad_batch_row_cannot_be_normalized_into_a_valid_row():
    weights = torch.tensor([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
    with pytest.raises(ValueError, match="nonnegative"):
        FAMILY_REGISTRY["Categorical"].dist_class(probs=weights)
    weights = torch.tensor([[0.25, 0.25, 0.5], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="simplex: its entries sum to 0.0"):
        _ValidatedCategorical(probs=weights)


@pytest.mark.parametrize("scale", [1.0, 1e308, 1e-300])
def test_weights_off_the_simplex_are_refused_at_every_scale(scale):
    weights = torch.tensor([scale, scale, 0.0], dtype=torch.double)
    with pytest.raises(ValueError, match="point of the probability simplex"):
        _ValidatedCategorical(probs=weights)


def test_a_point_of_the_simplex_with_a_zero_entry_has_no_mass_there():
    weights = torch.tensor([0.5, 0.5, 0.0], dtype=torch.double)
    d = _ValidatedCategorical(probs=weights)
    torch.testing.assert_close(d.probs, weights)
    assert d.log_prob(torch.tensor(2)) == -torch.inf
    assert d.logits[2] == -torch.inf
    backend = ReferenceBackend()
    assert backend.family_log_prob(
        "Categorical", {"probs": weights.tolist()}, 0
    ) == pytest.approx(-math.log(2))
    assert (
        backend.family_log_prob("Categorical", {"probs": weights.tolist()}, 2)
        == -math.inf
    )
    assert d.expand((4,)).sample((3,)).shape == (3, 4)
    assert (d.sample((100,)) < 2).all()


def test_normalized_weights_keep_batched_reverse_forward_and_second_derivatives():
    weights = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 2.0, 1.0]], dtype=torch.double, requires_grad=True
    )
    target = torch.tensor([1, 2])

    def score(value):
        point = value / value.sum(-1, keepdim=True)
        return _ValidatedCategorical(probs=point).log_prob(target)

    def expected(value):
        return (
            value.gather(-1, target.unsqueeze(-1)).squeeze(-1).log()
            - value.sum(-1).log()
        )

    torch.testing.assert_close(score(weights), expected(weights))
    torch.testing.assert_close(
        torch.func.jacrev(score)(weights), torch.func.jacrev(expected)(weights)
    )
    torch.testing.assert_close(
        torch.func.jacfwd(score)(weights), torch.func.jacfwd(expected)(weights)
    )
    assert torch.autograd.gradcheck(score, (weights,))
    assert torch.autograd.gradgradcheck(score, (weights,))


def test_zero_probability_retains_a_finite_observed_cell_gradient():
    weights = torch.tensor([0.0, 0.4, 0.6], dtype=torch.double, requires_grad=True)
    score = _ValidatedCategorical(probs=weights).log_prob(torch.tensor(1))
    # d/dp_j (log p_1 - log sum p) at a point of the simplex.
    torch.testing.assert_close(
        torch.autograd.grad(score, weights)[0],
        torch.tensor([-1.0, 1.5, -1.0], dtype=torch.double),
    )


def test_checked_source_fixed_and_dynamic_probabilities_reject_all_negative_weights():
    from quivers.modeling import Model

    static = """object Row : FinSet 2
object Class : FinSet 3
program model(y:(Fin Class)[Fin Row]): Row -> Class
    observe y : Row <- Categorical(probs=[-1.0, -2.0, -3.0])
    return y
export model
"""
    with pytest.raises(ValueError):
        Model(static).bind({"y": torch.tensor([0, 1])}).trace({})
    dynamic = static.replace(
        "model(y:(Fin Class)[Fin Row])",
        "model(p:Real[Fin Class], y:(Fin Class)[Fin Row])",
    ).replace("probs=[-1.0, -2.0, -3.0]", "probs=p")
    with pytest.raises(ValueError, match="nonnegative"):
        Model(dynamic).bind(
            {"p": torch.tensor([-1.0, -2.0, -3.0]), "y": torch.tensor([0, 1])}
        ).trace({})


def test_tied_maximum_weights_keep_second_derivatives_and_logits_zero_support():
    weights = torch.tensor([1.0, 1.0, 0.5], dtype=torch.double, requires_grad=True)

    def score(value):
        point = value / value.sum(-1, keepdim=True)
        return _ValidatedCategorical(probs=point).log_prob(torch.tensor(0))

    assert torch.autograd.gradcheck(score, (weights,))
    assert torch.autograd.gradgradcheck(score, (weights,))
    logits = torch.tensor(
        [0.0, -torch.inf, 0.0], dtype=torch.double, requires_grad=True
    )
    distribution = _ValidatedCategorical(logits=logits)
    assert distribution.log_prob(torch.tensor(1)) == -torch.inf
    assert not (distribution.expand((2,)).sample((100,)) == 1).any()
    torch.testing.assert_close(
        torch.autograd.grad(distribution.log_prob(torch.tensor(0)), logits)[0],
        torch.tensor([0.5, 0.0, -0.5], dtype=torch.double),
    )


def test_logits_normalize_to_the_density_torch_gives():
    logits = torch.tensor(
        [[[0.3, -2.0, 1.1], [700.0, -700.0, 699.0]]],
        dtype=torch.double,
        requires_grad=True,
    )
    target = torch.tensor([[2, 0]])

    def score(value):
        return _ValidatedCategorical(logits=value).log_prob(target)

    def expected(value):
        return torch.distributions.Categorical(logits=value).log_prob(target)

    torch.testing.assert_close(score(logits), expected(logits))
    torch.testing.assert_close(
        torch.func.jacrev(score)(logits), torch.func.jacrev(expected)(logits)
    )
    torch.testing.assert_close(
        torch.func.vmap(score)(logits[None]), expected(logits)[None]
    )
    assert torch.autograd.gradcheck(score, (logits,))
    assert torch.autograd.gradgradcheck(score, (logits,))


@pytest.mark.parametrize(
    "row",
    [[0.0, torch.nan], [0.0, torch.inf], [-torch.inf, -torch.inf]],
)
def test_logits_without_a_law_are_refused_as_torch_refuses_them(row):
    logits = torch.tensor([[0.0, 1.0], row])
    for law in (torch.distributions.Categorical, _ValidatedCategorical):
        with pytest.raises(ValueError, match="parameter logits"):
            law(logits=logits)
        assert not law(logits=logits, validate_args=False)._validate_args


def test_accepted_logits_leave_the_validation_of_a_point_as_it_was():
    logits = torch.tensor([[0.0, 1.0]])
    for law in (torch.distributions.Categorical, _ValidatedCategorical):
        for checked in (True, False):
            assert law(logits=logits, validate_args=checked)._validate_args is checked
        assert law(logits=logits)._validate_args
        with pytest.raises(ValueError):
            law(logits=logits).log_prob(torch.tensor([2]))


def test_a_recorded_score_checks_the_logits_of_every_call():
    def score(value):
        return (_ValidatedCategorical(logits=value).log_prob(torch.tensor(0)),)

    graph, _ = record_graph(score, [torch.tensor([0.0, 1.0])])
    given = torch.tensor([3.0, -torch.inf])
    replayed = graph.run([given])
    assert replayed is not None
    assert torch.equal(replayed[0], given.log_softmax(-1)[0])
    for bad in (torch.nan, torch.inf):
        assert graph.run([torch.tensor([0.0, bad])]) is None


@pytest.mark.parametrize(
    ("family", "rare", "absent"),
    [("Categorical", 1, 2), ("OneHotCategorical", [0, 1, 0], [0, 0, 1])],
)
def test_the_reference_score_distinguishes_rare_and_impossible_categories(
    family, rare, absent
):
    backend = ReferenceBackend()
    parameters = {"logits": [0.0, -1000.0, -math.inf]}
    assert backend.family_log_prob(family, parameters, rare) == -1000.0
    assert backend.family_log_prob(family, parameters, absent) == -math.inf
