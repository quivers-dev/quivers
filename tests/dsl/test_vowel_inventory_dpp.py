"""Finite subset, singular-support, derivative, and checked execution oracles."""

from fractions import Fraction
from itertools import combinations, permutations
import math
from pathlib import Path

import pytest
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.core import _dpp
from quivers.dsl import Compiler, loads as load_source, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_tooling import target_diagnostics
from quivers.modeling import Model, VariationalMethod
from quivers.qiec import QiecModule, dumps, loads, run_program
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.numbers import NumberDomain
from quivers.transpile import UnsupportedConstruct, available_targets, transpile


SOURCE = (
    Path(__file__).resolve().parents[2] / "docs/examples/qiec/vowel-inventory.qvr"
).read_text()

RAW = """object Vowel : FinSet 1
object Result : Real 1

program inventory[n : Nat, r : Nat](features : Tensor[Real]([n, r]), membership : Tensor[Bool]([n])) : Vowel -> Result
    let mass = dpp_log_prob(features, membership)
    return mass

export inventory
"""


def _subsets(n):
    return [subset for k in range(n + 1) for subset in combinations(range(n), k)]


def _signed_minor(kernel, subset, unit):
    """Expand a selected square determinant by the permutation definition."""
    return sum(
        (-1) ** sum(a > b for a, b in combinations(order, 2))
        * math.prod(
            (kernel[i][j] for i, j in zip(subset, order, strict=True)), start=unit
        )
        for order in permutations(subset)
    )


def _inventory_weights(features):
    kernel = features @ features.T
    return {
        subset: _signed_minor(kernel, subset, features.new_ones(()))
        for subset in _subsets(len(features))
    }


def _membership(subset, n):
    return torch.tensor([i in subset for i in range(n)])


@pytest.fixture(scope="module", autouse=True)
def _small_dense_factors():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_all_subsets_normalize_and_refits_follow_the_exact_polynomial():
    features = torch.tensor(
        [[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.5, 0.5], [0.25, -0.5, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    subsets = _subsets(len(features))
    masks = torch.stack([_membership(subset, len(features)) for subset in subsets])
    target = subsets.index((0, 2))
    for _ in range(3):
        weights = _inventory_weights(features)
        values = torch.stack(list(weights.values()))
        expected = values / values.sum()
        actual = _dpp.dpp_log_prob(features, masks)
        torch.testing.assert_close(actual.exp(), expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(actual.exp().sum(), features.new_ones(()))
        assert actual[-1].isneginf()
        (cycle_gradient,) = torch.autograd.grad(
            actual[target], features, retain_graph=True
        )
        (reference_gradient,) = torch.autograd.grad(expected[target].log(), features)
        torch.testing.assert_close(cycle_gradient, reference_gradient)
        subset = subsets[target]
        # Omitting the empty set or conditioning on the observed size
        # changes the law, including the scale derivative.
        assert (values[target] / (values.sum() - 1) - expected[target]).abs() > 0.001
        fixed_size = sum(
            value for key, value in weights.items() if len(key) == len(subset)
        )
        assert (values[target] / fixed_size - expected[target]).abs() > 0.05
        (zero_gradient,) = torch.autograd.grad(actual[-1], features)
        assert zero_gradient.count_nonzero() == 0
        with torch.no_grad():
            features.add_(0.05 * cycle_gradient)


def test_exact_rank_deficiency_numerical_refusal_and_modular_false_negative(
    monkeypatch,
):
    dependent = torch.tensor(
        [[1.0, 2.0, 3.0], [0.0, 1.0, 3.0], [1.0, 3.0, 6.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    full = _membership((0, 1, 2), 3)
    actual = _dpp.dpp_log_prob(dependent, full)
    assert actual.isneginf()
    (zero_gradient,) = torch.autograd.grad(actual, dependent)
    assert not zero_gradient.any()
    assert _dpp.dpp_log_prob(dependent, _membership((0, 1), 3)).isfinite()

    near = dependent.detach().clone()
    near[-1, -1] += 2.0**-45
    with pytest.raises(ValueError, match="ill-conditioned"):
        _dpp.dpp_log_prob(near, full)

    # This full-rank matrix reduces to rank one in the selected prime
    # field. The integer fallback must distinguish it from a true zero.
    prime = _dpp._RANK_PRIME
    rows = [[prime, 1], [prime, 2]]
    matrix = torch.tensor(rows, dtype=torch.float64)
    exact_rows = [[Fraction(entry) for entry in row] for row in rows]
    kernel = [
        [sum(a * b for a, b in zip(x, y, strict=True)) for y in exact_rows]
        for x in exact_rows
    ]
    weights = [_signed_minor(kernel, subset, Fraction(1)) for subset in _subsets(2)]
    certificates = []
    full_rank = _dpp._full_row_rank

    def record(values, modulus=None):
        result = full_rank(values, modulus)
        certificates.append((modulus, result))
        return result

    monkeypatch.setattr(_dpp, "_full_row_rank", record)
    actual = _dpp.dpp_log_prob(matrix, _membership((0, 1), 2))
    assert certificates == [(prime, False), (None, True)]
    torch.testing.assert_close(
        actual.exp(), matrix.new_tensor(float(weights[-1] / sum(weights)))
    )


@pytest.mark.parametrize(("n", "r", "k"), ((3, 7, 2), (8, 3, 2), (7, 5, 4)))
def test_factor_geometry_and_reverse_storage_are_bounded(n, r, k, monkeypatch):
    generator = torch.Generator().manual_seed(n * r)
    features = torch.randn((n, r), generator=generator, requires_grad=True)
    selected = _membership(tuple(range(k)), n)
    shapes, spectral, saved = [], [], []
    qr, singular_values = torch.linalg.qr, torch.linalg.svdvals

    def record(value, **flags):
        shapes.append(tuple(value.shape))
        return qr(value, **flags)

    def record_spectral(value):
        spectral.append(tuple(value.shape))
        return singular_values(value)

    def pack(tensor):
        saved.append(tensor.numel())
        return tensor

    monkeypatch.setattr(torch.linalg, "qr", record)
    monkeypatch.setattr(torch.linalg, "svdvals", record_spectral)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        score = _dpp.dpp_log_prob(features, selected)
    (gradient,) = torch.autograd.grad(score, features)
    assert gradient.isfinite().all()
    assert shapes == [(r, k), (n + r, min(n, r))]
    assert spectral == [(k, k), (max(n, r), min(n, r))]
    assert sum(saved) <= n + 8 * (n * r + k * r)
    shapes.clear()
    spectral.clear()
    impossible = torch.zeros_like(features)
    assert _dpp.dpp_log_prob(impossible, selected).isneginf()
    assert shapes == spectral == []


def test_small_empty_score_and_derivatives_at_a_repeated_spectrum():
    x = torch.tensor(1e-12, dtype=torch.float64, requires_grad=True)
    features = x * torch.eye(3, dtype=x.dtype)
    result = _dpp.dpp_log_prob(features, _membership((), 3))
    expected = -3 * x.square().log1p()
    torch.testing.assert_close(result, expected, atol=0, rtol=1e-14)
    actual = torch.autograd.grad(result, x, create_graph=True)[0]
    first = torch.autograd.grad(expected, x, create_graph=True)[0]
    torch.testing.assert_close(actual, first, atol=0, rtol=1e-14)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x)[0], torch.autograd.grad(first, x)[0]
    )


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_empty_ground_or_feature_axis_admits_only_empty_inventory(dtype):
    no_ground = torch.empty((0, 3), dtype=dtype, requires_grad=True)
    no_features = torch.empty((3, 0), dtype=dtype, requires_grad=True)
    for features in (no_ground, no_features):
        empty = torch.zeros(features.shape[0], dtype=torch.bool)
        result = _dpp.dpp_log_prob(features, empty)
        gradient = torch.autograd.grad(result, features)[0]
        assert (
            result == 0 and result.dtype == dtype and gradient.shape == features.shape
        )
    assert _dpp.dpp_log_prob(no_features, _membership((1,), 3)).isneginf()


def test_native_source_serializes_specializes_and_refuses_bad_arguments():
    source = load_source(RAW)
    wire = dumps(source.qiec)
    module = loads(wire)
    assert isinstance(module, QiecModule) and dumps(module) == wire
    for features in (
        torch.eye(2, dtype=torch.float64),
        torch.eye(3, 2, dtype=torch.float64),
    ):
        features.requires_grad_()
        membership = _membership((0,), len(features))
        result = run_program(
            module,
            "inventory",
            data={"features": features, "membership": membership},
            sites={},
            numbers=NumberDomain.of(features),
        )
        expected = _inventory_weights(features)
        score = (expected[(0,)] / sum(expected.values())).log()
        torch.testing.assert_close(result.value, score)
        torch.testing.assert_close(
            torch.autograd.grad(result.value, features)[0],
            torch.autograd.grad(score, features)[0],
        )
    with pytest.raises(ExecutionFailure, match="working range"):
        source.run("inventory", data={"features": [[math.nan]], "membership": [True]})
    with pytest.raises((KeyError, ExecutionFailure), match="shape|extent"):
        source.run("inventory", data={"features": [[1.0]], "membership": [True, False]})


@pytest.mark.parametrize(
    ("original", "replacement"),
    (
        ("Tensor[Bool]([n])", "Tensor[Real]([n])"),
        ("Tensor[Bool]([n])", "Tensor[Bool]([r])"),
        ("Tensor[Real]([n, r])", "Tensor[Real]([n])"),
    ),
)
def test_mismatched_tensor_operands_fail_in_checked_source(original, replacement):
    with pytest.raises(QiecDiagnosticError, match="same ground-set extent"):
        load_source(RAW.replace(original, replacement))


def test_untyped_operands_cannot_take_the_shape_of_a_consumer():
    source = (
        RAW.replace("features : Tensor[Real]([n, r]), ", "")
        .replace(
            "let mass = dpp_log_prob(features, membership)",
            "let mass = sum(dpp_log_prob(features, membership) + offsets)",
        )
        .replace("[n : Nat, r : Nat]", "[n : Nat]")
        .replace(
            "membership : Tensor[Bool]([n]))",
            "membership : Tensor[Bool]([n]), offsets : Tensor[Real]([n]))",
        )
    )
    with pytest.raises(
        QiecDiagnosticError, match="features.*needs a real feature matrix shape"
    ):
        load_source(source)


def test_target_refusals_are_source_located_and_reachable_only():
    source = (
        SOURCE
        + """
program ordinary : Vowel -> Result
    let x <- sample Normal(loc=0.0, scale=1.0)
    return x

export ordinary
"""
    )
    authored = parse(source)
    checked = Compiler(authored).qiec_module
    for target in available_targets():
        expected = "qiec:capability:dpp-log-prob:vowel_inventory"
        diagnostics = target_diagnostics(checked, authored, target)
        diagnostic = next(item for item in diagnostics if item.code == expected)
        assert diagnostic.line == 8
        with pytest.raises(UnsupportedConstruct) as refusal:
            transpile(parse(SOURCE), target=target)
        assert expected in refusal.value.kinds
    assert transpile(
        parse(source.replace("export vowel_inventory\n", "")), target="stan"
    )


def test_paper_aligned_prototype_model_matches_checked_and_fitting_gradients():
    formants = torch.tensor(
        [[0.0, 0.0], [0.5, 0.7], [1.0, -0.5], [0.7, 0.25]], dtype=torch.float64
    )
    centers = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    data = {
        "formants": formants,
        "centers": centers,
        "membership": _membership((0, 2), 4),
    }
    compiled = load_source(SOURCE)
    specification = Model(SOURCE)
    bound = specification.bind(data)
    scale = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    for _ in range(3):
        feature_oracle = (
            scale - (formants[:, None] - centers).square().sum(-1) / 2
        ).exp()
        weights = _inventory_weights(feature_oracle)
        likelihood = (weights[(0, 2)] / sum(weights.values())).log()
        prior = -2 * scale.square() - math.log(0.5 * math.sqrt(2 * math.pi))
        expected = likelihood + prior
        reference = compiled.run(
            "vowel_inventory", data=data, sites={"log_scale": scale.detach()}
        )
        native = run_program(
            compiled.qiec,
            "vowel_inventory",
            data=data,
            sites={"log_scale": scale},
            distributions=TensorBackend(),
        )
        trace = bound.trace({"log_scale": scale})
        torch.testing.assert_close(reference.log_joint, expected)
        torch.testing.assert_close(reference.value, likelihood)
        torch.testing.assert_close(native.log_joint, expected)
        torch.testing.assert_close(trace.log_joint.squeeze(), expected)
        (expected_gradient,) = torch.autograd.grad(expected, scale)
        (native_gradient,) = torch.autograd.grad(native.log_joint, scale)
        (trace_gradient,) = torch.autograd.grad(trace.log_joint.sum(), scale)
        torch.testing.assert_close(native_gradient, expected_gradient)
        torch.testing.assert_close(trace_gradient, expected_gradient)
        with torch.no_grad():
            scale.add_(0.05 * trace_gradient)
    fit = specification.fit(data, method=VariationalMethod(num_steps=5, seed=81))
    assert len(fit.losses) == 5 and all(math.isfinite(loss) for loss in fit.losses)
