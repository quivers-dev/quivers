"""Execute a typed lexical proof prefix under its authored handler."""

from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path

import pytest
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import loads as load_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import RANDOM_SAMPLE, QiecModule, dumps, loads, run_program


def _source() -> str:
    reference = Path(__file__).resolve().parents[2] / "docs/api/qiec/rules.md"
    section = reference.read_text().split("### Handling a prefixed chart proof", 1)[1]
    return section.split('source = """\n', 1)[1].split('"""', 1)[0]


def _checked(source: str) -> QiecModule:
    module = load_source(source).qiec
    assert isinstance(module, QiecModule)
    decoded = loads(dumps(module))
    assert isinstance(decoded, QiecModule) and decoded == module
    return decoded


def _measure(module, point, draws, *, scope_outside=False):
    inside, outside = inputs = tuple(
        torch.tensor(float(x), dtype=torch.float64, requires_grad=True) for x in point
    )
    setting = point[int(scope_outside)]
    reader = next(effect for effect in module.effects if effect.ref.name == "Inspect")
    (read,) = reader.operations
    (instance,) = [item.entry for item in module.instances if item.name == "cell"]
    atoms, traces, weighted = {}, {}, []
    for choices in product((False, True), repeat=draws):
        sites = (
            {"lexical": choices[0]}
            if draws == 1
            else {f"lexical@{i}": choice for i, choice in enumerate(choices)}
        )
        run = run_program(
            module,
            "read_prefix",
            data={"sentence": ("x", "y"), "inside": inside, "outside": outside},
            sites=sites,
            distributions=TensorBackend(),
        )
        agree = choices[0] == choices[-1]
        value = 10 * point[1] + 3 * setting + 2 + int(choices[0]) + int(agree)
        mass = prod(setting if outcome else 1 - setting for outcome in choices)
        torch.testing.assert_close(run.value, inside.new_tensor(float(value)))
        torch.testing.assert_close(run.log_joint.exp(), inside.new_tensor(float(mass)))
        atoms[choices] = Fraction(run.value.item())
        weighted.append(run.value * run.log_joint.exp())

        events = [
            detail
            for event in run.result.trace
            if event.event == "operation.requested"
            and (detail := event.detail)["operation"]
            in {str(read.id), str(RANDOM_SAMPLE)}
        ]
        assert tuple(item["operation"] for item in events) == (
            str(read.id),
            *((str(read.id), str(RANDOM_SAMPLE), str(read.id)) * draws),
        )
        assert all(
            item["instance"] == str(instance.instance)
            for item in events
            if item["operation"] == str(read.id)
        )
        addresses = tuple(item["address"] for item in events)
        assert len(set(addresses)) == 1 + 3 * draws
        assert all(shots == () for _, _, shots in addresses)
        assert all("reflect_child#" not in name for _, name in addresses[0][1])
        assert all(
            sum(name.startswith("reflect_child#") for _, name in frames)
            == int(not scope_outside)
            for _, frames, _ in addresses[1:]
        )
        traces[choices] = addresses

    mean = torch.stack(weighted).sum()
    gradient = torch.autograd.grad(mean, inputs, allow_unused=True)
    return (
        mean.detach(),
        tuple(
            lane if lane is not None else argument.new_zeros(())
            for lane, argument in zip(gradient, inputs, strict=True)
        ),
        atoms,
        traces,
    )


def _assert_moment(mean, gradient, oracle, slopes):
    torch.testing.assert_close(
        mean, mean.new_tensor(float(oracle)), rtol=1e-13, atol=1e-13
    )
    torch.testing.assert_close(
        torch.stack(gradient),
        mean.new_tensor([float(item) for item in slopes]),
        rtol=1e-13,
        atol=1e-13,
    )


def test_chart_prefix_selects_the_handler_before_interpreting_its_ordered_child():
    source = _source()
    before = (
        "    handle cell with read_env(inside) in\n"
        "        meaning[a, b, Wrap(S), lex](child)"
    )
    assert source.count(before) == 1
    moved = source.replace(
        ") : Real !{random} =\n" + before,
        ") : Real !{cell, random} =\n    meaning[a, b, Wrap(S), lex](child)",
    )
    assert moved != source
    ordinary = _checked(source)
    outside_only = _checked(moved)
    point = (Fraction(1, 4), Fraction(1, 4))
    a, b = point
    mean, gradients, atoms, traces = _measure(ordinary, point, 1)
    moved_mean, moved_gradients, moved_atoms, moved_traces = _measure(
        outside_only, point, 1, scope_outside=True
    )
    _assert_moment(mean, gradients, 10 * b + 4 * a + 3, (4, 10))
    _assert_moment(moved_mean, moved_gradients, 14 * b + 3, (0, 14))
    assert atoms == moved_atoms
    for choices, addresses in traces.items():
        assert moved_traces[choices] == tuple(
            (
                site,
                tuple(
                    pair for pair in frames if not pair[1].startswith("reflect_child#")
                ),
                shots,
            )
            for site, frames, shots in addresses
        )


def test_prefix_copies_the_value_and_an_extra_interpretation_changes_its_law():
    source = _source()
    before = "let second = first"
    assert source.count(before) == 1
    repeated = source.replace(
        before, "let second <- reflect_child[a, b](child, inside)"
    )
    point = (Fraction(1, 4), Fraction(4))
    a, b = point
    mean, gradients, atoms, original_traces = _measure(_checked(source), point, 1)
    other, other_gradients, other_atoms, repeated_traces = _measure(
        _checked(repeated), point, 2
    )
    expect = 10 * b + 4 * a + 3
    _assert_moment(mean, gradients, expect, (4, 10))
    _assert_moment(other, other_gradients, expect - 2 * a * (1 - a), (2 + 4 * a, 10))
    for bit in (False, True):
        assert other_atoms[bit, bit] == atoms[bit,]
        assert other_atoms[bit, not bit] == atoms[bit,] - 1
        assert repeated_traces[bit, bit][:4] == original_traces[bit,]
        assert len(repeated_traces[bit, bit]) == len(original_traces[bit,]) + 3


def test_reflection_requires_the_original_prefixed_proof_index():
    source = _source()
    before = "meaning[a, b, Wrap(S), lex](child)"
    assert source.count(before) == 1
    erased = source.replace(before, "meaning[a, b, S, lex](child)")
    with pytest.raises(QiecDiagnosticError, match="expected Prefix__SpanProof"):
        load_source(erased)
