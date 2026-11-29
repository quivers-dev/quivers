"""Execute the selected nominal pullback through the native and target plans."""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ComputationId,
    EffectLawBundle,
    ExecutionFailure,
    KernelError,
    PullbackRequest,
    checked_effect_plan,
    dumps,
    host_value,
    loads,
)
from quivers.transpile import UnsupportedConstruct
from quivers.transpile._entry import _emit_target
from quivers.transpile.ir import IRProgram
from quivers.transpile.qiec_ir import project_for_target
from tests.qiec.test_multishot_reverse_diff import _source as _binary_source
from tests.qiec.test_nominal_reverse_diff import _GRAPH
from tests.qiec.test_nominal_reverse_diff import _module as _linear_source
from tests.qiec.test_nominal_reverse_quotient import _SOURCE as _QUOTIENT_SOURCE


def _plan(module):
    (owner,) = module.computations
    return checked_effect_plan(EffectLawBundle(module=module, obligations=()), owner.id)


def _request(module, instance, *, mode="linear"):
    (owner,) = module.computations
    handler = next(item for item in module.handlers if item.name == "reverse")
    chosen = next(item for item in module.instances if item.name == instance)
    (constructor,) = module.constructors
    return PullbackRequest(
        owner.id, chosen.entry.instance, handler.id, constructor.id, mode
    )


def _entry(artifact, name):
    namespace = {}
    exec(artifact.code, namespace)
    return namespace["qiec_" + name]


def test_explicit_plan_executes_native_and_emitted_linear_pullback():
    pytest.importorskip("pyro")
    module = _linear_source()
    plan = _plan(module)
    request = _request(module, "reverse_scope")
    (ordinary,) = plan.stages
    assert ordinary.stage == "reference"
    assert ordinary.obstacle is not None and ordinary.obstacle.kind == "foreign"
    ordinary_target = plan.target_evidence("pyro")
    assert ordinary_target.projection == "source"
    ir = project_for_target(module, plan.discharge, "pyro")
    ordinary_bytes = _emit_target(
        IRProgram(name=ir.module, inputs=(), body=(), module=ir), "pyro"
    )
    assert sha256(ordinary_bytes).hexdigest() == ordinary_target.artifact_digest
    ordinary_namespace = {}
    exec(ordinary_bytes, ordinary_namespace)
    with pytest.raises(KeyError, match="missing QIEC handler attachment"):
        ordinary_namespace["qiec_objective"](2.0, 3.0)

    selected = plan.select_pullback(request)
    assert selected.stage == "immutable-pullback"
    (owner,) = selected.executable.computations
    assert owner.id == request.computation and owner.name == "objective"
    assert not selected.executable.handlers
    assert loads(dumps(selected.executable)) == selected.executable
    artifact = selected.emit_target("pyro")
    assert artifact.request == request
    assert artifact.artifact_digest == sha256(artifact.code).hexdigest()
    assert plan.verify_pullback_target(request, "pyro", artifact) == artifact
    emitted = _entry(artifact, owner.name)

    for x, y in ((2, 3), (Fraction(5, 4), Fraction(-3, 2)), (0, -2)):
        # For f = (2 x y) x, the intermediate adjoints are 2x and x.
        expected = (2 * x * x * y, 4 * x * y, 2 * x * x, 2 * x, x, 1)
        point = tuple(map(float, (x, y)))
        native = selected.run(point)
        assert host_value(native.value) == expected
        a, b = (
            torch.tensor(value, dtype=torch.float64, requires_grad=True)
            for value in point
        )
        output = emitted(a, b)
        differentiable = 2 * a.square() * b
        independent = torch.autograd.grad(differentiable, (a, b))
        assert (
            tuple(
                float(value.detach()) if isinstance(value, torch.Tensor) else value
                for value in output
            )
            == expected
        )
        assert tuple(float(value) for value in independent) == expected[1:3]


def test_explicit_binary_fork_keeps_both_ordered_cotangent_contributions():
    pytest.importorskip("pyro")
    compiler = Compiler(parse(_binary_source(right=2)), module_name="pullback-binary")
    module = compiler.qiec_module
    assert module is not None
    plan = compiler.effect_plan("objective")
    request = _request(module, "d", mode="binary-fork")
    selected = plan.select_pullback(request)
    emitted = _entry(selected.emit_target("pyro"), "objective")
    for point in (-2.0, 0.0, 1.25):
        x = torch.tensor(point, dtype=torch.float64, requires_grad=True)
        f = 4 * x**4
        (gradient,) = torch.autograd.grad(f, (x,))
        square = point * point
        expected = (
            f.item(),
            gradient.item(),
            8 * square,
            2 * square**2,
            2 * square,
            2 * square**2,
            2 * square,
            1,
        )
        assert host_value(selected.run((point,)).value) == emitted(point) == expected
    with pytest.raises(KernelError):
        plan.select_pullback(replace(request, mode="linear"))


def test_verification_binds_original_source_even_when_emission_bytes_are_equal():
    pytest.importorskip("pyro")
    module = _linear_source()
    request = _request(module, "reverse_scope")
    source = _plan(module)
    selected = source.select_pullback(request)
    artifact = selected.emit_target("pyro")
    with pytest.raises(ValueError, match="must carry emitted bytes"):
        source.verify_pullback_target(request, "pyro", replace(artifact, code="source"))
    for changed in (
        replace(artifact, request=replace(request, mode="binary-fork")),
        replace(artifact, target="numpyro"),
        replace(artifact, code=artifact.code + b"\n"),
    ):
        with pytest.raises(ValueError, match="differs from the checked source"):
            source.verify_pullback_target(request, "pyro", changed)

    # The alternate declaration is absent from the pure emitted graph.
    changed_source = module.with_(
        instances=tuple(item for item in module.instances if item.name != "alias")
    )
    independent = _plan(changed_source)
    chosen = independent.select_pullback(request)
    assert chosen.emit_target("pyro").code == artifact.code
    assert chosen.source_digest != artifact.source_digest
    with pytest.raises(ValueError, match="differs from the checked source"):
        independent.verify_pullback_target(request, "pyro", artifact)

    new_body = _linear_source(
        _GRAPH.replace("mul(4, double, first)", "mul(4, double, second)")
    )
    altered = _plan(new_body)
    altered_route = altered.select_pullback(request)
    assert host_value(altered_route.run((2, 3)).value) == (36, 18, 24, 6, 3, 1)
    with pytest.raises(ValueError, match="differs from the checked source"):
        altered.verify_pullback_target(request, "pyro", artifact)


def test_selection_refuses_a_different_owner_instance_or_trace_request():
    module = _linear_source()
    plan = _plan(module)
    request = _request(module, "reverse_scope")
    with pytest.raises(ValueError, match="this checked source entry"):
        plan.select_pullback(
            replace(request, computation=ComputationId.derive("different-owner"))
        )
    with pytest.raises(KernelError, match="one closed named handler"):
        plan.select_pullback(_request(module, "alias"))
    with pytest.raises(ValueError, match="unknown pullback mode"):
        plan.select_pullback(replace(request, mode="other"))
    with pytest.raises(KernelError) as trace:
        plan.select_pullback(replace(request, observation="addressed-trace"))
    assert trace.value.code == "qiec-pullback-observation"


def test_target_selection_checks_the_real_strict_division_capability_and_domain():
    pytest.importorskip("pyro")
    compiler = Compiler(parse(_QUOTIENT_SOURCE), module_name="pullback-quotient")
    module = compiler.qiec_module
    assert module is not None
    selected = compiler.effect_plan("quotient").select_pullback(_request(module, "r"))
    with pytest.raises(UnsupportedConstruct) as unknown:
        selected.emit_target("unregistered-target")
    assert unknown.value.kinds[0].startswith("target:unknown:unregistered-target:")
    with pytest.raises(UnsupportedConstruct) as stan:
        selected.emit_target("stan")
    assert "qiec:capability:strict-scalar-division:quotient" in stan.value.kinds

    emitted = _entry(selected.emit_target("pyro"), "quotient")
    assert (
        host_value(selected.run((3, 2)).value) == emitted(3, 2) == (1.5, 0.5, -0.75, 1)
    )
    with pytest.raises(ExecutionFailure, match="qiec-forward-division-domain"):
        selected.run((3, 0))
    with pytest.raises(ValueError, match="qiec-forward-division-domain"):
        emitted(3, 0)
