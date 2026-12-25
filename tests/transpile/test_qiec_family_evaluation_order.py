"""Named family operands evaluate before a target adapts their parameter order."""

import pytest

from quivers.dsl import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec import EvaluationError, Evaluator
from quivers.transpile import transpile


SOURCE = """\
define scalar_law(bad : Real) : Sampleable[Real] !{} =
    return MixtureNormal(loc=[log(bad), 0.0], weights=[sqrt(bad), 0.5], scale=[1.0, 1.0])
export scalar_law
"""


def test_target_parameter_order_does_not_change_the_first_partial_error():
    parsed = parse(SOURCE)
    law = lower_qvr_to_qiec(parsed).computations[0]
    with pytest.raises(EvaluationError, match="primitive 'log' failed"):
        Evaluator().evaluate(law.body, {law.parameters[0]: -1.0})

    namespace = {}
    exec(transpile(parsed, target="pyro"), namespace)
    names = []
    implementation = namespace["_qvr_qiec_primitive"]

    def observe(name, arguments):
        names.append(name)
        return implementation(name, arguments)

    namespace["_qvr_qiec_primitive"] = observe
    with pytest.raises(ValueError, match="positive input"):
        namespace["qiec_scalar_law"](-1.0)
    assert names == ["log"]


def test_target_parameter_adaptation_does_not_mask_the_later_operand_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = """\
define scalar_law(bad : Real) : Sampleable[Real] !{} =
    return MixtureNormal(weights=[bad, 2.0], loc=[log(bad), 0.0], scale=[1.0, 1.0])
export scalar_law
"""
    parsed = parse(source)
    law = lower_qvr_to_qiec(parsed).computations[0]
    with pytest.raises(EvaluationError, match="primitive 'log' failed"):
        Evaluator().evaluate(law.body, {law.parameters[0]: -1.0})

    namespace = {}
    exec(transpile(parsed, target="pyro"), namespace)

    def invalid_weights(*args, **kwargs):
        raise AssertionError(
            "target tried to instantiate Categorical before evaluating loc"
        )

    monkeypatch.setattr(namespace["pyro"].distributions, "Categorical", invalid_weights)
    with pytest.raises(ValueError, match="positive input"):
        namespace["qiec_scalar_law"](-1.0)


def test_target_retains_validation_during_a_nested_operand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = """\
define scalar_law(bad : Real) : Sampleable[Real] !{} =
    return Normal(loc=weight_value(log_mass(Normal(loc=0.0, scale=bad))), scale=sqrt(bad))
export scalar_law
"""
    parsed = parse(source)
    law = lower_qvr_to_qiec(parsed).computations[0]
    with pytest.raises(
        EvaluationError, match="Normal scale must be a finite positive real number"
    ):
        Evaluator().evaluate(law.body, {law.parameters[0]: -1.0})

    namespace = {}
    exec(transpile(parsed, target="pyro"), namespace)
    normal = namespace["pyro"].distributions.Normal

    def validate_normal(*args, **kwargs):
        return normal(*args, **kwargs, validate_args=True)

    monkeypatch.setattr(namespace["pyro"].distributions, "Normal", validate_normal)
    with pytest.raises(ValueError, match="Expected parameter scale"):
        namespace["qiec_scalar_law"](-1.0)
