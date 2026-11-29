"""Named family operands evaluate before a target adapts their parameter order."""

import pytest

from quivers.dsl import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec import EvaluationError, Evaluator
from quivers.transpile import transpile


SOURCE = """\
define scalar_law() : Sampleable[Real] !{} =
    return Truncated(high=log(-1.0), low=sqrt(-1.0), base=Normal(loc=0.0, scale=1.0))
export scalar_law
"""


def test_target_parameter_order_does_not_change_the_first_partial_error():
    parsed = parse(SOURCE)
    core = lower_qvr_to_qiec(parsed)
    with pytest.raises(EvaluationError, match="primitive 'log' failed"):
        Evaluator().evaluate(core.computations[0].body)

    namespace = {}
    exec(transpile(parsed, target="pyro"), namespace)
    names = []
    implementation = namespace["_qvr_qiec_primitive"]

    def observe(name, arguments):
        names.append(name)
        return implementation(name, arguments)

    namespace["_qvr_qiec_primitive"] = observe
    with pytest.raises(ValueError, match="positive input"):
        namespace["qiec_scalar_law"]()
    assert names == ["log"]


def test_target_parameter_adaptation_does_not_mask_the_later_operand_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = """\
define scalar_law() : Sampleable[Real] !{} =
    return MixtureNormal(weights=[-1.0, 2.0], loc=[log(-1.0), 0.0], scale=[1.0, 1.0])
export scalar_law
"""
    parsed = parse(source)
    core = lower_qvr_to_qiec(parsed)
    with pytest.raises(EvaluationError, match="primitive 'log' failed"):
        Evaluator().evaluate(core.computations[0].body)

    namespace = {}
    exec(transpile(parsed, target="pyro"), namespace)

    def invalid_weights(*args, **kwargs):
        raise AssertionError(
            "target tried to instantiate Categorical before evaluating loc"
        )

    monkeypatch.setattr(namespace["pyro"].distributions, "Categorical", invalid_weights)
    with pytest.raises(ValueError, match="positive input"):
        namespace["qiec_scalar_law"]()
