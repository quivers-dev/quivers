"""Checked law values bind named parameters and retain the measure contract."""

import math
from pathlib import Path

import pytest

from quivers.dsl import loads, module_to_source, parse
from quivers.dsl.ast_nodes import LetExprCall, LetExprVar
from quivers.dsl.composite_lets import POSITIONS_BUNDLE, positions_let_call
from quivers.dsl.qiec_lowering import QiecDiagnosticError, lower_qvr_to_qiec
from quivers.qiec import Evaluator
from quivers.transpile import transpile


def _evaluate_weight(expression: str) -> float:
    source = f"define query() : LogWeight !{{}} =\n    return {expression}\n"
    parsed = parse(source)
    checked = lower_qvr_to_qiec(parsed)
    reemitted = lower_qvr_to_qiec(parse(module_to_source(parsed)))
    result = float(Evaluator().evaluate(checked.computations[0].body))
    assert float(Evaluator().evaluate(reemitted.computations[0].body)) == result
    return result


def test_nested_independent_arguments_keep_the_event_axes():
    actual = _evaluate_weight(
        "log_prob(Independent(reinterpreted_batch_ndims=1, "
        "base=Normal(scale=0.8, loc=[0.0, 0.3])), [0.2, 0.5])"
    )
    expected = -math.log(2.0 * math.pi * 0.8**2) - (0.2 / 0.8) ** 2
    assert actual == pytest.approx(expected, abs=1e-6)


def test_log_rate_parameterization_keeps_the_count_probability():
    actual = _evaluate_weight(
        "log_prob(COMPoisson(log_rate=log(1.5), dispersion=1.0), 2)"
    )
    expected = -1.5 + 2.0 * math.log(1.5) - math.log(2.0)
    assert actual == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    ("endpoint", "expected"), [("false", -math.inf), ("true", 0.0)]
)
def test_restriction_respects_the_endpoint_of_a_point_mass(endpoint, expected):
    assert (
        _evaluate_weight(
            "log_mass(Restrict(base=PointMass(value=2.0), low=2.0, "
            f"lower_closed={endpoint}))"
        )
        == expected
    )


def test_constructing_a_law_and_reading_its_density_are_pure_program_bindings():
    source = """\
object Out : Real 1
program model : Out -> Out
    let d = Normal(loc=0.25, scale=2.0)
    let p = weight_value(log_prob(d, 0.0))
    return p
export model
"""
    entry = loads(source).run("model", data={"out": (0.0,)})
    assert float(entry.value) == pytest.approx(
        -math.log(2.0 * math.sqrt(2.0 * math.pi)) - 0.5 * (0.25 / 2.0) ** 2
    )
    assert entry.log_joint == 0.0


@pytest.mark.parametrize(
    "expression",
    ["Normal(loc=0.0, 1.0)", "Normal(loc=0.0, loc=1.0)", "Normal(scale=1.0)"],
)
def test_invalid_family_parameterizations_keep_the_constructor_location(expression):
    source = f"define invalid() : Sampleable[Real] !{{}} =\n    return {expression}\n"
    with pytest.raises(QiecDiagnosticError) as caught:
        lower_qvr_to_qiec(parse(source))
    assert caught.value.code == "qiec-distribution"
    assert (caught.value.line, caught.value.column) == (2, 11)


def test_positional_arguments_are_refused_only_for_resolved_family_values():
    ordinary = """\
define Normal(x : Real) : Real !{} =
    return x + 1.0
define caller() : Real !{} =
    Normal(0.25)
"""
    module = lower_qvr_to_qiec(parse(ordinary))
    assert module.computations[1].body.name == "Normal"

    positional_family = """\
define law() : Sampleable[Real] !{} =
    return Normal(0.0, 1.0)
"""
    with pytest.raises(QiecDiagnosticError, match="schema of named arguments"):
        lower_qvr_to_qiec(parse(positional_family))


def test_scan_does_not_discard_argument_names_before_expansion():
    path = (
        Path(__file__).resolve().parents[2]
        / "docs/examples/source/stochastic_volatility.qvr"
    )
    source = path.read_text()
    assert source.count("let h_last <- sample run_all") == 1
    source = source.replace(
        "let h_last <- sample run_all",
        "let h_last = scan(unknown=sv_step, wrong=val, ignored=h0)",
    )
    parsed = parse(source)
    for compile_source in (
        lambda: lower_qvr_to_qiec(parsed),
        lambda: loads(source),
        lambda: transpile(parsed, target="pyro"),
    ):
        with pytest.raises(QiecDiagnosticError, match=r"named arguments.*'scan'"):
            compile_source()


def test_internal_position_bundles_do_not_discard_argument_names():
    call = LetExprCall(
        func=POSITIONS_BUNDLE,
        args=(LetExprVar(name="a"), LetExprVar(name="b")),
        arg_names=("wrong", "ignored"),
    )
    assert positions_let_call(call) is None


@pytest.mark.parametrize(
    ("callee", "source"),
    [
        (
            "parse_outcomes",
            "object Out : Real 1\nprogram f : Out -> Out\n"
            "    let r = parse_outcomes(unknown=chart, tokens=words)\n"
            "    return r\nexport f\n",
        ),
        (
            "encode",
            "loss bound\n    -decoder.log_prob(term, encode(wrong=term))\n",
        ),
        (
            "map",
            "define f() : Tensor[Real]([1]) !{} =\n"
            "    return map(values=[1.0], transform=x -> x)\n",
        ),
    ],
)
def test_deduction_structural_and_collection_special_forms_cannot_drop_names(
    callee, source
):
    with pytest.raises(QiecDiagnosticError, match=rf"named arguments.*'{callee}'"):
        lower_qvr_to_qiec(parse(source))
