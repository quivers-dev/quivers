"""Integer lexemes retain exact values through each program boundary."""

import math

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads, lower_qvr_to_qiec, module_to_source, parse
from quivers.dsl.ast_nodes import DrawArgScalar, LetExprLiteral, ProgramDecl
from quivers.dsl.ast_nodes.program_steps import atom_to_draw_arg
from quivers.dsl.program_templates import draw_argument_expression
from quivers.dsl.step_resolution import ResolvedDist, _atom_to_text
from quivers.qiec import run_named
from quivers.transpile.ir import IRArgNumber


@pytest.mark.parametrize("number", [2**24 + 1, 2**53, 2**53 + 1, 2**63 - 1, -(2**63)])
def test_integer_expression_parse_emit_and_reference_are_exact(number):
    source = f"define exact() : Int !{{}} =\n    return {number}\n"
    rendered = module_to_source(parse(source))
    assert str(number) in rendered
    assert module_to_source(parse(rendered)) == rendered
    assert run_named(lower_qvr_to_qiec(parse(rendered)), "exact").value == number


@pytest.mark.parametrize("number", [2**53 + 1, 2**63 - 1])
def test_draw_wire_and_template_actuals_preserve_large_integer(number):
    argument = atom_to_draw_arg(number)
    assert isinstance(argument, DrawArgScalar)
    assert isinstance(argument.value, int) and argument.value == number
    expression = draw_argument_expression(argument)
    assert isinstance(expression, LetExprLiteral)
    assert expression.integral and expression.value == number
    resolved = ResolvedDist(
        family="Binomial", args=(number, 0.5), original_morphism_name="Binomial"
    )
    assert resolved.args[0] == number and isinstance(resolved.args[0], int)
    assert _atom_to_text(number) == str(number)
    lowered = IRArgNumber(value=number)
    assert isinstance(lowered.value, int) and lowered.value == number


@pytest.mark.parametrize("number", [2**53 + 1, 2**63 - 1])
@pytest.mark.parametrize(
    "surface", ["inline", "let", "program", "python", "computation"]
)
def test_trial_bound_rejects_exact_authored_integer_before_rounding(number, surface):
    if surface == "inline":
        body = f"    observe y : Row <- Binomial(total_count={number}, probs=0.5)\n    return y\n"
        declarations = ""
    elif surface == "let":
        body = f"    let n = {number}\n    observe y : Row <- Binomial(total_count=n, probs=0.5)\n    return y\n"
        declarations = ""
    elif surface == "computation":
        declarations = f"define count() : Int !{{}} =\n    return {number}\n"
        body = "    let n <- count()\n    observe y : Row <- Binomial(total_count=n, probs=0.5)\n    return y\n"
    else:
        declarations = "program part(n : Nat) : Row -> Row\n    observe y : Row <- Binomial(total_count=n, probs=0.5)\n    return y\n"
        if surface == "program":
            body = f"    let z <- program part({number})\n    return z\n"
        else:
            with pytest.raises(ValueError, match="2\\*\\*53"):
                compiled = loads(
                    "object Row : FinSet 1\n" + declarations + "export part\n"
                )
                compiled.part(number)
            return
    source = (
        "object Row : FinSet 1\n"
        + declarations
        + "program main : Row -> Row\n"
        + body
        + "export main\n"
    )
    with pytest.raises(ValueError, match="2\\*\\*53"):
        compiled = loads(source)
        # Computed values are checked by the native family at execution.
        compiled.morphism.log_joint(torch.zeros(1, 1), {"y": torch.zeros(1)})


def test_integer_draw_literal_roundtrip_keeps_its_ast_numeric_kind():
    number = 2**53 + 1
    source = f"object Row : FinSet 1\nprogram main : Row -> Row\n    observe y : Row <- Binomial(total_count={number}, probs=0.5)\n    return y\nexport main\n"
    module = parse(module_to_source(parse(source)))
    program = next(item for item in module.statements if isinstance(item, ProgramDecl))
    assert str(number) in module_to_source(module)
    assert program.draws


_TRIALS = """object Row : FinSet 1
object Counts : Int

program part[n : Nat] : Row -> Counts
    observe y : Row <- Binomial(total_count=n, probs=0.25)
    return y
define applied = part[{number}]()
export applied
"""


def test_a_static_extent_read_as_a_count_is_the_number_applied():
    """``n`` read as a value is the integer the application gives."""
    model = loads(_TRIALS.format(number=4)).morphism
    assert isinstance(model, MonadicProgram)
    joint = model.log_joint(torch.zeros(1, 1), {"y": torch.tensor([3])})
    expected = math.log(4 * 0.25**3 * 0.75)
    assert float(joint) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("written", ["the-static-argument", "the-value"])
def test_a_count_float64_cannot_hold_is_refused(written):
    """The capacity refuses a count alike through a binder and written."""
    source = _TRIALS.format(number=2**53 + 1)
    if written == "the-value":
        source = source.replace("total_count=n", f"total_count={2**53 + 1}")
    with pytest.raises(ValueError, match="exact float64 integer capacity 2\\*\\*53"):
        loads(source)
