"""A program's static arguments are read by the binders they meet, whatever their form.

A draw from a program writes its statics with the type grammar: a size at
an index binder may be a sum or product of sizes, and a type at a type
binder may be a product or a finite type. The compiled runtime and the
checker read each one as its binder reads it, and the compiler's internal
draws carry the statics apart from the runtime arguments.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import CompileError, loads, parse
from quivers.program import Program
from quivers.dsl.ast_nodes import (
    BindStep,
    DrawArgName,
    DrawStep,
    Module,
    ProgramDecl,
    QiecIndexLiteral,
    QiecProductType,
    QiecSumType,
    QiecTypeName,
    SampleStep,
    TypeName,
)
from quivers.dsl.emit import module_to_source, static_argument_to_source
from quivers.dsl.program_templates import TemplateError, validate_program_application
from quivers.dsl.qiec_lowering import QiecDiagnosticError, lower_qvr_to_qiec
from quivers.inference.trace import trace
from quivers.qiec.content_hash import module_hashes
from quivers.qiec.types import render_static

HEAD = "object Row : FinSet 3\nobject Out : Real 1\n"
SUB = """program sub[n : Nat](scale : Real) : n -> Out
    let z : n <- sample Normal(loc=0.0, scale=scale)
    return z
"""


def _program(program: Program) -> MonadicProgram:
    morphism = program.morphism
    assert isinstance(morphism, MonadicProgram)
    return morphism


def _density(
    program: Program, values: torch.Tensor, **data: torch.Tensor | float
) -> torch.Tensor:
    recorded = trace(
        _program(program), torch.zeros(1, 1), observations={"z": values, **data}
    )
    assert recorded.log_joint is not None
    return recorded.log_joint.sum()


def _normal(values: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return torch.distributions.Normal(0.0, sigma).log_prob(values).sum()


@pytest.mark.parametrize(("written", "size"), [("1 + 2", 3), ("2 * 2", 4), ("3", 3)])
def test_a_closed_size_expression_sizes_the_drawn_program(
    written: str, size: int
) -> None:
    program = loads(
        HEAD + SUB + f"define applied = sub[{written}](sigma)\nexport applied\n"
    )
    sigma = torch.tensor(0.7)
    values = torch.linspace(-0.5, 0.5, size)
    torch.testing.assert_close(
        _density(program, values, sigma=sigma), _normal(values, sigma)
    )
    with pytest.raises(
        ValueError, match=f"not divisible by the plate index size {size}$"
    ):
        _density(program, torch.zeros(size + 1), sigma=sigma)


def test_a_size_over_the_enclosing_binder_sizes_the_inlined_program() -> None:
    source = (
        HEAD
        + SUB
        + """program outer[m : Nat](scale : Real) : m -> Out
    let z <- program sub[m + 1](scale)
    return z

define applied = outer[2](sigma)
export applied
"""
    )
    program = loads(source)
    sigma = torch.tensor(0.4, requires_grad=True)
    values = torch.tensor((0.1, -0.2, 0.3))
    actual = _density(program, values, sigma=sigma)
    expected = _normal(values, sigma)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, sigma, retain_graph=True)[0],
        torch.autograd.grad(expected, sigma)[0],
    )
    factory = loads(
        source.replace(
            "define applied = outer[2](sigma)\nexport applied\n", "export outer\n"
        )
    )
    torch.testing.assert_close(
        _density(factory.templates["outer"](m=3, scale=1.0), torch.zeros(4)),
        torch.tensor(-2 * math.log(2 * math.pi)),
    )


def test_a_product_type_is_one_static_type_argument() -> None:
    source = (
        HEAD
        + """program typed_identity[A : Type](x : A) : Row -> Out * Out
    return x

define applied = typed_identity[Real * Real](pair)
export applied
"""
    )
    program = _program(loads(source))
    assert render_static(program.host_data_types["pair"]) == "Product2[Real, Real]"
    assert [
        (name, render_static(type_)) for name, type_ in program.host_output_types
    ] == [("x", "Product2[Real, Real]")]
    with pytest.raises(
        TypeError,
        match=r"^the program returns 'x' of type Product2\[Real, Real\], which a host",
    ):
        trace(program, torch.zeros(1, 1), observations={"pair": [1.5, -2.0]})


def test_a_tensor_type_is_one_static_type_argument() -> None:
    source = (
        HEAD
        + """program typed_identity[A : Type](x : A) : Row -> Row
    return x

define applied = typed_identity[Real[Fin 3]](v)
export applied
"""
    )
    program = _program(loads(source))
    values = torch.tensor((1.0, -2.0, 0.5))
    result = trace(program, torch.zeros(1, 1), observations={"v": values})
    assert isinstance(result.output, torch.Tensor)
    torch.testing.assert_close(result.output, values)


def test_a_finite_type_is_one_static_type_argument() -> None:
    source = (
        HEAD
        + """program typed_identity[A : Type](x : A) : Row -> Row
    return x

define applied = typed_identity[Fin 3](position)
export applied
"""
    )
    program = _program(loads(source))
    assert render_static(program.host_data_types["position"]) == "Fin 3"
    assert [
        (name, render_static(type_)) for name, type_ in program.host_output_types
    ] == [("x", "Fin 3")]
    result = trace(
        program, torch.zeros(1, 1), observations={"position": torch.tensor([2])}
    )
    torch.testing.assert_close(result.output, torch.tensor([2]))


def test_a_size_where_a_type_belongs_is_refused_with_the_binder() -> None:
    source = (
        HEAD
        + """program typed_identity[A : Type](x : A) : Row -> Row
    return x

define applied = typed_identity[Real * 2](pair)
export applied
"""
    )
    with pytest.raises(
        (CompileError, QiecDiagnosticError), match="static type 'A' takes a type"
    ):
        loads(source)


def test_a_type_where_a_size_belongs_is_refused_with_the_binder() -> None:
    for written in ("Real * Real", "Real"):
        with pytest.raises(
            QiecDiagnosticError,
            match=r"^<source>:6:21: \[qiec-program\] `Real` is not a size here",
        ):
            loads(
                HEAD + SUB + f"define applied = sub[{written}](sigma)\nexport applied\n"
            )


def test_an_object_parameter_takes_only_a_name() -> None:
    parsed = parse(
        HEAD
        + """program sub[A : FinSet](x : Real[Fin A], s : Real) : Row -> Out
    let z : A <- sample Normal(loc=x, scale=s)
    return z
"""
    )
    declared = next(s for s in parsed.statements if isinstance(s, ProgramDecl))
    with pytest.raises(
        TemplateError, match="static parameter 'A' takes an object, named"
    ):
        validate_program_application(
            declared,
            (DrawArgName(text="x"), DrawArgName(text="s")),
            static_arguments=(QiecIndexLiteral(value=3),),
        )


def test_an_indexed_static_draw_keeps_both_axes() -> None:
    source = (
        HEAD
        + "object Two : FinSet 2\n"
        + SUB.replace("n -> Out", "n -> n")
        + """program outer(scale : Real) : Row -> Row * Two
    let z : Row <- program sub[2](scale)
    return z

define applied = outer(sigma)
export applied
"""
    )
    values = torch.linspace(-0.5, 0.5, 6).reshape(3, 2)
    sigma = torch.tensor(0.7)
    torch.testing.assert_close(
        _density(loads(source), values, sigma=sigma), _normal(values, sigma)
    )


def test_internal_draws_keep_statics_apart_and_compare_by_them() -> None:
    three = DrawStep(
        vars=("z",), morphism="sub", static_args=(QiecIndexLiteral(value=3),)
    )
    four = three.with_(static_args=(QiecIndexLiteral(value=4),))
    assert three != four
    assert hash(three) != hash(four)
    bind = BindStep(
        vars=("z",),
        morphism="sub",
        static_args=(
            QiecSumType(summands=(QiecTypeName(name="m"), QiecIndexLiteral(value=1))),
        ),
        args=(DrawArgName(text="scale"),),
    )
    assert bind.args == (DrawArgName(text="scale"),)
    assert bind != bind.with_(static_args=())


def test_internal_draws_emit_their_statics_in_brackets() -> None:
    parsed = parse(HEAD + SUB)
    statics = (
        QiecSumType(summands=(QiecTypeName(name="m"), QiecIndexLiteral(value=1))),
        QiecProductType(components=(QiecIndexLiteral(value=2), QiecTypeName(name="k"))),
    )
    program = ProgramDecl(
        name="outer",
        domain=TypeName(name="Row"),
        codomain=TypeName(name="Out"),
        draws=(
            BindStep(
                vars=("a",),
                morphism="sub",
                static_args=statics,
                args=(DrawArgName(text="scale"),),
            ),
            DrawStep(
                vars=("b",),
                morphism="sub",
                static_args=statics[:1],
                args=(DrawArgName(text="scale"),),
            ),
        ),
        return_vars=("a",),
    )
    text = module_to_source(parsed.with_(statements=(program,)))
    assert "sample a <- sub[m + 1, 2 * k](scale)" in text
    assert "sample b <- sub[m + 1](scale)" in text


def test_modules_differing_in_one_static_size_hash_differently() -> None:
    def digest(size: str) -> object:
        module = lower_qvr_to_qiec(
            parse(
                HEAD
                + SUB
                + f"""program outer(scale : Real) : Row -> Out
    let z <- program sub[{size}](scale)
    return z
"""
            )
        )
        return module_hashes(module)

    assert digest("1 + 2") != digest("2 * 2")
    assert digest("1 + 2") != digest("1 + 3")
    assert digest("1 + 2") == digest("2 + 1") == digest("3")


def test_a_written_sum_draw_round_trips_through_emit() -> None:
    source = (
        HEAD
        + SUB
        + """program outer[m : Nat](scale : Real) : m -> Out
    let z <- program sub[(m + 1) * 2](scale)
    return z
"""
    )
    parsed = parse(source)
    text = module_to_source(parsed)
    assert "sub[(m + 1) * 2](scale)" in text
    assert module_to_source(parse(text)) == text

    def statics(module: Module) -> tuple[str, ...]:
        outer = next(
            s
            for s in module.statements
            if isinstance(s, ProgramDecl) and s.name == "outer"
        )
        step = outer.draws[0]
        assert isinstance(step, SampleStep)
        return tuple(static_argument_to_source(item) for item in step.static_args)

    assert statics(parse(text)) == statics(parsed) == ("(m + 1) * 2",)
