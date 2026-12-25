"""The Complex scalar sort: primitives, promotion, both runtimes, refusals.

Each primitive is checked against NumPy's complex128 arithmetic; the
reference machine and the compiled torch program are checked against each
other and against a direct torch evaluation, with gradients; and every
place Complex is not admitted (ordering, Real positions, exact runs) is
checked to be refused.
"""

from __future__ import annotations

import cmath
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import Compiler, loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.inference.trace import trace
from quivers.qiec import run_program
from quivers.qiec.execution import ExecutionFailure, run_named
from quivers.qiec.numbers import NumberDomain, complex_dtype
from quivers.qiec.primitives import IMPLEMENTATIONS, primitive
from quivers.qiec.types import COMPLEX, REAL, SCALAR_TYPES

_DOMAIN = NumberDomain()
_Z = torch.tensor([1.5 - 0.5j, -2.0 + 0.25j, 0.3 + 1.7j], dtype=torch.complex128)
_W = torch.tensor([0.5 + 2.0j, 1.0 - 1.0j, -0.7 + 0.2j], dtype=torch.complex128)


def _apply(name: str, *arguments: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(IMPLEMENTATIONS[name](_DOMAIN, *arguments))


def test_complex_is_a_scalar_type_with_its_own_dtype():
    assert SCALAR_TYPES["Complex"] == COMPLEX
    assert complex_dtype(torch.float64) == torch.complex128
    assert complex_dtype(torch.float32) == torch.complex64
    assert _DOMAIN.dtype("complex") == torch.complex128


@pytest.mark.parametrize(
    "name,reference",
    [
        ("exp_complex", np.exp),
        ("log_complex", np.log),
        ("sqrt_complex", np.sqrt),
        ("sin_complex", np.sin),
        ("cos_complex", np.cos),
        ("tan_complex", np.tan),
        ("sinh_complex", np.sinh),
        ("cosh_complex", np.cosh),
        ("tanh_complex", np.tanh),
        ("conj", np.conj),
        ("neg_complex", np.negative),
        ("square_complex", np.square),
        ("reciprocal_complex", np.reciprocal),
        ("re", np.real),
        ("im", np.imag),
        ("abs_complex", np.abs),
        ("arg", np.angle),
    ],
)
def test_unary_primitives_match_numpy(name, reference):
    got = _apply(name, _Z).numpy()
    np.testing.assert_allclose(got, reference(_Z.numpy()), rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize(
    "name,reference",
    [
        ("add_complex", np.add),
        ("sub_complex", np.subtract),
        ("mul_complex", np.multiply),
        ("div_complex", np.divide),
        ("pow_complex", np.power),
    ],
)
def test_binary_primitives_match_numpy(name, reference):
    got = _apply(name, _Z, _W).numpy()
    np.testing.assert_allclose(got, reference(_Z.numpy(), _W.numpy()), rtol=1e-14)


def test_constructors_and_parts_match_cmath():
    re, im = (
        torch.tensor(0.6, dtype=torch.float64),
        torch.tensor(-1.2, dtype=torch.float64),
    )
    assert complex(_apply("complex", re, im)) == complex(0.6, -1.2)
    assert complex(_apply("real_to_complex", re)) == complex(0.6, 0.0)
    np.testing.assert_allclose(
        complex(_apply("polar", torch.tensor(2.0, dtype=torch.float64), im)),
        cmath.rect(2.0, -1.2),
        rtol=1e-15,
    )
    np.testing.assert_allclose(complex(_apply("cis", im)), cmath.exp(-1.2j), rtol=1e-15)
    assert bool(_apply("eq_complex", _Z, _Z.clone()).all())
    assert not bool(_apply("ne_complex", _Z, _Z.clone()).any())
    assert bool(_apply("ne_complex", _Z, _Z.conj()).all())


@pytest.mark.parametrize(
    "name,arguments,code",
    [
        ("div_complex", (_Z, torch.zeros(3, dtype=torch.complex128)), "div_complex"),
        (
            "reciprocal_complex",
            (torch.zeros(1, dtype=torch.complex128),),
            "reciprocal_complex",
        ),
        (
            "pow_complex",
            (torch.zeros(1, dtype=torch.complex128), torch.tensor([-1.0 + 0j])),
            "pow_complex",
        ),
        (
            "polar",
            (torch.tensor(-1.0, dtype=torch.float64), torch.tensor(0.0)),
            "polar",
        ),
    ],
)
def test_partial_primitives_refuse_outside_their_domain(name, arguments, code):
    with pytest.raises((ZeroDivisionError, ValueError), match=code):
        _apply(name, *arguments)


def test_no_ordering_or_extremum_primitive_takes_complex():
    for name in ("lt", "le", "gt", "ge", "min", "max"):
        for suffix in ("_complex",):
            with pytest.raises(KeyError):
                primitive(f"{name}{suffix}")
    complex_entries = [
        name
        for name in ("lt_real", "le_real", "gt_real", "ge_real", "min_real", "max_real")
        if COMPLEX in primitive(name).parameters
    ]
    assert complex_entries == []
    assert all(parameter == REAL for parameter in primitive("lt_real").parameters)


_COMPUTATIONS = """
define f(x : Real[Fin 3], t : Real) : Complex !{} =
    let z = complex(x[0], x[1]) * cis(t) + 2
    return sum(exp(complex(x, x))) + z / conj(z) - pow(z, 2.0)

define g(z : Complex[Fin 3]) : Real !{} =
    return sum(abs(z)) + re(z[0]) + arg(z[1])

define promote(n : Int, x : Real, z : Complex) : Complex !{} =
    return n + x * z - n / z

define means(z : Complex[Fin 3]) : Complex !{} =
    return mean(z) + prod(z)
"""


def _direct_f(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    z = torch.complex(x[0], x[1]) * torch.polar(torch.ones_like(t), t) + 2
    return torch.exp(torch.complex(x, x)).sum() + z / z.conj() - z**2


def test_reference_machine_evaluates_complex_computations():
    compiled = loads(_COMPUTATIONS)
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    t = torch.tensor(0.5, dtype=torch.float64)
    value = _tensor(compiled.run("f", (1.0, 2.0, 3.0), 0.5).value)
    assert value.dtype == torch.complex128
    torch.testing.assert_close(value, _direct_f(x, t), rtol=1e-14, atol=0)
    got = _tensor(compiled.run("g", (1 + 1j, 2j, 3.0)).value)
    assert float(got) == pytest.approx(math.sqrt(2) + 5 + 1 + math.pi / 2, abs=1e-14)
    promoted = _tensor(compiled.run("promote", 3, 0.5, 1 - 2j).value)
    assert complex(promoted) == pytest.approx(
        3 + 0.5 * (1 - 2j) - 3 / (1 - 2j), abs=1e-14
    )
    z = (1 + 1j, -2.0, 0.5j)
    reduced = _tensor(compiled.run("means", z).value)
    expected = sum(z) / 3 + z[0] * z[1] * z[2]
    assert complex(reduced) == pytest.approx(expected, abs=1e-14)


def test_compiled_program_agrees_with_reference_and_differentiates():
    source = """object One : FinSet 1
define g(x : Real[Fin 3], t : Real) : Real !{} =
    let z = sum(exp(complex(x, x))) * cis(t)
    return re(z) / abs(z) + arg(conj(z)) + im(sqrt(z))

object Values : Real 1

program p(x : Real[Fin 3]) : One -> Values
    let m <- g(x, x[2])
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""
    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64)
    y = torch.tensor(0.5, dtype=torch.float64)

    def direct(values: torch.Tensor) -> torch.Tensor:
        z = torch.exp(torch.complex(values, values)).sum() * torch.polar(
            torch.ones_like(values[2]), values[2]
        )
        mean = z.real / z.abs() + torch.angle(z.conj()) + torch.sqrt(z).imag
        return torch.distributions.Normal(mean, 1.0).log_prob(y)

    reference = run_program(
        lower_qvr_to_qiec(parse(source)),
        "p",
        data={"x": tuple(x.tolist()), "y": 0.5},
        sites={},
    )
    assert float(reference.log_joint) == pytest.approx(float(direct(x)), abs=1e-14)
    leaf = x.clone().requires_grad_()
    native = trace(
        _program(source), torch.zeros(1, 1, dtype=torch.long), {"x": leaf, "y": y}
    )
    assert native.log_joint is not None
    torch.testing.assert_close(
        native.log_joint.squeeze(), direct(x), rtol=1e-14, atol=0
    )
    native.log_joint.sum().backward()
    expected_leaf = x.clone().requires_grad_()
    direct(expected_leaf).backward()
    assert leaf.grad is not None and expected_leaf.grad is not None
    torch.testing.assert_close(leaf.grad, expected_leaf.grad, rtol=1e-12, atol=0)


def test_complex_primitives_pass_gradcheck():
    z = _Z.clone().requires_grad_()
    w = _W.clone().requires_grad_()
    for name in ("exp_complex", "log_complex", "sqrt_complex", "conj", "tanh_complex"):
        assert torch.autograd.gradcheck(lambda value, n=name: _apply(n, value), (z,))
    for name in ("mul_complex", "div_complex", "pow_complex"):
        assert torch.autograd.gradcheck(lambda a, b, n=name: _apply(n, a, b), (z, w))
    for name in ("re", "im", "abs_complex", "arg"):
        assert torch.autograd.gradcheck(lambda value, n=name: _apply(n, value), (z,))


@pytest.mark.parametrize(
    "body,fragment",
    [
        ("define f(z : Complex, w : Complex) : Bool !{} =\n    return z < w\n", "<"),
        ("define f(z : Complex) : Real !{} =\n    return z\n", "Complex"),
        ("define f(z : Complex) : Real !{} =\n    return sigmoid(z)\n", "sigmoid"),
        ("define f(z : Complex) : Real !{} =\n    return log1p(z)\n", "log1p"),
        ("define f(z : Complex[Fin 3]) : Complex !{} =\n    return max(z)\n", "max"),
        ("define f(z : Complex) : Int !{} =\n    return z\n", "Complex"),
    ],
)
def test_complex_is_refused_where_only_reals_or_orders_are_admitted(body, fragment):
    with pytest.raises(QiecDiagnosticError, match=fragment):
        lower_qvr_to_qiec(parse(body))


def test_an_exact_run_refuses_complex_arithmetic():
    module = Compiler(
        parse("define f(x : Real) : Complex !{} =\n    return complex(x, x)\n"),
        module_name="exact_complex",
    ).qiec_module
    with pytest.raises(ExecutionFailure):
        run_named(module, "f", (Fraction(1, 2),), numbers=NumberDomain.exact())
    assert complex(_tensor(run_named(module, "f", (0.5,)).value)) == 0.5 + 0.5j


def test_a_complex_argument_must_be_a_number():
    compiled = loads(_COMPUTATIONS)
    with pytest.raises(Exception, match="complex number"):
        compiled.run("g", (1 + 1j, "two", 3.0))


def _program(source: str) -> MonadicProgram:
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program


def _tensor(value: object) -> torch.Tensor:
    assert isinstance(value, torch.Tensor)
    return value
