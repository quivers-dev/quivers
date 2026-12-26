"""``2.5i`` is the imaginary number of magnitude 2.5 in every runtime."""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads, parse
from quivers.dsl.emit import module_to_source

_SOURCE = """define f(x : Real) : Complex !{} =
    let z = 2.5i * x + 1 - .5e1i
    return z * 3i
"""


@pytest.mark.parametrize(
    ("spelling", "magnitude"),
    [("1i", 1.0), ("2.5i", 2.5), (".5e1i", 5.0), ("3.i", 3.0), ("1e-3i", 1e-3)],
)
def test_every_float_spelling_reads_as_its_magnitude(
    spelling: str, magnitude: float
) -> None:
    value = loads(f"define f() : Complex !{{}} =\n    return {spelling}\n").run("f")
    assert complex(value.value) == complex(0.0, magnitude)


def test_the_reference_machine_computes_with_imaginary_literals() -> None:
    value = loads(_SOURCE).run("f", 2.0).value
    expected = (2.5j * 2.0 + 1 - 5j) * 3j
    assert complex(value) == pytest.approx(expected, abs=1e-15)


def test_the_compiled_runtime_computes_with_imaginary_literals() -> None:
    source = """object One : FinSet 1

object Values : Real 1

program p(x : Real) : One -> Values
    let z = (2.5i * x + 1) * 3i
    let m = re(z) + im(z)
    observe y <- Normal(loc=m, scale=1.0)
    return y

export p
"""
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    x = torch.tensor(2.0, dtype=torch.float64)
    y = torch.tensor(0.5, dtype=torch.float64)
    z = (2.5j * 2.0 + 1) * 3j
    expected = torch.distributions.Normal(z.real + z.imag, 1.0).log_prob(y)
    value = program.log_joint(torch.zeros(1, 1), {"x": x, "y": y})
    assert float(value) == pytest.approx(float(expected), abs=1e-12)


def test_emit_writes_imaginary_literals_back() -> None:
    emitted = module_to_source(parse(_SOURCE))
    assert "2.5i" in emitted and "5.0i" in emitted and "3.0i" in emitted
    assert complex(loads(emitted).run("f", 2.0).value) == complex(
        loads(_SOURCE).run("f", 2.0).value
    )
