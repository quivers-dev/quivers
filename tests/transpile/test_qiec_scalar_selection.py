"""Keep the selected operand of scalar extrema in the emitted Pyro runtime."""

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import run_named
from quivers.transpile import transpile


def _run(execute, point):
    operands = tuple(
        torch.tensor(float(value), dtype=torch.float64, requires_grad=True)
        for value in point
    )
    result = execute(*operands)
    gradient = torch.autograd.grad(result, operands)
    return result.item(), tuple(item.item() for item in gradient)


@pytest.mark.parametrize("selector", ("min", "max"))
@pytest.mark.parametrize("swap", (False, True))
def test_emitted_extrema_keep_the_native_operand_and_first_tangent(selector, swap):
    pytest.importorskip("pyro")
    operands = "3.0 * y, x * x" if swap else "x * x, 3.0 * y"
    source = f"""
define extreme(x : Real, y : Real) : Real !{{}} =
    return {selector}({operands})
"""
    parsed = parse(source)
    module = Compiler(parsed).qiec_module
    assert module is not None
    namespace = {}
    exec(transpile(parsed, target="pyro"), namespace)
    emitted = namespace["qiec_extreme"]
    reference = min if selector == "min" else max

    for x, y in ((2, 3), (4, 3), (3, 3)):
        options = ((x * x, (2 * x, 0)), (3 * y, (0, 3)))
        wanted = reference(options[::-1] if swap else options, key=lambda item: item[0])
        assert _run(emitted, (x, y)) == wanted
        assert (
            _run(lambda *args: run_named(module, "extreme", args).value, (x, y))
            == wanted
        )

    selected = _run(emitted, (3, 3))
    namespace["_qvr_qiec_host_math"][f"{selector}_real"] = (
        torch.minimum if selector == "min" else torch.maximum
    )
    mutant = _run(emitted, (3, 3))
    assert mutant == (9, (3, 1.5))
    assert mutant[0] == selected[0] and mutant[1] != selected[1]
