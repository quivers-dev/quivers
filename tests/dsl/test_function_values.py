"""Function values, closures, higher-order computations, and local definitions.

Every program is run on the reference machine against a value the test
states by hand, and the forms the elaboration refuses are shown refused
with their diagnostics. Collection operations take function values as
well as lambdas, and an effectful function is handled where it is applied.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import Compiler, parse
from quivers.qiec.module import QiecModule
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import run_named


def _module(source: str) -> QiecModule:
    """The checked module of a source."""
    compiler = Compiler(parse(source), module_name="functions", file_path="f.qvr")
    module = compiler.qiec_module
    assert module is not None
    return module


def _number(value: HeldValue) -> float:
    """A returned scalar as a float."""
    assert isinstance(value, torch.Tensor | int | float)
    return float(value)


def _run(source: str, entry: str = "main") -> float:
    """The scalar an entry returns on the reference machine."""
    return _number(run_named(_module(source), entry).value)


def _run_pair(source: str, entry: str = "main") -> tuple[float, float]:
    """The pair an entry returns on the reference machine."""
    value = run_named(_module(source), entry).value
    assert isinstance(value, tuple) and len(value) == 2
    return _number(value[0]), _number(value[1])


def _refused(source: str) -> QiecDiagnosticError:
    """The diagnostic a source is refused with."""
    with pytest.raises(QiecDiagnosticError) as raised:
        _module(source)
    return raised.value


HIGHER_ORDER = """
define fold_steps(xs : Real[Fin 3], init : Real, step : Real * Real -> Real !{}) : Real !{} =
    let a <- step(init, xs[0])
    let b <- step(a, xs[1])
    let c <- step(b, xs[2])
    return c

define scaled_sum(xs : Real[Fin 3], scale : Real) : Real !{} =
    let total <- fold_steps(xs, 0.0, p -> p[0] + scale * p[1])
    return total

define main() : Real !{} =
    let t <- scaled_sum([1.0, 2.0, 3.0], 2.0)
    return t
"""


def test_a_closure_captures_the_values_in_scope() -> None:
    assert _run(HIGHER_ORDER) == pytest.approx(12.0, rel=1e-12)


DYNAMIC = """
define pick(flag : Bool) : Real -> Real !{} =
    if flag then
        return x -> x + 1.0
    else
        return x -> x * 2.0

define main() : Real !{} =
    let f <- pick(true)
    let g <- pick(false)
    let a <- f(3.0)
    let b <- g(3.0)
    return a * 10.0 + b
"""


def test_a_function_chosen_at_run_time_is_applied() -> None:
    assert _run(DYNAMIC) == pytest.approx(46.0, rel=1e-12)


def test_a_lambda_macro_can_shadow_an_earlier_value() -> None:
    source = """
define make() : Real -> Real !{} =
    let callback = 2.0
    let callback = x -> x + 1.0
    return callback

define main() : Real !{} =
    let f <- make()
    f(3.0)
"""
    assert _run(source) == 4.0


def test_a_named_computation_is_a_function_value() -> None:
    source = """
define double(x : Real) : Real !{} =
    return x + x

define twice(f : Real -> Real !{}, x : Real) : Real !{} =
    let y <- f(x)
    let z <- f(y)
    return z

define main() : Real !{} =
    let r <- twice(double, 1.5)
    return r
"""
    assert _run(source) == pytest.approx(6.0, rel=1e-12)


def test_a_polymorphic_computation_is_instantiated_by_the_function_type() -> None:
    source = """
define identity[A : Type](x : A) : A !{} =
    return x

define twice(f : Real -> Real !{}, x : Real) : Real !{} =
    let y <- f(x)
    let z <- f(y)
    return z

define main() : Real !{} =
    let r <- twice(identity, 2.5)
    return r
"""
    assert _run(source) == pytest.approx(2.5, rel=1e-12)


TALLY = """
effect Tally
    tick : Real -> Unit

instance tally : Tally

handler summed[A : Type] for Tally : A -> A * Real with (total : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, total)
    tick(w : Real) resumes 1 =>
        resume() with (total + w)

define ticking(x : Real) : Real !{tally} =
    perform tally.tick(x)
    return x * 2.0

define make() : Real -> Real !{tally} !{} =
    return x -> ticking(x)

define apply_both(f : Real -> Real !{| e}, x : Real) : Real !{| e} =
    let y <- f(x)
    let z <- f(y)
    return z

define main() : Real * Real !{} =
    let f <- make()
    handle tally with summed[Real](0.0) in
        let r <- apply_both(f, 1.0)
        return r
"""


def test_an_effectful_closure_is_handled_where_it_is_applied() -> None:
    value, total = _run_pair(TALLY)
    assert value == pytest.approx(4.0, rel=1e-12)
    assert total == pytest.approx(1.0 + 2.0, rel=1e-12)


def test_a_higher_order_computation_performs_the_row_of_its_function() -> None:
    module = _module(TALLY)
    main = next(item for item in module.computations if item.name == "main")
    from quivers.qiec.terms import Call
    from quivers.qiec.elimination import nodes

    call = next(
        node
        for node in nodes(main.body)
        if isinstance(node, Call) and node.name == "apply_both"
    )
    assert [entry.instance for entry in call.effects.entries] == [
        instance.entry.instance
        for instance in module.instances
        if instance.name == "tally"
    ]
    assert call.effects.tail is None


def test_applying_an_effectful_function_inside_a_pure_expression_is_refused() -> None:
    error = _refused(
        TALLY.replace(
            "        let r <- apply_both(f, 1.0)\n        return r\n",
            "        let r = f(1.0) + 1.0\n        return r\n",
        )
    )
    assert "performs effects" in error.message


LOCAL = """
define parity(n : Int) : Bool !{} =
    let e <- even(n)
    return e
where
    define even(k : Int) : Bool !{} =
        if k == 0 then
            return true
        else
            let o <- odd(k - 1)
            return o
    define odd(k : Int) : Bool !{} =
        if k == 0 then
            return false
        else
            let e <- even(k - 1)
            return e

define main() : Bool !{} =
    let a <- parity(10)
    let b <- parity(7)
    return a && not b
"""


def test_local_definitions_are_mutually_recursive() -> None:
    assert bool(_run(LOCAL)) is True


def test_local_definitions_capture_the_parameters() -> None:
    source = """
define shifted(x : Real, by : Real) : Real !{} =
    let y <- shift(x)
    return y
where
    define shift(z : Real) : Real !{} =
        return z + by

define main() : Real !{} =
    let r <- shifted(1.0, 0.5)
    return r
"""
    assert _run(source) == pytest.approx(1.5, rel=1e-12)


def test_a_local_definition_may_not_take_static_binders() -> None:
    error = _refused(
        "define f(x : Real) : Real !{} =\n"
        "    let y <- g[Real](x)\n"
        "    return y\n"
        "where\n"
        "    define g[A : Type](z : A) : A !{} =\n"
        "        return z\n"
    )
    assert "takes static binders" in error.message


def test_a_local_definition_may_not_repeat_a_name_in_scope() -> None:
    error = _refused(
        "define f(x : Real) : Real !{} =\n"
        "    let y <- x(1.0)\n"
        "    return y\n"
        "where\n"
        "    define x(z : Real) : Real !{} =\n"
        "        return z\n"
    )
    assert "repeats a name" in error.message


COLLECTIONS = """
define over(xs : Real[Fin 3], f : Real -> Real !{}) : Real !{} =
    let mapped = map(xs, f)
    let shifted = map(xs, x -> f(x) + 1.0)
    let total = fold(xs, 0.0, acc -> x -> acc + f(x))
    let soft = logsumexp_over(xs, f)
    let walked <- traverse(xs, f)
    return mapped[2] + shifted[0] + total + soft + walked[1]

define main() : Real !{} =
    let r <- over([0.0, 1.0, 2.0], x -> 2.0 * x)
    return r
"""


def test_collection_operations_take_function_values() -> None:
    mapped = 4.0
    shifted = 1.0
    total = 0.0 + 2.0 + 4.0
    soft = math.log(math.exp(0.0) + math.exp(2.0) + math.exp(4.0))
    walked = 2.0
    assert _run(COLLECTIONS) == pytest.approx(
        mapped + shifted + total + soft + walked, rel=1e-12
    )


def test_a_pure_application_inside_an_expression_runs_first() -> None:
    source = """
define main() : Real !{} =
    let f = x -> x * 3.0
    let g : Real -> Real !{} = y -> y + 1.0
    let z = g(f(2.0)) + g(1.0)
    return z
"""
    assert _run(source) == pytest.approx(7.0 + 2.0, rel=1e-12)


def test_a_resumption_cannot_be_captured_by_a_function() -> None:
    error = _refused(
        """
effect Ask
    ask : Unit -> Real

handler answer for Ask : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    ask resumes 1 =>
        let k : Real -> Real !{} = x -> resume(x)
        resume(1.0)
"""
    )
    assert "resume" in error.message


def test_a_function_without_a_known_type_names_its_polymorphic_type() -> None:
    error = _refused(
        "define main() : Real !{} =\n"
        "    let f = x -> x\n"
        "    let r = {g = f}\n"
        "    return 0.0\n"
    )
    assert "forall a. a -> a" in error.message


def test_a_function_performing_a_lacked_instance_is_refused_at_the_argument() -> None:
    error = _refused(
        """
effect Robust
    shrink : Real -> Real

instance robust : Robust

define caller_fn(x : Real) : Real !{robust} =
    let y <- perform robust.shrink(x)
    return y

define sealed(f : Real -> Real !{| rho lacks robust}) : Real !{| rho lacks robust} =
    let y <- f(1.0)
    return y

define leaky() : Real !{robust} =
    let r <- sealed(caller_fn)
    return r
"""
    )
    assert error.code == "qiec-row"
    assert (error.line, error.column) == (16, 20)
    assert "!{robust : Robust}" in str(error)
    assert "!{rho \\ robust}" in str(error)


NAMED_COLLECTIONS = """
define center(x : Real) : Real !{} =
    return x - 1.0

define add(total : Real, x : Real) : Real !{} =
    return total + x

define main() : Real !{} =
    let xs = [1.0, 2.0, 3.0]
    let ys <- traverse(xs, center)
    let zs = map(xs, center)
    let s = fold(xs, 0.0, add)
    let l = logsumexp_over(xs, center)
    return ys[2] + zs[0] + s + l
"""


def test_collection_operations_apply_named_computations() -> None:
    soft = math.log(math.exp(0.0) + math.exp(1.0) + math.exp(2.0))
    assert _run(NAMED_COLLECTIONS) == pytest.approx(2.0 + 0.0 + 6.0 + soft, rel=1e-12)


def test_a_pure_collection_refuses_an_effectful_named_computation() -> None:
    error = _refused(
        """
effect Tally
    tick : Real -> Unit

instance tally : Tally

define ticking(x : Real) : Real !{tally} =
    perform tally.tick(x)
    return x

define main() : Real !{tally} =
    let zs = map([1.0, 2.0], ticking)
    return zs[0]
"""
    )
    assert error.code == "qiec-primitive"
    assert "use `traverse`" in str(error)


def test_a_fold_refuses_a_named_computation_of_the_wrong_arity() -> None:
    error = _refused(
        NAMED_COLLECTIONS.replace("fold(xs, 0.0, add)", "fold(xs, 0.0, center)")
    )
    assert "takes 1 parameter(s)" in str(error)


def test_a_map_of_a_function_at_a_data_fixed_extent_names_traverse() -> None:
    # `map` expands a function value one application per item, which needs a
    # literal extent; the refusal names the traversal that takes any extent
    with pytest.raises(QiecDiagnosticError, match="literal leading extent") as error:
        _module(
            """define half(e : Real) : Real !{} =
    return e / 2.0

define halves[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    return map(xs, half)
"""
        )
    assert "`let ys <- traverse(xs, f)`" in str(error.value)
    assert (
        _run(
            """define half(e : Real) : Real !{} =
    return e / 2.0

define halves[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    let ys <- traverse(xs, half)
    return ys

define main() : Real !{} =
    let ys <- halves[3]([2.0, 4.0, 6.0])
    return ys[2]
"""
        )
        == 3.0
    )
