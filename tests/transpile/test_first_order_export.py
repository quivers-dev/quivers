"""Rows and function values reach no target.

A row-polymorphic computation specialized at two rows transpiles on every
target, and the rendered program holds the specializations and no row
machinery. A program whose function argument is chosen at run time renders
on every target with a ``case``; Stan, BUGS, and JAGS have none and refuse
it, naming the capability, while its statically known counterpart renders
there too, with the argument specialized into the callee. A computation of
the module that takes a function keeps a general, defunctionalized form
beside its specializations, since it remains callable with any function.
"""

from __future__ import annotations

import pathlib
import re
import subprocess

import pytest

from quivers.dsl import parse
from quivers.transpile import transpile
from tests.transpile._tools import require_tool

TARGETS = (
    "stan",
    "bugs",
    "jags",
    "pyro",
    "numpyro",
    "pymc",
    "edward2",
    "turing",
    "gen",
    "webppl",
    "church",
)
DYNAMIC_TARGETS = TARGETS[3:]

ROWS = """
define get_prior[r : Row](x : {prior : Real | r}) : Real !{} =
    return x.prior

define width(base : Real) : Real !{} =
    let a <- get_prior({prior = base, facts = 1.0})
    let b <- get_prior({prior = 2.0})
    return a + b

object Trial : FinSet 4
object Val : Real 1

program uses_rows : Trial -> Val
    let base <- sample HalfNormal(scale=1.0)
    let w <- width(base)
    observe y : Trial <- Normal(loc=0.0, scale=w)
    return base

export uses_rows
"""

DYNAMIC = """
define pick(flag : Bool) : Real -> Real !{} =
    if flag then
        return x -> x + 1.0
    else
        return x -> x * 2.0

define apply_to(f : Real -> Real !{}, x : Real) : Real !{} =
    let y <- f(x)
    return y

define width(base : Real) : Real !{} =
    let f <- pick(base > 1.0)
    let w <- apply_to(f, base)
    return w

object Trial : FinSet 4
object Val : Real 1

program dynamic_step : Trial -> Val
    let base <- sample HalfNormal(scale=1.0)
    let w <- width(base)
    observe y : Trial <- Normal(loc=0.0, scale=w)
    return base

export dynamic_step
"""

STATIC = DYNAMIC.replace("    let f <- pick(base > 1.0)\n", "").replace(
    "apply_to(f, base)", "apply_to(x -> x * 2.0, base)"
)

_MACHINERY = (
    "record_value",
    "field_projection",
    "record_concat",
    "record_restriction",
    "variant_injection",
    "variant_embed",
    "variant_case",
    "variant_split",
    "let_rec",
    "row_combination",
    "row_containment",
    "data_row",
)


def _text(source: str, target: str) -> str:
    """The emitted program."""
    return transpile(parse(source), target=target).decode()


@pytest.mark.parametrize("target", TARGETS)
def test_a_row_polymorphic_program_transpiles_with_no_row_machinery(
    target: str,
) -> None:
    text = _text(ROWS, target)
    for word in _MACHINERY:
        assert word not in text
    assert "qiec_get_prior(" not in text and "qiec_get_prior =" not in text


@pytest.mark.parametrize("target", DYNAMIC_TARGETS)
def test_a_host_runtime_target_defines_one_function_per_row(target: str) -> None:
    text = _text(ROWS, target)
    assert re.search(r"get_prior__at_1\b", text)
    assert re.search(r"get_prior__at_2\b", text)


def test_stan_states_the_specialization_on_a_scalar() -> None:
    emitted = transpile(parse(ROWS), target="stan")
    text = re.sub(r"\s+", " ", emitted.decode())
    assert re.search(
        r"real qiec_get_prior\w*at_1\(real qv_x\) \{ return qv_x; \}", text
    )
    assert "real a = base; real b = 2.0; real w = a+b;" in text
    completed = subprocess.run(
        [require_tool("stanc"), "--info", "-"],
        input=emitted,
        capture_output=True,
        timeout=120.0,
    )
    assert completed.returncode == 0, completed.stderr.decode()


@pytest.mark.parametrize("target", ["bugs", "jags"])
def test_the_graph_targets_inline_the_fields(target: str) -> None:
    text = re.sub(r"\s+", " ", _text(ROWS, target))
    assert "a <- base b <- 2 w <- a+b" in text


def test_jags_compiles_the_row_program(tmp_path: pathlib.Path) -> None:
    (tmp_path / "model.txt").write_bytes(transpile(parse(ROWS), target="jags"))
    (tmp_path / "data.txt").write_text('"y" <- c(0.4, -0.3, 0.9, 0.2)\n')
    (tmp_path / "run.txt").write_text(
        'model in "model.txt"\ndata in "data.txt"\ncompile\ninitialize\nexit\n'
    )
    completed = subprocess.run(
        [require_tool("jags"), "run.txt"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120.0,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "ERROR" not in completed.stdout.upper(), completed.stdout


@pytest.mark.parametrize("target", DYNAMIC_TARGETS)
def test_a_dynamic_function_argument_is_chosen_by_its_position(target: str) -> None:
    text = _text(DYNAMIC, target)
    for word in (*_MACHINERY, "__Closure_1"):
        assert word not in text
    # the two functions stay apart, each called where the position names it
    assert set(re.findall(r"\b__fn_lambda_\w+", text)) == {
        "__fn_lambda_1_1",
        "__fn_lambda_2_1",
    }
    assert "eq_int" in text


@pytest.mark.parametrize("target", ["stan", "bugs", "jags"])
def test_a_static_target_chooses_a_dynamic_function_by_its_position(
    target: str,
) -> None:
    text = _text(DYNAMIC, target)
    for word in _MACHINERY:
        assert word not in text
    # x + 1 is taken where the flag holds, at position 1, and 2 x at 0
    chosen = {
        "stan": "(f == 0)?(base*2.0):(base+1.0)",
        "bugs": "(base+1)+((f == 0)*((base*2)-(base+1)))",
        "jags": "ifelse(f == 0,base*2,base+1)",
    }
    assert chosen[target] in text


@pytest.mark.parametrize("target", ["stan", "bugs", "jags"])
def test_a_static_function_argument_leaves_no_closure(target: str) -> None:
    text = _text(STATIC, target)
    assert "__Closure" not in text
    for word in _MACHINERY:
        assert word not in text


@pytest.mark.parametrize("target", DYNAMIC_TARGETS)
def test_a_static_function_argument_is_specialized_into_its_callee(
    target: str,
) -> None:
    text = _text(STATIC, target)
    for word in _MACHINERY:
        assert word not in text
    assert re.search(r"apply_to__with_1\b", text)


GENERIC_RECORDS = """
define eq[r : Row](x : {| r}, y : {| r}) : Bool !{} =
    return fold_fields(x, true, acc -> l -> v -> acc && v == get_field(y, l))

define total[r : Row](x : {| r}) : Real !{} =
    return fold_fields(map_fields(x, l -> v -> v * v), 0.0, acc -> l -> v -> acc + v)

define width(base : Real) : Real !{} =
    let same <- eq({p = base, q = 2.0}, {p = 1.0, q = 2.0})
    let t <- total({a = base, b = 1.0, c = 0.5})
    if same then
        return 2.0
    else
        return t

object Trial : FinSet 4
object Val : Real 1

program generic_records : Trial -> Val
    let base <- sample HalfNormal(scale=1.0)
    let w <- width(base)
    observe y : Trial <- Normal(loc=0.0, scale=w)
    return base

export generic_records
"""

GENERIC_VARIANTS = """
define same[r : Row](v : <| r>, w : <| r>) : Bool !{} =
    return case_alternatives(v, l -> p -> if_alternative(w, l, q -> p == q, false))

define pick(base : Real) : <event, slider : Real> !{} =
    if base > 1.0 then
        return <slider = base>
    else
        return <event>

define width(base : Real) : Real !{} =
    let v <- pick(base)
    let b <- same(v, <slider = 1.5>)
    if b then
        return 2.0
    else
        return 1.0

object Trial : FinSet 4
object Val : Real 1

program generic_variants : Trial -> Val
    let base <- sample HalfNormal(scale=1.0)
    let w <- width(base)
    observe y : Trial <- Normal(loc=0.0, scale=w)
    return base

export generic_variants
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_generic_record_computation_exports_its_instances_only(target: str) -> None:
    text = _text(GENERIC_RECORDS, target)
    for word in (*_MACHINERY, "fold_fields", "map_fields", "get_field", "__Closure"):
        assert word not in text
    if target in DYNAMIC_TARGETS:
        assert re.search(r"eq__fields_1\b", text)
        assert re.search(r"total__fields_1\b", text)
    assert not re.search(r"\bqiec_(eq|total)\b", text)


@pytest.mark.parametrize("target", DYNAMIC_TARGETS)
def test_a_generic_variant_computation_exports_a_case_and_no_closure(
    target: str,
) -> None:
    text = _text(GENERIC_VARIANTS, target)
    for word in (*_MACHINERY, "case_alternatives", "if_alternative", "__Closure"):
        assert word not in text
    assert "__Variant__event__slider" in text
    assert re.search(r"same__fields_1\b", text)
