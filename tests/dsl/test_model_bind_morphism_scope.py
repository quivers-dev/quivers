"""Lexical morphism arguments take precedence during model expansion."""

from __future__ import annotations

import math
import re

import pytest
import torch

from quivers.cli.migrations import MigrationError, compose_migration
from quivers.dsl import Compiler, parse
from quivers.dsl.ast_nodes import ProgramDecl
from quivers.dsl.composite_lets import expand_program_scans
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec import run_program
from quivers.qiec.program_runtime import program_entry

_CHAIN = "define p = f >> g\n"
_SHADOWING = """object Row : FinSet 5
object Out : Real 1
morphism f : Row -> Row [role=kernel] ~ Normal(loc=0.0, scale=2.0)
morphism g : Row -> Out [role=kernel] ~ Normal(loc=0.0, scale=3.0)
morphism actual : Row -> Out [role=kernel] ~ Normal(loc=0.0, scale=4.0)
define p = f >> g
program prior : Row -> Out
    let z <- sample Normal(loc=0.0, scale=1.0)
    score prior_cost = -(z*z)
    return z
program inner[p : Mor[Row, Out]] : Row -> Out
    let x <- apply p
    return x
program outer[q : Mor[Row, Out]] : Row -> Out
    let x <- program inner[q]()
    return x
program caller : Row -> Out
    let x <- program outer[ACTUAL]()
    return x
export caller
"""

_CELL = """object State : FinSet 2
object Symbol : FinSet 2
program p(symbol, z_prev) : Symbol * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        observe symbol <- Categorical(probs=emission[z])
    return z
define chain = scan(p, init=start)
program prior : Symbol * State -> State
    let z <- sample Categorical(probs=[0.5, 0.5])
    return z
program inner[p : Mor[Symbol * State, State]] : Symbol * State -> State
    let x <- apply p
    return x
program outer[q : Mor[Symbol * State, State]] : Symbol * State -> State
    let x <- program inner[q]()
    return x
program caller : Symbol * State -> State
    let x <- program outer[ACTUAL]()
    return x
export caller
"""


@pytest.mark.parametrize(
    ("actual", "value", "log_joint"),
    [
        ("prior", 0.3, -math.log(2 * math.pi) / 2 - 1.5 * 0.3**2),
        (
            "actual",
            [0.3],
            -math.log(2 * math.pi) / 2 - math.log(4) - (0.3 / 4) ** 2 / 2,
        ),
    ],
)
def test_nested_morphism_actual_shadows_global_recipe(
    actual: str, value: float | list[float], log_joint: float
) -> None:
    source = _SHADOWING.replace("ACTUAL", actual)
    addresses = []
    for version in (source, source.replace(_CHAIN, "")):
        core = lower_qvr_to_qiec(parse(version), module_name="shadow")
        assert tuple(site.name for site in program_entry(core, "caller").sites) == (
            "x",
        )
        replay = run_program(core, "caller", data={}, sites={"x": value})
        assert replay.value.tolist() == value
        assert float(replay.log_joint) == pytest.approx(log_joint)
        addresses.append(
            tuple(
                event.detail["address"]
                for event in replay.result.trace
                if event.event == "operation.requested"
            )
        )
    assert addresses[0] == addresses[1]


@pytest.mark.parametrize(("step", "column"), [("sample", 17), ("observe", 18)])
def test_migration_refuses_historical_ambiguous_operand(step: str, column: int) -> None:
    predecessor = re.sub(
        r"(?m)^(    )let (\w+) <- (?:sample|program|apply) ",
        r"\1sample \2 <- ",
        _SHADOWING.replace("ACTUAL", "prior"),
    ).replace("sample x <- p\n", f"{step} x <- p\n")
    target = compose_migration("named-law-values", "HEAD")
    line = predecessor.partition(f"    {step} x <- p\n")[0].count("\n") + 1
    with pytest.raises(
        MigrationError, match=rf"{line}:{column}: 'p' names both .* global recipe"
    ):
        target(predecessor.encode())
    unambiguous = predecessor.replace(_CHAIN, "")
    assert target(unambiguous.encode())


def test_native_template_instantiates_the_lexical_morphism() -> None:
    source = _SHADOWING.replace("ACTUAL", "prior")
    actual = 0.3
    observed = {"x": torch.tensor(actual, dtype=torch.float64)}
    expected = -math.log(2 * math.pi) / 2 - 1.5 * actual**2
    for version in (source, source.replace(_CHAIN, "")):
        program = Compiler(parse(version), lower_qiec=False).compile().morphism
        log_joint = program.log_joint(torch.tensor([0]), observed)
        assert float(log_joint.sum()) == pytest.approx(expected)


def test_scan_selection_defers_a_lexical_morphism() -> None:
    source = _SHADOWING.replace(_CHAIN, "define p = scan(prior, init=f)\n")
    module = parse(source.replace("ACTUAL", "prior"))
    inner = next(
        stmt
        for stmt in module.statements
        if isinstance(stmt, ProgramDecl) and stmt.name == "inner"
    )
    draws, generated = expand_program_scans(inner, module)
    assert draws == inner.draws
    assert generated == {}


def test_marginalized_cell_check_uses_the_resolved_operand() -> None:
    core = lower_qvr_to_qiec(
        parse(_CELL.replace("ACTUAL", "prior")), module_name="cell_shadow"
    )
    assert tuple(site.name for site in program_entry(core, "caller").sites) == ("x",)

    with pytest.raises(QiecDiagnosticError, match="scan:marginal:entry:p"):
        lower_qvr_to_qiec(
            parse(_CELL.replace("ACTUAL", "p")), module_name="cell_shadow"
        )

    addressed = _CELL.replace("ACTUAL", "prior").replace("apply p", "p()")
    with pytest.raises(QiecDiagnosticError, match="scan:marginal:entry:p"):
        lower_qvr_to_qiec(parse(addressed), module_name="cell_shadow")
