"""Keep finite weighted answers and outward execution addresses distinct."""

import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    BOOL,
    If,
    LiteralValue,
    Return,
    RuntimeConfiguration,
    RuntimeSelection,
    TupleValue,
    Var,
    discharge_module,
    eliminate_finite_source,
    run_named,
    validate_module,
)
from quivers.qiec.builtins import SCORE_ADD
from tests.qiec import test_finite_elimination as weighted

_OUTWARD = """
instance score : Score

handler accumulate for Score : Real -> (Real * LogWeight) [coverage=total, implementation=foreign]
    add resumes 1

define mark(p : Bool * Bool, strength : Real) : Real !{score} =
    perform score.add(weight(2.0 * strength))
    if p[0] then
        if p[1] then
            return 3.0
        else
            return 2.0
    else
        if p[1] then
            return 1.0
        else
            return 0.0

define observed(x : Bool, strength : Real) : Real * LogWeight !{} =
    handle score with accumulate in
        let p <- weighted_chain(x)
        mark(p, strength)
"""
_RUNTIME = RuntimeConfiguration(
    selections=(
        RuntimeSelection(
            provider="core", options={"handlers": {"accumulate": {"kind": "score"}}}
        ),
    )
)


def _answer_replacement(module, rows):
    entry = next(item for item in module.computations if item.name == "weighted_chain")

    def row(bits):
        return Return(
            value=TupleValue(
                items=tuple(LiteralValue(type=BOOL, value=bit) for bit in bits),
                result_type=entry.type.result,
            )
        )

    body = If(
        condition=Var(local=entry.parameters[0]),
        then=row(rows[1]),
        otherwise=row(rows[0]),
    )
    result = module.with_(
        computations=tuple(
            item.with_(body=body) if item.id == entry.id else item
            for item in module.computations
        )
    )
    validate_module(result)
    return result


def _observe(module, flag):
    strength = torch.tensor(1.25, dtype=torch.float64, requires_grad=True)
    result = run_named(module, "observed", (flag, strength), runtime=_RUNTIME)
    value, score = result.value
    (gradient,) = torch.autograd.grad(score, strength)
    (address,) = (
        event.detail["address"]
        for event in result.trace
        if event.event == "operation.requested"
        and event.detail["operation"] == str(SCORE_ADD)
    )
    return (value.item(), score.item(), gradient.item()), address


def test_same_checked_weighted_value_and_derivative_do_not_determine_outward_address():
    # Reserve weight for the log-weight primitive in the outward score.
    source = weighted._weighted_chain_source(2).replace("weight(", "candidate(")
    source += _OUTWARD
    module = Compiler(parse(source), module_name="weighted-outward").qiec_module
    assert module is not None
    algebra = weighted._algebra(module, (False, False), (True, False))
    factors = weighted._source_factors(module, ("weighted_chain", ("x",)))
    certificate = eliminate_finite_source(
        module, algebra, factors, ("x",), discharge_weighted_handlers=True
    )
    rows = certificate.result.factor.cells
    flags = False, True
    assert rows == tuple(weighted._dense_weighted_chain(2, flag) for flag in flags)
    ordinary = discharge_module(module).module
    assert ordinary is not module
    replacement = _answer_replacement(module, rows)

    for flag, (first, second) in zip(flags, rows, strict=True):
        value = 2 * int(first) + int(second)
        observation, address = _observe(module, flag)
        assert observation == (value, 2.5, 2.0)
        assert _observe(ordinary, flag) == (observation, address)
        mutant, changed = _observe(replacement, flag)
        assert mutant == observation
        site, calls, shots = address
        assert calls == (("call", "mark#64"),)
        assert changed == (site, (("call", "mark#2"),), shots)
