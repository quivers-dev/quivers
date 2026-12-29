"""Nested patterns agree with their nested-``case`` encoding on every runtime.

A model calls two computations whose bodies match with nested, literal,
or-, as-, and guarded patterns and a wide tuple match whose decision tree
shares its default subtree. A second model calls hand-written encodings of
the same computations, written with one-level ``case`` and ``if`` only. The
two models must give the same log joint as an independent torch oracle on
the reference machine, on the compiled runtime, and on the Python targets
that run in this process; every other target renders the elaborated core or
refuses it under a capability it declares.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads, parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec import validate_module
from quivers.qiec.program_runtime import run_program
from quivers.transpile import UnsupportedConstruct, available_targets, transpile
from tests._target_runtimes import pymc_log_density, pyro_log_density


_DECLARATIONS = """\
family Color : Type
    constructor Red : Color
    constructor Green : Color
    constructor Blue : Color

family Term : Type
    constructor Var : Int -> Term
    constructor Name : String -> Term
    constructor Lam : Term -> Term
    constructor App : Term, Term -> Term

instance score : Score
"""

_PATTERNS = """\
define wide(a : Color, b : Color, c : Color) : Real !{} =
    case (a, b, c)
        (Red, _, _) =>
            return 1.0
        (_, Red, _) =>
            return 2.0
        (_, _, Red) =>
            return 3.0
        _ =>
            return 0.5

define shape(t : Term, k : Int) : Real !{} =
    case t
        App(Lam(body), Var(n)) if n > k =>
            return 1.5
        App(Lam(_) | Var(_), _) as whole =>
            return 2.5
        Name("c") =>
            return 4.5
        Var(0) =>
            return 3.5
        _ =>
            return 0.25
"""

_NESTED = """\
define wide(a : Color, b : Color, c : Color) : Real !{} =
    case a motive => Real
        Red =>
            return 1.0
        Green =>
            let r <- wide_rest(b, c)
            return r
        Blue =>
            let r <- wide_rest(b, c)
            return r

define wide_rest(b : Color, c : Color) : Real !{} =
    case b motive => Real
        Red =>
            return 2.0
        Green =>
            let r <- wide_last(c)
            return r
        Blue =>
            let r <- wide_last(c)
            return r

define wide_last(c : Color) : Real !{} =
    case c motive => Real
        Red =>
            return 3.0
        Green =>
            return 0.5
        Blue =>
            return 0.5

define shape(t : Term, k : Int) : Real !{} =
    case t motive => Real
        App(f, a) =>
            case f motive => Real
                Lam(body) =>
                    case a motive => Real
                        Var(n) =>
                            if n > k then
                                return 1.5
                            else
                                return 2.5
                        Name(s) =>
                            return 2.5
                        Lam(x) =>
                            return 2.5
                        App(p, q) =>
                            return 2.5
                Var(i) =>
                    return 2.5
                Name(s) =>
                    return 0.25
                App(p, q) =>
                    return 0.25
        Name(s) =>
            if s == "c" then
                return 4.5
            else
                return 0.25
        Var(i) =>
            if i == 0 then
                return 3.5
            else
                return 0.25
        Lam(b) =>
            return 0.25
"""

_MODEL = """\
object Resp : FinSet 3

program model : Resp -> Real 1
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let a <- wide(Green, Blue, Red)
    let b <- wide(Blue, Red, Green)
    let c <- shape(App(Lam(Var(1)), Var(5)), 2)
    let d <- shape(App(Lam(Var(1)), Var(1)), 2)
    let e <- shape(Name("c"), 2)
    let f <- shape(Var(0), 2)
    let g <- shape(Lam(Name("x")), 2)
    let m = mu + a + b + c + d + e + f + g
    observe y : Resp <- Normal(loc=m, scale=1.0)
    return mu

export model
"""

_SOURCES = {
    "patterns": _DECLARATIONS + "\n" + _PATTERNS + "\n" + _MODEL,
    "nested": _DECLARATIONS + "\n" + _NESTED + "\n" + _MODEL,
}

_DATA = {"y": [1.0, 2.0, 15.5]}
_POINTS = ({"mu": 0.3}, {"mu": -1.25}, {"mu": 2.0})

_ADMITTING = frozenset(
    {"pyro", "numpyro", "pymc", "edward2", "turing", "gen", "webppl", "church"}
)
_REFUSALS = {
    "stan": "qiec:capability:case:",
    "bugs": "call:graph:",
    "jags": "call:graph:",
}


def _oracle(mu: float) -> float:
    """The model's log joint by torch, from the matches worked by hand.

    Parameters
    ----------
    mu : float
        The latent.

    Returns
    -------
    float
        The log joint.
    """
    shift = mu + 3.0 + 2.0 + 1.5 + 2.5 + 4.5 + 3.5 + 0.25
    normal = torch.distributions.Normal
    value = torch.tensor(mu, dtype=torch.float64)
    y = torch.tensor(_DATA["y"], dtype=torch.float64)
    total = normal(0.0, 1.0).log_prob(value) + normal(shift, 1.0).log_prob(y).sum()
    return float(total)


@pytest.mark.parametrize("encoding", sorted(_SOURCES))
def test_reference_machine_agrees_with_the_oracle(encoding: str) -> None:
    module = lower_qvr_to_qiec(
        parse(_SOURCES[encoding]), module_name="matches", file_path="m.qvr"
    )
    validate_module(module)
    for point in _POINTS:
        run = run_program(
            module, "model", data={"y": tuple(_DATA["y"])}, sites=dict(point)
        )
        assert float(run.log_joint) == pytest.approx(_oracle(point["mu"]), rel=1e-6)


@pytest.mark.parametrize("encoding", sorted(_SOURCES))
def test_compiled_runtime_agrees_with_the_oracle(encoding: str) -> None:
    program = loads(_SOURCES[encoding]).morphism
    assert isinstance(program, MonadicProgram)
    for point in _POINTS:
        joint = program.log_joint(
            torch.zeros(1, 1),
            {
                "y": torch.tensor(_DATA["y"], dtype=torch.float64),
                "mu": torch.tensor(point["mu"], dtype=torch.float64),
            },
        )
        assert float(joint[0]) == pytest.approx(_oracle(point["mu"]), rel=1e-6)


def test_inlined_constructor_patterns_read_the_payload_as_text() -> None:
    """An inlined string comparison sees the payload of each Name."""
    source = (
        _SOURCES["nested"]
        .replace('if s == "c" then', 'if s + "!" != "x!" then')
        .replace('shape(Lam(Name("x")), 2)', 'shape(Name("x"), 2)')
    )
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    mu = 0.3
    joint = program.log_joint(
        torch.zeros(1, 1),
        {
            "y": torch.tensor(_DATA["y"], dtype=torch.float64),
            "mu": torch.tensor(mu, dtype=torch.float64),
        },
    )
    assert float(joint[0]) == pytest.approx(_oracle(mu), rel=1e-6)


@pytest.mark.parametrize("target", ["pyro", "pymc"])
@pytest.mark.parametrize("encoding", sorted(_SOURCES))
def test_python_targets_agree_with_the_oracle(target: str, encoding: str) -> None:
    emitted = transpile(parse(_SOURCES[encoding]), target=target)
    for point in _POINTS:
        if target == "pyro":
            scored = pyro_log_density(emitted, _DATA, point)
        else:
            scored = pymc_log_density(emitted, _DATA, point)
        assert scored == pytest.approx(_oracle(point["mu"]), rel=1e-6)


@pytest.mark.parametrize("target", sorted(available_targets()))
def test_every_target_renders_the_match_or_refuses_by_capability(target: str) -> None:
    module = parse(_SOURCES["patterns"])
    if target in _ADMITTING:
        emitted = transpile(module, target=target).decode("utf-8")
        assert "__stage_" in emitted, "the shared default subtree is not rendered"
        assert "__select_" in emitted, "the shared clause bodies are not rendered"
        assert "eq_string" in emitted, "the string literal test is not rendered"
        return
    with pytest.raises(UnsupportedConstruct) as caught:
        transpile(module, target=target)
    expected = _REFUSALS[target]
    assert any(kind.startswith(expected) for kind in caught.value.kinds), (
        caught.value.kinds
    )


def test_every_target_is_classified() -> None:
    assert set(available_targets()) == _ADMITTING | set(_REFUSALS)
