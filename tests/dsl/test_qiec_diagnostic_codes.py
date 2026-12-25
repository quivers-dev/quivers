"""Stable diagnostic codes for the conditions a tool dispatches on.

A code is what an editor, a CI gate, or a migration script keys off, so
it has to name the condition rather than the pass that happened to catch
it. Codes are attached where a rejection is raised, because only that
site knows which condition fired, and the lowerer preserves them rather
than overwriting with its own.

Every case here is a source module that must be rejected, paired with
the code the rejection must carry. A test that only checked rejection
would pass even if every condition collapsed to one code.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import quivers

from quivers.cli import main
from quivers.dsl import parse
from quivers.dsl.qiec_lowering import QiecDiagnosticError, lower_qvr_to_qiec
from quivers.dsl.qiec_tooling import QIEC_DIAGNOSTIC_CODES, qiec_diagnostic


_HANDLER = """effect E
    op : Int
handler h for E : Int -> Int [coverage=total, implementation=authored]
    return x =>
        return {answer}
    op() resumes {grade} =>
{body}
"""


def _handler(
    *, grade: str = "1", body: str = "        resume(0)", answer: str = "x"
) -> str:
    """A one-operation handler, varied where a test needs it.

    Parameters
    ----------
    grade : str
        The clause's declared resumption grade.
    body : str
        The clause body, indented to its block.
    answer : str
        What the return clause answers with.

    Returns
    -------
    str
        QVR source for the module.
    """
    return _HANDLER.format(grade=grade, body=body, answer=answer)


_COUNTED_CHAIN = """object State : FinSet 2
object Symbol : FinSet 3
object Other : FinSet 4
object Values : Real 1

program cell(symbol, z_prev) : Symbol * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        observe symbol <- Categorical(probs=emission[z])
    return z

define chain = scan(cell, init=start)

program prog : Other -> Values
    let start <- sample Dirichlet(concentration=1.0) [over=State]
    let transition : State <- sample Dirichlet(concentration=1.0) [over=State, iid_over=State]
    let emission : State <- sample Dirichlet(concentration=1.0) [over=Symbol, iid_over=State]
    let path <- apply chain [transition, emission, start]
    return start
export prog
"""

_GAUSSIAN_CHAIN = """object State : Real 2
object Obs : Real 2
object Other : Real 3
object K : FinSet 2

program cell(y_t, s_prev) : Obs * State -> State
    let center = matmul(transition, s_prev)
    marginalize s : State <- MultivariateNormal(loc=center, scale_tril=noise)
        let reading = matmul(loading, s)
        observe y_t <- MultivariateNormal(loc=reading, scale_tril=readout)
    return s

define chain = scan(cell, init=s0)

program prog : Other -> State
    let transition : K <- sample Normal(loc=0.0, scale=1.0) [over=K, iid_over=K]
    let noise : K <- sample Normal(loc=0.0, scale=1.0) [over=K, iid_over=K]
    let loading : K <- sample Normal(loc=0.0, scale=1.0) [over=K, iid_over=K]
    let readout : K <- sample Normal(loc=0.0, scale=1.0) [over=K, iid_over=K]
    let s0 <- sample Normal(loc=0.0, scale=1.0) [over=K]
    let path <- apply chain [transition, noise, loading, readout, s0]
    return s0
export prog
"""


_CASES: dict[str, tuple[str, str]] = {
    "a marginalized chain over another object than its cell reads": (
        _COUNTED_CHAIN,
        "qiec-chain-entry",
    ),
    "a marginalized Gaussian chain over entries of another width": (
        _GAUSSIAN_CHAIN,
        "qiec-chain-entry",
    ),
    "a marginalized chain whose sequence and cell agree but start does not": (
        _COUNTED_CHAIN.replace(": Other ->", ": Symbol ->").replace(
            "start <- sample Dirichlet(concentration=1.0) [over=State]",
            "start <- sample Dirichlet(concentration=1.0) [over=Symbol]",
        ),
        "qiec-program",
    ),
    "a clause resuming under grade zero": (
        _handler(grade="0"),
        "qiec-resumption",
    ),
    "a linear clause that never resumes": (
        _handler(grade="1", body="        return 0"),
        "qiec-resumption",
    ),
    "a return clause answering the wrong type": (
        _handler(answer='"text"'),
        "qiec-handler-body",
    ),
    "a call to an undeclared computation": (
        "define a() : Int !{} =\n    missing()\n",
        "qiec-route",
    ),
    "a call with the wrong value arity": (
        "define one(x : Int) : Int !{} =\n    return x\n"
        "define two() : Int !{} =\n    one()\n",
        "qiec-call-arity",
    ),
    "a call with the wrong static arity": (
        "define one[A : Type](x : A) : A !{} =\n    return x\n"
        "define two() : Int !{} =\n    one[Int, Int](1)\n",
        "qiec-call-arity",
    ),
    "a filter with data-dependent output shape": (
        "define positives() : Real[Fin 2] !{} =\n"
        "    return filter([-1.0, 1.0], x -> x > 0.0)\n",
        "qiec-collection:filter:dynamic-shape",
    ),
    "an eager-only builtin": (
        "define dropped(x : Real[Fin 2]) : Real[Fin 2] !{} =\n    return dropout(x)\n",
        "qiec-builtin:host-only",
    ),
    "a branch every earlier branch already matches": (
        "define flip(b : Bool) : Int !{} =\n"
        "    case b\n"
        "        true =>\n"
        "            return 1\n"
        "        false =>\n"
        "            return 0\n"
        "        _ =>\n"
        "            return 2\n",
        "qiec-redundant",
    ),
}


@pytest.mark.parametrize(
    ("source", "expected"), list(_CASES.values()), ids=list(_CASES)
)
def test_a_rejection_carries_the_code_for_its_condition(
    source: str, expected: str
) -> None:
    """Each condition reports its own code, not a neighbour's.

    The arity and resumption cases are the ones that regressed before:
    the lowerer wrapped a kernel rejection and replaced its code with
    whichever one the surrounding pass used, collapsing a precise
    condition into a generic one.
    """
    with pytest.raises(QiecDiagnosticError) as raised:
        lower_qvr_to_qiec(parse(source), module_name="codes")
    assert raised.value.code == expected


@pytest.mark.parametrize("expected", sorted({code for _, code in _CASES.values()}))
def test_every_code_used_here_is_published(expected: str) -> None:
    """A code a tool can receive must appear in the published set.

    `qiec_diagnostic` falls back to classifying by message text for a
    code it does not recognise, so an unpublished code would be silently
    reclassified and the dispatch it was meant to drive would not happen.
    """
    assert expected in QIEC_DIAGNOSTIC_CODES


@pytest.mark.parametrize("source", [_COUNTED_CHAIN, _GAUSSIAN_CHAIN])
def test_a_chain_entry_code_reaches_the_command(
    source: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal of a chain's entries is reported at the step that feeds them."""
    path = tmp_path / "chain.qvr"
    path.write_text(source)
    line = source[: source.index("    let path")].count("\n") + 1
    assert main(["check", str(path)]) == 1
    captured = capsys.readouterr()
    assert (
        f"chain.qvr:{line}:4: error[qiec-chain-entry]: " in captured.out + captured.err
    )
    path.write_text(
        source.replace("Other ->", "Symbol ->" if "Symbol" in source else "Obs ->")
    )
    assert main(["check", str(path)]) == 0


def test_a_valid_module_raises_nothing() -> None:
    """The control: the fixtures differ from valid source only where intended.

    Without it, a mistake in the shared template could make every case
    above fail for a reason unrelated to the code being tested.
    """
    lower_qvr_to_qiec(parse(_handler()), module_name="codes")


def test_every_code_the_source_raises_is_published() -> None:
    """No carried code is reclassified by its message text.

    Every ``"qiec-..."`` literal in the package is a code some rejection
    carries, so each must be in the published set; otherwise
    `qiec_diagnostic`, and the CLI that reports through it, would print the
    code its text suggests, such as ``qiec-handler`` for an effect law a
    handler refutes.
    """
    root = Path(quivers.__file__).parent
    raised = {
        match
        for path in root.rglob("*.py")
        for match in re.findall(r'"(qiec-[a-z0-9:-]+)"', path.read_text())
    }
    assert raised - QIEC_DIAGNOSTIC_CODES == set()


@pytest.mark.parametrize(
    "code", ["qiec-effect-law", "qiec-effect-interchange", "qiec-simplex"]
)
def test_a_carried_code_is_reported_as_carried(code: str) -> None:
    error = QiecDiagnosticError(
        "effect law `swap` of instance `cell` is refuted by the listed handler "
        "`constant`",
        code=code,
        file="main.qvr",
    )
    assert qiec_diagnostic(error, None).code == code


def test_an_exception_without_a_code_is_classified_by_its_text() -> None:
    """Control: classification remains for an exception that carries no code."""
    assert (
        qiec_diagnostic(ValueError("unknown handler 'h'"), None).code == "qiec-handler"
    )
