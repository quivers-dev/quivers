"""Enumeration leaves out support values of zero prior probability.

A `marginalize` block's log marginal is a log-sum-exp over the support of
the latent's law, and a value of prior probability zero contributes
``-inf`` to it whatever its continuation scores. The enumeration handler
therefore resumes only values of positive prior (at some position of a
plated draw), and a marginalized chain's transition table keeps a zero-prior
value's prior as its entry without running the cell. Each check compares
the handler with the same handler made to resume every value, by
monkeypatching `quivers.qiec.builtins._impossible` to answer ``False``:
values and gradients are bitwise equal, and the resumptions are counted.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import loads
from quivers.qiec import builtins
from quivers.qiec.program_runtime import run_program
from quivers.testing import run_module

GUARDED = """\
import std.weights as Weights

object Trial : FinSet 1
object Coin : FinSet 2

program guarded(y : Bool) : Trial -> Trial
    let law = [1.0, 0.0]
    marginalize c : Coin <- Categorical(probs=law)
        let chance = 0.25 / real(1 - c)
        observe y <- Bernoulli(probs=chance)
    return y

define run(y : Bool) : Bool * LogWeight !{} =
    handle score with Weights.weigh[Bool] in
        guarded(y)

define probability(y : Bool) : Real !{} =
    let result <- run(y)
    return exp(weight_value(result[1]))

test "the marginal ignores a branch of zero prior" [numbers=float64] =
    expect probability(true) == 0.25 within 1e-15
"""

THREE = """
object Trial : FinSet 1
object Item : FinSet 6

program three(law : Real[Fin 6], y : Bool) : Trial -> Trial
    marginalize a : Item <- Categorical({FORM})
        marginalize b : Item <- Categorical({FORM})
            marginalize c : Item <- Categorical({FORM})
                let chance = 0.1 + 0.1 * real(a + b + c) / 15.0
                observe y <- Bernoulli(probs=chance)
    return y
"""


@pytest.fixture
def resumes_every_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the enumeration resume every support value, as a reference.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The fixture that restores the handler afterwards.
    """
    monkeypatch.setattr(builtins, "_impossible", lambda _prior: False)


@pytest.fixture
def checks(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[bool]]:
    """Record whether each support value the enumeration meets is skipped.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The fixture that restores the handler afterwards.

    Yields
    ------
    list[bool]
        One entry per support value met, true when it was not resumed.
    """
    seen: list[bool] = []
    original = builtins._impossible

    def counted(prior: torch.Tensor) -> bool:
        impossible = original(prior)
        seen.append(impossible)
        return impossible

    monkeypatch.setattr(builtins, "_impossible", counted)
    yield seen


def _three(form: str, law: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The log joint of three nested draws over six values, and its gradient.

    Parameters
    ----------
    form : str
        The Categorical's argument, ``probs=law`` or ``logits=law``.
    law : torch.Tensor
        The law's probabilities or logits, a leaf that requires a gradient.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The log joint and its gradient with respect to the law.
    """
    module = loads(THREE.replace("{FORM}", form)).qiec
    assert module is not None
    run = run_program(
        module,
        "three",
        data={"law": law, "y": True},
        sites={},
        distributions=TensorBackend(),
    )
    run.log_joint.backward()
    assert law.grad is not None
    return run.log_joint.detach(), law.grad.clone()


def _law(values: list[float]) -> torch.Tensor:
    """A float64 leaf that requires a gradient.

    Parameters
    ----------
    values : list[float]
        The entries.

    Returns
    -------
    torch.Tensor
        The leaf.
    """
    return torch.tensor(values, dtype=torch.float64, requires_grad=True)


_PROBS = [0.5, 0.0, 0.25, 0.0, 0.25, 0.0]
_LOGITS = [0.0, float("-inf"), -0.5, float("-inf"), 1.0, float("-inf")]


@pytest.mark.parametrize(
    ("form", "values", "tolerance"),
    [("probs=law", _PROBS, 0.0), ("logits=law", _LOGITS, 1e-16)],
    ids=["probs", "logits"],
)
def test_skipping_zero_prior_values_is_exact_with_gradients(
    form: str, values: list[float], tolerance: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The log marginal is bitwise equal, and so is its gradient by ``probs``.

    By ``logits``, the gradient through the log normalizer sums the
    contributions of a log-sum-exp with more or fewer ``-inf`` entries, in a
    different order, so it is pinned at an absolute ``1e-16`` (the observed
    difference is ``5.6e-17``, below one unit in the last place of the
    largest entry), and the entries of the impossible values are bitwise
    equal.
    """
    # Every skipped value has a finite, nonzero downstream score: the
    # observation's chance grows with a + b + c, so it differs at every value.
    skipped = _three(form, _law(values))
    monkeypatch.setattr(builtins, "_impossible", lambda _prior: False)
    resumed = _three(form, _law(values))
    assert torch.isfinite(skipped[0])
    assert torch.equal(skipped[0], resumed[0])
    assert float((skipped[1] - resumed[1]).abs().max()) <= tolerance
    zero = 0.0 if form == "probs=law" else float("-inf")
    impossible = torch.tensor([value == zero for value in values])
    assert torch.equal(skipped[1][impossible], resumed[1][impossible])


def test_three_draws_resume_only_the_positive_values(checks: list[bool]) -> None:
    _three("probs=law", _law(_PROBS))
    # three live values at each level: 6 + 3 * 6 + 9 * 6 values met
    assert len(checks) == 6 + 18 + 54
    assert sum(not skipped for skipped in checks) == 3 + 9 + 27


def test_a_body_undefined_off_the_support_runs(tmp_path: Path) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(GUARDED)
    report = run_module(path, roots=(tmp_path,))
    assert not report.error
    assert [(result.name, result.status) for result in report.results] == [
        ("the marginal ignores a branch of zero prior", "passed")
    ]


@pytest.mark.usefixtures("resumes_every_value")
def test_resuming_the_zero_prior_value_fails_that_body(tmp_path: Path) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(GUARDED)
    report = run_module(path, roots=(tmp_path,))
    (result,) = report.results
    assert result.status == "error"
    assert "div_real divides by zero" in result.message


HMM = """
object State : FinSet 3
object Symbol : FinSet 2
object StartVec : Real 3

program hmm_step(symbol, z_prev) : Symbol * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        observe symbol <- Categorical(probs=emission[z])
    return z

define chain = scan(hmm_step, init=start)

program hmm : Symbol -> StartVec
    let start = [0.5, 0.5, 0.0]
    let transition = [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]]
    let emission = [[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]]
    let path <- apply chain [transition, emission, start]
    return start

export hmm
"""


def _chain() -> float:
    """The log joint of a marginalized chain whose transitions have zeros.

    Returns
    -------
    float
        The reference machine's log joint.
    """
    program = loads(HMM)
    run = program.run("hmm", data={"symbol": (0, 1, 1, 0, 1)}, sites={}, seed=0)
    assert run.log_joint is not None
    return float(run.log_joint)


def test_a_chain_with_zero_transitions_is_unchanged_by_skipping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skipped = _chain()
    monkeypatch.setattr(builtins, "_impossible", lambda _prior: False)
    assert skipped == _chain()
    assert skipped == skipped and skipped > float("-inf")


def test_a_chain_row_keeps_zero_transitions_without_running_the_cell(
    checks: list[bool],
) -> None:
    _chain()
    # each of the three rows of the transition table has one zero entry
    assert any(checks)
    assert not all(checks)
