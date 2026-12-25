"""Forward plans run a program forward exactly as the reference machine does.

`MonadicProgram.rsample` runs through `quivers.effects.forward_plan`: a
plan compiled once per layout and replayed as a traced graph. Every check
here compares it with the reference machine
(`quivers.effects.interpreter.REFERENCE_EVALUATOR`) at the same seed with
`torch.equal`: the plan draws from the random stream in the machine's
order, so the values agree bit for bit. Errors agree in type: a value
outside its family's support, a draw its own family refuses, a host value
the machine refuses.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Mapping

import pytest
import torch

from quivers._domain_errors import ParameterDomainError
from quivers.continuous.parameter_parts import stack_parameters
from quivers.continuous.plate import VectorisedObserve
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.effects import forward_plan
from quivers.effects.do import do
from quivers.effects.forward_plan import ForwardPlan, compiled_forward
from quivers.effects.interpreter import REFERENCE_EVALUATOR
from quivers.inference.trace import trace
from quivers.qiec.kinds import NAT
from quivers.qiec.types import IndexLiteral

_ROOT = pathlib.Path(__file__).resolve().parents[1]

_CORPORA = (
    "tests/transpile/fixtures/steps",
    "tests/transpile/fixtures/families",
    "tests/transpile/fixtures/let_expressions",
    "tests/transpile/fixtures/axes",
    "tests/transpile/fixtures/statements",
    "tests/transpile/fixtures/options",
    "tests/benchmarks/models",
)


_NO_PROGRAM: dict[str, str] = {
    "composition_decl": "line 6, col 0: composition 'log_prob': missing required "
    "entries ['join', 'tensor_op']",
    "morphism_decl_init_family": "line 3, col 42: morphism 'prior': option 'scale' "
    "is not read by role=kernel",
    "option_flag": "line 6, col 42: sample step: unknown option 'learnable'",
    "option_number": "line 3, col 43: morphism 'kernel': option 'scale' is not read "
    "by role=kernel",
    "qiec_computation_decl": "",
    "qiec_effectful_computation": "",
    "qiec_weight_primitives": "",
}
"""The fixtures that give no program to run, by name.

Each has the error its compilation stops at, or nothing where the module
compiles and exports no program."""

_SOURCES = sorted(
    path for corpus in _CORPORA for path in (_ROOT / corpus).glob("*.qvr")
)

_FIXTURES = [path for path in _SOURCES if path.stem not in _NO_PROGRAM]

Output = torch.Tensor | dict[str, torch.Tensor]


def _program(source: str) -> MonadicProgram:
    """Compile a module whose export is a program.

    Parameters
    ----------
    source : str
        The QVR source.

    Returns
    -------
    MonadicProgram
        The exported program.
    """
    exported = loads(source).morphism
    assert isinstance(exported, MonadicProgram)
    return exported


def _input(program: MonadicProgram) -> torch.Tensor:
    """One run's input to a program.

    Parameters
    ----------
    program : MonadicProgram
        The program.

    Returns
    -------
    torch.Tensor
        A zero input of one row, as wide as the program's parameters.
    """
    width = sum(program._param_dims) if program._param_dims else 1
    return torch.zeros(1, max(width, 1))


def _same(left: Output, right: Output) -> bool:
    """Whether two outputs are equal, tensor for tensor.

    Parameters
    ----------
    left : Output
        One output.
    right : Output
        The other.

    Returns
    -------
    bool
        Equal keys, shapes, dtypes, and entries, NaN equal to NaN.
    """
    if isinstance(left, dict) or isinstance(right, dict):
        return (
            isinstance(left, dict)
            and isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_same(left[key], right[key]) for key in left)
        )
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and bool(
            torch.equal(left, right)
            or (
                left.is_floating_point()
                and torch.allclose(left, right, rtol=0.0, atol=0.0, equal_nan=True)
            )
        )
    )


def _runs(run: Callable[[], Output], seed: int, count: int) -> list[Output] | Exception:
    """Several consecutive runs from one seed, or the error the first raises.

    Parameters
    ----------
    run : Callable[[], Output]
        One run.
    seed : int
        The seed.
    count : int
        The runs.

    Returns
    -------
    list[Output] | Exception
        The outputs, or the error.
    """
    torch.manual_seed(seed)
    try:
        return [run() for _ in range(count)]
    except Exception as error:  # noqa: BLE001
        return error


@pytest.mark.parametrize("name", sorted(_NO_PROGRAM))
def test_a_fixture_without_a_program_is_pinned_to_its_reason(name: str) -> None:
    """A fixture no test here runs has an error, or a module without a program.

    Parameters
    ----------
    name : str
        The fixture's name.
    """
    (path,) = (path for path in _SOURCES if path.stem == name)
    if _NO_PROGRAM[name]:
        with pytest.raises(CompileError) as refused:
            loads(path.read_text())
        assert str(refused.value).startswith(_NO_PROGRAM[name])
    else:
        assert loads(path.read_text()).morphism is None


@pytest.mark.parametrize("path", _FIXTURES, ids=lambda path: path.stem)
def test_runs_equal_the_machine(path: pathlib.Path) -> None:
    """Consecutive runs from a seed equal the machine's, or both raise alike.

    The first run prepares and traces the plan; the later ones replay the
    traced graph, so the check covers both.
    """
    program = _program(path.read_text())
    x = _input(program)
    for seed in (0, 1):
        expected = _runs(
            lambda: REFERENCE_EVALUATOR.sample_program(program, x, torch.Size(), None),
            seed,
            3,
        )
        actual = _runs(lambda: program.rsample(x), seed, 3)
        if isinstance(expected, Exception):
            assert isinstance(actual, Exception), f"the machine raises {expected!r}"
            assert type(actual) is type(expected)
            return
        assert not isinstance(actual, Exception), f"the plan raises {actual!r}"
        assert all(
            _same(left, right) for left, right in zip(expected, actual, strict=True)
        )


_REGRESSION = """
object Row : FinSet 6
object Column : FinSet 3

object Values : Real 1

program regression(design : Real[Fin Row, Fin Column]) : Row -> Values
    let beta : Column <- sample Normal(loc=0.0, scale=1.0)
    let mean = matmul(design, beta)
    let sigma <- sample LogNormal(loc=0.0, scale=0.5)
    observe y : Row <- Normal(loc=mean, scale=sigma)
    return y

export regression
"""


@pytest.fixture
def regression() -> tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]]:
    """A regression program, one run's input, and its design matrix.

    Returns
    -------
    tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]]
        The program, the input, and the host data.
    """
    design = torch.randn(
        6, 3, generator=torch.Generator().manual_seed(6), dtype=torch.float64
    )
    return _program(_REGRESSION), torch.zeros(1, 1), {"design": design}


def test_a_regression_runs_through_its_plan(
    regression: tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]],
) -> None:
    """A program with host data is prepared once and replayed as a graph."""
    program, x, data = regression
    plan = compiled_forward(program, x, data)
    assert isinstance(plan, ForwardPlan)
    expected = _runs(
        lambda: REFERENCE_EVALUATOR.sample_program(program, x, torch.Size(), data),
        5,
        4,
    )
    actual = _runs(lambda: program.rsample(x, observations=data), 5, 4)
    assert not isinstance(expected, Exception)
    assert not isinstance(actual, Exception)
    assert all(_same(a, b) for a, b in zip(expected, actual, strict=True))
    assert compiled_forward(program, x, data) is plan
    graphs = forward_plan._GRAPHS.entries(plan)
    assert len(graphs) == 1
    assert not any(isinstance(entry, str) for entry in graphs.values())


def test_recent_one_run_layout_reads_current_data(
    regression: tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]],
) -> None:
    """A warm sampling call reads changed data and revalidates a changed shape."""
    program, x, data = regression
    design = data["design"]
    with torch.no_grad():
        program.rsample(x, observations=data)
        design.mul_(-0.75)
        expected = _runs(
            lambda: REFERENCE_EVALUATOR.sample_program(program, x, torch.Size(), data),
            5,
            2,
        )
        actual = _runs(lambda: program.rsample(x, observations=data), 5, 2)
    assert not isinstance(expected, Exception)
    assert not isinstance(actual, Exception)
    assert all(_same(a, b) for a, b in zip(expected, actual, strict=True))

    design.resize_(2, 3)
    with torch.no_grad(), pytest.raises(ValueError, match="design"):
        program.rsample(x, observations=data)


@pytest.mark.parametrize("sample_shape", [torch.Size(), torch.Size([3])])
def test_a_forward_plan_specializes_for_argument_gradients(
    regression: tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]],
    sample_shape: torch.Size,
) -> None:
    """One prepared layout has separate graphs for the two gradient layouts.

    Parameters
    ----------
    regression : tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]]
        The program, its input and its host data.
    sample_shape : torch.Size
        The shape of the draw, either one call or several mapped calls.
    """
    program, x, data = regression
    plan = compiled_forward(program, x, data)
    assert isinstance(plan, ForwardPlan)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        plain = program.rsample(x, sample_shape, observations=data)

        design = data["design"].clone().requires_grad_()
        differentiated = {"design": design}
        assert compiled_forward(program, x, differentiated) is plan
        torch.manual_seed(21)
        value = program.rsample(x, sample_shape, observations=differentiated)
        assert isinstance(value, torch.Tensor)
        (gradient,) = torch.autograd.grad(value.sum(), design)
        assert torch.isfinite(gradient).all() and bool(gradient.abs().any())

        torch.manual_seed(21)
        reference = REFERENCE_EVALUATOR.sample_program(
            program, x, sample_shape, differentiated
        )
        assert isinstance(reference, torch.Tensor)
        (reference_gradient,) = torch.autograd.grad(reference.sum(), design)
    assert isinstance(plain, torch.Tensor) and torch.equal(plain, value)
    torch.testing.assert_close(value, reference, rtol=0, atol=0)
    torch.testing.assert_close(gradient, reference_gradient, rtol=0, atol=0)
    assert len(forward_plan._GRAPHS.entries(plan)) == 2


def test_each_layout_of_a_plan_replays_its_own_graph(
    regression: tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two run counts share a prepared layout and replay on changed data."""
    program, x, data = regression
    plan = compiled_forward(program, x, data)
    assert isinstance(plan, ForwardPlan)
    calls = 0
    original = forward_plan._prepare_mapped_layout

    def counted(
        model: MonadicProgram, rows: torch.Tensor, values: Mapping[str, torch.Tensor]
    ) -> tuple[ForwardPlan, dict[str, bool]] | str:
        nonlocal calls
        calls += 1
        return original(model, rows, values)

    monkeypatch.setattr(forward_plan, "_prepare_mapped_layout", counted)
    for count, multiplier in ((3, 1.0), (5, 1.0), (3, -2.0), (5, 3.0)):
        given = {"design": data["design"] * multiplier}
        shape = torch.Size([count])
        expected = _runs(
            lambda: REFERENCE_EVALUATOR.sample_program(program, x, shape, given),
            count,
            2,
        )
        actual = _runs(
            lambda: program.rsample(x, sample_shape=shape, observations=given),
            count,
            2,
        )
        assert not isinstance(expected, Exception)
        assert not isinstance(actual, Exception)
        assert all(_same(a, b) for a, b in zip(expected, actual, strict=True))
    graphs = forward_plan._GRAPHS.entries(plan)
    assert calls == 1
    assert len(graphs) == 2
    assert not any(isinstance(entry, str) for entry in graphs.values())


def test_shared_draw_replays_new_data_and_rechecks_layout(
    regression: tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm shared draws read live tensors, falling back on layout changes."""
    program, x, data = regression
    design = data["design"]
    original = forward_plan._mapped_layout
    calls = 0

    def counted(
        model: MonadicProgram, rows: torch.Tensor, values: Mapping[str, torch.Tensor]
    ) -> tuple[ForwardPlan, dict[str, bool]] | str:
        nonlocal calls
        calls += 1
        return original(model, rows, values)

    monkeypatch.setattr(forward_plan, "_mapped_layout", counted)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for shape, matrix, expected_calls in (
            ((6,), design, 1),
            ((2, 3), -design, 1),
            ((6,), design.T.contiguous().T, 2),
            ((4,), design, 3),
        ):
            given = {"design": matrix}
            torch.manual_seed(2027)
            expected = REFERENCE_EVALUATOR.sample_program(
                program, x, torch.Size(shape), given
            )
            state = torch.get_rng_state()
            torch.manual_seed(2027)
            actual = program.rsample(
                x, sample_shape=torch.Size(shape), observations=given
            )
            assert _same(actual, expected)
            assert torch.equal(torch.get_rng_state(), state)
            assert calls == expected_calls


def test_sampling_and_full_traces_share_a_guarded_draw(regression, monkeypatch):
    """Keep bindings and site values on replay in either folding mode."""
    program, x, data = regression
    count = 6
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        program.rsample(x, sample_shape=torch.Size([count]), observations=data)
        plan = compiled_forward(program, x, data)
        assert isinstance(plan, ForwardPlan)
        given = {"design": -data["design"]}

        def unexpected(*args):
            pytest.fail("the shared layout should already be prepared")

        monkeypatch.setattr(forward_plan, "_mapped_layout", unexpected)
        for fold in (False, True):
            torch.manual_seed(239)
            expected = plan.run_mapped(x, given, {"design": False}, count, fold)
            state = torch.get_rng_state()
            torch.manual_seed(239)
            actual = forward_plan.forward_runs(program, x, given, count, fold=fold)
            assert not isinstance(actual, str)
            assert actual[-1] == expected[-1]
            for got, want in zip(actual[:-1], expected[:-1], strict=True):
                assert _same(got, want)
            assert torch.equal(torch.get_rng_state(), state)


def test_explicit_per_run_flags_do_not_install_a_shared_replay(
    regression: tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]],
) -> None:
    """A caller's mutable classification belongs to its own mapped call."""
    program, x, data = regression
    plan = compiled_forward(program, x, data)
    assert isinstance(plan, ForwardPlan)
    flags = {"design": False}
    with torch.no_grad():
        plan.run_mapped(x, data, flags, 4, fold=False)
    flags["design"] = True
    assert forward_plan._PREPARED[program].mapped is None


@pytest.mark.parametrize("shape", [torch.Size(), torch.Size([3])])
def test_a_mapped_plan_rechecks_external_indices(shape: torch.Size) -> None:
    """Both a changed value and a changed declaration can invalidate an index."""
    program = _program("""
object One : FinSet 1
object Values : Real 1

program lookup(table : Real[Fin 3], i : Int) : One -> Values
    let loc = table[i]
    observe y : One <- Normal(loc=loc, scale=1.0)
    return y
export lookup
""")
    assert "i" in program.host_index_bounds
    run = _input(program)
    data = {"table": torch.tensor([6.0, 8.0, 9.0]), "i": torch.tensor(2)}
    assert isinstance(program.rsample(run, shape, observations=data), torch.Tensor)
    data["i"].fill_(3)
    with pytest.raises(ValueError, match=r"index datum 'i' must contain indices"):
        program.rsample(run, shape, observations=data)
    data["i"].fill_(2)
    assert isinstance(program.rsample(run, shape, observations=data), torch.Tensor)
    program.host_index_bounds = {"i": (IndexLiteral(value=2, sort=NAT),)}
    with pytest.raises(ValueError, match=r"index datum 'i' must contain indices"):
        program.rsample(run, shape, observations=data)


def test_given_values_clamp_and_score_as_the_machine_does(
    regression: tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]],
) -> None:
    """A given site value is taken, and a value outside the support is refused."""
    program, x, data = regression
    given = {**data, "sigma": torch.tensor([[0.25]], dtype=torch.float64)}
    expected = _runs(
        lambda: REFERENCE_EVALUATOR.sample_program(program, x, torch.Size(), given),
        2,
        2,
    )
    actual = _runs(lambda: program.rsample(x, observations=given), 2, 2)
    assert not isinstance(expected, Exception)
    assert not isinstance(actual, Exception)
    assert all(_same(a, b) for a, b in zip(expected, actual, strict=True))
    refused = {**data, "sigma": torch.tensor([[-1.0]], dtype=torch.float64)}
    with pytest.raises(ValueError) as machine:
        REFERENCE_EVALUATOR.sample_program(program, x, torch.Size(), refused)
    with pytest.raises(ValueError) as plan:
        program.rsample(x, observations=refused)
    assert str(plan.value) == str(machine.value)


def test_an_intervention_fixes_its_site(
    regression: tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]],
) -> None:
    """Under ``do``, the plan takes the fixed value, as the machine does."""
    program, x, data = regression
    fixed = {"beta": torch.tensor([[1.0, -2.0, 0.5]], dtype=torch.float64)}
    with do(fixed):
        expected = _runs(
            lambda: REFERENCE_EVALUATOR.sample_program(program, x, torch.Size(), data),
            3,
            2,
        )
        actual = _runs(lambda: program.rsample(x, observations=data), 3, 2)
    assert not isinstance(expected, Exception)
    assert not isinstance(actual, Exception)
    assert all(_same(a, b) for a, b in zip(expected, actual, strict=True))


def test_other_handlers_run_on_the_machine(
    regression: tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]],
) -> None:
    """A run under a handler that does more than fix sites is the machine's."""
    program, x, data = regression
    torch.manual_seed(4)
    recorded = trace(program, x, observations={"design": data["design"]})
    torch.manual_seed(4)
    expected = REFERENCE_EVALUATOR.sample_program(program, x, torch.Size(), data)
    value = recorded.sites["y"].value
    assert isinstance(expected, torch.Tensor)
    assert isinstance(value, torch.Tensor)
    assert torch.equal(value, expected)


def test_a_reversed_scan_compiles_and_runs_in_visit_order() -> None:
    """The compiled scan returns the reference output at the same seed."""
    path = _ROOT / "tests/transpile/fixtures/steps/scan_reverse.qvr"
    program = _program(path.read_text())
    x = torch.tensor([[[0.1], [-0.2], [0.4]]])
    plan = compiled_forward(program, x, {})
    assert isinstance(plan, ForwardPlan), plan
    actual = _runs(lambda: program.rsample(x), 7, 2)
    reference = _runs(
        lambda: REFERENCE_EVALUATOR.sample_program(program, x, torch.Size(), None),
        7,
        2,
    )
    assert isinstance(actual, list) and isinstance(reference, list)
    assert all(_same(a, b) for a, b in zip(actual, reference, strict=True))


def test_a_draw_its_family_refuses_is_refused() -> None:
    """The first run of a layout scores its draws, as the machine scores each.

    A draw whose parameters its family's density refuses, a uniform law
    whose lower bound exceeds its upper one, raises on the first call,
    from a copy of the random state, so the run that follows the check
    still draws what the machine draws.
    """
    source = """
object Obs : FinSet 3
object Values : Real 1

program uniform_fixture : Obs -> Values
    let upper <- sample Normal(loc=0.0, scale=1.0)
    observe y : Obs <- Uniform(low=1.0, high=upper)
    return y
export uniform_fixture
"""
    with pytest.raises(QiecDiagnosticError, match="Uniform low must be below high"):
        _program(source.replace("high=upper", "high=0.0"))
    program = _program(source)
    x = _input(program)
    # The first Normal draw falls below one at seed 1 and above it at seed 0.
    for seed in (1, 0):
        expected = _runs(
            lambda: REFERENCE_EVALUATOR.sample_program(program, x, torch.Size(), None),
            seed,
            1,
        )
        actual = _runs(lambda: program.rsample(x), seed, 1)
        if seed == 1:
            assert isinstance(expected, ParameterDomainError)
            assert "Uniform low must be below high" in str(expected)
            assert type(actual) is type(expected)
            assert str(actual) == str(expected)
        else:
            assert isinstance(expected, list) and isinstance(actual, list)
            assert _same(actual[0], expected[0])


def test_an_observation_draws_at_its_parts_as_at_its_packed_parameters(
    regression: tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]],
) -> None:
    """Drawing at the parts equals drawing at the packed parameters."""
    program, _, _ = regression
    (observe,) = [
        module for module in program.modules() if isinstance(module, VectorisedObserve)
    ]
    mean = torch.randn(6, dtype=torch.float64)
    for scale in (torch.tensor(0.7, dtype=torch.float64), torch.rand(6) + 0.5):
        parts = ((mean, scale.to(torch.float64)), (0, 0), (None, None))
        for shape in (torch.Size(), torch.Size([4])):
            torch.manual_seed(11)
            direct = observe.rsample_parts(parts, shape)
            torch.manual_seed(11)
            packed = observe.rsample(stack_parameters(*parts), shape)
            assert _same(direct, packed)
