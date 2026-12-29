"""What a prepared density decides once, and what every call still refuses.

A density of a compiled tensor computation reads its family's record when it is
prepared. A finite value proves some of its parameters to be in their sets, so
their checks run only when the value leaves them open. Every parameter outside
its set is refused as the reference machine refuses it, before the point.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from types import ModuleType

import didactic.api as dx
import pytest
import torch
from torch.distributions import constraints

from quivers import _parameter_domains
from quivers._domain_errors import ParameterDomainError
from quivers._positions import map_positions, map_runs
from quivers.continuous._closed_probability import (
    ClosedOneHotCategorical,
    _ValidatedCategorical,
)
from quivers.continuous.family_spec import FAMILY_REGISTRY
from quivers.continuous.param_transforms import category_logits
from quivers.continuous.tensor_backend import TensorBackend, prepared_density
from quivers.dsl import loads
from quivers.program import Program
from quivers.qiec import ExecutionFailure, run_named
from quivers.qiec.execution import parse_static_arguments
from quivers.qiec.families import FAMILIES
from quivers.qiec.numbers import NumberDomain

SOURCE = """
define category[n : Nat, v : Nat](x : Real[Fin n, Fin v], id : Int[Fin n]) : Real[Fin n] !{} =
    return for i : Fin n. weight_value(log_prob(Categorical(logits=x[i]), id[i]))
define shared[n : Nat, v : Nat](x : Real[Fin v], id : Int[Fin n]) : Real[Fin n] !{} =
    return for i : Fin n. weight_value(log_prob(Categorical(logits=x), id[i]))
define normal[n : Nat](loc : Real[Fin n], scale : Real[Fin n], y : Real[Fin n]) : Real[Fin n] !{} =
    return for i : Fin n. weight_value(log_prob(Normal(loc=loc[i], scale=scale[i]), y[i]))
define rate[n : Nat](rate : Real[Fin n], y : Real[Fin n]) : Real[Fin n] !{} =
    return for i : Fin n. weight_value(log_prob(Exponential(rate=rate[i]), y[i]))
define gamma[n : Nat](a : Real[Fin n], b : Real[Fin n], y : Real[Fin n]) : Real[Fin n] !{} =
    return for i : Fin n. weight_value(log_prob(Gamma(concentration=a[i], rate=b[i]), y[i]))
define uniform[n : Nat](a : Real[Fin n], b : Real[Fin n], y : Real[Fin n]) : Real[Fin n] !{} =
    return for i : Fin n. weight_value(log_prob(Uniform(low=a[i], high=b[i]), y[i]))
define level[n : Nat](a : Real[Fin n], id : Int[Fin n]) : Real[Fin n] !{} =
    return for i : Fin n. weight_value(log_prob(Categorical(logits=for j : Fin 3. a[i]), id[i]))
"""

OBSERVED = """
object Row : FinSet 2
object Class : FinSet 4

program seen(x : Real[Fin Row, Fin Class]) : Row -> Class
    observe y : Row <- Categorical(logits=x)
    return y

export seen
"""

_REFUSED = "a vector with a finite maximum"


@pytest.fixture(scope="module")
def program() -> Program:
    return loads(SOURCE)


@pytest.fixture(scope="module")
def observed() -> Program:
    return loads(OBSERVED)


def _real(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def _machine(
    program: Program, name: str, static: tuple[str, ...], *args: torch.Tensor
) -> torch.Tensor:
    module = program.qiec
    value = run_named(
        module,
        name,
        args,
        static_arguments=parse_static_arguments(module, name, static),
        distributions=TensorBackend(),
        numbers=NumberDomain.of(args[0]),
    ).value
    assert isinstance(value, torch.Tensor)
    return value


# Each row is scored at category 1. The row above it is a member.
ILLEGAL = {
    "nan elsewhere": (0.5, 1.0, math.nan, 0.0),
    "nan first": (math.nan, 1.0, 0.0, 0.0),
    "nan observed": (0.5, math.nan, 0.0, 0.0),
    "infinite elsewhere": (0.5, 1.0, 0.0, math.inf),
    "infinite observed": (0.5, math.inf, 0.0, 0.0),
    "no possible category": (-math.inf,) * 4,
    "infinite beside impossible": (-math.inf, 1.0, math.inf, -math.inf),
}
LEGAL = {
    "impossible elsewhere": (-math.inf, 1.0, 0.0, -math.inf),
    "impossible observed": (0.5, -math.inf, 0.0, 1.0),
    "one possible category": (-math.inf, 3.0, -math.inf, -math.inf),
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("row", ILLEGAL.values(), ids=ILLEGAL)
def test_a_row_with_no_law_is_refused_as_the_direct_check_refuses_it(
    program: Program,
    observed: Program,
    row: tuple[float, ...],
    dtype: torch.dtype,
) -> None:
    x = torch.tensor([(0.3, -0.7, 1.1, 0.2), row], dtype=dtype)
    ids = torch.tensor([1, 1])
    with pytest.raises(ParameterDomainError) as direct:
        _parameter_domains.demand_parameter(
            x, "Categorical", "logits", "category_logits"
        )
    text = str(direct.value)
    assert text.startswith(f"Categorical logits must be {_REFUSED}, not [")
    compiled = program.compile_tensor("category", static_arguments=("n=2", "v=4"))
    for given in (x, x.clone().requires_grad_()):
        with pytest.raises(ParameterDomainError) as scored:
            compiled(given, ids)
        assert str(scored.value) == text
    with pytest.raises(ExecutionFailure) as failure:
        _machine(program, "category", ("n=2", "v=4"), x, ids)
    assert text.split(", not")[0] in str(failure.value)
    if dtype == torch.float64:
        with pytest.raises(ParameterDomainError, match=f"'y'.*{_REFUSED}"):
            observed.morphism.log_joint(
                torch.zeros(1, dtype=torch.long), {"x": x, "y": ids}
            )


@pytest.mark.parametrize("row", LEGAL.values(), ids=LEGAL)
def test_a_row_with_an_impossible_category_is_scored(
    program: Program,
    observed: Program,
    monkeypatch: pytest.MonkeyPatch,
    row: tuple[float, ...],
) -> None:
    """The mass of an impossible category is zero, and the check admits the row."""
    x = torch.stack([_real(0.3, -0.7, 1.1, 0.2), _real(*row)])
    ids = torch.tensor([1, 1])
    mass = [sum(math.exp(entry) for entry in line) for line in x.tolist()]
    expected = x[:, 1] - _real(*mass).log()
    checks: list[str] = []
    original = _parameter_domains.demand_parameter

    def record(
        value: torch.Tensor, family: str, parameter: str, constraint: str
    ) -> None:
        checks.append(parameter)
        original(value, family, parameter, constraint)

    monkeypatch.setattr(_parameter_domains, "demand_parameter", record)
    compiled = program.compile_tensor("category", static_arguments=("n=2", "v=4"))
    torch.testing.assert_close(compiled(x, ids), expected)
    # A density of negative infinity answers nothing, so the check answers.
    assert checks == ([] if math.isfinite(row[1]) else ["logits"])
    monkeypatch.undo()
    torch.testing.assert_close(
        _machine(program, "category", ("n=2", "v=4"), x, ids), expected
    )
    joint = observed.morphism.log_joint(
        torch.zeros(1, dtype=torch.long), {"x": x, "y": ids}
    )
    torch.testing.assert_close(joint.sum(), expected.sum())


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("width", [4, 9, 67])
def test_no_category_of_a_row_with_no_law_has_a_finite_density(
    dtype: torch.dtype, width: int
) -> None:
    """The formula itself, with no check run, at every place of the bad entry."""
    rows = [torch.full((width,), -math.inf, dtype=dtype)]
    for bad in (math.nan, math.inf):
        for rest in (0.25, -math.inf):
            for place in range(width):
                row = torch.full((width,), rest, dtype=dtype)
                row[place] = bad
                rows.append(row)
    x = torch.stack(rows)
    assert not bool(category_logits.check(x).any())
    categories = torch.arange(width)
    scores = _ValidatedCategorical(logits=x[:, None], validate_args=False).log_prob(
        categories
    )
    assert scores.shape == (len(rows), width)
    assert not bool(torch.isfinite(scores).any())
    hot = ClosedOneHotCategorical(logits=x[:, None], validate_args=False).log_prob(
        torch.eye(width, dtype=dtype)
    )
    assert hot.shape == (len(rows), width)
    assert not bool(torch.isfinite(hot).any())


_BOUNDARY = (-math.inf, -1.0, -5e-324, -0.0, 0.0, math.inf, math.nan)
_POINTS = (-math.inf, -1.0, -0.0, 0.0, 5e-324, 0.5, 1.0, 1e300, math.inf)


@pytest.mark.parametrize(
    ("law", "name"),
    [
        (law, name)
        for law, spec in FAMILY_REGISTRY.items()
        for name in sorted(spec.finite_proves)
        if spec.log_density is not None
    ],
)
def test_the_density_torch_computes_proves_what_the_closed_form_proves(
    law: str, name: str
) -> None:
    """A prepared density reads the law's own ``log_prob``."""
    spec = FAMILY_REGISTRY[law]
    member = _parameter_domains.entrywise(FAMILIES[law].parameter(name).constraint)
    outside = [value for value in _BOUNDARY if not bool(member(_real(value)))]
    assert len(outside) >= 3
    for value in outside:
        given = {
            key: torch.tensor(value if key == name else 1.0, dtype=torch.float64)
            for key in spec.param_names
        }
        density = spec.dist_class(**given, validate_args=False).log_prob(
            _real(*_POINTS)
        )
        assert not bool(torch.isfinite(density).any()), (value, density)


@pytest.mark.parametrize(
    ("name", "given", "text"),
    [
        ("normal", ((0.0, math.nan), (1.0, -1.0), (0.0, 0.0)), "Normal loc"),
        ("normal", ((0.0, 0.0), (1.0, -1.0), (0.0, math.nan)), "Normal scale"),
        ("normal", ((0.0, math.inf), (1.0, 1.0), (0.0, 0.0)), "Normal loc"),
        ("rate", ((1.0, 0.0), (1.0, -1.0)), "Exponential rate"),
        ("gamma", ((1.0, 0.0), (-1.0, 1.0), (-1.0, 1.0)), "Gamma concentration"),
        ("uniform", ((0.0, 1.0), (1.0, 1.0), (0.5, 9.0)), "Uniform low must be"),
    ],
)
def test_the_first_parameter_outside_its_set_is_refused_before_the_point(
    program: Program,
    name: str,
    given: tuple[tuple[float, ...], ...],
    text: str,
) -> None:
    args = tuple(_real(*row) for row in given)
    with pytest.raises(ParameterDomainError) as scored:
        program.compile_tensor(name, static_arguments=("n=2",))(*args)
    assert str(scored.value).startswith(text)
    with pytest.raises(ExecutionFailure) as failure:
        _machine(program, name, ("n=2",), *args)
    assert text in str(failure.value)


def test_a_point_outside_the_support_is_refused_when_the_parameters_are_members(
    program: Program,
) -> None:
    f = program.compile_tensor("rate", static_arguments=("n=2",))
    with pytest.raises(ValueError, match="within the support") as refused:
        f(_real(1.0, 2.0), _real(1.0, -1.0))
    assert not isinstance(refused.value, ParameterDomainError)


def test_a_density_over_no_position_still_checks_its_parameter() -> None:
    score = prepared_density("Categorical", ("logits",), (0,), (), ())
    none = torch.zeros(0, dtype=torch.int64)
    assert score((_real(0.1, 0.2, 0.3),), none).shape == (0,)
    with pytest.raises(ParameterDomainError, match=_REFUSED):
        score((_real(0.1, math.nan, 0.3),), none)


def test_a_finite_density_whose_total_overflows_is_returned(program: Program) -> None:
    f = program.compile_tensor("normal", static_arguments=("n=3",))
    y = _real(1.3e154, 1.3e154, 1.3e154)
    scores = f(torch.zeros_like(y), torch.ones_like(y), y)
    assert bool(torch.isfinite(scores).all()) and not bool(torch.isfinite(scores.sum()))
    torch.testing.assert_close(scores, -(y**2) / 2)


def test_a_dtype_that_carries_no_reals_is_refused(program: Program) -> None:
    f = program.compile_tensor("normal", static_arguments=("n=2",))
    narrow = torch.ones(2, dtype=torch.float8_e4m3fn)
    with pytest.raises(TypeError, match="is not a real dtype of the machine"):
        f(narrow, narrow, narrow)


def _counting(
    monkeypatch: pytest.MonkeyPatch,
    owner: type | ModuleType,
    name: str,
    seen: list[str],
) -> None:
    """Count the calls of an attribute without changing what it does."""
    original: Callable[..., torch.Tensor | None] = getattr(owner, name)

    def counted(*args: torch.Tensor | str, **given: float) -> torch.Tensor | None:
        seen.append(name)
        return original(*args, **given)

    monkeypatch.setattr(owner, name, counted)


@pytest.mark.parametrize("n, v", [(1, 3), (64, 256)])
def test_an_evaluation_builds_no_record_and_checks_its_support_once(
    program: Program, monkeypatch: pytest.MonkeyPatch, n: int, v: int
) -> None:
    f = program.compile_tensor("category", static_arguments=(f"n={n}", f"v={v}"))
    x = torch.linspace(-1, 1, n * v, dtype=torch.float64).reshape(n, v)
    ids = torch.arange(n) % v
    f(x, ids)
    seen: list[str] = []
    _counting(monkeypatch, dx.Model, "__init__", seen)
    _counting(monkeypatch, _parameter_domains, "demand_parameter", seen)
    _counting(monkeypatch, type(category_logits), "check", seen)
    _counting(monkeypatch, type(constraints.integer_interval(0, 1)), "check", seen)
    for calls in (1, 2):
        torch.testing.assert_close(
            f(x, ids), x.log_softmax(-1).gather(1, ids[:, None])[:, 0]
        )
        assert seen == ["check"] * calls


@pytest.mark.parametrize("n", [1, 64])
def test_a_law_whose_density_proves_nothing_checks_each_parameter_once(
    program: Program, monkeypatch: pytest.MonkeyPatch, n: int
) -> None:
    f = program.compile_tensor("gamma", static_arguments=(f"n={n}",))
    ones = torch.ones(n, dtype=torch.float64)
    f(ones, ones, ones)
    seen: list[str] = []
    _counting(monkeypatch, dx.Model, "__init__", seen)
    _counting(monkeypatch, _parameter_domains, "demand_parameter", seen)
    torch.testing.assert_close(f(ones, ones, ones), -ones)
    assert seen == ["demand_parameter"] * 2


def test_only_the_parameters_left_open_are_checked_before_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parameter a finite density proves is checked when the density is not."""
    constraints_of = tuple(
        (item.name, item.constraint) for item in FAMILIES["Normal"].parameters
    )
    proved = tuple(item for item in constraints_of if item[0] == "scale")
    assert len(constraints_of) == 2 and len(proved) == 1
    given = {"loc": _real(0.0), "scale": _real(1.0)}
    checks: list[str] = []
    original = _parameter_domains.demand_parameter

    def record(
        value: torch.Tensor, family: str, parameter: str, constraint: str
    ) -> None:
        checks.append(parameter)
        original(value, family, parameter, constraint)

    monkeypatch.setattr(_parameter_domains, "demand_parameter", record)
    for density, expected in ((-1.0, ["loc"]), (-math.inf, ["loc", "scale"])):
        checks.clear()
        value = _parameter_domains.demand_scored(
            "Normal", constraints_of, (), proved, given, lambda: _real(density)
        )
        assert value.tolist() == [density]
        assert checks == expected


def test_a_vector_parameter_of_one_repeated_entry_has_its_full_extent(
    program: Program,
) -> None:
    """Equal logits give each of the three categories a third of the mass."""
    f = program.compile_tensor("level", static_arguments=("n=2",))
    scores = f(_real(2.0, -3.5), torch.tensor([0, 2]))
    torch.testing.assert_close(scores, _real(-math.log(3), -math.log(3)))


def test_a_scalar_given_for_a_vector_parameter_fills_it() -> None:
    a = 2.5
    y = torch.tensor([(0.2, 0.3, 0.5), (0.1, 0.8, 0.1)], dtype=torch.float64)
    score = prepared_density("Dirichlet", ("concentration",), (2,), (), (3,))
    constant = math.lgamma(3 * a) - 3 * math.lgamma(a)
    torch.testing.assert_close(
        score((torch.tensor(a, dtype=torch.float64),), y),
        constant + (a - 1) * y.log().sum(-1),
    )


def test_a_point_changed_after_the_call_leaves_the_value_alone(
    program: Program,
) -> None:
    """The density reads views of its operands and returns storage of its own."""
    f = program.compile_tensor("shared", static_arguments=("n=2", "v=3"))
    x, ids = _real(0.1, 0.2, 0.3), torch.tensor([0, 2])
    scores = f(x, ids)
    kept = scores.clone()
    x.zero_()
    ids.zero_()
    assert torch.equal(scores, kept)


def test_mapped_positions_are_scored_and_checked_with_no_shared_truth(
    program: Program,
) -> None:
    """A density along a mapped axis proves nothing, and each check is direct."""
    f = program.compile_tensor("category", static_arguments=("n=2", "v=3"))
    ids = torch.tensor([0, 2])
    x = torch.linspace(-1, 2, 24, dtype=torch.float64).reshape(4, 2, 3)

    def score(row: torch.Tensor) -> torch.Tensor:
        value = f(row, ids)
        assert isinstance(value, torch.Tensor)
        return value

    expected = x.log_softmax(-1).gather(2, ids.expand(4, 2)[..., None])[..., 0]
    torch.testing.assert_close(map_runs(score, x), expected)
    x[3, 1, 1] = math.nan
    with pytest.raises(ParameterDomainError, match=_REFUSED):
        map_runs(score, x)


def test_a_parameter_is_refused_before_the_point_at_a_mapped_position(
    program: Program,
) -> None:
    f = program.compile_tensor("category", static_arguments=("n=2", "v=3"))
    x = torch.zeros(3, 2, 3, dtype=torch.float64)
    x[1, 0, 2] = math.nan
    ids = torch.tensor([(0, 2), (7, 1), (1, 1)])

    def score(given: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        value = f(*given)
        assert isinstance(value, torch.Tensor)
        return value

    with pytest.raises(ParameterDomainError, match=_REFUSED):
        map_runs(score, (x, ids))


def test_a_mapped_point_outside_the_support_refuses_its_position_alone() -> None:
    x = _real(0.5, -1.0, 2.0)
    law = _ValidatedCategorical(logits=x)
    outcome = map_positions(law.log_prob, torch.tensor([2, 7, 0]))
    assert outcome.accepted.tolist() == [True, False, True]
    torch.testing.assert_close(outcome.values[[0, 2]], x.log_softmax(-1)[[2, 0]])


def test_a_differentiated_call_under_a_transform_keeps_value_and_refusal(
    program: Program,
) -> None:
    f = program.compile_tensor("category", static_arguments=("n=2", "v=3"))
    ids = torch.tensor([0, 2])
    x = torch.linspace(-1, 2, 6, dtype=torch.float64).reshape(2, 3)
    given = torch.func.grad(lambda row: f(row, ids).sum())(x)
    hot = torch.nn.functional.one_hot(ids, 3).to(x.dtype)
    torch.testing.assert_close(given, hot - x.softmax(-1))
    x[1, 0] = math.inf
    with pytest.raises(ParameterDomainError, match=_REFUSED):
        torch.func.grad(lambda row: f(row, ids).sum())(x)
