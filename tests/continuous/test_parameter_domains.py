"""No path returns a number for a law that does not exist.

Each family's record states one constraint per parameter, and some records
a relation between several. Every family of the registry is run here with
one parameter at a time moved outside its set, on the reference machine and
on the compiled runtime. Both must refuse, naming the site, the parameter
and the set, and both must agree on the density where every parameter is a
member. Values written in the source are refused when it is checked.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from functools import cache

import didactic.api as dx
import numpy as np
import pytest
import torch
from torch.distributions import MultivariateNormal

from quivers._domain_errors import ParameterDomainError
from quivers._parameter_domains import (
    CONDITION_PARAMETERS,
    DESCRIPTIONS,
    STRUCTURED_SETS,
    demand_condition,
    demand_parameter,
    entrywise,
    is_numeric,
)
from quivers._positions import rejects_position
from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers._family_schemas import FAMILY_ALIASES
from quivers.continuous._low_rank_normal import LowRankMultivariateNormal
from quivers.continuous._von_mises import VonMises
from quivers.continuous.inline import make_inline_distribution
from quivers.continuous.spaces import Euclidean
from quivers.dsl import loads
from quivers.dsl.ast_nodes import DrawArgName, DrawArgNamed, DrawArgScalar
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.families import FAMILIES
from quivers.qiec.types import BOOL, COMPLEX, INT, REAL
from quivers.program import Program
from quivers.qiec.execution import ExecutionFailure
from tests.qiec.test_reference_alternatives import _CASES as ALTERNATIVES
from tests.qiec.test_reference_families import CASES

type Entry = float | bool | complex | tuple["Entry", ...]

_NAN = math.nan
_INF = math.inf

_CORE: dict[str, tuple[dict[str, Entry], Entry]] = {
    "Normal": ({"loc": 0.1, "scale": 1.0}, 0.3),
    "LogNormal": ({"loc": 0.1, "scale": 1.0}, 0.3),
    "HalfNormal": ({"scale": 1.0}, 0.3),
    "Bernoulli": ({"probs": 0.3}, True),
    "Categorical": ({"probs": (0.2, 0.3, 0.5)}, 1),
    "Beta": ({"concentration1": 2.0, "concentration0": 3.0}, 0.3),
    "Gamma": ({"concentration": 2.0, "rate": 1.0}, 0.3),
    "Exponential": ({"rate": 1.0}, 0.3),
    "Uniform": ({"low": 0.0, "high": 1.0}, 0.3),
    "Poisson": ({"rate": 2.0}, 1),
    "Binomial": ({"total_count": 5, "probs": 0.3}, 2),
    "Geometric": ({"probs": 0.3}, 2),
    "Laplace": ({"loc": 0.0, "scale": 1.0}, 0.3),
    "Cauchy": ({"loc": 0.0, "scale": 1.0}, 0.3),
    "StudentT": ({"df": 3.0, "loc": 0.0, "scale": 1.0}, 0.3),
    "Dirichlet": ({"concentration": (1.0, 2.0, 3.0)}, (0.2, 0.3, 0.5)),
    "AsymmetricLaplace": ({"loc": 0.0, "scale": 1.0, "quantile": 0.4}, 0.3),
    "ExGaussian": ({"loc": 0.0, "scale": 1.0, "rate": 1.0}, 0.3),
    "HurdleGamma": ({"zero_prob": 0.3, "concentration": 2.0, "rate": 1.0}, 0.3),
    "HurdleLogNormal": ({"zero_prob": 0.3, "loc": 0.0, "scale": 1.0}, 0.3),
    "InverseGaussian": ({"mu": 1.0, "shape": 1.0}, 0.3),
    "LogisticNormal": ({"loc": 0.3, "scale": 0.8}, (0.2, 0.3, 0.5)),
    "OneHotCategorical": ({"probs": (0.2, 0.3, 0.5)}, (1, 0, 0)),
}
"""Arguments and a point for the families the reference tables lack."""

_OTHER_FORMS: dict[str, dict[str, Entry]] = {
    "AdditiveLogRatioNormal": {"reference": 2},
    "COMPoisson": {"log_rate": 0.7, "dispersion": 1.3},
    "ComplexNormal": {
        "loc": (1j, 0.5 - 0.25j),
        "covariance_matrix": ((2.0, 0.5 - 0.5j), (0.5 + 0.5j, 1.0)),
        "pseudo_covariance": ((0.2 + 0.1j, 0.1 + 0j), (0.1 + 0j, 0.3 - 0.1j)),
    },
    "CovarianceSeries": {"df": 5.0},
    "GaussianMarkov": {
        "loc": (0.1, 0.0, -0.2, 0.3),
        "rows": (0, 0, 1, 1, 1, 2, 2, 2, 3, 3),
        "cols": (0, 1, 0, 1, 2, 1, 2, 3, 2, 3),
        "values": (2.5, -1.5, -1.5, 4.0, -1.5, -1.5, 4.0, -1.5, -1.5, 2.5),
        "constraint_matrix": ((1.0, 1.0, 1.0, 1.0),),
        "constraint_value": (0.5,),
    },
    "BernsteinHazard": {
        "breaks": (0.0, 1.0),
        "controls": ((1.0,),),
        "log_rate": 0.3,
    },
}
"""Forms the reference tables lack: an argument to add, or the arguments whole."""

_LAWS: dict[str, tuple[str, dict[str, tuple[str, Entry]], Entry]] = {
    "Mixture": (
        "Mixture(weights=p_w, components="
        "[Normal(loc=0.0, scale=1.0), Normal(loc=2.0, scale=0.5)])",
        {"p_w": ("Mixture.weights", (0.3, 0.7))},
        0.5,
    ),
    "Mixture-component": (
        "Mixture(weights=[0.3, 0.7], components="
        "[Normal(loc=0.0, scale=1.0), Normal(loc=p_m, scale=p_s)])",
        {"p_m": ("Normal.loc", 2.0), "p_s": ("Normal.scale", 0.5)},
        0.5,
    ),
    "Independent": (
        "Independent(base=Normal(loc=p_m, scale=p_s), reinterpreted_batch_ndims=1)",
        {"p_m": ("Normal.loc", (0.0, 2.0)), "p_s": ("Normal.scale", (1.0, 0.5))},
        (0.5, 2.5),
    ),
    "Transformed": (
        "Transformed(base=Normal(loc=0.2, scale=p_s), transforms=[Exp])",
        {"p_s": ("Normal.scale", 0.7)},
        0.6,
    ),
    "Truncated": (
        "Truncate(base=Normal(loc=0.5, scale=p_s), low=p_l, high=p_h)",
        {
            "p_s": ("Normal.scale", 1.5),
            "p_l": ("Truncated.low", -1.0),
            "p_h": ("Truncated.high", 2.0),
        },
        0.6,
    ),
    "Restrict": (
        "Restrict(base=Normal(loc=0.5, scale=p_s), low=p_l, high=p_h)",
        {
            "p_s": ("Normal.scale", 1.5),
            "p_l": ("Restrict.low", -1.0),
            "p_h": ("Restrict.high", 2.0),
        },
        0.6,
    ),
    "Normalize-Restrict": (
        "Normalize(base=Restrict(base=Normal(loc=p_m, scale=p_s), low=p_l, high=2.0))",
        {
            "p_m": ("Normal.loc", 0.5),
            "p_s": ("Normal.scale", 1.5),
            "p_l": ("Restrict.low", -1.0),
        },
        0.6,
    ),
    "Transformed-Truncated": (
        "Transformed(base=Truncate(base=Normal(loc=0.5, scale=p_s), "
        "low=p_l, high=2.0), transforms=[Exp])",
        {"p_s": ("Normal.scale", 1.5), "p_l": ("Truncated.low", -1.0)},
        0.6,
    ),
    "Independent-Transformed": (
        "Independent(base=Transformed(base=Normal(loc=p_m, scale=p_s), "
        "transforms=[Exp]), reinterpreted_batch_ndims=1)",
        {"p_m": ("Normal.loc", (0.0, 2.0)), "p_s": ("Normal.scale", (1.0, 0.5))},
        (0.5, 2.5),
    ),
    "Mixture-Truncated": (
        "Mixture(weights=[0.3, 0.7], components=[Truncate(base=Normal(loc=0.0, "
        "scale=p_s), low=-1.0, high=2.0), Normal(loc=p_m, scale=0.5)])",
        {"p_s": ("Normal.scale", 1.5), "p_m": ("Normal.loc", 2.0)},
        0.5,
    ),
    "Normalize": (
        "Normalize(base=Normal(loc=0.5, scale=p_s))",
        {"p_s": ("Normal.scale", 1.5)},
        0.6,
    ),
}
"""The families built from laws: the law, its numeric arguments, a point."""

_WRITTEN = {
    "LogitNormal": {"loc": "mu", "scale": "sigma"},
    "TruncatedNormal": {"loc": "mu", "scale": "sigma"},
    "OrderedLogistic": {"eta": "predictor"},
}
"""The parameter names a source writes where they are not the record's."""

_AXES = {
    "LKJCholesky": " [over=[D, D]]",
    "LogisticNormal": " [over=K]",
    "OneHotCategorical": " [over=K]",
}
"""The event axes of the families no argument sizes."""


def _last(value: Entry, entry: float) -> Entry:
    """A value with its last entry replaced."""
    return (*value[:-1], _last(value[-1], entry)) if isinstance(value, tuple) else entry


def _row(value: Entry, column: int, change: float) -> Entry:
    """A matrix with one entry of its first row changed."""
    assert isinstance(value, tuple) and isinstance(value[0], tuple)
    first = list(value[0])
    entry = first[column]
    assert not isinstance(entry, tuple)
    first[column] = entry + change
    return (tuple(first), *value[1:])


def _outside(constraint: str, value: Entry) -> list[Entry]:
    """Values one change away from a member, each outside the set."""
    numbers: Mapping[str, tuple[float, ...]] = {
        "real": (_INF, -_INF, _NAN),
        "extended_real": (_NAN,),
        "positive": (0.0, -1.0, _INF, _NAN),
        "nonnegative": (-1.0, _INF, _NAN),
        "nonnegative_integer": (-1,),
        "unit_interval": (1.5, -0.5, _NAN),
        "unit_interval_open": (0.0, 1.0, 1.5, -0.5, _NAN),
        "unit_interval_half_open": (1.0, -0.5, _NAN),
        "unit_interval_open_left": (0.0, 1.5, _NAN),
        "simplex": (0.9, -0.5, _NAN),
        "simplex_open": (0.9, 0.0, _NAN),
        "category_logits": (_INF, _NAN),
        "lower_cholesky": (-1.0, 0.0, _NAN),
        "complex_lower_cholesky": (-1.0, 0.0),
        "positive_definite": (-5.0, _NAN),
        "hermitian_positive_definite": (-5.0,),
        "complex": (_INF, _NAN),
        "boolean": (),
        "complex_symmetric": (),
    }
    found = [_last(value, entry) for entry in numbers[constraint]]
    if constraint in STRUCTURED_SETS:
        found.append(_row(value, 1, 0.7))
    return found


def _tensor(value: Entry) -> torch.Tensor:
    tensor = torch.as_tensor(np.asarray(value))
    if tensor.is_complex():
        return tensor.to(torch.complex128)
    return tensor.to(torch.float64) if tensor.is_floating_point() else tensor


def _type(value: torch.Tensor) -> str:
    element = (
        "Bool"
        if value.dtype == torch.bool
        else "Complex"
        if value.is_complex()
        else "Real"
        if value.is_floating_point()
        else "Int"
    )
    axes = ", ".join(f"Fin {extent}" for extent in value.shape)
    return f"{element}[{axes}]" if axes else element


_SPACES = {REAL: "Real 1", COMPLEX: "Complex 1", INT: "Int", BOOL: "Bool"}
"""The space of a table of values of each element type."""


class _Case(ValueModel):
    """One law, its arguments with the record parameter each fills, a point."""

    law: str
    arguments: dict[str, tuple[str, str]] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    values: dict[str, Entry] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    point: Entry = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    def source(self) -> str:
        header = ", ".join(
            f"{name} : {_type(_tensor(value))}" for name, value in self.values.items()
        )
        # A one-hot vector is held as a class where it is observed.
        step = (
            f"let y <- sample {self.law}"
            if self.law.startswith("OneHot")
            else f"observe y <- {self.law}"
        )
        name = self.law.partition("(")[0]
        family = FAMILIES[FAMILY_ALIASES.get(name, name)]
        # A law over classes returns a member of the finite set it counts.
        codomain = "K" if family.class_count else _SPACES[family.element]
        return (
            "object One : FinSet 1\nobject D : FinSet 2\nobject K : FinSet 3\n\n"
            f"program seen({header}) : One -> {codomain}\n    {step}\n"
            "    return y\n\nexport seen\n"
        )


def _cases() -> dict[str, _Case]:
    """Every family with each of its parameterizations, by an id."""
    forms: dict[str, list[tuple[dict[str, Entry], Entry]]] = {
        name: [value] for name, value in _CORE.items()
    }
    for name, (arguments, points) in CASES.items():
        point = points[1] if name == "Wiener" else points[0]
        forms.setdefault(name, []).append((arguments, point))
    for name, (shared, alternatives, point, _) in ALTERNATIVES.items():
        for alternative in alternatives.values():
            forms.setdefault(name, []).append(({**shared, **alternative}, point))
    found: dict[str, _Case] = {}
    for name, given in forms.items():
        record = FAMILIES[name]
        if name in _CORE and name not in ALTERNATIVES:
            given = given[:1]
        if any(parameter.constraint == "sampleable" for parameter in record.parameters):
            continue
        if name in _OTHER_FORMS:
            shared, point = given[0]
            other = _OTHER_FORMS[name]
            whole = len(other) > 1
            given = [*given, (other if whole else {**shared, **other}, point)]
        written = _WRITTEN.get(name, {})
        for arguments, point in given:
            read = {
                parameter: value
                for parameter, value in arguments.items()
                if parameter in record.parameter_names
                and not (name == "LKJCholesky" and parameter == "dimension")
            }
            law = ", ".join(f"{written.get(key, key)}=p_{key}" for key in read)
            found["-".join((name, *read))] = _Case(
                law=f"{name}({law}){_AXES.get(name, '')}",
                arguments={f"p_{key}": (name, key) for key in read},
                values={f"p_{key}": value for key, value in read.items()},
                point=int(point)
                if record.discrete
                and isinstance(point, float)
                and name in ("COMPoisson", "DiscreteWeibull")
                else point,
            )
    for name, (law, arguments, point) in _LAWS.items():
        pairs = {key: owner.split(".") for key, (owner, _) in arguments.items()}
        found[name] = _Case(
            law=law,
            arguments={key: (pair[0], pair[1]) for key, pair in pairs.items()},
            values={key: value for key, (_, value) in arguments.items()},
            point=point,
        )
    return found


_CASES = _cases()


@cache
def _loaded(source: str) -> Program:
    """One model per source, so that a later value meets a run already recorded."""
    return loads(source)


def _reference(case: _Case, data: Mapping[str, torch.Tensor]) -> float:
    given = dict(data)
    sites: dict[str, torch.Tensor] = {}
    if case.law.startswith("OneHot"):
        sites["y"] = given.pop("y")
    run = _loaded(case.source()).run("seen", data=given, sites=sites)
    return float(run.log_joint)


def _compiled(case: _Case, data: Mapping[str, torch.Tensor]) -> float:
    model = _loaded(case.source()).morphism
    row = torch.zeros(1, dtype=torch.long)
    return float(model.log_joint(row, dict(data)).real.sum())


def _data(case: _Case) -> dict[str, torch.Tensor]:
    return {
        **{name: _tensor(value) for name, value in case.values.items()},
        "y": _tensor(case.point),
    }


def _domain(owner: tuple[str, str]) -> str:
    return FAMILIES[owner[0]].parameter(owner[1]).constraint


def test_every_parameter_of_every_family_is_in_the_table() -> None:
    """A family is absent only when no source can write it."""
    covered = {owner for case in _CASES.values() for owner in case.arguments.values()}
    expected = {
        (name, parameter.name)
        for name, record in FAMILIES.items()
        for parameter in record.parameters
        if is_numeric(parameter.constraint)
    }
    assert expected - covered == set(_STATIC)


_STATIC = {
    ("Independent", "reinterpreted_batch_ndims"),
    ("Restrict", "lower_closed"),
    ("Restrict", "upper_closed"),
}
"""Sizes a source fixes by its axes or its text, and Booleans that say which
endpoints a law keeps, of which every value names a law."""


def test_the_retired_factor_has_no_qvr_family() -> None:
    name = "LKJCorrelationFactor"
    assert name not in FAMILIES
    source = (
        "object One : FinSet 1\nobject D : FinSet 2\n\nprogram seen : One -> One\n"
        f"    let y <- sample {name}(concentration=1.0) [over=[D, D]]\n"
        "    return y\n\nexport seen\n"
    )
    with pytest.raises(
        QiecDiagnosticError, match="`LKJCorrelationFactor` names no family"
    ):
        loads(source)


@pytest.mark.parametrize("name", sorted(_CASES))
def test_members_agree_and_everything_else_is_refused(name: str) -> None:
    case = _CASES[name]
    data = _data(case)
    expected = pytest.approx(_reference(case, data), rel=1e-9)
    # The compiled runtime replays the run it recorded from the second call on.
    assert [_compiled(case, data) for _ in range(3)] == [expected] * 3
    for argument, owner in case.arguments.items():
        constraint = _domain(owner)
        if not is_numeric(constraint):
            continue
        parameter = _WRITTEN.get(owner[0], {}).get(owner[1], owner[1])
        for value in _outside(constraint, case.values[argument]):
            moved = {**data, argument: _tensor(value)}
            for run in (_reference, _compiled):
                with pytest.raises((ExecutionFailure, ParameterDomainError)) as caught:
                    run(case, moved)
                message = str(caught.value)
                assert "at site 'y', " in message, (run.__name__, value, message)
                assert DESCRIPTIONS[constraint] in message, message
                assert f" {owner[1]} must" in message or f" {parameter} must" in message


_JOINT = {
    "Uniform": ("Uniform(low=p_l, high=p_h)", (1.0, 0.0)),
    "Uniform-empty": ("Uniform(low=p_l, high=p_h)", (1.0, 1.0)),
    "TruncatedNormal": (
        "TruncatedNormal(mu=0.5, sigma=1.5, low=p_l, high=p_h)",
        (2.0, -1.0),
    ),
    "Restrict": (
        "Restrict(base=Normal(loc=0.5, scale=1.5), low=p_l, high=p_h)",
        (2.0, -1.0),
    ),
}


@pytest.mark.parametrize("name", sorted(_JOINT))
def test_endpoints_out_of_order_are_refused_by_both_runtimes(name: str) -> None:
    law, (low, high) = _JOINT[name]
    case = _Case(
        law=law,
        arguments={},
        values={"p_l": low, "p_h": high},
        point=0.5,
    )
    for run in (_reference, _compiled):
        with pytest.raises(
            (ExecutionFailure, ParameterDomainError),
            match="at site 'y', .* low must be",
        ):
            run(case, _data(case))


def _low_rank(diagonal: tuple[float, float]) -> _Case:
    return _Case(
        law="LowRankMVN(loc=p_m, cov_factor=p_w, cov_diag=p_d)",
        arguments={},
        values={"p_m": (0.0, 0.5), "p_w": ((1.0,), (0.5,)), "p_d": diagonal},
        point=(0.1, 0.2),
    )


def test_a_zero_on_the_diagonal_scores_where_the_covariance_is_definite() -> None:
    case = _low_rank((0.0, 0.75))
    factor = _tensor(((1.0,), (0.5,)))
    expected = MultivariateNormal(
        _tensor((0.0, 0.5)), factor @ factor.mT + torch.diag(_tensor((0.0, 0.75)))
    ).log_prob(_tensor((0.1, 0.2)))
    for run in (_reference, _compiled):
        assert run(case, _data(case)) == pytest.approx(float(expected), rel=1e-12)


def test_one_model_scores_both_diagonals_in_any_order() -> None:
    """The formula follows the value of each call, not of the first one."""
    entries = [(0.4, 0.75), (0.4, 0.75), (0.0, 0.75), (0.4, 0.75), (0.75, 0.0)]
    for entry in entries:
        case = _low_rank(entry)
        assert _compiled(case, _data(case)) == pytest.approx(
            _reference(case, _data(case)), rel=1e-12
        )
    singular = _low_rank((0.0, 0.0))
    with pytest.raises(ParameterDomainError, match="positive definite"):
        _compiled(singular, _data(singular))


def test_a_singular_low_rank_covariance_is_refused() -> None:
    case = _low_rank((0.0, 0.0))
    for run in (_reference, _compiled):
        with pytest.raises(
            (ExecutionFailure, ParameterDomainError),
            match="at site 'y', LowRankMVN cov_factor .* must be positive definite",
        ):
            run(case, _data(case))


@pytest.mark.parametrize("entry", [0.0, 1e-6, 1e-3, 2.0])
def test_the_two_low_rank_formulas_are_one_density(entry: float) -> None:
    """The value alone chooses the formula, and the choice is continuous."""
    loc = _tensor((0.0, 1.0, -1.0))
    factor = _tensor(((1.0, 0.2), (0.5, 1.0), (-0.5, 0.1)))
    diagonal = _tensor((0.5, 1.0, entry)).requires_grad_()
    points = _tensor(((0.3, 0.8, -0.2), (-1.0, 2.0, 0.5)))
    law = LowRankMultivariateNormal(loc, factor, diagonal)
    dense = MultivariateNormal(loc, factor @ factor.mT + torch.diag(diagonal))
    torch.testing.assert_close(
        law.log_prob(points), dense.log_prob(points), rtol=1e-8, atol=1e-8
    )
    (left,) = torch.autograd.grad(law.log_prob(points).sum(), diagonal)
    (right,) = torch.autograd.grad(dense.log_prob(points).sum(), diagonal)
    torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(law.scale_tril, dense.scale_tril)
    torch.testing.assert_close(law.entropy(), dense.entropy())
    torch.testing.assert_close(
        law.expand((4,)).log_prob(points[0]),
        dense.log_prob(points[0]).expand(4),
        rtol=1e-8,
        atol=1e-8,
    )


def test_a_batch_of_low_rank_laws_mixes_the_two_diagonals() -> None:
    factor = _tensor(((1.0, 0.2), (0.5, 1.0), (-0.5, 0.1)))
    loc = _tensor((0.0, 1.0, -1.0))
    diagonals = _tensor(((0.5, 1.0, 0.0), (0.5, 1.0, 2.0)))
    point = _tensor((0.3, 0.8, -0.2))
    batched = LowRankMultivariateNormal(loc, factor, diagonals).log_prob(point)
    alone = torch.stack(
        [
            LowRankMultivariateNormal(loc, factor, diagonal).log_prob(point)
            for diagonal in diagonals
        ]
    )
    torch.testing.assert_close(batched, alone, rtol=1e-12, atol=1e-12)


def test_samples_of_a_low_rank_law_with_a_zero_have_its_covariance() -> None:
    factor = _tensor(((1.0, 0.2), (0.5, 1.0), (-0.5, 0.1)))
    law = LowRankMultivariateNormal(
        torch.zeros(3, dtype=torch.float64), factor, _tensor((0.5, 1.0, 0.0))
    )
    torch.manual_seed(3)
    drawn = law.rsample(torch.Size((200_000,)))
    torch.testing.assert_close(
        torch.cov(drawn.T), law.covariance_matrix, rtol=0.0, atol=0.03
    )


def test_a_circular_law_of_no_concentration_is_uniform() -> None:
    case = _Case(
        law="VonMises(loc=p_m, concentration=p_k)",
        arguments={},
        values={"p_m": 0.4, "p_k": 0.0},
        point=2.0,
    )
    for run in (_reference, _compiled):
        assert run(case, _data(case)) == pytest.approx(
            -math.log(2 * math.pi), rel=1e-12
        )
    torch.manual_seed(5)
    zero = torch.tensor(0.0, dtype=torch.float64)
    angles = VonMises(zero, zero).sample(torch.Size((100_000,)))
    assert angles.min() >= -math.pi and angles.max() < math.pi
    # The first two trigonometric moments of the uniform law vanish; each
    # sample mean has standard error 1 / sqrt(2 * 100000).
    for order in (1, 2):
        for part in (torch.cos, torch.sin):
            assert abs(float(part(order * angles).mean())) < 5 / math.sqrt(200_000)


@pytest.mark.parametrize(
    ("constraint", "members"),
    [
        ("real", [-2.5, -1.0, 0.0, 0.5, 1.0, 3.0]),
        ("extended_real", [-_INF, -2.5, -1.0, 0.0, 0.5, 1.0, 3.0, _INF]),
        ("positive", [0.5, 1.0, 3.0]),
        ("extended_positive", [0.5, 1.0, 3.0, _INF]),
        ("nonnegative", [0.0, 0.5, 1.0, 3.0]),
        ("extended_nonnegative", [0.0, 0.5, 1.0, 3.0, _INF]),
        ("unit_interval", [0.0, 0.5, 1.0]),
        ("unit_interval_open", [0.5]),
        ("unit_interval_half_open", [0.0, 0.5]),
        ("unit_interval_open_left", [0.5, 1.0]),
        ("integer", [-1.0, 0.0, 1.0, 3.0]),
        ("nonnegative_integer", [0.0, 1.0, 3.0]),
    ],
)
def test_the_members_of_each_set_of_numbers(
    constraint: str, members: list[float]
) -> None:
    entries = _tensor((-_INF, -2.5, -1.0, 0.0, 0.5, 1.0, 3.0, _INF, _NAN))
    assert entries[entrywise(constraint)(entries)].tolist() == members


@pytest.mark.parametrize("family", ["Categorical", "OneHotCategorical", "Multinomial"])
def test_a_logit_row_must_allow_at_least_one_category(family: str) -> None:
    domain = _domain((family, "logits"))
    logits = _tensor(((0.0, -_INF), (-_INF, -1.0)))
    demand_parameter(logits, family, "logits", domain)
    logits[1, 1] = -_INF
    with pytest.raises(ParameterDomainError, match="finite maximum"):
        demand_parameter(logits, family, "logits", domain)


def test_every_constraint_of_the_registry_is_decided() -> None:
    constraints = {
        parameter.constraint
        for record in FAMILIES.values()
        for parameter in record.parameters
        if is_numeric(parameter.constraint)
    }
    assert constraints <= set(DESCRIPTIONS)
    conditions = {name for record in FAMILIES.values() for name in record.conditions}
    assert conditions <= set(CONDITION_PARAMETERS)


def test_a_sampler_reads_a_refused_parameter_as_a_rejected_position() -> None:
    """A computed scale that underflows is a position, not a program defect."""
    model = loads(
        "object One : FinSet 1\n\nprogram seen(p : Real) : One -> Real 1\n"
        "    let z <- sample Normal(loc=0.0, scale=1.0)\n"
        "    observe y <- Normal(loc=0.0, scale=z)\n    return z\n\nexport seen\n"
    ).morphism
    values = {"p": _tensor(0.0), "z": _tensor(-1.0), "y": _tensor(0.3)}
    with pytest.raises(
        ParameterDomainError, match="at site 'y', Normal scale"
    ) as caught:
        model.log_joint(torch.zeros(1, dtype=torch.long), values)
    assert rejects_position(caught.value)
    with pytest.raises(ParameterDomainError) as demanded:
        demand_parameter(_tensor(-1.0), "Normal", "scale", "positive")
    assert not rejects_position(demanded.value)


def test_a_condition_relates_parameters_entry_by_entry() -> None:
    low, high = _tensor((0.0, 0.0)), _tensor((1.0, 0.0))
    demand_condition("Restrict", "nondecreasing_endpoints", (low, high))
    with pytest.raises(ParameterDomainError, match="low must be below high"):
        demand_condition("Uniform", "increasing_endpoints", (low, high))


_HEAD = "object One : FinSet 1\nobject K : FinSet 3\nobject R : Real 1\n\n"


def _drawn(law: str) -> str:
    return (
        f"{_HEAD}program seen : One -> Real 1\n    let y <- sample {law}\n"
        "    return y\n\nexport seen\n"
    )


def _scored(law: str) -> str:
    return (
        f"define mass() : Real !{{}} =\n    return weight_value(log_prob({law}, 0.5))\n"
    )


def _kernel(law: str) -> str:
    return f"{_HEAD}morphism f : One -> R [role=kernel] ~ {law}\n\nexport f\n"


@pytest.mark.parametrize("place", [_drawn, _scored])
@pytest.mark.parametrize("vector", ["[0.25, 0.125]", "[1.0 / 4.0, 1.0 / 8.0]"])
def test_the_simplex_diagnostic_points_at_the_written_vector(
    place: Callable[[str], str], vector: str
) -> None:
    source = place(f"Categorical(probs={vector})")
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    assert caught.value.code == "qiec-simplex"
    line = source.splitlines()[caught.value.line - 1]
    assert line[caught.value.column :].startswith(vector)


@pytest.mark.parametrize(
    ("place", "law", "at", "message"),
    [
        (_drawn, "Normal(loc=0.0, scale=0.0)", "scale", "not 0.0"),
        (_scored, "Normal(loc=0.0, scale=-1.0)", "-1.0", "not -1.0"),
        (_kernel, "Normal(loc=0.0, scale=-1.0)", "scale", "not -1.0"),
        (_drawn, "Bernoulli(probs=1.5)", "probs", "from zero to one, not 1.5"),
        (_drawn, "Bernoulli(probs=-0.5)", "probs", "from zero to one, not -0.5"),
        (_drawn, "Binomial(total_count=2, probs=1.5)", "probs", "not 1.5"),
        (_drawn, "NegativeBinomial(total_count=2.0, probs=1.5)", "probs", "not 1.5"),
        (_drawn, "Poisson(rate=-1.0)", "rate", "not -1.0"),
        (_drawn, "Dirichlet(concentration=0.0) [over=K]", "conc", "not 0.0"),
        (
            _drawn,
            "Dirichlet(concentration=[1.0, -2.0, 1.0]) [over=K]",
            "concentration",
            "not -2.0",
        ),
        (_scored, "Normal(loc=0.0, scale=1.0 - 1.0)", "1.0 - 1.0", "not 0.0"),
        (_drawn, "Uniform(low=1.0, high=0.0)", "high", "low must be below high"),
        (_scored, "Uniform(low=1.0, high=0.0)", "0.0)", "low must be below high"),
        (
            _drawn,
            "Truncate(base=Normal(loc=0.0, scale=-1.0), low=0.0, high=1.0)",
            "scale",
            "not -1.0",
        ),
        (
            _drawn,
            "MultivariateNormal(loc=[0.0, 0.0], "
            "covariance_matrix=[[1.0, 2.0], [2.0, 1.0]])",
            "covariance_matrix",
            "symmetric positive definite",
        ),
    ],
)
def test_a_written_value_outside_its_set_is_refused_when_checked(
    place: Callable[[str], str], law: str, at: str, message: str
) -> None:
    source = place(law)
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    assert caught.value.code == "qiec-parameter"
    assert message in caught.value.message
    line = source.splitlines()[caught.value.line - 1]
    assert line[caught.value.column :].startswith(at)


@pytest.mark.parametrize(
    "source",
    [
        _drawn("Normal(loc=0.0, scale=1.0)"),
        _drawn("VonMises(loc=0.0, concentration=0.0)"),
        _drawn("Uniform(low=0.0, high=1.0)"),
        _scored("Normal(loc=0.0, scale=2.0 - 1.0)"),
        _kernel("Normal(loc=0.0, scale=1.0)"),
    ],
)
def test_a_written_member_is_accepted(source: str) -> None:
    loads(source)


def test_a_parameter_fixed_when_the_law_is_made_is_checked_then() -> None:
    space = Euclidean(name="line", dim=1)
    with pytest.raises(ParameterDomainError, match="Normal scale must be"):
        make_inline_distribution(
            "Normal",
            (
                DrawArgNamed(parameter="loc", value=DrawArgName(text="m")),
                DrawArgNamed(parameter="scale", value=DrawArgScalar(value=-1.0)),
            ),
            space,
            variable_types={"m": space},
        )


def test_a_point_outside_the_support_is_not_blamed_on_a_parameter() -> None:
    """The checks an infinite density calls for pass where every parameter is a member."""
    program = loads(
        "object One : FinSet 1\n\n"
        "program seen(s : Real) : One -> Real 1\n"
        "    observe y <- Exponential(rate=s)\n    return y\n\nexport seen\n"
    ).morphism
    data = {
        "s": torch.tensor(2.0, dtype=torch.float64),
        "y": torch.tensor(-1.0, dtype=torch.float64),
    }
    for _ in range(3):
        with pytest.raises(ValueError, match="within the support") as caught:
            program.log_joint(torch.zeros(1, 1), data)
        assert not isinstance(caught.value, ParameterDomainError)
