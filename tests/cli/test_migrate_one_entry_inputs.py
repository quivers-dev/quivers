"""An input the codomain gave one entry is declared at that type.

The values are those v0.98.0 computed for the undeclared program: the draw at
seed 3 and the log joint of an observation.
"""

from __future__ import annotations

import re

import pytest
import torch

from quivers.cli.migrations import v0_98_0_to_v0_99_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._unit import MigrationUnit
from quivers.dsl import loads
from quivers.dsl.compiler import CompileError
from quivers.qiec.families import FAMILIES

_LOCATION = (0.4,)
_SCALE = ((1.3,),)
_BOTH = "m : Real[Fin 1], L : Real[Fin 1, Fin 1]"
_ONE = "m : Real[Fin 1]"
_GRAPH = {"r": (0,), "c": (0,)}
_LAWS = [
    pytest.param(f"{law}", declared, data, drawn, scored, id=name)
    for name, law, declared, data, drawn, scored in [
        (
            "normal-factor",
            "MultivariateNormal(loc=m, scale_tril=L)",
            _BOTH,
            {},
            0.5231204497734956,
            -1.255267294713584,
        ),
        (
            "normal-covariance",
            "MultivariateNormal(loc=m, covariance_matrix=L)",
            _BOTH,
            {},
            0.5079837778145325,
            -1.1462745115922643,
        ),
        (
            "normal-precision",
            "MultivariateNormal(loc=m, precision_matrix=L)",
            _BOTH,
            {},
            0.48306444447271735,
            -0.9502564009709271,
        ),
        (
            "student",
            "MultivariateStudentT(df=4.0, loc=m, scale_tril=L)",
            _BOTH,
            {},
            0.544773271300968,
            -1.3339805449582818,
        ),
        (
            "group",
            "GroupLaplace(loc=m, scale=0.8)",
            _ONE,
            {},
            0.7695714383353703,
            -1.0950036292457352,
        ),
        (
            "arma",
            "ArmaSeries(loc=m, scale=0.8, ar=[0.5], ma=[0.3])",
            _ONE,
            {},
            0.5031462863732072,
            -1.1096723341336967,
        ),
        (
            "covariance",
            "CovarianceSeries(loc=m, covariance=L)",
            _BOTH,
            {},
            0.5079837778145325,
            -1.1462745115922646,
        ),
        (
            "sar",
            "SarSeries(loc=m, rho=0.3, scale=0.8, rows=r, cols=c, values=v)",
            _ONE,
            {**_GRAPH, "v": (0.5,)},
            0.4891369772115805,
            -0.999427192638238,
        ),
        (
            "markov",
            "GaussianMarkov(loc=m, rows=r, cols=c, values=v)",
            _ONE,
            {**_GRAPH, "v": (1.7,)},
            0.47263774952877863,
            -0.8661244076735876,
        ),
    ]
]
_NORMAL = "MultivariateNormal(loc=m, scale_tril=L)"
_GROUP = "GroupLaplace(loc=m, scale=0.8)"
_COMPLEX = "ComplexNormal(loc=m, covariance_matrix=K, pseudo_covariance=J)"
_LOW_RANK = "LowRankMVN(loc=m, cov_factor=F, cov_diag=d)"
_PROCESS = "GP(inputs=X, length_scale=1.0, amplitude=1.0)"


def _program(law: str, codomain: str = "Real 1", header: str = "p") -> str:
    """A program that returns one draw of a law."""
    return f"""object Row : FinSet 1
program {header} : Row -> {codomain}
    let x <- sample {law}
    return x
export p
"""


def _migrated(source: str) -> str:
    """The migration of a program the compiler refuses to build, settled."""
    with pytest.raises(CompileError, match="fixes no event size"):
        loads(source)
    return _settled(source)


def _settled(source: str) -> str:
    """The migration of a program, which the compiler accepts as it is."""
    result = hop.migrate(source.encode())
    assert hop.migrate(result) == result
    loads(result.decode())
    return result.decode()


@pytest.mark.parametrize(("law", "declared", "more", "drawn", "scored"), _LAWS)
def test_each_law_keeps_its_draw_and_density(
    law: str,
    declared: str,
    more: dict[str, tuple[float, ...]],
    drawn: float,
    scored: float,
) -> None:
    migrated = _migrated(_program(law))
    assert migrated == _program(law, header=f"p({declared})")
    data: dict[str, tuple[float, ...] | tuple[tuple[float, ...]]] = {
        "m": _LOCATION,
        **more,
        **({"L": _SCALE} if declared == _BOTH else {}),
    }
    run = loads(migrated).run("p", data=data, seed=3)
    assert isinstance(run.value, torch.Tensor)
    assert run.value.tolist() == pytest.approx([drawn], rel=1e-12)
    observed = migrated.replace("let x <- sample", "observe x <-")
    given = loads(observed).run("p", data={**data, "x": (0.9,)}, seed=3)
    assert given.log_joint is not None
    assert float(given.log_joint) == pytest.approx(scored, rel=1e-12)


def test_the_laws_are_those_of_the_family_table() -> None:
    """Every law of real or complex vectors is migrated or refused here."""
    laws = [str(case.values[0]) for case in _LAWS]
    laws += [_COMPLEX, _LOW_RANK, _PROCESS]
    assert {law.split("(")[0] for law in laws} == {
        name
        for name, family in FAMILIES.items()
        if family.event_rank == 1 and family.support in ("real", "complex")
    }


def test_a_complex_law_keeps_its_density() -> None:
    declared = "m : Real[Fin 1], K : Real[Fin 1, Fin 1], J : Real[Fin 1, Fin 1]"
    source = _program(_COMPLEX, "Complex 1")
    migrated = _migrated(source)
    assert migrated == source.replace("p :", f"p({declared}) :")
    data = {"m": _LOCATION, "K": _SCALE, "J": ((0.2,),), "x": (0.9 + 0.3j,)}
    given = loads(migrated.replace("let x <- sample", "observe x <-")).run(
        "p", data=data, seed=3
    )
    assert given.log_joint is not None
    assert float(given.log_joint) == pytest.approx(-1.6436023782904932, rel=1e-12)


@pytest.mark.parametrize(
    "law",
    [
        "Dirichlet(concentration=m)",
        "RelaxedOneHotCategorical(temperature=0.7, probs=m)",
        "RelaxedOneHotCategorical(temperature=0.7, logits=m)",
    ],
)
def test_a_point_of_a_simplex_keeps_its_value_undeclared(law: str) -> None:
    source = _program(law)
    assert hop.migrate(source.encode()).decode() == source
    run = loads(source).run("p", data={"m": (1.0,)}, seed=3)
    assert isinstance(run.value, torch.Tensor)
    assert run.value.tolist() == [1.0]
    assert run.log_joint is not None
    assert float(run.log_joint) == 0.0


def test_a_wider_codomain_still_gives_the_length() -> None:
    source = _program(_NORMAL, "Real 3")
    loads(source)
    assert hop.migrate(source.encode()).decode() == source


def test_a_law_drawn_per_row_was_not_sized() -> None:
    source = _program(_NORMAL).replace("let x <- sample", "observe x : Row <-")
    assert hop.migrate(source.encode()).decode() == source


def test_a_table_of_the_vector_was_refused_and_is_left_alone() -> None:
    """The release sized one axis or two equal ones, and not a vector's rows."""
    source = _program(_NORMAL).replace(
        "    return x", "    let rows = for i : Fin 2. x\n    return rows"
    )
    unit = MigrationUnit.of((("p.qvr", source.encode()),), revision="v0.98.0")
    failure = unit.checked("p.qvr").failure
    assert failure is not None
    assert "fixes no event size" in failure
    assert hop.migrate(source.encode()).decode() == source


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("p(s : Real) :", "p(s : Real, m : Real[Fin 1]) :"),
        (
            "p[n : Nat](v : Real[Fin n]) :",
            "p[n : Nat](v : Real[Fin n], m : Real[Fin 1]) :",
        ),
        ("p[n : Nat] :", "p[n : Nat](m : Real[Fin 1]) :"),
    ],
)
def test_the_declaration_joins_the_header(before: str, after: str) -> None:
    source = _program(_GROUP).replace("p :", before)
    assert _settled(source.replace("export p\n", "")) == source.replace(
        before, after
    ).replace("export p\n", "")


def test_a_documented_program_is_rewritten() -> None:
    source = (
        _program(_GROUP)
        .replace("program p", "#! One number.\nexport program p")
        .replace("export p\n", "")
    )
    assert _migrated(source) == source.replace("p :", "p(m : Real[Fin 1]) :")


def test_each_factor_sizes_its_own_draw() -> None:
    source = """object Row : FinSet 1
program p : Row -> Real 1 * Real 1
    let x <- sample GroupLaplace(loc=m, scale=0.8)
    let y <- sample GroupLaplace(loc=k, scale=0.8)
    return (x, y)
export p
"""
    assert _migrated(source) == source.replace(
        "p :", "p(m : Real[Fin 1], k : Real[Fin 1]) :"
    )


def test_a_draw_beside_a_finite_factor_is_rewritten_with_it() -> None:
    source = """object Row : FinSet 1
program p : Row -> Real 1 * Row
    let x <- sample GroupLaplace(loc=m, scale=0.8)
    return (x, 1.5)
"""
    unit = MigrationUnit.of((("p.qvr", source.encode()),), revision="v0.98.0")
    assert unit.checked("p.qvr").failure is None
    result = hop.migrate(source.encode()).decode()
    assert result == source.replace(
        "p : Row -> Real 1 * Row", "p(m : Real[Fin 1]) : Row -> Real 1 * Real 1"
    )
    loads(result)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            _program(_NORMAL, header="p(row)"),
            "line 2, column 1: this program's codomain gave inputs it does not "
            f"declare one entry, and they have to be declared, as `{_BOTH}`",
        ),
        (
            _program(_PROCESS),
            "line 2, column 1: this program's codomain gave the input 'X' one entry "
            "along an axis",
        ),
        (
            _program(_LOW_RANK),
            "line 2, column 1: this program's codomain gave the input 'F' one entry "
            "along an axis",
        ),
    ],
)
def test_a_header_that_cannot_declare_the_input_is_refused(
    source: str, message: str
) -> None:
    with pytest.raises(MigrationError, match=re.escape(message)):
        hop.migrate(source.encode())
