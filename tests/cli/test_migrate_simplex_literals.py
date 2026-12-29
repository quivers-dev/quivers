"""Arguments v0.97.0 divided by their sum are written divided.

Each case is a complete source that v0.97.0 loads. Its migration is the real
one, from v0.97.0 to the current revision, and both executors of the current
revision score the result. ``released`` is what v0.97.0 returned for the
source as written, to six places, and ``expected`` is the same quantity
computed here from the density's definition, so a case fails if either the
migration or the reading of the released value is wrong.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence

import didactic.api as dx
import pytest
import torch
import torch.distributions as D

from quivers.cli.migrations import compose_unit_migration
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.simplex_literals import (
    FEATURE,
    _started_labels,
)
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads, parse
from quivers.qiec import sample_program
from quivers.qiec.entries import HostValue

_F64 = torch.float64
_AT_HEAD = compose_unit_migration("v0.97.0", "HEAD")


@pytest.fixture(autouse=True)
def _double_precision() -> Iterator[None]:
    """Read a program's literals in double precision."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(_F64)
    yield
    torch.set_default_dtype(before)


def _vector(*values: float) -> torch.Tensor:
    """A double-precision vector."""
    return torch.tensor(values, dtype=_F64)


def _row(source: str) -> str:
    """The source after this row alone."""
    unit = migrate_unit_with(
        (FEATURE,),
        MigrationUnit.of((("<source>", source.encode()),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    return unit.files[0].source.decode()


def _migrated(source: str) -> str:
    """The source after every row of every hop to the current revision."""
    unit = _AT_HEAD(MigrationUnit.of((("<source>", source.encode()),)))
    return unit.files[0].source.decode()


def _share(weights: Sequence[float], position: int) -> float:
    """The log of one weight's share of the total."""
    return math.log(weights[position] / math.fsum(weights))


def _normal(value: float, loc: float = 0.0) -> float:
    """The log density of a normal of unit scale."""
    return -0.5 * (value - loc) ** 2 - 0.5 * math.log(2.0 * math.pi)


def _components(weights: Sequence[float], value: float) -> float:
    """The log density of the two-component normal mixture of the shares."""
    return math.log(
        math.fsum(
            weight / math.fsum(weights) * math.exp(_normal(value, float(place)))
            for place, weight in enumerate(weights)
        )
    )


def _between(low: float, high: float, loc: float) -> float:
    """The probability a unit normal at a location gives an interval."""
    return 0.5 * (
        math.erf((high - loc) / math.sqrt(2.0)) - math.erf((low - loc) / math.sqrt(2.0))
    )


class Define(dx.Model):
    """A computation of one real, and its value.

    Parameters
    ----------
    body : str
        The computation's steps, one a line.
    after : str
        The same steps as this row writes them.
    released : float
        The value v0.97.0 returned.
    expected : float
        The value computed from the definition.
    parameters : str
        The computation's parameters.
    before : str
        The declarations before it.
    """

    body: str
    after: str
    released: float
    expected: float
    parameters: str = ""
    before: str = ""

    def source(self, body: str) -> str:
        """The complete source with one body."""
        return f"{self.before}define f({self.parameters}) : Real !{{}} =\n" + "".join(
            f"    {line}\n" for line in body.splitlines()
        )


def _scored(law: str, value: str) -> str:
    """The step returning a law's log density."""
    return f"return weight_value(log_prob({law}, {value}))"


def _mixture(weights: str) -> str:
    """The two-component normal mixture with some weights."""
    return f"MixtureNormal(weights={weights}, loc=[0.0, 1.0], scale=[1.0, 1.0])"


def _law(law: str, value: str, released: float, expected: float) -> Define:
    """A case scoring one law, whose weights ``W`` stands for."""
    return Define(
        body=_scored(law.replace("W", "[1.0, 3.0]"), value),
        after=_scored(law.replace("W", "[0.25, 0.75]"), value),
        released=released,
        expected=expected,
    )


_W = (1.0, 3.0)
_RELAXED = float(
    D.RelaxedOneHotCategorical(
        torch.tensor(0.5, dtype=_F64), probs=_vector(0.25, 0.75)
    ).log_prob(_vector(0.25, 0.75))
)
_INSIDE = 0.25 * _between(-1.0, 2.0, 0.0) + 0.75 * _between(-1.0, 2.0, 1.0)

DEFINES = {
    "categorical": _law("Categorical(probs=W)", "0", -1.386294, _share(_W, 0)),
    "one-hot": _law("OneHotCategorical(probs=W)", "[1, 0]", -1.386294, _share(_W, 0)),
    "multinomial": _law(
        "Multinomial(total_count=2, probs=W)",
        "[1, 1]",
        -0.980829,
        math.log(2.0) + _share(_W, 0) + _share(_W, 1),
    ),
    "relaxed": _law(
        "RelaxedOneHotCategorical(temperature=0.5, probs=W)",
        "[0.25, 0.75]",
        -0.47997,
        _RELAXED,
    ),
    "mixture-normal": _law(_mixture("W"), "0.0", -1.268641, _components(_W, 0.0)),
    "mixture-restricted": _law(
        f"Restrict(base={_mixture('W')}, low=-1.0, high=2.0)",
        "0.0",
        -1.268641,
        _components(_W, 0.0),
    ),
    "mixture-independent": _law(
        f"Independent(base={_mixture('W')}, reinterpreted_batch_ndims=0)",
        "0.0",
        -1.268641,
        _components(_W, 0.0),
    ),
    "mixture-truncated": _law(
        f"Truncated(base={_mixture('W')}, low=-1.0, high=2.0)",
        "0.0",
        -1.068474,
        _components(_W, 0.0) - math.log(_INSIDE),
    ),
    "mixture-normalized": _law(
        f"Normalize(base={_mixture('W')})", "0.0", -1.268641, _components(_W, 0.0)
    ),
    "nested": Define(
        body=_scored(
            "Mixture(weights=[0.5, 0.5], components=[Categorical(probs=[1.0, 3.0]), "
            "Categorical(probs=[2.0, 2.0])])",
            "0",
        ),
        after=_scored(
            "Mixture(weights=[0.5, 0.5], components=[Categorical(probs=[0.25, 0.75]), "
            "Categorical(probs=[0.5, 0.5])])",
            "0",
        ),
        released=-0.980829,
        expected=math.log(0.5 * 0.25 + 0.5 * 0.5),
    ),
    "mass": Define(
        body=f"return weight_value(log_mass({_mixture('[1.0, 3.0]')}))",
        after=f"return weight_value(log_mass({_mixture('[0.25, 0.75]')}))",
        released=0.0,
        expected=0.0,
    ),
    "restricted-mass": Define(
        body="return weight_value(log_mass(Restrict(base="
        f"{_mixture('[1.0, 3.0]')}, low=-1.0, high=2.0)))",
        after="return weight_value(log_mass(Restrict(base="
        f"{_mixture('[0.25, 0.75]')}, low=-1.0, high=2.0)))",
        released=-0.200166,
        expected=math.log(_INSIDE),
    ),
    "integers": Define(
        body=_scored("Categorical(probs=[1, 3])", "0"),
        after=_scored("Categorical(probs=[0.25, 0.75])", "0"),
        released=-1.386294,
        expected=_share(_W, 0),
    ),
    "thirds": Define(
        body=_scored("Categorical(probs=[1.0, 2.0])", "0"),
        after=_scored("Categorical(probs=[1.0 / 3.0, 2.0 / 3.0])", "0"),
        released=-1.098612,
        expected=-math.log(3.0),
    ),
    "closed-arithmetic": Define(
        body=_scored("Categorical(probs=[(1.0 + 1.0) * 0.5, -(1.0) + 4.0])", "0"),
        after=_scored("Categorical(probs=[0.25, 0.75])", "0"),
        released=-1.386294,
        expected=_share(_W, 0),
    ),
    "open-entry": Define(
        body=_scored("Categorical(probs=[exp(0.5), 1])", "0"),
        after=_scored("Categorical(probs=normalize([exp(0.5), 1.0]))", "0"),
        released=-0.474077,
        expected=_share((math.exp(0.5), 1.0), 0),
    ),
    "scaled-list": Define(
        body=_scored("Categorical(probs=[1.0, 3.0] * 2.0)", "0"),
        after=_scored("Categorical(probs=normalize([1.0, 3.0] * 2.0))", "0"),
        released=-1.386294,
        expected=_share(_W, 0),
    ),
    "parenthesized": Define(
        body=_scored("Categorical(probs=([1.0, 3.0]))", "0"),
        after=_scored("Categorical(probs=normalize(([1.0, 3.0])))", "0"),
        released=-1.386294,
        expected=_share(_W, 0),
    ),
    "tabulated": Define(
        body=_scored("Categorical(probs=for i : Fin 2. real(int(i)) + 1.0)", "0"),
        after=_scored(
            "Categorical(probs=normalize(for i : Fin 2. real(int(i)) + 1.0))", "0"
        ),
        released=-1.098612,
        expected=-math.log(3.0),
    ),
    "bound-vector": Define(
        body="let q = [1.0, 3.0]\n" + _scored("Categorical(probs=q)", "0"),
        after="let q = [1.0, 3.0]\n" + _scored("Categorical(probs=normalize(q))", "0"),
        released=-1.386294,
        expected=_share(_W, 0),
    ),
    "bound-law": Define(
        body="let d = Categorical(probs=[1.0, 3.0])\n" + _scored("d", "0"),
        after="let d = Categorical(probs=[0.25, 0.75])\n" + _scored("d", "0"),
        released=-1.386294,
        expected=_share(_W, 0),
    ),
    "bound-mixture": Define(
        body="let q = [1.0, 3.0]\n" + _scored(_mixture("q"), "0.0"),
        after="let q = [1.0, 3.0]\n" + _scored(_mixture("normalize(q)"), "0.0"),
        released=-1.268641,
        expected=_components(_W, 0.0),
    ),
    "gathered-point": Define(
        body="let s = softmax(q)\nlet k = s[0] * 2.0\n"
        + _scored("Categorical(probs=k)", "0"),
        after="let s = softmax(q)\nlet k = s[0] * 2.0\n"
        + _scored("Categorical(probs=normalize(k))", "0"),
        released=-2.126928,
        expected=-math.log1p(math.exp(2.0)),
        parameters="q : Real[Fin 2, Fin 2]",
    ),
    "user-function": Define(
        before="define softmax(x : Real[Fin 2]) : Real[Fin 2] !{} =\n    return x\n\n",
        body="let q <- softmax([1.0, 3.0])\n" + _scored("Categorical(probs=q)", "0"),
        after="let q <- softmax([1.0, 3.0])\n"
        + _scored("Categorical(probs=normalize(q))", "0"),
        released=-1.386294,
        expected=_share(_W, 0),
    ),
}

DEFINES["local-function"] = Define(
    body="let softmax = x -> x\nlet q = softmax([1.0, 3.0])\n"
    + _scored("Categorical(probs=q)", "0"),
    after="let softmax = x -> x\nlet q = softmax([1.0, 3.0])\n"
    + _scored("Categorical(probs=normalize(q))", "0"),
    released=-1.386294,
    expected=_share(_W, 0),
)

ARGUMENTS = {"gathered-point": (torch.tensor([[1.0, 3.0], [1.0, 1.0]], dtype=_F64),)}


@pytest.mark.parametrize("name", DEFINES)
def test_a_computation_keeps_the_value_v0_97_0_gave_it(name: str) -> None:
    case = DEFINES[name]
    assert _row(case.source(case.body)) == case.source(case.after)
    value = loads(_migrated(case.source(case.body))).run("f", *ARGUMENTS.get(name, ()))
    assert float(value.value) == pytest.approx(case.expected, abs=1e-12)
    assert case.expected == pytest.approx(case.released, abs=5e-7)


HEADER = """object Row : FinSet 3
object Class : FinSet 2
object Out : Real 1
"""
STEPS = """
program p : Row -> Out
    let m <- sample Normal(loc=0.0, scale=1.0)
{steps}
    return m
export p
"""


class Steps(dx.Model):
    """The steps of a program, and the joint density of its values.

    Parameters
    ----------
    steps : str
        The steps after the draw of ``m``, one a line.
    after : str
        The same steps as this row writes them.
    values : dict[str, torch.Tensor]
        The host data and drawn values, ``m`` excepted.
    drawn : frozenset[str]
        The names among them the program draws.
    released : float
        The joint v0.97.0's reference machine gave.
    expected : float
        The joint computed from the definition.
    before : str
        The declarations before the program.
    before_after : str
        The same declarations as this row writes them.
    entries : int
        The rows of the program's input.
    """

    steps: str
    after: str
    values: dict[str, torch.Tensor] = dx.field(opaque=True)
    released: float
    expected: float
    drawn: frozenset[str] = frozenset()
    before: str = ""
    before_after: str = ""
    entries: int = 1

    def source(self, before: str, steps: str) -> str:
        """The complete source with some declarations and steps."""
        body = "\n".join(f"    {line}" for line in steps.splitlines())
        return HEADER + before + STEPS.format(steps=body)


_CLASSES = torch.tensor([0, 1, 1])
_SEEN = (0.1, 0.2, 0.3)
_M = _normal(0.0)
_TWO = 2.0 * math.log(0.75) + math.log(0.25)


def _seen(classes: Sequence[Sequence[float]]) -> float:
    """The log mass of the three observed classes, one row of weights each."""
    return math.fsum(
        _share(row, int(seen)) for row, seen in zip(classes, _CLASSES, strict=True)
    )


def _marginal(weights: Sequence[float]) -> float:
    """The log of the mixture over one class of the three readings' density."""
    return math.log(
        math.fsum(
            weight
            / math.fsum(weights)
            * math.exp(math.fsum(_normal(value, float(place)) for value in _SEEN))
            for place, weight in enumerate(weights)
        )
    )


def _half(*values: float) -> float:
    """The log density of values of a unit half-normal."""
    return math.fsum(math.log(2.0) + _normal(value) for value in values)


_MARGINAL = (
    "let mu = [0.0, 1.0]\n{first}marginalize c : Class <- Categorical(probs={probs})\n"
    "    observe y : Row <- Normal(loc=mu[c], scale=1.0)"
)

PROGRAMS = {
    "literal": Steps(
        steps="observe y : Row <- Categorical(probs=[1, 3])",
        after="observe y : Row <- Categorical(probs=[0.25, 0.75])",
        values={"y": _CLASSES},
        released=-2.880597,
        expected=_M + _TWO,
    ),
    "drawn-class": Steps(
        steps="let c : Row <- sample Categorical(probs=[1.0, 3.0])",
        after="let c : Row <- sample Categorical(probs=[0.25, 0.75])",
        values={"c": _CLASSES},
        drawn=frozenset({"c"}),
        released=-2.880597,
        expected=_M + _TWO,
    ),
    "thirds": Steps(
        steps="observe y : Row <- Categorical(probs=[1, 2])",
        after="observe y : Row <- Categorical(probs=[1.0 / 3.0, 2.0 / 3.0])",
        values={"y": _CLASSES},
        released=-2.828481,
        expected=_M + math.log(4.0 / 27.0),
    ),
    "bound-literal": Steps(
        steps="let w = [1.0, 3.0]\nobserve y : Row <- Categorical(probs=w)",
        after="let w = [1.0, 3.0]\nobserve y : Row <- Categorical(probs=normalize(w))",
        values={"y": _CLASSES},
        released=-2.880597,
        expected=_M + _TWO,
    ),
    "data": Steps(
        steps="observe y : Row <- Categorical(probs=w)",
        after="observe y : Row <- Categorical(probs=normalize(w))",
        values={"y": _CLASSES, "w": _vector(1.0, 3.0)},
        released=-2.880597,
        expected=_M + _TWO,
    ),
    "data-by-row": Steps(
        steps="observe y : Row <- Categorical(probs=w)",
        after="observe y : Row <- Categorical(probs=normalize(w))",
        values={
            "y": _CLASSES,
            "w": torch.tensor([[1.0, 3.0], [2.0, 2.0], [1.0, 1.0]], dtype=_F64),
        },
        released=-3.691527,
        expected=_M + _seen(((1.0, 3.0), (2.0, 2.0), (1.0, 1.0))),
    ),
    "gathered": Steps(
        steps="let v = w[i]\nobserve y : Row <- Categorical(probs=v)",
        after="let v = w[i]\nobserve y : Row <- Categorical(probs=normalize(v))",
        values={
            "y": _CLASSES,
            "i": torch.tensor([0, 1, 0]),
            "w": torch.tensor([[1.0, 3.0], [2.0, 2.0]], dtype=_F64),
        },
        released=-3.286062,
        expected=_M + _seen(((1.0, 3.0), (2.0, 2.0), (1.0, 3.0))),
    ),
    "half-normal": Steps(
        steps="let w : Class <- sample HalfNormal(scale=1.0)\n"
        "observe y : Row <- Categorical(probs=w)",
        after="let w : Class <- sample HalfNormal(scale=1.0)\n"
        "observe y : Row <- Categorical(probs=normalize(w))",
        values={"y": _CLASSES, "w": _vector(1.0, 3.0)},
        drawn=frozenset({"w"}),
        released=-8.33218,
        expected=_M + _half(1.0, 3.0) + _TWO,
    ),
    "tabulated": Steps(
        steps="let e : Class <- sample Normal(loc=0.0, scale=1.0)\n"
        "let w = factor k : Class in exp(e[k])\n"
        "observe y : Row <- Categorical(probs=w)",
        after="let e : Class <- sample Normal(loc=0.0, scale=1.0)\n"
        "let w = factor k : Class in exp(e[k])\n"
        "observe y : Row <- Categorical(probs=normalize(w))",
        values={"y": _CLASSES, "e": _vector(0.0, 1.0)},
        drawn=frozenset({"e"}),
        released=-5.196601,
        expected=_M + _normal(0.0) + _normal(1.0) + _seen(((1.0, math.e),) * 3),
    ),
    "marginal-of-data": Steps(
        steps=_MARGINAL.format(first="", probs="w"),
        after=_MARGINAL.format(first="", probs="normalize(w)"),
        values={"y": _vector(*_SEEN), "w": _vector(1.0, 3.0)},
        released=-4.334672,
        expected=_M + _marginal((1.0, 3.0)),
    ),
    "marginal-of-a-let": Steps(
        steps=_MARGINAL.format(first="let w = [1.0, 3.0]\n", probs="w"),
        after=_MARGINAL.format(first="let w = [1.0, 3.0]\n", probs="normalize(w)"),
        values={"y": _vector(*_SEEN)},
        released=-4.334672,
        expected=_M + _marginal((1.0, 3.0)),
    ),
    "nested": Steps(
        steps="observe y : Row <- Mixture(weights=[0.5, 0.5], components="
        "[Categorical(probs=[1.0, 3.0]), Categorical(probs=[1.0, 1.0])])",
        after="observe y : Row <- Mixture(weights=[0.5, 0.5], components="
        "[Categorical(probs=[0.25, 0.75]), Categorical(probs=[0.5, 0.5])])",
        values={"y": _CLASSES},
        released=-2.839775,
        expected=_M + math.log(0.375) + 2.0 * math.log(0.625),
    ),
    "score": Steps(
        steps=f"score s = weight_value(log_prob({_mixture('[1.0, 3.0]')}, 0.0))",
        after=f"score s = weight_value(log_prob({_mixture('[0.25, 0.75]')}, 0.0))",
        values={},
        released=-2.187579,
        expected=_M + _components(_W, 0.0),
    ),
    "initializer": Steps(
        before="morphism g : Row -> Class ~ Categorical(probs=[1, 3])\n",
        before_after="morphism g : Row -> Class ~ Categorical(probs=[0.25, 0.75])\n",
        steps="observe y : Row <- g",
        after="observe y : Row <- g",
        values={"y": _CLASSES},
        released=-2.880597,
        expected=_M + _TWO,
        entries=3,
    ),
    "initializer-thirds": Steps(
        before="morphism g : Row -> Row ~ Categorical(probs=[1, 1, 1])\n",
        before_after="morphism g : Row -> Row ~ Categorical(logits=[0.0, 0.0, 0.0])\n",
        steps="observe y : Row <- g",
        after="observe y : Row <- g",
        values={"y": torch.tensor([0, 1, 2])},
        released=-4.214775,
        expected=_M - 3.0 * math.log(3.0),
        entries=3,
    ),
    "initializer-sevenths": Steps(
        before="morphism g : Row -> Row ~ Categorical(probs=[1, 2, 4])\n",
        before_after="morphism g : Row -> Row ~ Categorical(logits="
        "[-1.3862943611198906, -0.6931471805599453, 0.0])\n",
        steps="observe y : Row <- g",
        after="observe y : Row <- g",
        values={"y": torch.tensor([0, 1, 2])},
        released=-4.677227,
        expected=_M + math.log(8.0 / 343.0),
        entries=3,
    ),
}


def _joints(source: str, case: Steps) -> tuple[float, float]:
    """A program's joint on the reference machine and compiled."""
    program = loads(source)
    values = {**case.values, "m": torch.tensor(0.0, dtype=_F64)}
    drawn = {name: values[name] for name in ("m", *case.drawn)}
    data = {name: value for name, value in values.items() if name not in drawn}
    machine = sample_program(program.qiec, "p", data=data, sites=drawn)
    compiled = program.morphism
    assert isinstance(compiled, MonadicProgram)
    scored = compiled.log_joint(torch.zeros(case.entries, 1, dtype=_F64), values)
    return float(machine.log_joint), float(scored.reshape(-1)[0])


@pytest.mark.parametrize("name", PROGRAMS)
def test_a_program_keeps_the_joint_v0_97_0_gave_it(name: str) -> None:
    case = PROGRAMS[name]
    source = case.source(case.before, case.steps)
    assert _row(source) == case.source(case.before_after, case.after)
    machine, compiled = _joints(_migrated(source), case)
    assert machine == pytest.approx(case.expected, abs=1e-12)
    assert compiled == pytest.approx(case.expected, abs=1e-12)
    assert case.expected == pytest.approx(case.released, abs=5e-7)


RETURNED = {
    "gathered-table": (
        """object Row : FinSet 5
object Kind : FinSet 3
object Class : FinSet 4
object Out : Real 4
program p : Row -> Out
    let e : Kind <- sample Normal(loc=0.0, scale=1.0)
    let table = factor k : Kind, c : Class in sigmoid(e[k] + real(c))
    let probs = table[idx]
    observe y : Row <- Categorical(probs={probs})
    return table
export p
""",
        "probs",
    ),
    "drawn-weights": (
        """object Row : FinSet 3
object Class : FinSet 2
object Out : Real 1
program p : Row -> Out
    let pa : Class <- sample HalfNormal(scale=1.0)
    marginalize a : Class <- Categorical(probs={probs})
        observe y : Row <- Normal(loc=pa[a], scale=1.0)
    return pa
export p
""",
        "pa",
    ),
}


def _returned(
    name: str, data: dict[str, torch.Tensor], drawn: str, at: torch.Tensor
) -> tuple[HostValue, float, float]:
    """The value and the two joints of a migrated program that returns its weights."""
    source, argument = RETURNED[name]
    migrated = _migrated(source.replace("{probs}", argument))
    assert f"Categorical(probs=normalize({argument}))" in migrated
    program = loads(migrated)
    core = program.qiec
    assert core is not None
    machine = sample_program(core, "p", data=data, sites={drawn: at})
    compiled = program.morphism
    assert isinstance(compiled, MonadicProgram)
    given = {**data, drawn: at}
    scored = compiled.log_joint(torch.zeros(1, 1, dtype=_F64), given)
    return machine.value, float(machine.log_joint), float(scored.reshape(-1)[0])


def test_a_gathered_table_is_returned_as_it_was_computed() -> None:
    """Each observed row is divided by its sum, and the table is not."""
    effects, rows, seen = (-1.0, 0.25, 2.0), (0, 1, 2, 1, 0), (1, 2, 3, 0, 3)
    value, *joints = _returned(
        "gathered-table",
        {"idx": torch.tensor(rows), "y": torch.tensor(seen)},
        "e",
        _vector(*effects),
    )
    table = [
        [1.0 / (1.0 + math.exp(-effect - place)) for place in range(4)]
        for effect in effects
    ]
    assert isinstance(value, torch.Tensor)
    torch.testing.assert_close(value, torch.tensor(table), rtol=0.0, atol=1e-12)
    expected = math.fsum(_normal(effect) for effect in effects) + math.fsum(
        _share(table[row], entry) for row, entry in zip(rows, seen, strict=True)
    )
    assert joints == pytest.approx([expected, expected], abs=1e-12)


def test_drawn_weights_are_returned_as_they_were_drawn() -> None:
    """The class law reads the shares, and the locations read the weights."""
    weights, seen = (1.0, 2.0), (0.1, 0.2, 0.3)
    value, *joints = _returned(
        "drawn-weights", {"y": _vector(*seen)}, "pa", _vector(*weights)
    )
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == list(weights)
    expected = _half(*weights) + math.log(
        math.fsum(
            weight / 3.0 * math.exp(math.fsum(_normal(y, weight) for y in seen))
            for weight in weights
        )
    )
    assert joints == pytest.approx([expected, expected], abs=1e-12)


FORWARDED = """import std.weights as Weights

object Trial : FinSet 1

program respond(cells : Real[Fin 2], bin : Fin 2) : Trial -> Trial
    let position = int(bin)
    observe bin <- Categorical(probs=cells)
    return position

define weighed(cells : Real[Fin 2], bin : Int) : Int * LogWeight !{} =
    handle score with Weights.weigh[Int] in
        respond(cells, from_int[Fin 2](bin))

define weight(i : Int) : Real !{} =
    return real(i) * 0.25

define mass(bin : Int) : Real !{} =
    let cells <- traverse([1, 2], i -> weight(i))
    let run <- weighed(cells, bin)
    return exp(weight_value(run[1])) * sum(cells)
"""


@pytest.mark.parametrize(("position", "expected"), [(0, 0.25), (1, 0.5)])
def test_forwarded_weights_are_normalized_only_in_the_law(
    position: int, expected: float
) -> None:
    """The law scores a share, and its product with the total is the weight."""
    migrated = _migrated(FORWARDED)
    assert migrated.count("normalize(") == 1
    value = loads(migrated).run("mass", position).value
    assert float(value) == pytest.approx(expected, abs=1e-12)


def test_weights_of_a_thousand_orders_keep_their_logarithms() -> None:
    """The logits of an initializer name the shares to the rounding of a log.

    Each logit is the correctly rounded logarithm of an exact quotient up to
    one unit in the last place, and normalizing them adds a few more, so a
    class's log mass agrees within ``2 ** -49`` times its size.
    """
    weights = (3, 700, 1, 90000)
    source = HEADER + (
        "object Kind : FinSet 4\n"
        f"morphism g : Kind -> Kind ~ Categorical(probs={list(weights)})\n"
        "program p : Kind -> Out\n"
        "    let m <- sample Normal(loc=0.0, scale=1.0)\n"
        "    observe y : Kind <- g\n"
        "    return m\n"
        "export p\n"
    )
    migrated = _migrated(source)
    assert "Categorical(logits=[" in migrated
    for kind in range(4):
        machine = sample_program(
            loads(migrated).qiec,
            "p",
            data={"y": torch.full((4,), kind)},
            sites={"m": torch.tensor(0.0, dtype=_F64)},
        )
        expected = _M + 4.0 * _share(weights, kind)
        assert float(machine.log_joint) == pytest.approx(expected, rel=2.0**-49)


ALONE = {
    "exact": "    observe y : Row <- Categorical(probs=[0.25, 0.75])",
    "exact-quotients": "    let d = Categorical(probs=[1.0 / 3.0, 2.0 / 3.0])",
    "normalized": "    observe y : Row <- Categorical(probs=normalize(w))",
    "softmax": "    observe y : Row <- Categorical(probs=softmax(w))",
    "bound-softmax": "    let q = softmax([0.0, 1.0])\n"
    "    observe y : Row <- Categorical(probs=q)",
    "renamed": "    let q = softmax([0.0, 1.0])\n    let r = (q)\n"
    "    observe y : Row <- Categorical(probs=r)",
    "dirichlet": "    let q : Class <- sample Dirichlet(concentration=1.0)\n"
    "    observe y : Row <- Categorical(probs=q)",
    "dirichlet-rows": "    let q : Class <- sample Dirichlet(concentration=1.0) "
    "[over=Class, iid_over=Class]\n"
    "    let v = q[i]\n    observe y : Row <- Categorical(probs=v)",
    "logits": "    observe y : Row <- Categorical(logits=[1.0, 3.0])",
    "mixture": "    observe y : Row <- Mixture(weights=[1.0, 3.0], components="
    "[Normal(loc=0.0, scale=1.0), Normal(loc=1.0, scale=1.0)])",
    "drawn-mixture-normal": "    observe y : Row <- " + _mixture("[1.0, 3.0]"),
}


@pytest.mark.parametrize("name", ALONE)
def test_an_argument_no_release_changes_is_left_as_written(name: str) -> None:
    source = HEADER + STEPS.format(steps=ALONE[name])
    assert _row(source) == source


@pytest.mark.parametrize(
    ("steps", "argument"),
    [
        # Two bindings of a name, one of them not on the simplex.
        (
            "    marginalize c : Class <- Categorical(probs=[0.5, 0.5])\n"
            "        let q = [1.0, real(c)]\n"
            "        observe y : Row <- Categorical(probs=q)\n"
            "    let q = softmax([0.0, 1.0])",
            "q",
        ),
        # One index more than the draw has rows reads one entry.
        (
            "    let q : Class <- sample Dirichlet(concentration=1.0)\n"
            "    let v = q[i]\n    observe y : Row <- Categorical(probs=v)",
            "v",
        ),
        # A named axis need not be the last one.
        (
            "    let q = softmax(w, axis=0)\n"
            "    observe y : Row <- Categorical(probs=q)",
            "q",
        ),
        # A positional draw is of a program the module names, not a family.
        (
            "    let q <- sample Dirichlet(m)\n"
            "    observe y : Row <- Categorical(probs=q)",
            "q",
        ),
        # The expression of a simplex point is not one.
        (
            "    let q = softmax([0.0, 1.0]) * 2.0\n"
            "    observe y : Row <- Categorical(probs=q)",
            "q",
        ),
        # Entries that sum to one are masses only if none is negative.
        (
            "    let q = [1.5, -0.5]\n    observe y : Row <- Categorical(probs=q)",
            "q",
        ),
    ],
    ids=["rebound", "over-indexed", "named-axis", "positional", "scaled", "negative"],
)
def test_a_name_not_shown_to_be_on_the_simplex_is_normalized(
    steps: str, argument: str
) -> None:
    source = HEADER + STEPS.format(steps=steps)
    assert _row(source) == source.replace(
        f"Categorical(probs={argument})", f"Categorical(probs=normalize({argument}))"
    )


REFUSED = {
    "negative": (
        "define f() : Real !{} =\n"
        "    return weight_value(log_prob(Categorical(probs=[1.0, -0.5]), 0))\n",
        "line 2, column 52: these weights name no distribution",
    ),
    "empty-mass": (
        "define f() : Real !{} =\n"
        "    return weight_value(log_prob(Categorical(probs=[0.0, 0.0]), 0))\n",
        "line 2, column 52: these weights name no distribution",
    ),
    "negative-row": (
        HEADER
        + STEPS.format(
            steps="    observe y : Row <- Categorical(probs=[[1, 1], [2, -1], [1, 1]])"
        ),
        "line 7, column 51: these weights name no distribution",
    ),
    "zero-weight-initializer": (
        HEADER + "morphism g : Row -> Row ~ Categorical(probs=[0, 1, 2])\n",
        "line 4, column 39: the shares of these weights have no decimal expansion",
    ),
}


@pytest.mark.parametrize("name", REFUSED)
def test_weights_with_no_spelling_are_refused_where_they_stand(name: str) -> None:
    source, message = REFUSED[name]
    with pytest.raises(MigrationError) as caught:
        _migrated(source)
    assert message in str(caught.value)


def test_a_zero_weight_with_decimal_shares_stays_a_probability() -> None:
    source = HEADER + "morphism g : Row -> Row ~ Categorical(probs=[0, 1, 3])\n"
    assert _row(source) == source.replace("[0, 1, 3]", "[0.0, 0.25, 0.75]")


# A quotient in a draw's argument is source of the target only.
_REREAD = {
    **{f"define-{name}": case.source(case.after) for name, case in DEFINES.items()},
    **{
        f"program-{name}": case.source(case.before_after, case.after)
        for name, case in PROGRAMS.items()
        if name != "thirds"
    },
}


@pytest.mark.parametrize("name", _REREAD)
def test_the_row_leaves_its_own_output_unchanged(name: str) -> None:
    assert _row(_REREAD[name]) == _REREAD[name]


def test_the_row_declares_its_meaning_change() -> None:
    assert FEATURE.semantic
    assert FEATURE.emits == ("normalize",)
    assert not FEATURE.keywords
    assert FEATURE in hop.FEATURES


def test_a_point_of_the_simplex_an_experiment_binds_is_kept() -> None:
    """An experiment binds a value with the same ``let`` a computation does."""
    source = """define score(q : Real[Fin 2]) : Weight !{} =
    return log_prob(Categorical(probs=softmax(q)), 0)

experiment graded
    program score
    let q = {value}
    let w = log_prob(Categorical(probs=q), 0)
    infer sample
    seed 1
"""
    for value, kept in (
        ("softmax([1.0, 3.0])", True),
        ("[0.25, 0.75]", True),
        ("exp([1.0, 3.0])", False),
    ):
        written = source.replace("{value}", value)
        migrated = hop.migrate(written.encode()).decode()
        assert migrated == (
            written if kept else written.replace("probs=q", "probs=normalize(q)")
        )


STARTED = """program cell[Time : Nat, S : Nat](t, before) : Time * S -> S
    let row = scores[t]
    marginalize now : S <- Categorical(probs=normalize(transition[before]))
        score seen = log(row[now])
    return now

define chain = scan(cell, init=start)

export program p[S : Nat, Time : Nat](
    start : Real[Fin S], transition : Real[Fin S, Fin S], scores : Real[Fin Time, Fin S],
) : Time -> Int
{steps}    let v = 0
    return v
"""
_APPLY = "    let path <- apply chain [transition, scores, {start}]\n"
_SHARES = "    let start_shares = normalize(start)\n"
STARTS = {
    "by-its-own-name": (
        _APPLY.format(start="start"),
        _SHARES + _APPLY.format(start="start = start_shares"),
        (0.8, 1.2),
        -3.948355,
    ),
    "named": (
        _APPLY.format(start="start = start"),
        _SHARES + _APPLY.format(start="start = start_shares"),
        (0.8, 1.2),
        -3.948355,
    ),
    "bound": (
        "    let first = start * 2.0\n" + _APPLY.format(start="start = first"),
        "    let first = start * 2.0\n    let first_shares = normalize(first)\n"
        + _APPLY.format(start="start = first_shares"),
        (0.8, 1.2),
        -3.948355,
    ),
    "name-in-use": (
        "    let start_shares = 1.0\n" + _APPLY.format(start="start"),
        "    let start_shares = 1.0\n    let start_shares_2 = normalize(start)\n"
        + _APPLY.format(start="start = start_shares_2"),
        (0.8, 1.2),
        -3.948355,
    ),
    "applied-twice": (
        _APPLY.format(start="start")
        + _APPLY.format(start="start").replace("path", "way"),
        _SHARES
        + _APPLY.format(start="start = start_shares")
        + "    let start_shares_2 = normalize(start)\n"
        + _APPLY.format(start="start = start_shares_2").replace("path", "way"),
        (0.8, 1.2),
        -7.896710,
    ),
    "on-the-simplex": (
        "    let first = normalize(start)\n" + _APPLY.format(start="start = first"),
        "    let first = normalize(start)\n" + _APPLY.format(start="start = first"),
        (0.8, 1.2),
        -3.948355,
    ),
}


@pytest.mark.parametrize("name", STARTS)
def test_a_scan_starts_from_the_shares_of_its_weights(name: str) -> None:
    """The last number of each case is the log joint v0.97.0 gave."""
    steps, after, start, released = STARTS[name]
    source = STARTED.replace("{steps}", steps)
    assert _row(source) == STARTED.replace("{steps}", after)
    transition, scores = ((0.9, 0.1), (0.2, 0.8)), ((0.2, 0.1), (0.5, 0.8), (0.3, 0.1))
    total = 0.0
    for path in itertools.product(range(2), repeat=4):
        weight = start[path[0]] / math.fsum(start)
        for time in range(3):
            weight *= (
                transition[path[time]][path[time + 1]] * scores[time][path[time + 1]]
            )
        total += weight
    expected = math.log(total) * steps.count("apply")
    core = loads(_migrated(source)).qiec
    assert core is not None
    joint = sample_program(
        core,
        "p",
        data={
            "time": torch.arange(3),
            "start": _vector(*start),
            "transition": torch.tensor(transition, dtype=_F64),
            "scores": torch.tensor(scores, dtype=_F64),
        },
    ).log_joint
    assert float(joint) == pytest.approx(expected, abs=1e-12)
    assert expected == pytest.approx(released, abs=5e-7)


def test_a_scan_that_keeps_its_state_starts_from_the_value_it_is_given() -> None:
    """Only a cell that sums its state out reads the value as weights."""
    source = """object Tick : FinSet 3
object Level : Real 1

program cell(tick, before) : Tick * Level -> Level
    let after = before + 1.0
    return after

define chain = scan(cell, init=start)

program p(start : Real) : Tick -> Level
    let path <- apply chain [start]
    return path
"""
    assert _row(source) == source


@pytest.mark.parametrize("start", ["zeros", "learned"])
def test_a_start_the_scan_chooses_is_no_label(start: str) -> None:
    source = STARTED.replace("{steps}", _APPLY.format(start="start"))
    assert _started_labels(parse(source)) == {"chain": "start"}
    chosen = source.replace("init=start", f"init={start}")
    assert _started_labels(parse(chosen)) == {}
