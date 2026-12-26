"""A class a step draws, observes or marginalizes is read as v0.97.0 read it.

The programs' values were recorded by running the same sources with the
published ``quivers`` 0.97.0 package.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations import v0_98_0_to_v0_99_0 as current
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._unit import FileMigrationError, MigrationUnit
from quivers.dsl import load, loads
from quivers.qiec.entries import HostValue

type RecordedValue = float | bool | list[RecordedValue]
"""A value as the recording holds it, a tensor as nested lists."""


class ClassRun(TypedDict):
    """One recorded run of a program."""

    seed: int
    value: RecordedValue
    log_joint: float


class ClassCase(TypedDict):
    """A program and its recorded runs."""

    name: str
    files: dict[str, str]
    entry: str
    data: dict[str, HostValue]
    sites: list[str]
    runs: list[ClassRun]


class PositionRun(TypedDict):
    """One recorded run of a program at a given draw."""

    site: int
    value: RecordedValue
    log_joint: float


class PositionCase(TypedDict):
    """A program that reads its draw ``x`` at one position, and its runs."""

    name: str
    source: str
    data: dict[str, HostValue]
    runs: list[PositionRun]


RECORDED = json.loads(
    (
        Path(__file__).resolve().parent / "fixtures/released-v0.97.0/class-draws.json"
    ).read_text(encoding="utf-8")
)

HEAD = """object Class : FinSet 3
object Row : FinSet 3

"""


def _migrated(text: str) -> str:
    """A source after the hop, which the target compiler checks."""
    result = hop.migrate(text.encode()).decode()
    loads(current.migrate(result.encode()).decode())
    return result


def _plain(value: HostValue) -> RecordedValue:
    """A value as the recording holds one."""
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    assert isinstance(value, int | float)
    return value


def _kinds(value: RecordedValue) -> list[type]:
    """The type of each entry of a value."""
    if isinstance(value, list):
        return [kind for item in value for kind in _kinds(item)]
    return [type(value)]


@pytest.mark.parametrize("case", RECORDED["cases"], ids=lambda case: case["name"])
def test_a_program_keeps_its_released_value(case: ClassCase, tmp_path: Path) -> None:
    """The migrated program draws at the same sites, the same values, of one kind."""
    assert RECORDED["package"] == "quivers 0.97.0"
    unit = MigrationUnit.of(
        tuple(
            (str(tmp_path / name), text.encode())
            for name, text in case["files"].items()
        )
    )
    released = hop.migrate_unit(unit)
    migrated = current.migrate_unit(
        unit.with_sources((item.path, item.source) for item in released.files)
    )
    for item in migrated.files:
        Path(item.path).write_bytes(item.source)
    program = load(tmp_path / "main.qvr")
    assert list(program.entry(case["entry"]).sites) == case["sites"]
    for recorded in case["runs"]:
        run = program.run(case["entry"], data=case["data"], seed=recorded["seed"])
        found = _plain(run.value)
        assert found == recorded["value"]
        assert _kinds(found) == _kinds(recorded["value"])
        assert run.log_joint is not None
        assert float(run.log_joint) == pytest.approx(recorded["log_joint"], rel=1e-12)


def test_a_marginalized_class_is_bound_at_the_head_of_its_block() -> None:
    text = (
        HEAD
        + """program p : Row -> Row
    let probs <- sample Dirichlet(concentration=1.0) [over=Class]
    marginalize z : Class <- Categorical(probs=probs) [reduction=logsumexp]
        # the shift
        let shifted = real(z + 1)
        observe x : Row <- Normal(loc=shifted, scale=1.0)
    return x
"""
    )
    assert _migrated(text) == text.replace(
        "        let shifted = real(z + 1)\n",
        "        let z_position = int(z)\n        let shifted = real(z_position + 1)\n",
    )


@pytest.mark.parametrize(
    ("declared", "retyped"),
    [("Int", "Fin 3"), ("Int[Fin Row]", "(Fin 3)[Fin Row]")],
)
def test_a_declared_datum_takes_the_type_it_is_observed_at(
    declared: str, retyped: str
) -> None:
    plate = "" if declared == "Int" else " : Row"
    text = (
        HEAD
        + f"""program p(v : {declared}) : Row -> Row
    let probs <- sample Dirichlet(concentration=1.0) [over=Class]
    observe v{plate} <- Categorical(probs=probs)
    observe x : Row <- Normal(loc=0.0, scale=1.0)
    return x
"""
    )
    assert _migrated(text) == text.replace(f"v : {declared}", f"v : {retyped}")


def test_a_datum_read_before_and_after_its_step_is_bound_first() -> None:
    text = (
        HEAD
        + """program p(v : Int) : Row -> Row
    let before = real(v)
    let probs <- sample Dirichlet(concentration=1.0) [over=Class]
    observe v <- Categorical(probs=probs)
    let mean = before + real(v)
    observe x : Row <- Normal(loc=mean, scale=1.0)
    return x
"""
    )
    assert _migrated(text) == text.replace("v : Int", "v : Fin 3").replace(
        "    let before = real(v)\n",
        "    let v_position = int(v)\n    let before = real(v_position)\n",
    ).replace("before + real(v)", "before + real(v_position)")


@pytest.mark.parametrize(
    ("codomain", "returned"), [("Class", "v"), ("One", "v_position")]
)
def test_a_returned_datum_stays_where_the_codomain_takes_it(
    codomain: str, returned: str
) -> None:
    text = (
        "object Class : FinSet 3\nobject One : FinSet 1\n\n"
        + f"""program p(v : Int) : One -> {codomain}
    let probs <- sample Dirichlet(concentration=1.0) [over=Class]
    observe v <- Categorical(probs=probs)
    return v
"""
    )
    assert _migrated(text).endswith(f"    return {returned}\n")


def test_a_datum_observed_at_two_types_is_refused_at_the_second() -> None:
    text = """object Three : FinSet 3
object Four : FinSet 4

program p(v : Int) : Three -> Three
    let a <- sample Dirichlet(concentration=1.0) [over=Three]
    let b <- sample Dirichlet(concentration=1.0) [over=Four]
    observe v <- Categorical(probs=a)
    observe v <- Categorical(probs=b)
    observe x : Three <- Normal(loc=0.0, scale=1.0)
    return x
"""
    with pytest.raises(
        (MigrationError, FileMigrationError),
        match=r"line 8.*`v` is observed here as an element of `Fin 4` and in an "
        "earlier step as one of `Fin 3`",
    ):
        hop.migrate(text.encode())


def test_a_step_runs_a_program_at_the_element_of_its_integer() -> None:
    text = (
        HEAD
        + """object Out : Real 1

program step(s : Int, p : Real[Fin 3]) : Class -> Out
    observe s <- Categorical(probs=p)
    let y <- sample Normal(loc=0.0, scale=1.0)
    return y

program runs(k : Int, p : Real[Fin 3]) : Class -> Out
    let a <- program step(k, p)
    let b <- program step(1, p)
    let total = a + b
    return total
"""
    )
    assert _migrated(text) == text.replace("step(s : Int", "step(s : Fin 3").replace(
        "    let a <- program step(k, p)\n",
        "    let k_element = from_int[Fin 3](k)\n"
        "    let a <- program step(k_element, p)\n",
    ).replace(
        "    let b <- program step(1, p)\n",
        "    let observed_element = from_int[Fin 3](1)\n"
        "    let b <- program step(observed_element, p)\n",
    )


def test_the_rewrite_leaves_its_own_result_alone() -> None:
    for case in RECORDED["cases"]:
        for text in case["files"].values():
            released = hop.migrate(text.encode())
            assert hop.migrate(released) == released
            once = MigrationUnit.of((("p.qvr", current.migrate(released)),))
            assert once.checked("p.qvr").failure is None


POSITIONS = json.loads(
    (
        Path(__file__).resolve().parent
        / "fixtures/released-v0.97.0/draw-positions.json"
    ).read_text(encoding="utf-8")
)
"""A draw read once at each position a rewritten name can stand in.

The draw is a class or a count of a kernel, or a class a step draws; a table
it indexes is a parameter of the program or a name the program leaves free.
"""


@pytest.mark.parametrize("case", POSITIONS["cases"], ids=lambda case: case["name"])
def test_a_draw_read_at_any_position_keeps_its_released_value(
    case: PositionCase,
) -> None:
    """The target accepts the name written there, and computes the same."""
    assert POSITIONS["package"] == "quivers 0.97.0"
    migrated = hop.migrate(case["source"].encode()).decode()
    assert "x_position" in migrated or "x_count" in migrated
    program = loads(current.migrate(migrated.encode()).decode())
    for recorded in case["runs"]:
        site = recorded["site"]
        sites = {"x": (site,) if "Poisson" in case["source"] else site}
        run = program.run("prog", data=case["data"], sites=sites, seed=0)
        found = _plain(run.value)
        assert found == recorded["value"]
        assert _kinds(found) == _kinds(recorded["value"])
        assert run.log_joint is not None
        assert float(run.log_joint) == pytest.approx(recorded["log_joint"], rel=1e-12)


def test_a_mismatched_chain_domain_is_refused_at_the_application() -> None:
    source = b"""object State : FinSet 2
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
    with pytest.raises(
        MigrationError, match="give the program the domain its cell reads"
    ):
        hop.migrate(source)


def test_a_class_vector_index_retains_the_callers_single_open_extent() -> None:
    text = """object Obs : FinSet 3
program prog : Obs -> Obs
    let probs <- sample Dirichlet(concentration=alpha)
    marginalize z <- Categorical(probs=probs)
        observe y <- Normal(loc=mu[z], scale=1.0)
    return probs
export prog
define fixed(alpha : Real[Fin 3], mu : Real[Fin 3], y : Real) : Real[Fin 3] !{random, score} =
    let inner <- prog[3](alpha, mu, y)
    return inner
"""
    assert _migrated(text) == text


def test_marginalization_enumerates_the_weights_when_a_class_size_was_ignored() -> None:
    text = """object Resp : FinSet 5
object K : FinSet 2
object Val : Real 1
program p : Resp -> Val
    let w <- sample Dirichlet(concentration=1.0) [over=K]
    let m <- sample Normal(loc=0.0, scale=2.0) [over=K]
    marginalize c : Resp <- Categorical(probs=w) [reduction=logsumexp]
        let loc = m[c]
        observe y : Resp <- Normal(loc=loc, scale=1.0)
    return w
export p
"""
    result = hop.migrate_unit(MigrationUnit.of((("main.qvr", text.encode()),)))
    migrated = result.files[0].source.decode()
    (note,) = result.notes
    assert note.line == 7
    assert "removed `Resp` from `c`" in note.message
    assert "marginalize c <- Categorical" in migrated
    assert "observe y : Resp" in migrated
    assert _migrated(migrated) == migrated
    # v0.97.0, tests/test_input_runs.py MIXTURE, interval filling at seed 0.
    run = loads(migrated).run(
        "p", data={"y": [0.375, 0.625, 0.25, 0.8125, 0.5]}, seed=0
    )
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(-8.526202053043555, abs=1e-12)
