"""A finite program codomain gives the returned elements their type in 0.99."""

from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import UNIT_MIGRATORS
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as earlier
from quivers.cli.migrations import v0_98_0_to_v0_99_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._unit import MigrationUnit
from quivers.dsl import load, loads
from quivers.dsl.program_elaboration import READING_098_CODOMAINS
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_ROW = b"""object Row : FinSet 4
program m : Row -> Row
    observe y : Row <- Normal(loc=0.0, scale=1.0)
    return y
export m
"""


def test_retarget_the_return_and_keep_the_observation_plate() -> None:
    with pytest.raises(QiecDiagnosticError, match="Real.*Row"):
        loads(_ROW.decode())
    migrated = hop.migrate(_ROW)
    assert migrated == _ROW.replace(
        b"program", b"family Measurement : Type = Real\n\nprogram"
    ).replace(b"-> Row", b"-> Measurement")
    assert hop.migrate(migrated) == migrated
    assert loads(migrated.decode()).qiec is not None


def test_reuse_the_visible_object_without_touching_a_valid_finite_factor() -> None:
    source = b"""object Row : FinSet 4
object Loss : Real 1

program pair(x) : Row -> Row * Row
    let y <- sample Normal(loc=0.0, scale=1.0)
    return (x, y)
"""
    migrated = hop.migrate(source)
    assert migrated == source.replace(b"Row * Row", b"Row * Loss")
    assert loads(migrated.decode()).qiec is not None


@pytest.mark.parametrize("codomain", ["Row", "Row * Row"])
def test_every_component_keeps_its_element_type(codomain: str) -> None:
    source = f"""object Row : FinSet 2
program pair : Row -> {codomain}
    let x = true
    let y = 3
    return (x, y)
"""
    migrated = hop.migrate(source.encode()).decode()
    assert "object Flags : Bool" in migrated
    assert "object Integers : Int" in migrated
    assert "Row -> Flags * Integers" in migrated
    assert loads(migrated).qiec is not None


def test_a_released_cardinality_error_stays_an_error() -> None:
    identity = b"""object Row : FinSet 2
program echo(x) : Row -> Row
    return x
"""
    assert hop.migrate(identity) == identity
    assert loads(identity.decode()).qiec is not None
    wrong = b"object Choice : FinSet 3\n" + identity.replace(b"-> Row", b"-> Choice")
    assert hop.migrate(wrong) == wrong
    with pytest.raises(QiecDiagnosticError, match="Fin 2.*Choice.*Fin 3"):
        loads(wrong.decode())


def test_an_existing_name_of_the_wrong_type_cannot_be_used() -> None:
    with pytest.raises(MigrationError, match="already names a declaration in scope"):
        hop.migrate(b"object Measurement : FinSet 2\n" + _ROW)


def test_a_finite_factor_resolves_against_its_sibling_module(tmp_path: Path) -> None:
    sibling = b"export object Row : FinSet 4\n"
    source = _ROW.replace(b"object Row : FinSet 4", b"import spaces").replace(
        b"Row", b"spaces.Row"
    )
    files = [("spaces.qvr", sibling), ("main.qvr", source)]
    migrated = UNIT_MIGRATORS["v0.98.0", "v0.99.0"](MigrationUnit.of(files))
    assert migrated.files[0].source == sibling
    assert b"spaces.Row -> Measurement" in migrated.files[1].source
    for item in migrated.files:
        (tmp_path / item.path).write_bytes(item.source)
    assert load(tmp_path / "main.qvr").qiec is not None


def test_an_earlier_finite_factor_cannot_hide_a_later_coordinate_rewrite() -> None:
    source = (
        b"object Score : Real 1\n"
        + _ROW
        + b"""
program count : Row -> Score
    let result = 3
    return result
"""
    )
    middle = earlier.migrate(source)
    assert b"program m : Row -> Row" in middle
    assert b"program count : Row -> Integers" in middle
    assert not READING_098_CODOMAINS.get()
    strict = hop.migrate(middle)
    assert strict == middle.replace(
        b"program m : Row -> Row", b"program m : Row -> Score"
    )
    assert loads(strict.decode()).qiec is not None


@pytest.mark.parametrize("existing", [False, True])
def test_the_number_of_classes_is_independent_of_a_static_plate_size(
    existing: bool,
) -> None:
    source = (
        (b"object Label : FinSet 3\n" if existing else b"")
        + b"""program table[n : Nat](v : (Fin 3)[Fin n], p : Real[Fin 3]) : n -> n
    observe v : n <- Categorical(probs=p)
    return v
"""
    )
    migrated = hop.migrate(source)
    target = b"Label" if existing else b"Positions3"
    preamble = b"" if existing else b"object Positions3 : FinSet 3\n\n"
    assert migrated == preamble + source.replace(b"n -> n", b"n -> " + target)
    assert loads(migrated.decode()).qiec is not None


def test_a_returned_dirichlet_draw_still_takes_its_width_from_the_finite_axis() -> None:
    source = b"""object Cat : FinSet 3
program p : Cat -> Cat
    let x <- sample Dirichlet(concentration=1.0)
    return x
export p
"""
    migrated = hop.migrate(source)
    assert b"Dirichlet(concentration=1.0) [over=Cat]" in migrated
    assert b"program p : Cat -> Measurement" in migrated
    assert hop.migrate(migrated) == migrated
    run = loads(migrated.decode()).run("p", seed=0)
    assert isinstance(run.value, torch.Tensor)
    assert run.value.shape == (3,)


def test_a_single_scalar_alias_keeps_variable_axes_open() -> None:
    source = b"""object Obs : FinSet 3
object Score : Real 1
family Reading : Type = Real
program prog : Obs -> Obs
    let probs <- sample Dirichlet(concentration=alpha)
    return probs
export prog
define fixed(alpha : Real[Fin 3]) : Real[Fin 3] !{random} =
    let inner <- prog[3](alpha)
    return inner
"""
    migrated = hop.migrate(source)
    assert migrated == source.replace(b"Obs -> Obs", b"Obs -> Reading")
    assert loads(migrated.decode()).qiec is not None


@pytest.mark.parametrize(
    ("returned", "expected"),
    [("x", "Flags"), ("(x, y, z)", "Flags * Integers * Measurement")],
)
def test_an_arity_change_gives_all_the_returned_values_one_codomain(
    returned: str, expected: str
) -> None:
    source = f"""object Row : FinSet 2
object Cat : FinSet 4
program p : Row -> Row * Cat
    let x = true
    let y = 3
    let z = 1.0
    return {returned}
"""
    migrated = hop.migrate(source.encode()).decode()
    assert f"program p : Row -> {expected}\n" in migrated
    assert loads(migrated).qiec is not None


_DYNAMIC = b"""object Trial : FinSet 5
program pick : Trial -> Trial
    let bias <- sample Normal(loc=0.0, scale=1.0)
    observe choice : Trial <- Categorical(logits=scores)
    return choice
export pick
"""


def test_the_observed_classes_can_have_fewer_or_more_levels_than_rows() -> None:
    migrated = hop.migrate(_DYNAMIC)
    assert migrated == _DYNAMIC.replace(
        b"program", b"object Integers : Int\n\nprogram"
    ).replace(b"-> Trial", b"-> Integers").replace(
        b"return choice", b"return int(choice)"
    )
    assert hop.migrate(migrated) == migrated
    program = loads(migrated.decode())
    for classes in (2, 6):
        choice = (0, classes - 1, 0, 1, 0)
        run = program.run(
            "pick",
            sites={"bias": 0.0},
            data={"choice": choice, "scores": (0.0,) * classes},
        )
        assert isinstance(run.value, torch.Tensor)
        assert torch.equal(run.value, torch.tensor(choice))


def test_an_integer_position_cannot_replace_a_class_expected_by_a_caller() -> None:
    source = (
        _DYNAMIC
        + b"""
define caller(scores : Real[Fin 5, Fin 3], choice : (Fin 3)[Fin 5]) : (Fin 3)[Fin 5] !{random, score} =
    let result <- pick[3](scores, choice)
    return result
"""
    )
    with READING_098_CODOMAINS.set(True):
        assert loads(source.decode()).qiec is not None
    with pytest.raises(MigrationError, match="previously checked.*Int.*Fin 3"):
        hop.migrate(source)
    assert not READING_098_CODOMAINS.get()
