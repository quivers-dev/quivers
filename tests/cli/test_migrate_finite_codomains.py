"""A program's finite codomain is rewritten to the space of what it returns.

Each case migrates source the 0.98.0 reading accepts through the real parser
and compiler, and requires the compiler to accept the exact result, or the
migration to refuse the source at a place in it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch

from quivers.cli import migrate as migrate_cli
from quivers.cli.migrations import compose_unit_migration
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as earlier
from quivers.cli.migrations import v0_98_0_to_v0_99_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._unit import FileMigrationError, MigrationUnit
from quivers.dsl import load, loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_ROW = "object Row : FinSet 4\n"
_PLATE = f"""{_ROW}
program m : Row -> Row
    observe y : Row <- Normal(loc=0.0, scale=1.0)
    return y
export m
"""


def _reading(source: str, revision: str | None) -> str | None:
    """Why a release refuses a source, or None when it accepts it."""
    unit = MigrationUnit.of((("p.qvr", source.encode()),), revision=revision)
    return unit.checked("p.qvr").failure


def _migrated(source: str) -> str:
    """The migration of a source only the release accepts, checked and settled."""
    assert _reading(source, "v0.98.0") is None
    with pytest.raises(QiecDiagnosticError, match="at its codomain|at a codomain"):
        loads(source)
    result = hop.migrate(source.encode())
    assert hop.migrate(result) == result
    loads(result.decode())
    return result.decode()


def _refused(source: str, match: str) -> None:
    """Require the migration to refuse a source the release accepts."""
    assert _reading(source, "v0.98.0") is None
    with pytest.raises(MigrationError, match=match):
        hop.migrate(source.encode())


def test_the_space_is_written_in_the_arrow_and_no_line_moves() -> None:
    migrated = _migrated(_PLATE)
    assert migrated == _PLATE.replace("-> Row", "-> Real 1")
    run = loads(migrated).run("m", data={"y": (0.0, 1.0, 2.0, 3.0)}, seed=0)
    assert isinstance(run.value, torch.Tensor)
    assert run.value.tolist() == [0.0, 1.0, 2.0, 3.0]
    normal = torch.distributions.Normal(
        torch.tensor(0.0, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
    )
    expected = normal.log_prob(torch.arange(4, dtype=torch.float64)).sum()
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(float(expected), rel=1e-12)


@pytest.mark.parametrize(
    ("bound", "space"),
    [
        ("1.0", "Real 1"),
        ("true", "Bool"),
        ("3", "Int"),
        ('"a"', "String"),
        ("weight(0.0)", "LogWeight"),
        ("for i : Fin 2. for j : Fin 4. 1.0", "Real 1"),
        ("for i : Fin 4. true", "Bool"),
    ],
)
def test_each_builtin_value_type_has_its_space(bound: str, space: str) -> None:
    source = f"{_ROW}program p : Row -> Row\n    let y = {bound}\n    return y\n"
    assert _migrated(source) == source.replace("-> Row", f"-> {space}")


def test_a_complex_table_keeps_its_plate() -> None:
    source = f"{_ROW}program p(z : Complex[Fin 4]) : Row -> Row\n    return z\n"
    assert _migrated(source) == source.replace("-> Row", "-> Complex 1")


def test_a_finite_factor_that_holds_its_value_is_kept() -> None:
    source = f"""{_ROW}
program pair(x) : Row -> Row * Row
    let y <- sample Normal(loc=0.0, scale=1.0)
    return (x, y)
"""
    assert _migrated(source) == source.replace("Row * Row", "Row * Real 1")


def test_a_set_written_in_the_arrow_is_rewritten_too() -> None:
    source = f"{_ROW}program p : Row -> FinSet 4\n    let y = 1.0\n    return y\n"
    assert _migrated(source) == source.replace("FinSet 4\n    let", "Real 1\n    let")


@pytest.mark.parametrize("codomain", ["Row", "Row * Row", "(Row * Row) * Row"])
def test_the_codomain_has_one_factor_per_returned_value(codomain: str) -> None:
    source = f"""{_ROW}program p : Row -> {codomain}
    let x = true
    let y = 3
    return (x, y)
"""
    assert _migrated(source) == source.replace(f"-> {codomain}\n", "-> Bool * Int\n")


def test_fewer_values_than_factors_leave_one_factor() -> None:
    source = f"{_ROW}program p : Row -> Row * Row\n    let x = true\n    return x\n"
    assert _migrated(source) == source.replace("Row * Row", "Bool")


def test_elements_of_another_alphabet_are_returned_at_their_own() -> None:
    source = """object Left : {a, b}
object Right : {c, d}
program copy(x) : Left -> Right
    return x
"""
    assert _migrated(source) == source.replace("-> Right", "-> Left")


def test_classes_are_returned_at_a_set_of_their_number() -> None:
    source = """program table[n : Nat](v : (Fin 3)[Fin n], w : (Fin n)[Fin 3], p : Real[Fin 3]) : n -> n * FinSet 3
    observe v : n <- Categorical(probs=p)
    return (v, w)
"""
    assert _migrated(source) == source.replace("n * FinSet 3", "FinSet 3 * n")


def test_a_set_of_another_size_was_refused_and_is_left_alone() -> None:
    source = f"object Choice : FinSet 3\n{_ROW}program echo(x) : Row -> Choice\n    return x\n"
    assert _reading(source, "v0.98.0") is not None
    assert hop.migrate(source.encode()) == source.encode()
    with pytest.raises(QiecDiagnosticError, match="Fin 4.*Choice.*Fin 3"):
        loads(source)


_OPEN = f"""{_ROW}program p : Row -> Row
    let probs <- sample Dirichlet(concentration=alpha)
    return probs
"""


def test_an_axis_only_the_data_size_is_left_open() -> None:
    migrated = _migrated(_OPEN)
    assert migrated == _OPEN.replace("-> Row", "-> Real 1")
    for size in (2, 5):
        run = loads(migrated).run("p", data={"alpha": (1.0,) * size}, seed=0)
        assert isinstance(run.value, torch.Tensor)
        assert run.value.shape == (size,)


_TUPLES = f"""{_ROW}program p : Row -> Row
    let k = for i : Fin 4. (1.0, true)
    return k
"""


def test_a_taken_name_is_refused_at_the_codomain() -> None:
    _refused(
        "object ValuesAndFlags : FinSet 2\n" + _TUPLES,
        "line 3, column 20: .*`ValuesAndFlags` already names a declaration",
    )


_DYNAMIC = f"""{_ROW}
program pick : Row -> Row
    let bias <- sample Normal(loc=0.0, scale=1.0)
    observe choice : Row <- Categorical(logits=scores)
    return choice
"""


def test_a_class_only_the_data_number_is_returned_as_its_position() -> None:
    migrated = _migrated(_DYNAMIC)
    assert migrated == _DYNAMIC.replace("-> Row", "-> Int").replace(
        "return choice", "return int(choice)"
    )
    for classes in (2, 6):
        choice = (0, classes - 1, 0, 1)
        run = loads(migrated).run(
            "pick",
            sites={"bias": 0.0},
            data={"choice": choice, "scores": (0.0,) * classes},
        )
        assert isinstance(run.value, torch.Tensor)
        assert run.value.tolist() == list(choice)


@pytest.mark.parametrize("codomain", ["Row", "Row * Row"])
def test_such_a_class_in_a_written_tuple_is_converted_there(codomain: str) -> None:
    source = _DYNAMIC.replace("-> Row", f"-> {codomain}").replace(
        "return choice", "return (bias, choice)"
    )
    assert _migrated(source) == source.replace(
        f"-> {codomain}", "-> Real 1 * Int"
    ).replace("(bias, choice)", "(bias, int(choice))")


def test_such_a_class_under_a_label_is_refused_at_the_return() -> None:
    source = _DYNAMIC.replace("-> Row", "-> Row * Row").replace(
        "return choice", "return (a: bias, b: choice)"
    )
    _refused(source, "line 6, column 5: the number of classes")


def test_a_caller_that_needs_the_class_is_refused() -> None:
    source = (
        _DYNAMIC
        + """
define caller(scores : Real[Fin 4, Fin 3], choice : (Fin 3)[Fin 4]) : (Fin 3)[Fin 4] !{random, score} =
    let result <- pick[3](scores, choice)
    return result
"""
    )
    _refused(source, r"<source>:8:0: .*Int\[Fin 4\], expected \(Fin 3\)")


_CALLEE = f"""{_ROW}object Wide : FinSet 5
program sub(a : Real) : Row -> Real 4
    let pc <- sample Dirichlet(concentration=1.0)
    return pc
program p : Row -> Row
    let q <- program sub(1.0)
    return q
"""


def test_a_draw_keeps_the_length_it_took_from_the_codomain() -> None:
    source = f"""{_ROW}program p : Row -> Row
    let x <- sample Dirichlet(concentration=1.0)
    return x
"""
    migrated = _migrated(source)
    assert migrated == source.replace("1.0)", "1.0) [over=Row]").replace(
        "-> Row", "-> Real 1"
    )
    value = loads(migrated).run("p", seed=0).value
    assert isinstance(value, torch.Tensor)
    assert value.shape == (4,)


def test_a_draw_the_program_does_not_return_keeps_its_length() -> None:
    source = f"""{_ROW}program p : Row -> Row
    let x <- sample Dirichlet(concentration=1.0)
    return sum(x)
"""
    assert _migrated(source) == source.replace("1.0)", "1.0) [over=Row]").replace(
        "-> Row", "-> Real 1"
    )


@pytest.mark.parametrize(
    ("codomain", "written"),
    [("Score", "1.0) [over=Score]"), ("Real 1", "[1.0])")],
)
def test_a_draw_at_a_space_of_single_numbers_keeps_its_one_entry(
    codomain: str, written: str
) -> None:
    source = f"""object Score : Real 1
{_ROW}program p : Row -> {codomain}
    let x <- sample Dirichlet(concentration=1.0)
    return x
"""
    assert _reading(source, "v0.98.0") is None
    with pytest.raises(QiecDiagnosticError, match="nothing fixes how many entries"):
        loads(source)
    migrated = hop.migrate(source.encode()).decode()
    assert migrated == source.replace("1.0)", written)
    value = loads(migrated).run("p", seed=0).value
    assert isinstance(value, torch.Tensor)
    assert value.shape == (1,)


def test_a_draw_of_a_program_drawn_in_place_keeps_its_length() -> None:
    assert _migrated(_CALLEE) == _CALLEE.replace(
        "=1.0)", "=[1.0, 1.0, 1.0, 1.0])"
    ).replace("-> Row", "-> Real 1")


def test_a_draw_read_at_two_lengths_is_refused_at_its_step() -> None:
    _refused(
        _CALLEE.replace("-> Row", "-> Wide"),
        "line 4, column 5: this draw takes its length",
    )


@pytest.mark.parametrize("export", ["", "export "])
@pytest.mark.parametrize("comment", ["", "#! The model.\n", "# The model.\n"])
def test_a_documented_declaration_is_read_as_its_declaration(
    export: str, comment: str
) -> None:
    source = (
        f"{comment}{export}object Row : FinSet 4\n"
        f"{comment}{export}object Flagged : Real 1 * Bool\n\n"
        f"{comment}{export}program p : Row -> Row\n"
        "    let k = for i : Fin 4. (1.0, true)\n    return k\n"
    )
    assert _migrated(source) == source.replace("-> Row", "-> Flagged")


_GENERIC = f"""{_ROW}
program same[A : Type](x : A) : Row -> Row
    return x

"""
_AT_A_DEFINITION = "define applied = same[{}](v)\nexport applied\n"
_AT_A_DRAW = """program main(v : {}) : Row -> Real 1
    let y <- program same[{}](v)
    return y

export main
"""


@pytest.mark.parametrize(
    "use",
    [
        _AT_A_DEFINITION.format("Real[Fin 3]"),
        _AT_A_DRAW.format("Real", "Real"),
        _AT_A_DRAW.format("Real[Fin 3]", "Real[Fin 3]").replace("Real 1", "Real 3"),
    ],
    ids=["definition", "draw", "array-at-a-draw"],
)
def test_a_program_over_a_type_is_rewritten_where_it_is_written(use: str) -> None:
    """Its return has a type only where the program is instantiated."""
    source = _GENERIC + use
    assert _migrated(source) == source.replace("-> Row", "-> Real 1")


def test_a_draw_s_instance_is_read_in_a_block_of_a_page() -> None:
    """The compiler reports the draw in the page, and the unit holds the block."""
    source = _GENERIC + _AT_A_DRAW.format("Real", "Real")
    unit = MigrationUnit.of((("page.md#block", source.encode()),))
    (block,) = hop.migrate_unit(unit).files
    assert block.source.decode() == source.replace("-> Row", "-> Real 1")


_AT_A_PARAMETER = _GENERIC + (
    "program outer[B : Type](z : B) : Row -> Row\n"
    "    let w <- program same[B](z)\n    return w\n\n"
)


@pytest.mark.parametrize(
    ("argument", "codomain"), [("Real", "Real 1"), ("Bool", "Bool")]
)
def test_programs_drawn_at_a_parameter_take_the_codomain_of_the_instance(
    argument: str, codomain: str
) -> None:
    """Both headers name the space of the type the outer program is given."""
    source = (
        _AT_A_PARAMETER + f"define applied = outer[{argument}](v)\nexport applied\n"
    )
    assert _migrated(source) == source.replace("-> Row", f"-> {codomain}")


def test_a_parameter_given_two_elements_is_refused() -> None:
    source = _AT_A_PARAMETER + (
        "define first = outer[Real](v)\ndefine second = outer[Bool](w)\n"
        "export first\nexport second\n"
    )
    _refused(
        source,
        r"line 6, column 1: .* of type Real where line 10 .* of type Bool where line 11",
    )


def test_two_instances_that_return_one_element_share_a_codomain() -> None:
    source = (
        _GENERIC
        + _AT_A_DRAW.format("Real", "Real")
        + "\ndefine applied = same[Real[Fin 3]](v)\nexport applied\n"
    )
    assert _migrated(source) == source.replace("-> Row", "-> Real 1")


@pytest.mark.parametrize("other", ["Bool", "Fin 4"])
def test_two_instances_no_codomain_holds_are_refused(other: str) -> None:
    """The second instance may fit the written set, and a rewrite would lose it."""
    source = (
        _GENERIC
        + "define first = same[Real](v)\n"
        + f"define second = same[{other}](w)\nexport first\nexport second\n"
    )
    _refused(
        source,
        rf"line 3, column 1: .* of type Real where line 6 .* of type {other} "
        "where line 7 does",
    )


def test_a_table_of_tuples_is_returned_at_their_product() -> None:
    source = f"""{_ROW}program p : Row -> Row
    let k = for i : Fin 4. ((1.0, true), 3)
    return k
"""
    assert _migrated(source) == source.replace(
        "program",
        "object ValuesAndFlags : Real 1 * Bool\n\n"
        "object ValuesAndFlagsAndIntegers : ValuesAndFlags * Int\n\nprogram",
    ).replace("-> Row", "-> ValuesAndFlagsAndIntegers")


def test_a_tuple_beside_another_value_is_one_factor() -> None:
    source = f"""{_ROW}object Scored : Real 1 * Int
define pair(a : Real) : Real * Int !{{}} =
    return (a, 3)
program p : Row -> Row * Row
    let k <- pair(1.0)
    let b = true
    return (k, b)
"""
    assert _migrated(source) == source.replace("Row * Row", "Scored * Bool")


def test_a_record_is_returned_at_its_declaration() -> None:
    source = f"""{_ROW}record Pair {{a : Real, b : Real}}
record Box[n : Nat] {{w : Real[Fin n]}}
define pair(a : Real) : Pair !{{}} =
    return {{a = a, b = a}}
program p(x : Real) : Row -> Row * Row
    let k <- pair(x)
    let v = [1.0, 2.0]
    let b : Box[2] = {{w = v}}
    return (k, b)
"""
    assert _migrated(source) == source.replace("Row * Row", "Pair * Box[2]")


_MODULE = f"""{_ROW}
module M
    export object In : FinSet 3
    export record P {{a : Real}}
    define mk(a : Real) : P !{{}} =
        return {{a = a}}
    export program p(x : Real) : In -> In
        let k <- mk(x)
        return k
"""

_FUNCTOR = """signature S
    object Row : FinSet 4
    family T : Type
    define f(x : Real) : T !{}
    program step(x : Real) : Row -> Row returns Real

module Impl : S
    export object Row : FinSet 4
    export family T : Type = Bool
    export define f(x : Real) : T !{} =
        return true
    export program step(x : Real) : Row -> Row
        return x

module F(A : S)
    export program run(x : Real) : A.Row -> A.Row
        let y <- program A.step(x)
        return y
    export program flag(x : Real) : A.Row -> A.Row
        let y <- A.f(x)
        return y

module App = F(Impl)
export App
"""


def test_a_program_of_a_module_names_the_modules_type() -> None:
    assert _migrated(_MODULE) == _MODULE.replace("In -> In", "In -> P")


def test_a_signature_its_module_and_a_functor_agree() -> None:
    """A functor's program names its parameter's type, not one argument's."""
    assert _migrated(_FUNCTOR) == (
        _FUNCTOR.replace(": Row -> Row", ": Row -> Real 1")
        .replace("run(x : Real) : A.Row -> A.Row", "run(x : Real) : A.Row -> Real 1")
        .replace("flag(x : Real) : A.Row -> A.Row", "flag(x : Real) : A.Row -> A.T")
    )


def test_an_object_is_declared_where_every_module_can_name_it() -> None:
    source = _FUNCTOR.replace(
        "let y <- program A.step(x)", "let y = for i : Fin 4. (x, true)"
    )
    migrated = _migrated(source)
    assert migrated.startswith("object ValuesAndFlags : Real 1 * Bool\n\nsignature S\n")
    assert "run(x : Real) : A.Row -> ValuesAndFlags\n" in migrated


def test_a_signature_in_another_file_must_agree() -> None:
    signature, rest = _FUNCTOR.split("module Impl : S")
    files = (
        ("sigs.qvr", f"export {signature}".encode()),
        ("main.qvr", f"import sigs\n\nmodule Impl : sigs.S{rest}".encode()),
    )
    text = files[1][1].replace(b"(A : S)", b"(A : sigs.S)")
    unit = MigrationUnit.of((files[0], ("main.qvr", text)))
    assert unit.at("v0.98.0").checked("main.qvr").failure is None
    with pytest.raises(FileMigrationError, match="step") as refusal:
        hop.migrate_unit(unit)
    assert refusal.value.path == "main.qvr"


def test_a_set_of_another_file_is_read_there(tmp_path: Path) -> None:
    files = (
        ("spaces.qvr", b"export object Row : FinSet 4\n"),
        (
            "main.qvr",
            _PLATE.replace(_ROW, "import spaces\n")
            .replace("Row", "spaces.Row")
            .encode(),
        ),
    )
    migrated = compose_unit_migration("v0.98.0", "HEAD")(MigrationUnit.of(files))
    assert migrated.files[0].source == files[0][1]
    assert migrated.files[1].source == files[1][1].replace(
        b"-> spaces.Row", b"-> Real 1"
    )
    for item in migrated.files:
        (tmp_path / item.path).write_bytes(item.source)
    assert load(tmp_path / "main.qvr").qiec is not None


def test_the_earlier_hop_reads_its_own_release() -> None:
    """A finite codomain does not hide a later mismatch from the earlier hop."""
    source = (
        f"object Score : Real 1\n{_PLATE}"
        "\nprogram count : Row -> Score\n    let result = 3\n    return result\n"
    )
    middle = earlier.migrate(source.encode()).decode()
    assert "program m : Row -> Row" in middle
    assert "program count : Row -> Integers" in middle
    assert _reading(middle, "v0.98.0") is None
    assert _reading(middle, None) is not None
    loads(hop.migrate(middle.encode()).decode())


def _command(path: Path) -> argparse.Namespace:
    """The arguments of ``qvr migrate`` over one path, in place."""
    return argparse.Namespace(
        check=False,
        roots=None,
        from_ref="v0.98.0",
        to_ref=["HEAD"],
        output=None,
        dry_run=False,
        paths=[str(path)],
    )


@pytest.mark.parametrize("name", ["page.md", "model.qvr.md", "model.qvr"])
def test_the_command_migrates_every_kind_of_file(tmp_path: Path, name: str) -> None:
    fence = "# Page\n\n```qvr\n{}```\n\nText.\n" if name.endswith(".md") else "{}"
    path = tmp_path / name
    path.write_text(fence.format(_PLATE))
    assert migrate_cli.main(_command(path)) == 0
    assert path.read_text() == fence.format(_PLATE.replace("-> Row", "-> Real 1"))


@pytest.mark.parametrize("name", ["page.md", "model.qvr.md", "model.qvr"])
def test_the_command_leaves_a_refused_file_as_it_was(
    tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    fence = "# Page\n\n```qvr\n{}```\n" if name.endswith(".md") else "{}"
    source = "object ValuesAndFlags : FinSet 2\n" + _TUPLES
    path = tmp_path / name
    path.write_text(fence.format(source))
    assert migrate_cli.main(_command(path)) != 0
    assert path.read_text() == fence.format(source)
    assert "`ValuesAndFlags` already names" in capsys.readouterr().err


_JUMPS = f"""{_ROW}
family Found[A : Type] : Type
    constructor Hit : A -> Found[A]
    constructor Miss : Found[A]

record Jump {{elapsed : Real, event : Int}}

"""


def test_a_record_inside_a_type_is_written_by_its_declaration() -> None:
    """The compiler knows a record type by its fields, which no arrow holds."""
    source = f"""{_JUMPS}define hit(x : Real) : Found[Found[Jump]] !{{}} =
    let jump : Jump = {{elapsed = x, event = 1}}
    return Hit(Hit(jump))
program next(x : Real) : Row -> Row
    let k <- hit(x)
    return k
"""
    assert _migrated(source) == source.replace(
        "Row -> Row", "Row -> Found[Found[Jump]]"
    )


@pytest.mark.parametrize(
    ("type_", "value"),
    [
        pytest.param("{a : Real}", "{a = x}", id="record-no-declaration-names"),
        pytest.param("Jump[Fin 2]", "[jump, jump]", id="table-of-records"),
        pytest.param("Real -> Real", "y -> y + x", id="function"),
    ],
)
def test_a_type_no_arrow_holds_is_refused_with_the_remedy(
    type_: str, value: str
) -> None:
    _refused(
        f"""{_JUMPS}define hit(x : Real) : Found[{type_}] !{{}} =
    let jump : Jump = {{elapsed = x, event = 1}}
    return Hit({value})
program next(x : Real) : Row -> Row
    let k <- hit(x)
    return k
""",
        r"line \d+, column \d+: .* which the hop cannot name: .* or declare one",
    )


def test_a_type_a_family_is_defined_as_is_refused_with_the_families() -> None:
    """The compiler keeps no name of such a family, and the author can."""
    _refused(
        """object Row : FinSet 1

family Moments[N : Nat] : Type = {mean : Real[Fin N], scale : Real}

family Mask[N : Nat] : Type = {kept : Bool[Fin N]}

signature Held
    family Item : Type

program prior[N : Nat](mean : Real[Fin N]) : Row -> Row
    let deviation <- sample Normal(loc=0.0, scale=1.0)
    let moments : Moments[N] = {mean = mean, scale = deviation}
    return moments
""",
        r"line 10, column \d+: .* write the codomain as the type's name at its "
        r"arguments, a `record` or a `family` defined as it \(this file defines "
        r"`Moments`, `Mask`\), or declare one",
    )
