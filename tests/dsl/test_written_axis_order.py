"""The written order of a tensor type's axes is its layout, under functors too.

A functor body is checked once with its parameters' families abstract and
run at each application with the families realized. Every decision the
elaborator makes from an axis's type (the layout, inference of a callee's
extents, which axis an index selects) must therefore be the same at every
realization, whatever the families are called. These tests pin that: the
#666 reproducer on every entry point, the verdict, types and values under
every renaming of the families, equal and named realizations, nested and
sealed modules, and the refusals that keep a decision from depending on the
realization.
"""

from __future__ import annotations

import itertools
import shutil
from pathlib import Path

import pytest
import torch

from quivers._values import HeldValue
from quivers.cli import main
from quivers.dsl import check_flat_program, load, loads
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.packages.workspace import Workspace
from quivers.qiec import render_static
from quivers.transpile.axis_layout import index_map

FIXTURES = (
    Path(__file__).resolve().parents[1] / "fixtures" / "axes" / "functor_axis_order"
)
TOLERANCE = 1e-12
POOL = ("Rows", "Cols", "Alpha", "Beta", "Zeta", "Aardvark")
"""Family names whose alphabetical order disagrees with the declared order in
some assignment and agrees in another."""

FIRST_COLUMN = """define first_column[d : Nat, k : Nat](m : Real[Fin d, Fin k]) : Real[Fin d] !{} =
    return for i : Fin d. m[i, 0]
"""


def _close(actual: HeldValue, expected: list[float] | list[list[float]]) -> None:
    assert isinstance(actual, torch.Tensor)
    torch.testing.assert_close(
        actual.to(torch.float64),
        torch.tensor(expected, dtype=torch.float64),
        rtol=0.0,
        atol=TOLERANCE,
    )


def _reader(rows: str, cols: str, realization: str) -> str:
    """The #666 reproducer with the families named and realized as given."""
    return (
        FIRST_COLUMN
        + f"""
signature Shape
    family {rows} : FinSet
    family {cols} : FinSet

module Reader(S : Shape)
    export define apply(m : Real[S.{rows}, S.{cols}]) : Real[S.{rows}] !{{}} =
        first_column(m)

{realization}

module F = Reader(Small)
"""
    )


def _small(rows: str, cols: str) -> str:
    return (
        "module Small : Shape\n"
        f"    export family {rows} : Type = Fin 3\n"
        f"    export family {cols} : Type = Fin 2\n"
    )


def _named(rows: str, cols: str) -> str:
    return (
        "object Ar : {a0, a1, a2}\n"
        "object Bc : {b0, b1}\n\n"
        "module Small : Shape\n"
        f"    export family {rows} : Type = Ar\n"
        f"    export family {cols} : Type = Bc\n"
    )


ARGUMENT = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]


def _run_reader(source: str, result: str) -> HeldValue:
    program = loads(
        source + f"\ndefine run() : {result} !{{}} =\n    F.apply({ARGUMENT!r})\n"
    )
    return program.run("run").value


# ---------------------------------------------------------------------------
# 6.1 the reproducer on every entry point
# ---------------------------------------------------------------------------


def test_the_reproducer_loads_from_its_file() -> None:
    program = load(FIXTURES / "single.qvr")
    _close(program.run("run").value, [1.0, 3.0, 5.0])


def test_the_reproducer_loads_from_its_text() -> None:
    program = loads((FIXTURES / "single.qvr").read_text())
    _close(program.run("run").value, [1.0, 3.0, 5.0])


def test_the_reproducer_passes_qvr_test(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["test", str(FIXTURES / "single.qvr"), "--no-cache"]) == 0
    assert "1 passed (0 cached)" in capsys.readouterr().out


def test_the_instance_computation_runs_on_its_realized_layout() -> None:
    program = load(FIXTURES / "single.qvr")
    assert program.qiec is not None
    (name,) = [
        item.name
        for item in program.qiec.computations
        if item.name.endswith("Reader(single.Small):apply")
    ]
    argument = torch.tensor(ARGUMENT, dtype=torch.float64)
    _close(program.run(name, argument).value, [1.0, 3.0, 5.0])


@pytest.mark.xfail(
    strict=True,
    reason="the tensor compiler cannot lift a tabulated axis through a gather at "
    "a literal position, as in `for i : Fin d. m[i, 0]`, with or without a functor",
)
def test_the_instance_computation_compiles_to_a_tensor_function() -> None:
    program = load(FIXTURES / "single.qvr")
    assert program.qiec is not None
    (name,) = [
        item.name
        for item in program.qiec.computations
        if item.name.endswith("Reader(single.Small):apply")
    ]
    apply = program.compile_tensor(name)
    argument = torch.tensor(ARGUMENT, dtype=torch.float64)
    _close(apply(argument), [1.0, 3.0, 5.0])


@pytest.fixture
def workspaces(tmp_path: Path) -> Path:
    for name in ("lib", "app"):
        shutil.copytree(FIXTURES / name, tmp_path / name)
    return tmp_path


def test_a_consumer_locks_a_package_whose_functor_reads_two_abstract_axes(
    workspaces: Path,
) -> None:
    Workspace(workspaces / "lib").lock()
    locked = Workspace(workspaces / "app").lock()
    assert any(package.name == "lib" for package in locked.packages)


def test_the_package_module_builds(workspaces: Path) -> None:
    workspace = Workspace(workspaces / "lib")
    workspace.lock()
    built = workspace.build_module("lib", workspace.resolve())
    assert built.qiec is not None


# ---------------------------------------------------------------------------
# 6.2.1 renaming invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("rows", "cols"), list(itertools.permutations(POOL, 2)))
def test_renaming_the_families_changes_no_verdict_type_or_value(
    rows: str, cols: str
) -> None:
    fin = loads(_reader(rows, cols, _small(rows, cols)))
    assert fin.qiec is not None
    apply = next(item for item in fin.qiec.computations if item.name.endswith("apply"))
    assert render_static(apply.type.result) == "Real[Fin 3]"
    assert [render_static(p.type) for p in apply.parameters] == ["Real[Fin 3, Fin 2]"]
    _close(
        _run_reader(_reader(rows, cols, _small(rows, cols)), "Real[Fin 3]"),
        [1.0, 3.0, 5.0],
    )
    named = _run_reader(_reader(rows, cols, _named(rows, cols)), "Real[Ar]")
    _close(named, [1.0, 3.0, 5.0])


# ---------------------------------------------------------------------------
# 6.2.2 equal extents and selection by type
# ---------------------------------------------------------------------------


def _sums(rows: str, cols: str, indices: str, realization: str) -> str:
    return f"""signature Shape
    family {rows} : FinSet
    family {cols} : FinSet

module Sums(S : Shape)
    export define col_sums(m : Real[S.{rows}, S.{cols}]) : Real[S.{cols}] !{{}} =
        return for c : S.{cols}. sum over r : S.{rows}. m[{indices}]
{realization}"""


SQUARE = """
module Square : Shape
    export family {rows} : Type = Fin 2
    export family {cols} : Type = Fin 2

module F = Sums(Square)

define run() : Real[Fin 2] !{{}} =
    F.col_sums([[1.0, 2.0], [3.0, 4.0]])
"""

NAMED_SQUARE = """
object Ar : {{a0, a1}}
object Bc : {{b0, b1}}

module Named : Shape
    export family {rows} : Type = Ar
    export family {cols} : Type = Bc

module F = Sums(Named)

define run() : Real[Bc] !{{}} =
    F.col_sums([[1.0, 2.0], [3.0, 4.0]])
"""


@pytest.mark.parametrize("instance", [SQUARE, NAMED_SQUARE])
@pytest.mark.parametrize(("rows", "cols"), [("Rows", "Cols"), ("Alpha", "Beta")])
def test_selection_in_written_order_sums_columns_at_every_realization(
    instance: str, rows: str, cols: str
) -> None:
    program = loads(_sums(rows, cols, "r, c", instance.format(rows=rows, cols=cols)))
    _close(program.run("run").value, [4.0, 6.0])


@pytest.mark.parametrize("instance", ["", SQUARE, NAMED_SQUARE])
def test_selection_that_passes_a_family_not_apart_is_refused_at_the_functor(
    instance: str,
) -> None:
    source = _sums("Rows", "Cols", "c, r", instance.format(rows="Rows", cols="Cols"))
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    assert caught.value.code == "qiec-axis"
    assert caught.value.message == (
        "the index selects the axis S.Cols of this tensor's axes [S.Rows, S.Cols] "
        "after passing S.Rows, which may be the same type once modules are supplied "
        "for a functor's parameters, and would then be selected instead; write the "
        "indices in the order of the tensor's axes"
    )
    assert ":7:" in str(caught.value)


def test_qvr_test_refuses_the_selection_that_depends_on_the_realization(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["test", str(FIXTURES / "column_sums.qvr"), "--no-cache"]) != 0
    captured = capsys.readouterr()
    assert "after passing" in captured.out + captured.err


def test_a_body_that_needs_two_families_equal_is_refused() -> None:
    source = (
        "define diagonal[n : Nat](m : Real[Fin n, Fin n]) : Real[Fin n] !{} =\n"
        "    return for i : Fin n. m[i, i]\n\n"
        "signature Shape\n    family Rows : FinSet\n    family Cols : FinSet\n\n"
        "module Diag(S : Shape)\n"
        "    export define apply(m : Real[S.Rows, S.Cols]) : Real[S.Rows] !{} =\n"
        "        diagonal(m)\n"
    )
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(source)
    assert (
        "call to 'diagonal' argument 0: expected Real[S.Rows, S.Rows], got "
        "Real[S.Rows, S.Cols]"
    ) in str(refused.value)
    loads(source.replace("Real[S.Rows, S.Cols]", "Real[S.Rows, S.Rows]"))


# ---------------------------------------------------------------------------
# 6.2.3 three axes, the transformers key shape
# ---------------------------------------------------------------------------


def _middle(banks: str, width: str, key: str) -> str:
    entries = [
        [
            [float(2 * j + 1) if b == 0 and k == 0 else 0.0 for k in range(3)]
            for j in range(4)
        ]
        for b in range(2)
    ]
    return f"""define middle[g : Nat, d : Nat, k : Nat](x : Real[Fin g, Fin d, Fin k]) : Real[Fin d] !{{}} =
    return for j : Fin d. x[0, j, 0]

signature Shape
    family {banks} : FinSet
    family {width} : FinSet
    family {key} : FinSet

module Reader(S : Shape)
    export define apply(x : Real[S.{banks}, S.{width}, S.{key}]) : Real[S.{width}] !{{}} =
        middle(x)

module Small : Shape
    export family {banks} : Type = Fin 2
    export family {width} : Type = Fin 4
    export family {key} : Type = Fin 3

module F = Reader(Small)

define run() : Real[Fin 4] !{{}} =
    F.apply({entries!r})
"""


@pytest.mark.parametrize(
    "names", list(itertools.permutations(("Banks", "Width", "Key")))
)
def test_three_abstract_axes_keep_their_written_order(names: tuple[str, ...]) -> None:
    program = loads(_middle(*names))
    _close(program.run("run").value, [1.0, 3.0, 5.0, 7.0])


def test_a_call_whose_axes_really_mismatch_is_refused_with_the_written_order() -> None:
    source = _reader("Rows", "Cols", _small("Rows", "Cols")).replace(
        "apply(m : Real[S.Rows, S.Cols]) : Real[S.Rows]",
        "apply(m : Real[S.Rows, S.Cols]) : Real[S.Cols]",
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    assert "Real[S.Rows, S.Cols]" in str(caught.value)


def test_returning_the_argument_with_its_axes_exchanged_is_refused_at_the_functor() -> (
    None
):
    source = (
        "signature Shape\n    family Rows : FinSet\n    family Cols : FinSet\n\n"
        "module Swap(S : Shape)\n"
        "    export define same(m : Real[S.Rows, S.Cols]) : Real[S.Cols, S.Rows] !{} =\n"
        "        return m\n"
    )
    with pytest.raises(QiecDiagnosticError, match="write the transpose"):
        loads(source)
    written = source.replace("return m", "return for c : S.Cols, r : S.Rows. m[r, c]")
    loads(written)


# ---------------------------------------------------------------------------
# 6.2.4 record form
# ---------------------------------------------------------------------------


RECORD = (
    "define first_field[d : Nat, k : Nat](p : {m : Real[Fin d, Fin k]}) : Real[Fin d] !{} =\n"
    "    return for i : Fin d. p.m[i, 0]\n\n"
    "signature Shape\n    family Rows : FinSet\n    family Cols : FinSet\n\n"
    "module Reader(S : Shape)\n"
    "    export define apply(p : {m : Real[S.Rows, S.Cols]}) : Real[S.Rows] !{} =\n"
    "        first_field(p)\n\n"
    + _small("Rows", "Cols")
    + "\nmodule F = Reader(Small)\n\n"
    "define run() : Real[Fin 3] !{} =\n"
    f"    F.apply({{m = {ARGUMENT!r}}})\n"
)


def test_a_record_field_keeps_its_written_axis_order(tmp_path: Path) -> None:
    _close(loads(RECORD).run("run").value, [1.0, 3.0, 5.0])
    path = tmp_path / "record.qvr"
    path.write_text(RECORD)
    _close(load(path).run("run").value, [1.0, 3.0, 5.0])


# ---------------------------------------------------------------------------
# 6.2.5 nested functors, 6.2.6 sealed modules
# ---------------------------------------------------------------------------


NESTED = (
    FIRST_COLUMN
    + "\nsignature Shape\n    family Rows : FinSet\n    family Cols : FinSet\n\n"
    "module Reader(S : Shape)\n"
    "    export define apply(m : Real[S.Rows, S.Cols]) : Real[S.Rows] !{} =\n"
    "        first_column(m)\n\n"
    "module Outer(T : Shape)\n"
    "    module R = Reader(T)\n"
    "    export define twice(m : Real[T.Rows, T.Cols]) : Real[T.Rows] !{} =\n"
    "        let once <- R.apply(m)\n"
    "        return for r : T.Rows. once[r] * 2.0\n\n"
    "{realization}\n"
    "module O = Outer(Small)\n\n"
    "define run() : {result} !{{}} =\n"
    f"    O.twice({ARGUMENT!r})\n"
)


@pytest.mark.parametrize(
    ("realization", "result"),
    [(_small("Rows", "Cols"), "Real[Fin 3]"), (_named("Rows", "Cols"), "Real[Ar]")],
)
def test_a_functor_applied_inside_a_functor_keeps_the_written_order(
    realization: str, result: str
) -> None:
    source = NESTED.replace("{realization}", realization).replace("{result}", result)
    source = source.replace("{{}}", "{}")
    _close(loads(source).run("run").value, [2.0, 6.0, 10.0])


SEALED = (
    FIRST_COLUMN
    + "\nsignature Shape\n    family Rows : FinSet\n    family Cols : FinSet\n\n"
    + _small("Rows", "Cols")
    + "\nmodule Sm = Small :> Shape\n\n"
    "define column() : Real[Sm.Rows] !{} =\n"
    "    let m = for r : Sm.Rows, c : Sm.Cols. 1.0\n"
    "    first_column(m)\n"
)


def test_client_code_of_a_sealed_module_reads_its_axes_in_written_order() -> None:
    program = loads(SEALED)
    assert program.qiec is not None
    column = next(item for item in program.qiec.computations if item.name == "column")
    assert render_static(column.type.result) == "Real[Fin 3]"
    _close(program.run("column").value, [1.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# 6.2.8 closed axes against an abstract one
# ---------------------------------------------------------------------------


def test_a_closed_and_an_abstract_axis_are_not_apart() -> None:
    source = (
        "record World {linguist : Bool, knows : Bool}\n\n"
        "signature Shape\n    family Rows : FinSet\n\n"
        "module Pick(S : Shape)\n"
        "    export define pick(t : Real[World, S.Rows]) : Real[World] !{} =\n"
        "        return for w : World. sum over r : S.Rows. t[r, w]\n"
    )
    with pytest.raises(QiecDiagnosticError, match="after passing World"):
        loads(source)
    loads(source.replace("t[r, w]", "t[w, r]"))
    with pytest.raises(QiecDiagnosticError, match="write the transpose"):
        loads(
            source.replace(
                "pick(t : Real[World, S.Rows]) : Real[World] !{} =\n"
                "        return for w : World. sum over r : S.Rows. t[r, w]",
                "pick(t : Real[World, S.Rows]) : Real[S.Rows, World] !{} =\n"
                "        return t",
            )
        )


def test_an_int_may_not_pass_an_abstract_axis() -> None:
    source = (
        "signature Shape\n    family Rows : FinSet\n\n"
        "module Pick(S : Shape)\n"
        "    export define pick(t : Real[S.Rows, Fin 3]) : Real[S.Rows] !{} =\n"
        "        return for r : S.Rows. t[r, 2]\n\n"
        "    export define bad(t : Real[S.Rows, Fin 3]) : Real !{} =\n"
        "        return sum over r : S.Rows. t[2]\n"
    )
    with pytest.raises(QiecDiagnosticError, match="an Int selects a positional axis"):
        loads(source)


# ---------------------------------------------------------------------------
# no functor: typing does not depend on spelling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("item", ["Item", "Zitem"])
def test_a_dimension_generic_call_reads_the_first_written_axis(item: str) -> None:
    source = (
        FIRST_COLUMN
        + f"\nindex Subject = Ann | Bo | Cy\nindex {item} = Easy | Hard\n\n"
        f"define pick(m : Real[Subject, {item}]) : Real[Subject] !{{}} =\n"
        "    first_column(m)\n"
    )
    program = loads(source)
    assert program.qiec is not None
    pick = next(item_ for item_ in program.qiec.computations if item_.name == "pick")
    assert render_static(pick.type.result) == "Real[Subject]"
    table = {
        "dims": ["Subject", item],
        "coords": {"Subject": ["Ann", "Bo", "Cy"], item: ["Easy", "Hard"]},
        "data": [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]],
    }
    _close(program.run("pick", table).value, [0.0, 2.0, 4.0])
    with pytest.raises(QiecDiagnosticError, match="incompatible static types"):
        loads(source.replace("Real[Subject] !{}", f"Real[{item}] !{{}}"))


# ---------------------------------------------------------------------------
# 6.2.9 the substitution property over a table of bodies and realizations
# ---------------------------------------------------------------------------


BODIES = {
    "selection": (
        "export define body(m : Real[S.Rows, S.Cols]) : Real[S.Cols] !{} =\n"
        "        return for c : S.Cols. sum over r : S.Rows. m[r, c]",
        "Real[{C}]",
    ),
    "tabulation": (
        "export define body(m : Real[S.Rows, S.Cols]) : Real[S.Rows, S.Cols] !{} =\n"
        "        return for r : S.Rows, c : S.Cols. m[r, c] * 2.0",
        "Real[{R}, {C}]",
    ),
    "reduction": (
        "export define body(m : Real[S.Rows, S.Cols]) : Real[S.Rows] !{} =\n"
        "        return for r : S.Rows. max over c : S.Cols. m[r, c]",
        "Real[{R}]",
    ),
    "generic call": (
        "export define body(m : Real[S.Rows, S.Cols]) : Real[S.Rows] !{} =\n"
        "        first_column(m)",
        "Real[{R}]",
    ),
}
"""Each body, and its result type with the families written {R} and {C}."""

REALIZATIONS = {
    "Fin of distinct extents": ("Fin 3", "Fin 2", "", (3, 2)),
    "Fin of equal extents": ("Fin 2", "Fin 2", "", (2, 2)),
    "named, spelling in declared order": (
        "Ar",
        "Bc",
        "object Ar : {a0, a1, a2}\nobject Bc : {b0, b1}\n",
        (3, 2),
    ),
    "named, spelling against declared order": (
        "Zr",
        "Ac",
        "object Zr : {z0, z1, z2}\nobject Ac : {c0, c1}\n",
        (3, 2),
    ),
}
"""Each realization of Rows and Cols, the objects it declares, and its extents."""


def _instance(body: str, rows: str, cols: str, objects: str, sealed: bool) -> str:
    argument = "Sm" if sealed else "Small"
    seal = "\nmodule Sm = Small :> Shape\n" if sealed else ""
    return (
        FIRST_COLUMN
        + "\n"
        + objects
        + "\nsignature Shape\n    family Rows : FinSet\n    family Cols : FinSet\n\n"
        "module Body(S : Shape)\n"
        f"    {body}\n\n"
        "module Small : Shape\n"
        f"    export family Rows : Type = {rows}\n"
        f"    export family Cols : Type = {cols}\n"
        f"{seal}\n"
        f"module F = Body({argument})\n"
    )


def _computation_type(program_text: str, suffix: str) -> str:
    checked = check_flat_program(
        interpret_source(program_text), module_name="main", file_path="<source>"
    )
    assert checked.runtime is not None
    (found,) = [
        item for item in checked.runtime.computations if item.name.endswith(suffix)
    ]
    return render_static(found.type.result)


@pytest.mark.parametrize("body", list(BODIES))
def test_generic_acceptance_carries_to_every_realization_with_the_realized_type(
    body: str,
) -> None:
    text, pattern = BODIES[body]
    values: dict[str, list[float]] = {}
    for name, (rows, cols, objects, (n, m)) in REALIZATIONS.items():
        source = _instance(text, rows, cols, objects, sealed=False)
        assert _computation_type(source, "):body") == pattern.format(R=rows, C=cols), (
            name
        )
        entries = [[float(m * i + j + 1) for j in range(m)] for i in range(n)]
        result = (
            "Real["
            + ", ".join(
                {
                    "Real[{R}]": [rows],
                    "Real[{C}]": [cols],
                    "Real[{R}, {C}]": [rows, cols],
                }[pattern]
            )
            + "]"
        )
        program = loads(
            source + f"\ndefine run() : {result} !{{}} =\n    F.body({entries!r})\n"
        )
        value = program.run("run").value
        assert isinstance(value, torch.Tensor)
        values[name] = value.flatten().tolist()
    # realizations of one extent related by the bijection of positions give
    # equal values, whatever the families are realized by and spelled
    shaped = [values[name] for name in REALIZATIONS if REALIZATIONS[name][3] == (3, 2)]
    assert all(entry == shaped[0] for entry in shaped)


@pytest.mark.parametrize("body", list(BODIES))
def test_a_sealed_argument_realizes_the_body_at_its_hidden_families(body: str) -> None:
    text, pattern = BODIES[body]
    source = _instance(text, "Fin 3", "Fin 2", "", sealed=True)
    assert _computation_type(source, "):body") == pattern.format(R="Fin 3", C="Fin 2")


# ---------------------------------------------------------------------------
# 6.2.10 the data boundary
# ---------------------------------------------------------------------------


BOUNDARY = """index Subject = Ann | Bo | Cy
index Item = Easy | Hard

define first(y : Real[Subject, Item]) : Real[Item] !{} =
    return y[Ann]
"""


@pytest.mark.parametrize("item_major", [False, True])
def test_labeled_data_is_laid_out_in_the_written_order(item_major: bool) -> None:
    program = loads(BOUNDARY)
    entries = [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
    coords = {"Subject": ["Ann", "Bo", "Cy"], "Item": ["Easy", "Hard"]}
    table = (
        {
            "dims": ["Item", "Subject"],
            "coords": coords,
            "data": [list(c) for c in zip(*entries)],
        }
        if item_major
        else {"dims": ["Subject", "Item"], "coords": coords, "data": entries}
    )
    _close(program.run("first", table).value, [0.0, 1.0])


def test_the_index_map_lists_axes_in_the_written_order() -> None:
    program = loads(BOUNDARY)
    assert program.qiec is not None
    mapped = index_map(program.qiec)
    (parameter,) = [item for item in mapped.parameters if item.entry == "first"]
    assert [axis.name for axis in parameter.axes] == ["Subject", "Item"]
    assert parameter.axes[0].coordinates == ("Ann", "Bo", "Cy")


# ---------------------------------------------------------------------------
# 6.2.11 an attention record over four abstract families
# ---------------------------------------------------------------------------


ATTENTION = [[1.0, 12.0, 23.0], [2.0, 14.0, 26.0]]


def test_an_attention_record_reaches_a_generic_computation_on_every_entry_point(
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = FIXTURES / "attention.qvr"
    _close(load(path).run("run").value, ATTENTION)
    _close(loads(path.read_text()).run("run").value, ATTENTION)
    assert main(["test", str(path), "--no-cache"]) == 0
    assert "1 passed (0 cached)" in capsys.readouterr().out


PRODUCT_BODY = (
    "export define body(m : Real[S.Rows * S.Cols]) : Real[S.Rows, S.Cols] !{} =\n"
    "        return unflatten(m)"
)


def test_a_body_over_a_product_of_families_holds_at_named_realizations() -> None:
    source = _instance(
        PRODUCT_BODY,
        "Ar",
        "Bc",
        "object Ar : {a0, a1, a2}\nobject Bc : {b0, b1}\n",
        False,
    )
    assert _computation_type(source, "):body") == "Real[Ar, Bc]"


def test_a_body_over_a_product_of_families_holds_at_fin_realizations() -> None:
    source = _instance(PRODUCT_BODY, "Fin 3", "Fin 2", "", False)
    assert _computation_type(source, "):body") == "Real[Fin 3, Fin 2]"
