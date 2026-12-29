"""The 0.98.0 hop writes each tensor type and tabulation in v0.97.0's layout."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import (
    Feature,
    IdentityProbe,
    RewriteExample,
    migrate_unit_with,
)
from quivers.cli.migrations._unit import (
    FileContext,
    MigrationUnit,
    UnitMigration,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.written_axis_order import (
    FEATURE,
    _alphabets,
)
from quivers.dsl import Compiler, loads, parse
from quivers.dsl.modules.errors import ModuleError
from quivers.qiec import run_named
from quivers.qiec.entries import invoke_entry

_SHAPE = """\
signature Shape
    family Rows : Type

index Item = Easy | Hard

module Spread(S : Shape)
    export define widen(m : Real[S.Rows, Item]) : Real[S.Rows, Item] !{} =
        return m
"""


def _run(
    path: Path, text: bytes, features: tuple[Feature, ...] = hop.FEATURES
) -> UnitMigration:
    path.write_bytes(text)
    return migrate_unit_with(
        features,
        MigrationUnit.of(((str(path), text),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )


def _migrate(
    path: Path, text: bytes, features: tuple[Feature, ...] = hop.FEATURES
) -> bytes:
    return _run(path, text, features).files[0].source


@pytest.mark.parametrize(
    "example", FEATURE.rewrites, ids=[item.name for item in FEATURE.rewrites]
)
def test_a_site_is_written_in_the_released_layout(
    tmp_path: Path, example: RewriteExample
) -> None:
    migrated = _migrate(tmp_path / "site.qvr", example.source)
    assert migrated == example.expected
    assert _migrate(tmp_path / "again.qvr", migrated) == migrated


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_site_in_the_released_layout_is_unchanged(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    assert _migrate(tmp_path / "probe.qvr", probe.source) == probe.source


def test_without_the_row_the_site_keeps_its_written_order(tmp_path: Path) -> None:
    """The row, and nothing else in the hop, moves the axes."""
    (example, *_) = FEATURE.rewrites
    others = tuple(item for item in hop.FEATURES if item.name != FEATURE.name)
    assert _migrate(tmp_path / "site.qvr", example.source, others) == example.source


def test_an_instance_laid_out_otherwise_than_written_is_refused(tmp_path: Path) -> None:
    text = _SHAPE + (
        "\nmodule Pair : Shape\n"
        "    export family Rows : Type = Fin 2\n\n"
        "module P = Spread(Pair)\n"
    )
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "mixed.qvr", text.encode())
    message = str(caught.value)
    assert (
        "line 7, column 29: an axis of this site is over an abstract family" in message
    )
    assert "an instance laid the site out in the order (1, 0)" in message


def test_a_site_no_instance_reads_is_noted(tmp_path: Path) -> None:
    result = _run(tmp_path / "open.qvr", _SHAPE.encode())
    assert (
        result.files[0].source
        == _SHAPE.replace("Rows : Type", "Rows : FinSet").encode()
    )
    lines = sorted((note.line, note.column) for note in result.notes)
    assert lines == [(7, 29), (7, 51)]
    assert all(
        "no instance in the unit reads it; the written order is kept" in note.message
        for note in result.notes
    )


def test_a_tabulation_whose_body_axis_led_is_refused(tmp_path: Path) -> None:
    text = (
        "index Item = Easy | Hard\n\n"
        "define repeat(w : Real[Item]) : Real[Fin 2, Item] !{} =\n"
        "    return for i : Fin 2. w\n"
    )
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "led.qvr", text.encode())
    message = str(caught.value)
    assert "line 4, column 12: at v0.97.0 this tabulation laid its value out" in message
    assert "putting an axis of its body before a binder's" in message


_PAGE = Path(__file__).resolve().parents[2] / "docs/reference/qvr/finite-axes.md"
_FENCE = re.compile(r"^```qvr[^\n]*\n(.*?)^```", re.M | re.S)
_DEFINED = re.compile(r"^(?:export )?define (\w+)", re.M)
_D = torch.float64
_SCORES = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=_D)

_ELEMENTS = ("weights", "table")
_SELECTIONS = ("predict", "hardest", "bo")
_REDUCTIONS = ("normalize", "marginal")

_RELEASED_VALUES = (
    (_ELEMENTS, "weights", (), [0.13999999999999999, 0.06, 0.5599999999999999, 0.24]),
    (_ELEMENTS, "table", (), [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
    (
        _SELECTIONS,
        "predict",
        (
            torch.tensor([0.5, -1.0, 2.0], dtype=_D),
            torch.tensor([0.25, -0.75], dtype=_D),
        ),
        [[0.25, -1.25, 1.75], [1.25, -0.25, 2.75]],
    ),
    (_SELECTIONS, "hardest", (_SCORES,), [4.0, 5.0, 6.0]),
    (_SELECTIONS, "bo", (_SCORES,), 2.0),
    (
        _REDUCTIONS,
        "marginal",
        (torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], dtype=_D),),
        [1.0, 2.6],
    ),
)
"""Computations of the finite-axes page, each with the names its block defines, which
name the block wherever the page has it, its arguments in the layout v0.97.0
gave them, and the value v0.97.0 computed (recorded with the released package)."""


def _page_block(defined: tuple[str, ...]) -> str:
    """The one block of the page that defines exactly these computations."""
    (block,) = (
        text
        for text in _FENCE.findall(_PAGE.read_text(encoding="utf-8"))
        if tuple(_DEFINED.findall(text)) == defined
    )
    return block


@pytest.mark.parametrize(
    ("defined", "name", "arguments", "released"),
    _RELEASED_VALUES,
    ids=[name for _, name, _, _ in _RELEASED_VALUES],
)
def test_a_migrated_page_block_computes_the_released_values(
    tmp_path: Path,
    defined: tuple[str, ...],
    name: str,
    arguments: tuple[torch.Tensor, ...],
    released: float | list[float] | list[list[float]],
) -> None:
    migrated = _migrate(tmp_path / "block.qvr", _page_block(defined).encode())
    module = Compiler(parse(migrated.decode("utf-8"))).qiec_module
    assert module is not None
    value = run_named(module, name, arguments).value
    assert isinstance(value, torch.Tensor)
    assert torch.equal(value, torch.tensor(released, dtype=_D))


_RELATION = """object Sigma : {a, b}
object Alpha : {p, q, r}

relation pair [algebra=markov]
    input Sigma
    output Alpha
    state s
    initial s [weight=1.0]
    for x BINDS Sigma, y BINDS Alpha
        arc s -> s [labels=(x, y), weight=EMIT]
    final s [weight=1.0]

relation steps [algebra=markov]
    input Sigma
    output Sigma
    state s
    initial s [weight=1.0]
    for k BINDS 0..2, x BINDS Sigma
        arc s -> s [labels=(x, x), weight=KEEP]
        arc s -> s [labels=(x, x), weight=KEEP]
    for x BINDS Sigma, z BINDS Sigma
        arc s -> s [labels=(x, z), weight=swap[x, z]]
    final s [weight=1.0]
"""
"""Two relations at v0.97.0 (``BINDS`` is ``in``) or at the target (``:``):
``emit`` over two objects, ``keep`` over a range and an object and written
twice, and ``swap`` over one object twice, which keeps its written order."""

_RELEASED_WEIGHTS = """
export define one(x : String, y : String) : Real !{} =
    let lim <- S.limits()
    let w : pair.Weights = {emit = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]}
    pair.weight(pair.tape0(x), pair.tape1(y), w, lim)
"""
"""A computation that reads ``emit`` as v0.97.0 laid it out, over
``Real[Alpha, Sigma]``."""


def _relation(binds: str, emit: str, keep: str) -> bytes:
    return (
        _RELATION.replace("BINDS", binds).replace("EMIT", emit).replace("KEEP", keep)
    ).encode()


def test_a_relation_weight_is_written_in_the_released_layout(tmp_path: Path) -> None:
    released = _relation("in", "emit[x, y]", "keep[k, x]")
    expected = _relation(":", "emit[y, x]", "keep[x, k]")
    assert _migrate(tmp_path / "weights.qvr", released) == expected


_NUMBERED = """object Symbols : FinSet 2

relation counts [algebra=markov, states=2]
    input Symbols
    initial 0 [weight=1.0]
    for i BINDS 0..2, j BINDS 0..3
        arc 0 -> 1 [labels=(i), weight=pair[j, i]]
    final 1 [weight=1.0]
"""
"""A relation over a numbered alphabet, whose tapes are no enumerated object."""


def test_a_relation_over_a_numbered_alphabet_reads_its_weight_axes(
    tmp_path: Path,
) -> None:
    """Positional axes kept their written order, so the weight is unchanged."""
    released = _NUMBERED.replace("BINDS", "in").encode()
    assert _migrate(tmp_path / "numbered.qvr", released) == (
        _NUMBERED.replace("BINDS", ":").encode()
    )


def test_without_the_row_a_relation_weight_keeps_its_written_order(
    tmp_path: Path,
) -> None:
    others = tuple(item for item in hop.FEATURES if item.name != FEATURE.name)
    released = _relation("in", "emit[x, y]", "keep[k, x]")
    assert _migrate(tmp_path / "weights.qvr", released, others) == _relation(
        ":", "emit[x, y]", "keep[k, x]"
    )


def test_a_relation_weight_in_the_released_layout_is_unchanged(tmp_path: Path) -> None:
    released = _relation("in", "emit[y, x]", "keep[x, k]")
    assert _migrate(tmp_path / "weights.qvr", released) == _relation(
        ":", "emit[y, x]", "keep[x, k]"
    )


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    (("a", "p", 0.1), ("a", "r", 0.5), ("b", "q", 0.4), ("b", "r", 0.6)),
)
def test_a_migrated_relation_reads_its_released_weights(
    tmp_path: Path, x: str, y: str, expected: float
) -> None:
    released = (
        b"import std.strings as S\n\n"
        + _relation("in", "emit[x, y]", "keep[k, x]")
        + _RELEASED_WEIGHTS.encode()
    )
    migrated = _migrate(tmp_path / "weights.qvr", released)
    module = loads(migrated.decode("utf-8")).qiec
    assert module is not None
    value = invoke_entry(module, "one", (x, y)).value
    assert isinstance(value, torch.Tensor)
    assert value.item() == pytest.approx(expected, rel=1e-12)


_ALPHABET = """\
signature Model
    alphabet Component
    define rest() : Real[Component] !{}

module Path(M : Model)
    export define table[m : Nat](times : Real[Fin m]) : Real[Fin m, M.Component] !{} =
        let start <- M.rest()
        return for i : Fin m, k : M.Component. times[i] + start[k]
"""
_INSTANCE = """
object Part : {neural, venous}

module Linear : Model
    export object Component : Part
    export define rest() : Real[Component] !{} =
        return [10.0, 20.0]

module P = Path(Linear)

export define main(times : Real[Fin 3]) : Real[Fin 3, Part] !{} =
    let value <- P.table[3](times)
    return value
"""
_ALPHABET_LED = _ALPHABET.replace(
    "Real[Fin m, M.Component]", "Real[M.Component, Fin m]"
).replace("for i : Fin m, k : M.Component.", "for k : M.Component, i : Fin m.")


def test_an_alphabet_s_axis_is_written_first_as_every_instance_laid_it_out(
    tmp_path: Path,
) -> None:
    """The migrated program returns the tensor v0.97.0 stored, entry for entry."""
    result = _run(tmp_path / "path.qvr", (_ALPHABET + _INSTANCE).encode())
    migrated = result.files[0].source.decode("utf-8")
    assert migrated == _ALPHABET_LED + _INSTANCE.replace(
        "Real[Fin 3, Part]", "Real[Part, Fin 3]"
    )
    assert result.notes == ()
    module = Compiler(parse(migrated)).qiec_module
    assert module is not None
    value = run_named(module, "main", (torch.tensor([1.0, 2.0, 3.0], dtype=_D),)).value
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == [[11.0, 12.0, 13.0], [21.0, 22.0, 23.0]]


def test_an_alphabet_s_axis_is_written_first_without_an_instance(
    tmp_path: Path,
) -> None:
    result = _run(tmp_path / "path.qvr", _ALPHABET.encode())
    assert result.files[0].source == _ALPHABET_LED.encode()
    assert result.notes == ()


def test_an_alphabet_beside_another_named_axis_keeps_its_written_order(
    tmp_path: Path,
) -> None:
    """An alphabet's type may sort before ``Bool`` or after it."""
    text = _ALPHABET.replace("Real[Fin m, M.Component]", "Real[M.Component, Bool]")
    text = text.replace("[m : Nat](times : Real[Fin m])", "(times : Real[Bool])")
    text = text.replace(
        "for i : Fin m, k : M.Component. times[i]",
        "for k : M.Component, i : Bool. times[i]",
    )
    result = _run(tmp_path / "path.qvr", text.encode())
    assert result.files[0].source == text.encode()
    assert [note.line for note in result.notes] == [6, 8]
    assert all("no instance in the unit reads" in note.message for note in result.notes)


@pytest.mark.parametrize(
    ("fill", "refusal"),
    [
        ("object Component : FinSet 2", "'Component' must enumerate its symbols"),
        ("object Component : Real 2", "'Component' must enumerate its symbols"),
        ("family Component : Type = Fin 2", "'Component' is a family"),
        ("family Component : Type = Bool", "'Component' is a family"),
    ],
)
def test_only_an_enumerated_type_fills_an_alphabet(fill: str, refusal: str) -> None:
    """The layout of a table over an alphabet rests on this refusal.

    v0.97.0 refused each of these modules with this text (recorded with the
    released package) and accepted ``object Component : {neural, venous}``,
    an object named for one, and ``index Component = Neural | Venous``, whose
    axes are named.
    """
    text = _ALPHABET + _INSTANCE.replace("object Component : Part", fill)
    with pytest.raises(ModuleError, match=refusal):
        loads(text)


def test_a_family_beside_a_fin_axis_keeps_its_written_order(tmp_path: Path) -> None:
    """A ``Fin`` type may fill a family, and v0.97.0 left its axis in place."""
    text = _SHAPE.replace("index Item = Easy | Hard\n\n", "").replace(
        "Real[S.Rows, Item]", "Real[Fin 3, S.Rows]"
    )
    instance = (
        "\nmodule Pair : Shape\n"
        "    export family Rows : Type = Fin 2\n\n"
        "module P = Spread(Pair)\n"
    )
    result = _run(tmp_path / "filled.qvr", (text + instance).encode())
    written = (text + instance).replace("Rows : Type\n", "Rows : FinSet\n")
    assert result.files[0].source == written.encode()


_OBJECT_ITEM = """\
signature Shape
    object Rows : {ROWS}
    alphabet Component
    define rest() : Real[Component] !{}

module Path(M : Shape)
    export define table[m : Nat](times : Real[Fin m]) : Real[Fin m, M.Component] !{} =
        let start <- M.rest()
        return for i : Fin m, k : M.Component. times[i] + start[k]

object Part : {neural, venous}

module Linear : Shape
    export object Rows : {FILL}
    export object Component : Part
    export define rest() : Real[Component] !{} =
        return [10.0, 20.0]

module P = Path(Linear)
"""


@pytest.mark.parametrize(
    ("rows", "fill"),
    [
        ("FinSet 2", "{a, b}"),
        ("FinSet 2", "FinSet 3"),
        ("{a, b}", "FinSet 2"),
        ("{a, b}", "{z, y}"),
    ],
)
def test_an_object_of_a_signature_is_filled_as_declared(rows: str, fill: str) -> None:
    """A signature's object names its axis, or not, in every instance alike.

    v0.97.0 refused each of these modules with this text, recorded with the
    released package, so an instance never named an axis that the signature
    declares by its size.
    """
    text = _OBJECT_ITEM.replace("{ROWS}", rows).replace("{FILL}", fill)
    with pytest.raises(ModuleError, match="object 'Rows' differs from the signature's"):
        loads(text)


def test_only_alphabets_are_read_as_alphabets(tmp_path: Path) -> None:
    """The objects a signature or a file declares otherwise are not alphabets."""
    path = tmp_path / "items.qvr"
    text = _OBJECT_ITEM.replace("{ROWS}", "{a, b}").replace("{FILL}", "{a, b}")
    unit = MigrationUnit.of(((str(path), text.encode()),), revision=hop.TARGET_REVISION)
    (name,) = _alphabets(FileContext(unit=unit, path=str(path), notes=[]))
    assert name.endswith("Component")
