"""Clients of the meta prelude's ``TypeProduct`` quote their operands."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.dsl.meta.library import LIBRARY_DIRECTORY
from tests.cli._release_0_98_support import feature

FEATURE = feature("meta_type_products")
_RELEASED_LIBRARY = Path(__file__).resolve().parent / "fixtures/released-v0.97.0/meta"
"""The meta library's prelude and deriving modules as v0.97.0 shipped them."""


def _migrate(*files: Path) -> tuple[bytes, ...]:
    unit = MigrationUnit.of((str(path), path.read_bytes()) for path in files)
    result = migrate_unit_with(
        (FEATURE,), unit, source_revision="v0.97.0", target_revision="HEAD"
    )
    return tuple(item.source for item in result.files)


def _meta(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "client.qvr"
    path.write_text(
        "meta define gen(t : SynType) : Seq[SynDecl] !{} =\n" + body,
        encoding="utf-8",
    )
    return path


def test_a_written_construction_quotes_each_operand(tmp_path: Path) -> None:
    client = _meta(
        tmp_path,
        '    let pair = TypeProduct(SeqCons(TypeName("Int"), '
        'SeqCons(TypeName("Bool"), SeqNil)))\n'
        "    return SeqNil\n",
    )
    assert _migrate(client) == (
        b"meta define gen(t : SynType) : Seq[SynDecl] !{} =\n"
        b'    let pair = TypeProduct(SeqCons(StaticType(TypeName("Int")), '
        b'SeqCons(StaticType(TypeName("Bool")), SeqNil)))\n'
        b"    return SeqNil\n",
    )


CASES = """    case t
        TypeProduct(SeqCons(a, SeqCons(_, SeqNil))) =>
            return SeqNil
        TypeProduct(_) =>
            return SeqNil
        TypeName(n) =>
            return SeqNil
"""


def test_a_written_pattern_quotes_each_operand_and_a_wildcard_list_is_kept(
    tmp_path: Path,
) -> None:
    client = _meta(tmp_path, CASES)
    (migrated,) = _migrate(client)
    assert migrated == client.read_bytes().replace(
        b"TypeProduct(SeqCons(a, SeqCons(_, SeqNil)))",
        b"TypeProduct(SeqCons(StaticType(a), SeqCons(_, SeqNil)))",
    )


def test_migrating_twice_quotes_once(tmp_path: Path) -> None:
    client = _meta(tmp_path, CASES)
    (migrated,) = _migrate(client)
    client.write_bytes(migrated)
    assert _migrate(client) == (migrated,)


@pytest.mark.parametrize(
    ("body", "line", "column"),
    [
        ("    let p = TypeProduct(cs)\n    return SeqNil\n", 2, 25),
        (
            '    let p = TypeProduct(SeqCons(TypeName("Int"), rest))\n'
            "    return SeqNil\n",
            2,
            50,
        ),
        (
            "    case t\n"
            "        TypeProduct(components) =>\n"
            "            return f(components)\n"
            "        TypeName(n) =>\n"
            "            return SeqNil\n",
            3,
            21,
        ),
    ],
    ids=["computed-list", "computed-tail", "used-binder"],
)
def test_an_operand_list_that_is_not_written_out_is_refused_at_its_location(
    tmp_path: Path, body: str, line: int, column: int
) -> None:
    client = _meta(tmp_path, body)
    with pytest.raises(MigrationError) as raised:
        _migrate(client)
    assert str(raised.value) == (
        f"line {line}, column {column}: `TypeProduct` takes a `Seq[SynStatic]`, "
        "and this operand list is not written out; write each operand wrapped in "
        "`StaticType`, for instance with `types_as_statics` from the meta "
        "prelude instead"
    )


def test_an_unused_list_binder_is_kept(tmp_path: Path) -> None:
    client = _meta(
        tmp_path,
        "    case t\n"
        "        TypeProduct(components) =>\n"
        "            return SeqNil\n"
        "        TypeName(n) =>\n"
        "            return SeqNil\n",
    )
    assert _migrate(client) == (client.read_bytes(),)


COPY = """export family Seq[A : Type] : Type
    constructor SeqNil : Seq[A]
    constructor SeqCons : A * Seq[A] -> Seq[A]

export family SynType : Type
    constructor TypeName : String -> SynType
    constructor TypeProduct : Seq[SynType] -> SynType

export family SynStatic : Type
    constructor StaticType : SynType -> SynStatic

define pair() : SynType !{} =
    return TypeProduct(SeqCons(TypeName("Int"), SeqNil))
"""

USER = """import copy as C

define pair() : C.SynType !{} =
    return C.TypeProduct(C.SeqCons(C.TypeName("Int"), C.SeqNil))
"""


def test_a_copy_of_the_declaration_is_left_to_its_unit_and_its_clients_migrate(
    tmp_path: Path,
) -> None:
    copy = tmp_path / "copy.qvr"
    user = tmp_path / "user.qvr"
    copy.write_text(COPY, encoding="utf-8")
    user.write_text(USER, encoding="utf-8")
    assert _migrate(copy) == (COPY.encode(),)
    assert _migrate(user) == (
        USER.replace(
            'C.SeqCons(C.TypeName("Int"), C.SeqNil)',
            'C.SeqCons(C.StaticType(C.TypeName("Int")), C.SeqNil)',
        ).encode(),
    )
    assert _migrate(copy, user) == (COPY.encode(), USER.encode())


def test_another_constructor_spelled_type_product_is_not_a_client(
    tmp_path: Path,
) -> None:
    own = tmp_path / "own.qvr"
    text = COPY.replace("Seq[SynType] -> SynType", "Seq[SynType] * Int -> SynType")
    text = text.replace("SeqNil))\n", "SeqNil), 2)\n")
    user = tmp_path / "user.qvr"
    own.write_text(text, encoding="utf-8")
    user.write_text(
        USER.replace("import copy", "import own").replace(
            "C.SeqNil))", "C.SeqNil), 2)"
        ),
        encoding="utf-8",
    )
    assert _migrate(user) == (user.read_bytes(),)


def test_the_library_unit_is_left_to_its_owner() -> None:
    """The meta library's own files declare the products, so the row skips them.

    The files are read at the library's paths with the text v0.97.0 shipped,
    since the library in the tree is already written at the target surface.
    """
    names = ("prelude.qvr", "deriving.qvr")
    released = tuple((_RELEASED_LIBRARY / name).read_bytes() for name in names)
    unit = MigrationUnit.of(
        (str(LIBRARY_DIRECTORY / name), text)
        for name, text in zip(names, released, strict=True)
    )
    result = migrate_unit_with(
        (FEATURE,), unit, source_revision="v0.97.0", target_revision="HEAD"
    )
    assert tuple(item.source for item in result.files) == released
