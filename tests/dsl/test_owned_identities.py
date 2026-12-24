"""An entity's identity comes from the module that declares it."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli import main
from quivers.dsl.loading import check_flat_program, load, loads
from quivers.dsl.modules import interpret
from quivers.dsl.modules.sources import load_file_graph
from quivers.qiec import QiecModule
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    FamilyId,
    SiteId,
)
from quivers.qiec.names import declaration_of, split_module, within_module

LIBRARY = """effect Ask
    ask : Real

export family Shade : Type
    constructor Dark : Shade
    constructor Light : Real -> Shade

export define depth(s : Shade) : Real !{} =
    case s
        Dark =>
            return 0.0
        Light(x) =>
            return x

export define darker(s : Shade) : Bool !{} =
    let d <- depth(s)
    return d < 1.0

deduction Walk : Shade -> Shade [start=done]
    atoms ready, done
    rule finish : ready(X) |- done(X)
"""

FIRST = """import library

define first() : Real !{} =
    library.depth(library.Dark)
"""

SECOND = """import library

object Other : FinSet 5

define depth(x : Real) : Real !{} =
    return x

define second() : Bool !{} =
    library.darker(library.Light(2.0))
"""


def _core(directory: Path, name: str) -> QiecModule:
    """Check one file of a directory as the root of its program.

    Parameters
    ----------
    directory : Path
        The directory.
    name : str
        The module's name.

    Returns
    -------
    QiecModule
        The checked core.
    """
    path = directory / f"{name}.qvr"
    flat = interpret(load_file_graph(path))
    core = check_flat_program(flat, module_name=name, file_path=str(path)).core
    assert core is not None
    return core


def _identities(module: QiecModule) -> dict[tuple[str, str], str]:
    """The identity of every named declaration of the library in a core.

    Parameters
    ----------
    module : QiecModule
        The core.

    Returns
    -------
    dict[tuple[str, str], str]
        Each identity's digest, by kind and flat name.
    """
    found = {("effect", item.ref.name): item.ref.id.digest for item in module.effects}
    for kind, items in (
        ("family", module.families),
        ("constructor", module.constructors),
        ("handler", module.handlers),
        ("computation", module.computations),
    ):
        found.update({(kind, item.name): item.id.digest for item in items})
    found.update(
        {
            ("site", item.name): item.origin.site_id().digest
            for item in module.computations
        }
    )
    return {
        (kind, name): digest
        for (kind, name), digest in found.items()
        if name.startswith("library:")
    }


@pytest.fixture(scope="module")
def cores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, QiecModule]:
    """The library and two programs that import it, each checked as a root.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Makes the directory.

    Returns
    -------
    dict[str, QiecModule]
        The cores, by module name.
    """
    directory = tmp_path_factory.mktemp("owned")
    texts = {"library": LIBRARY, "first": FIRST, "second": SECOND}
    for name, text in texts.items():
        (directory / f"{name}.qvr").write_text(text)
    return {name: _core(directory, name) for name in texts}


def test_an_imported_declaration_has_one_identity_under_every_root(
    cores: dict[str, QiecModule],
) -> None:
    first, second = _identities(cores["first"]), _identities(cores["second"])
    assert first.keys() == second.keys()
    assert {kind for kind, _ in first} >= {
        "effect",
        "family",
        "constructor",
        "handler",
        "computation",
        "site",
    }
    assert first == second


def test_a_module_gives_its_declarations_the_identity_importers_see(
    cores: dict[str, QiecModule],
) -> None:
    imported = _identities(cores["first"])
    library = cores["library"]
    own = {
        **{("family", item.name): item.id.digest for item in library.families},
        **{("constructor", c.name): c.id.digest for c in library.constructors},
        **{("handler", item.name): item.id.digest for item in library.handlers},
        **{("computation", c.name): c.id.digest for c in library.computations},
        **{("site", c.name): c.origin.site_id().digest for c in library.computations},
    }
    for (kind, name), digest in imported.items():
        if kind != "effect":
            assert own[kind, name.removeprefix("library:")] == digest


def test_a_root_declaration_named_as_an_imported_one_is_another(
    cores: dict[str, QiecModule],
) -> None:
    by_name = {item.name: item.id for item in cores["second"].computations}
    assert by_name["depth"] != by_name["library:depth"]


_SAME_STEM = {
    "shade.qvr": """export family Tone : Type
    constructor Flat : Tone

export define level() : Real !{} =
    return 1.0
""",
    "deep/shade.qvr": """import shade

family Tone : Type
    constructor Sharp : Tone
    constructor Natural : Tone

define level() : Real !{} =
    shade.level()
""",
}


def _same_stem(directory: Path) -> Path:
    """Write a module and one of the same file name that imports it.

    Parameters
    ----------
    directory : Path
        The directory module paths are relative to.

    Returns
    -------
    Path
        The importing module's file.
    """
    for name, text in _SAME_STEM.items():
        path = directory / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    return directory / "deep" / "shade.qvr"


def test_a_module_imports_another_of_its_file_name(tmp_path: Path) -> None:
    path = _same_stem(tmp_path)
    program = load(path, roots=(tmp_path,))
    core = program.qiec
    assert core is not None
    assert core.module == "deep.shade"
    assert len({item.id for item in core.families}) == len(core.families) == 2
    assert main(["check", str(path), "--root", str(tmp_path)]) == 0


def test_text_may_import_a_module_named_source() -> None:
    program = loads(
        "import source\n\ndefine twice() : Real !{} =\n    source.level()\n",
        modules={"source": "export define level() : Real !{} =\n    return 1.0\n"},
    )
    core = program.qiec
    assert core is not None
    assert {item.name for item in core.computations} == {"twice", "source:level"}


def test_an_entity_belongs_to_its_declaration_not_to_a_name_it_mentions() -> None:
    mentions = ("computations", "main", "body", "lib:f")
    assert SiteId.at("p", "root", mentions, "call") == SiteId.derive(
        "p", "root", mentions, "call"
    )
    assert SiteId.at(
        "p", "root", ("computations", "lib:main", "body", "lib:f"), "call"
    ) == SiteId.derive("p", "lib", ("computations", "main", "body", "f"), "call")
    assert SiteId.at(
        "p", "root", ("computations", "lib:main", "body", "other:f"), "call"
    ) == SiteId.derive("p", "lib", ("computations", "main", "body", "other:f"), "call")


def test_a_bare_declaration_derives_in_the_root() -> None:
    assert ComputationId.owned("root", "f", "computation", "f") == ComputationId.derive(
        "root", "computation", "f"
    )
    family = FamilyId.derive("lib", "family", "F")
    assert ConstructorId.declared(family, "lib:C") == ConstructorId.derive(
        family, "constructor", "C"
    )


@pytest.mark.parametrize(
    ("name", "split"),
    [
        ("f", (None, "f")),
        ("a.b:f", ("a.b", "f")),
        ("F(a.b,c):G.Item", ("F(a.b,c)", "G.Item")),
        ("(M:>S)#site:f", ("(M:>S)#site", "f")),
        ("((M:>S)#site).Inner:f", ("((M:>S)#site).Inner", "f")),
        ("T[lib:Nat]", (None, "T[lib:Nat]")),
        ("a:T[lib:Nat]", ("a", "T[lib:Nat]")),
    ],
)
def test_a_flat_name_splits_outside_brackets(
    name: str, split: tuple[str | None, str]
) -> None:
    assert split_module(name) == split


def test_a_path_names_its_declaration() -> None:
    assert declaration_of(("computations", "f", "body")) == "f"
    assert declaration_of(("structural", "encoder", "E", "apply")) == "E"
    assert declaration_of(("structural", "encoder")) == ""
    assert declaration_of(("computations", 3)) == ""


def test_only_the_module_s_own_names_become_bare() -> None:
    assert within_module("b", "T[b:X, a.b:Y, c:Z]") == "T[X, a.b:Y, c:Z]"
    assert within_module("(M:>S)#s", "(M:>S)#s:f") == "f"
