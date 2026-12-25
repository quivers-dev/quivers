"""An entity's identity comes from the module that declares it."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.cli.migrations import CHAIN, IDENTITY_PAIRS
from quivers.dsl.loading import check_flat_program, load, loads
from quivers.dsl.meta.phase import expand_meta
from quivers.dsl.modules import interpret
from quivers.dsl.modules.sources import load_file_graph, load_source_graph
from quivers.dsl.program_elaboration import (
    COLLECT_HANDLER,
    ENUMERATE_TABLE_HANDLER,
    MARGINAL_HANDLERS,
)
from quivers.dsl.qiec_lowering import _Elaborator
from quivers.qiec import QiecModule
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    FamilyId,
    SiteId,
)
from quivers.testing import check_module, load_module, run_module
from quivers.qiec.names import PRELUDE, declaration_of, split_module, within_module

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


_WALK = """object T : FinSet 2

deduction Walk : T -> T [start=done]
    atoms ready, done
    rule finish : ready(X) |- done(X)
"""

_DERIVING = """family Tag : Type deriving (Eq)
    constructor Named : String -> Tag
"""


_SPLICED = """meta define constant(name : String, value : Int) : SynDecl !{} =
    return DeclComputation(name, SeqNil, SeqNil, TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueInt(value)))

$constant("Int.size", 64)
"""


def _computation_identities(source: str, module: str) -> dict[str, ComputationId]:
    """Check a source under a module name and read its computations' identities.

    Parameters
    ----------
    source : str
        The QVR source.
    module : str
        The root's module name.

    Returns
    -------
    dict[str, ComputationId]
        Each computation's identity by its flat name.
    """
    flat = interpret(load_source_graph(source, label=f"{module}.qvr"))
    core = check_flat_program(flat, module_name=module, file_path=f"{module}.qvr").core
    return {item.name: item.id for item in core.computations}


def test_a_builtin_type_s_instance_belongs_to_no_module() -> None:
    first = _computation_identities(_DERIVING, "first")
    second = _computation_identities(_DERIVING, "second")
    assert first["String.eq"] == second["String.eq"]
    assert first["Tag.eq"] != second["Tag.eq"]


def _by_loads(path: Path) -> None:
    loads(path.read_text(), file_path=path)


def _by_the_runner(path: Path) -> None:
    assert run_module(path).error == ""


def _by_check_module(path: Path) -> None:
    check_module(load_module(path), str(path))


def _by_the_command(path: Path) -> None:
    assert main(["check", str(path)]) == 0


def _by_expanding_first(path: Path) -> None:
    flat = interpret(load_source_graph(path.read_text(), label=str(path)))
    module = flat.module
    for _ in range(3):
        module = expand_meta(module, module_name=path.stem, file_path=str(path)).module
    check_flat_program(
        flat.with_(module=module), module_name=path.stem, file_path=str(path)
    )


def _by_migration(path: Path) -> None:
    # An identity hop can copy the file without elaborating its declarations.
    previous = next(
        source
        for source, target in reversed(list(zip(CHAIN, CHAIN[1:])))
        if (source, target) not in IDENTITY_PAIRS
    )
    assert main(["migrate", "--from", previous, "--dry-run", str(path)]) == 0


def _by_a_second_process(path: Path) -> None:
    for _ in range(2):
        _by_the_command(path)


@pytest.mark.parametrize(
    "route",
    [
        _by_loads,
        _by_the_runner,
        _by_check_module,
        _by_the_command,
        _by_expanding_first,
        _by_migration,
        _by_a_second_process,
    ],
)
def test_every_route_gives_a_builtin_type_s_instance_the_prelude_s_identity(
    route: Callable[[Path], None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: set[tuple[str, ComputationId]] = set()
    identity = _Elaborator._computation_id

    def recorded(self: _Elaborator, name: str) -> ComputationId:
        found = identity(self, name)
        given.add((name, found))
        return found

    monkeypatch.setattr(_Elaborator, "_computation_id", recorded)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QVR_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("first", "second"):
        path = tmp_path / f"{name}.qvr"
        path.write_text(_DERIVING + f"\ndefine {name} : Int !{{}} =\n    return 1\n")
        route(path)
    assert {id_ for name, id_ in given if name == "String.eq"} == {
        ComputationId.derive(PRELUDE, "computation", "String.eq")
    }
    assert ComputationId.derive(PRELUDE, "computation", "Tag.eq") not in {
        id_ for _, id_ in given
    }


def test_what_a_module_s_own_generator_declares_belongs_to_the_module() -> None:
    first = _computation_identities(_SPLICED, "first")
    second = _computation_identities(_SPLICED, "second")
    assert first["Int.size"] != second["Int.size"]


_MIXTURE = """object Step : FinSet 4
object Tau : FinSet 4
object Val : Real 1

program change : Step -> Val
    let rate <- sample Gamma(concentration=2.0, rate=1.0)
    let prior = factor k : Tau in 1.0 / 4.0
    marginalize tau : Tau <- Categorical(probs=prior) [reduction=logsumexp]
        let after = factor t : Step in real(min(max(t - int(tau), 0), 1))
        let mean = 1.0 + after * rate
        observe y : Step <- Poisson(rate=mean)
    return rate
"""


@pytest.mark.parametrize(
    ("source", "names"),
    [
        (_WALK, {"Search", "Settle"}),
        (
            _MIXTURE,
            {
                *MARGINAL_HANDLERS.values(),
                ENUMERATE_TABLE_HANDLER,
                COLLECT_HANDLER,
            },
        ),
    ],
    ids=["deduction effects", "marginalization handlers"],
)
def test_what_the_elaboration_supplies_belongs_to_no_module(
    source: str, names: set[str]
) -> None:
    found = []
    for module in ("first", "second"):
        flat = interpret(load_source_graph(source, label=f"{module}.qvr"))
        core = check_flat_program(
            flat, module_name=module, file_path=f"{module}.qvr"
        ).core
        found.append(
            {item.ref.name: item.ref.id for item in core.effects}
            | {item.name: item.id for item in core.handlers}
        )
    first, second = found
    assert names <= first.keys()
    assert {name for name in names if first[name] != second[name]} == set()
