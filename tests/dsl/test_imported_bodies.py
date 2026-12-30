"""An imported body is lowered once and is the same in every program that takes it.

A program that imports a module another program imported takes the module's
lowered bodies from it. These tests hold the two halves of that: the core is
byte for byte the one the program's own lowering gives, wherever the module's
lines fall, and a change to anything a body's lowering reads lowers it again.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import didactic.api as dx
import pytest

from quivers.cli import main
from quivers.dsl import _imported_bodies as imported_bodies
from quivers.dsl.ast_nodes import DeductionDecl, Statement
from quivers.dsl.ast_nodes.module import DeductionBound
from quivers.dsl.ast_nodes.qiec import QiecComputationDecl, QiecEffectInstanceDecl
from quivers.dsl.loading import check_flat_program
from quivers.dsl.modules import MappingLoader, interpret, load_source_graph
from quivers.dsl.parser import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import (
    QvrQiecLowerer,
    QvrQiecSource,
    _Elaborator,
    qiec_projection,
)
from quivers.incremental import engine as engine_module
from quivers.incremental.bodies import BODIES_NAMESPACE, StoredBodies
from quivers.incremental.store import ArtifactStore
from quivers.qiec import KernelError
from quivers.qiec._recheck_reads import (
    REFUSED_REUSES,
    RecheckReads,
    RecordingRegistry,
)
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.module import NamedComputation, QiecModule, validate_module
from quivers.qiec.serialization import dumps
from quivers.qiec.kinds import Telescope
from quivers.testing import run_module

BASE = """export object Hue : {red, green, blue}

export define scale(x : Real) : Real !{} =
    return x * 2.0
"""

SHAPES = """import lib.base as B

export family Shape : Type
    constructor Dot : Shape
    constructor Disc : Real -> Shape
    constructor Box : Real, Real -> Shape

export define area(s : Shape) : Real !{} =
    case s
        Dot =>
            return 0.0
        Disc(r) =>
            return r * r
        Box(w, h) =>
            return w * h

export define radius(s : Shape) : Real !{} =
    case s
        Disc(r) if r > 1.0 =>
            return r
        _ =>
            return 0.0

export define scaled(s : Shape) : Real !{} =
    let a <- area(s)
    B.scale(a)
"""

ASIDE = """export define unrelated(x : Real) : Real !{} =
    return x + 1.0
"""

ALPHA = "import lib.shapes as S\n"

BETA = """import lib.aside as A
import lib.shapes as S

object Local : {here, there}

define twice(s : S.Shape) : Real !{} =
    let a <- S.scaled(s)
    return a + a
"""


class _Recorded(imported_bodies.ProcessBodies):
    """Held bodies, with the names of those lowered."""

    def __init__(self) -> None:
        super().__init__()
        self.lowered: list[str] = []
        self.kept: list[imported_bodies.ModuleBodies] = []

    def keep(self, closure: str, bodies: imported_bodies.ModuleBodies) -> None:
        self.lowered.extend(bodies)
        self.kept.append(dict(bodies))
        super().keep(closure, bodies)


@pytest.fixture(autouse=True)
def held() -> Iterator[_Recorded]:
    """A process that has lowered nothing."""
    holder = _Recorded()
    with imported_bodies.using_held_bodies(holder):
        yield holder


def _fresh(root: str, text: str, *, shapes: str = SHAPES) -> str:
    """The core a program has when it lowers every body itself."""
    with imported_bodies.using_held_bodies(imported_bodies.ProcessBodies()):
        return dumps(_check(root, text, shapes=shapes))


def _check(
    root: str, text: str, *, base: str = BASE, shapes: str = SHAPES
) -> QiecModule:
    loader = MappingLoader({"lib.base": base, "lib.shapes": shapes, "lib.aside": ASIDE})
    graph = load_source_graph(
        text, label=f"{root}.qvr", module_path=root, loader=loader
    )
    checked = check_flat_program(
        interpret(graph), module_name=root, file_path=f"{root}.qvr"
    )
    assert checked.core is not None
    return checked.core


def _computation(core: QiecModule, name: str) -> NamedComputation:
    (found,) = (item for item in core.computations if item.name == name)
    return found


IMPORTED = [
    "lib.base:scale",
    "lib.shapes:area",
    "lib.shapes:radius",
    "lib.shapes:scaled",
]


def test_a_second_importer_lowers_no_imported_body(held: _Recorded) -> None:
    _check("alpha", ALPHA)
    assert sorted(held.lowered) == IMPORTED
    held.lowered.clear()
    _check("beta", BETA)
    assert held.lowered == ["lib.aside:unrelated"]


def _key(root: str, *extra: Statement, checking: str = "strict") -> str:
    """The key of ``lib.shapes:area`` in a program, with statements added to it."""
    loader = MappingLoader({"lib.base": BASE, "lib.shapes": SHAPES, "lib.aside": ASIDE})
    flat = interpret(load_source_graph(root, loader=loader))
    found = imported_bodies.ImportedBodies(
        flat.module.imported,
        (*flat.module.statements, *extra),
        root="alpha",
        file="alpha.qvr",
        context={"checking": checking},
    ).find("lib.shapes:area")
    assert found is not None
    return found[0]


def _instance(name: str, line: int) -> QiecEffectInstanceDecl:
    (declared,) = parse("instance score : Score\n").statements
    assert isinstance(declared, QiecEffectInstanceDecl)
    return declared.with_(name=name, line=line)


def test_the_roots_own_names_are_in_no_key() -> None:
    assert _key(BETA) == _key(ALPHA)
    assert _key(ALPHA, _instance("score", 1)) == _key(ALPHA)


@pytest.mark.parametrize(
    ("name", "line"), [("Int.eq", 1), ("lib.shapes:score", 1), ("score", 0)]
)
def test_what_imported_code_may_see_is_in_its_key(name: str, line: int) -> None:
    assert _key(ALPHA, _instance(name, line)) != _key(ALPHA)


def test_an_instance_of_the_prelude_is_in_no_key() -> None:
    (declared,) = parse(
        "define eq(a : String, b : String) : Bool !{} =\n    return true\n"
    ).statements
    assert isinstance(declared, QiecComputationDecl)
    instance = declared.with_(name="String.eq", of_prelude=True)
    assert _key(ALPHA, instance) == _key(ALPHA)
    assert _key(ALPHA, instance.with_(of_prelude=False)) != _key(ALPHA)


NAMED = """export family Label : Type deriving (Eq)
    constructor Named : String -> Label
"""

TEXTS = """export define alike(a : String, b : String) : Bool !{} =
    String.eq(a, b)
"""

LABELLED = """import lib.named as N

export define itself() : Bool !{} =
    N.Label.eq(N.Named("one"), N.Named("one"))

test "a label is itself" =
    expect itself()
"""

SCORED = """import std.weights as weights

object Trial : FinSet 1

object Values : Real 1

program observed(y : Real) : Trial -> Values
    observe y <- Normal(loc=0.0, scale=1.0)
    return y

export define weighed(y : Real) : Real * LogWeight !{} =
    handle score with weights.weigh in
        observed(y)
"""

SIZED = """meta define constant(name : String, value : Int) : SynDecl !{} =
    return DeclComputation(name, SeqNil, SeqNil, TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueInt(value)))

$constant("Int.size", 64)

export define twice() : Int !{} =
    let size <- Int.size()
    return size + size
"""


def _pages(directory: Path) -> tuple[Path, Path]:
    """Two modules, each importing one whose instance calls ``String.eq``."""
    (directory / "lib").mkdir()
    (directory / "lib" / "named.qvr").write_text(NAMED)
    first, second = directory / "first.qvr", directory / "second.qvr"
    first.write_text(LABELLED)
    second.write_text(LABELLED + '\ndefine other : String !{} =\n    return "o"\n')
    return first, second


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_modules_run_in_one_process_in_either_order(
    order: tuple[int, int], tmp_path: Path, held: _Recorded
) -> None:
    pages = _pages(tmp_path)
    for index in order:
        report = run_module(pages[index])
        assert report.error == ""
        assert [result.status for result in report.results] == ["passed"]
    assert held.lowered.count("lib.named:Label.eq") == 1


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_modules_run_in_processes_that_share_a_cache(
    order: tuple[int, int],
    tmp_path: Path,
    store: ArtifactStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = _pages(tmp_path)
    times = 0
    for index in order:
        holder, lowered = _stored(store, monkeypatch)
        with imported_bodies.using_held_bodies(holder):
            assert run_module(pages[index]).error == ""
        times += lowered.count("lib.named:Label.eq")
    assert times == 1


def _core_with(root: str, text: str) -> QiecModule:
    """The core of a program that may import the small libraries."""
    loader = MappingLoader(
        {
            "lib.named": NAMED,
            "lib.scored": SCORED,
            "lib.sized": SIZED,
            "lib.texts": TEXTS,
        }
    )
    graph = load_source_graph(
        text, label=f"{root}.qvr", module_path=root, loader=loader
    )
    core = check_flat_program(
        interpret(graph), module_name=root, file_path=f"{root}.qvr"
    ).core
    assert core is not None
    return core


@pytest.mark.parametrize("order", [("alpha", "beta"), ("beta", "alpha")])
@pytest.mark.parametrize(
    ("text", "body"),
    [
        ("import lib.scored\n", "lib.scored:weighed"),
        ("import lib.sized\n", "lib.sized:twice"),
    ],
    ids=["effect instance", "generated computation"],
)
@pytest.mark.parametrize("stored", [False, True], ids=["process", "store"])
def test_a_body_that_refers_to_what_the_root_owns_is_lowered_by_each_root(
    text: str,
    body: str,
    order: tuple[str, str],
    stored: bool,
    held: _Recorded,
    store: ArtifactStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for root in (*order, *order):
        holder, lowered = (
            _stored(store, monkeypatch) if stored else (held, held.lowered)
        )
        lowered.clear()
        with imported_bodies.using_held_bodies(holder):
            core = _core_with(root, text)
        assert body in lowered
        with imported_bodies.using_held_bodies(imported_bodies.ProcessBodies()):
            assert dumps(_core_with(root, text)) == dumps(core)


def test_a_body_refers_to_declarations_of_every_kind(held: _Recorded) -> None:
    _core_with("alpha", "import lib.scored\nimport lib.texts\nimport lib.named\n")
    bodies = {name: body for kept in held.kept for name, body in kept.items()}
    kinds = {
        type(identity).__name__
        for name in ("lib.scored:weighed", "lib.texts:alike", "lib.named:Label.eq")
        for identity in bodies[name].references
    }
    assert {
        "ComputationId",
        "ConstructorId",
        "EffectInstanceId",
        "TypeId",
        "HandlerId",
    } <= kinds


def test_a_body_is_not_taken_by_a_program_without_an_instance_it_calls(
    held: _Recorded,
) -> None:
    has = "import lib.texts\nimport lib.named\n"
    for root in ("alpha", "beta"):
        _core_with(root, has)
        assert held.lowered.count("lib.texts:alike") == 1
    with pytest.raises(QiecDiagnosticError, match="String.eq"):
        _core_with("gamma", "import lib.texts\n")


def test_the_way_a_program_is_checked_is_in_its_keys() -> None:
    assert _key(ALPHA, checking="relaxed") != _key(ALPHA)


def _source(
    *,
    checking: bool = False,
    abstract: tuple[str, ...] = (),
    specialized: tuple[str, ...] = (),
    bounds: tuple[DeductionBound, ...] = (),
) -> QvrQiecSource:
    """A program that imports ``lib.shapes``, checked in one of the ways one is."""
    loader = MappingLoader({"lib.base": BASE, "lib.shapes": SHAPES})
    flat = interpret(
        load_source_graph(ALPHA, label="alpha.qvr", module_path="alpha", loader=loader)
    )
    return QvrQiecSource(
        syntax=qiec_projection(
            flat.module.with_(
                checking=checking,
                abstract=abstract,
                specialized=specialized,
                bounds=bounds,
            )
        ),
        module_name="alpha",
        file_path="alpha.qvr",
        imported=flat.module.imported,
    )


def test_a_checking_program_and_the_one_that_runs_share_their_imports(
    held: _Recorded,
) -> None:
    checking = QvrQiecLowerer().check(_source(checking=True)).module
    assert sorted(held.lowered) == IMPORTED and checking.checking
    held.lowered.clear()
    run = QvrQiecLowerer().check(_source()).module
    assert held.lowered == [] and not run.checking
    with imported_bodies.using_held_bodies(imported_bodies.ProcessBodies()):
        assert dumps(QvrQiecLowerer().check(_source()).module) == dumps(run)
    assert run.computations == checking.computations


def _bound(algebra: str) -> DeductionBound:
    """What generic code knows of a module parameter's deduction."""
    (declaration,) = (
        item
        for item in parse(
            "deduction Known : Hue -> Hue\n    atoms red, green\n"
        ).statements
        if isinstance(item, DeductionDecl)
    )
    return DeductionBound(
        name="G", declaration=declaration, algebra=algebra, carrier_name="Bool"
    )


@pytest.mark.parametrize(
    ("abstract", "specialized", "bounds"),
    [
        (("lib.shapes:area",), (), ()),
        ((), ("lib.shapes:area",), ()),
        ((), (), (_bound("boolean"),)),
        ((), (), (_bound("counting"),)),
    ],
    ids=["abstract", "specialized", "bound", "other-bound"],
)
def test_what_a_checking_program_leaves_open_is_in_its_keys(
    abstract: tuple[str, ...],
    specialized: tuple[str, ...],
    bounds: tuple[DeductionBound, ...],
) -> None:
    def key(source: QvrQiecSource) -> str:
        """The key of ``lib.shapes:area`` in a program."""
        found = _Elaborator(source)._imported_bodies.find("lib.shapes:area")
        assert found is not None
        return found[0]

    asked = key(
        _source(
            checking=True, abstract=abstract, specialized=specialized, bounds=bounds
        )
    )
    assert asked not in {
        key(_source()),
        key(_source(checking=True)),
        key(_source(checking=True, bounds=(_bound("tropical"),))),
    }


def test_a_held_body_is_the_one_the_program_lowers() -> None:
    _check("alpha", ALPHA)
    taken = dumps(_check("beta", BETA))
    assert _fresh("beta", BETA) == taken


def test_a_held_body_has_the_importers_source_positions() -> None:
    first = _computation(_check("alpha", ALPHA), "lib.shapes:area")
    second = _computation(_check("beta", BETA), "lib.shapes:area")
    assert second.origin.module == "beta"
    assert second.origin.file == "beta.qvr"
    assert second.origin.line != first.origin.line


def test_a_body_edit_lowers_its_own_module_again(held: _Recorded) -> None:
    _check("alpha", ALPHA)
    held.lowered.clear()
    _check("alpha", ALPHA, shapes=SHAPES.replace("r * r", "r * r * 3.0"))
    assert sorted(held.lowered) == IMPORTED[1:]
    held.lowered.clear()
    _check(
        "alpha",
        ALPHA,
        shapes=SHAPES.replace("r * r", "r * r * 3.0"),
        base=BASE.replace("2.0", "4.0"),
    )
    assert held.lowered == ["lib.base:scale"]


def test_private_edit_reuses_callers_but_new_interface_invalidates(
    held: _Recorded,
) -> None:
    base = (
        "define helper(x : Real) : Real !{} =\n    return x * 2.0\n\n"
        + BASE.replace("return x * 2.0", "helper(x)")
    )
    _check("alpha", ALPHA, base=base)
    held.lowered.clear()
    edited = base.replace("return x * 2.0", "let y = x * 3.0\n    return y + 1.0")
    after = _check("alpha", ALPHA, base=edited)
    assert sorted(held.lowered) == ["lib.base:helper", "lib.base:scale"]
    with imported_bodies.using_held_bodies(imported_bodies.ProcessBodies()):
        assert dumps(after) == dumps(_check("alpha", ALPHA, base=edited))
    held.lowered.clear()
    changed = edited.replace("scale(x : Real)", "scale(value : Real)").replace(
        "helper(x)", "helper(value)"
    )
    _check("alpha", ALPHA, base=changed)
    assert sorted(held.lowered) == sorted([*IMPORTED, "lib.base:helper"])


@pytest.mark.parametrize(
    "edited",
    [
        SHAPES.replace(
            "constructor Dot : Shape", "constructor Dot : Int -> Shape"
        ).replace("Dot =>", "Dot(n) =>"),
        SHAPES.replace(
            "export define scaled",
            "define hidden(x : Real) : Real !{} =\n    return x\n\nexport define scaled",
        ),
    ],
)
def test_an_edited_declaration_gives_the_core_of_a_fresh_check(edited: str) -> None:
    _check("alpha", ALPHA)
    after = dumps(_check("alpha", ALPHA, shapes=edited))
    assert _fresh("alpha", ALPHA, shapes=edited) == after


@pytest.mark.parametrize(
    "spaced",
    [
        SHAPES.replace("export define area", "\n# a remark\n\nexport define area"),
        SHAPES.replace("return r * r", "return    r  *  r"),
        SHAPES.replace("        Disc(r) =>\n", "\n        Disc(r)   =>\n\n", 1),
        SHAPES.replace("    B.scale(a)", "    B.scale( a )"),
    ],
    ids=["line", "column", "case", "argument"],
)
def test_a_spacing_edit_reuses_a_body_at_its_new_positions(
    spaced: str, held: _Recorded
) -> None:
    assert spaced != SHAPES
    before = _computation(_check("alpha", ALPHA), "lib.shapes:area")
    held.lowered.clear()
    core = _check("alpha", ALPHA, shapes=spaced)
    assert held.lowered == []
    assert dumps(core) == _fresh("alpha", ALPHA, shapes=spaced)
    assert (dumps(_computation(core, "lib.shapes:area")) == dumps(before)) == (
        "B.scale( a )" in spaced
    )


def test_nodes_at_one_position_that_part_name_none() -> None:
    def place(*lines: int) -> imported_bodies.Place:
        syntax = imported_bodies.ModuleSyntax(
            tuple(_instance("score", line) for line in lines)
        )
        return imported_bodies.Place("root", "root.qvr", {"m": syntax})

    shared = place(3, 3, 5).addresses((3, 0))
    assert len(shared) == 2
    assert place(7, 7, 9).position(shared) == (7, 0)
    assert place(7, 8, 9).position(shared) is None


def test_a_body_that_cannot_be_placed_is_lowered_again(
    monkeypatch: pytest.MonkeyPatch, held: _Recorded
) -> None:
    _check("alpha", ALPHA)
    held.lowered.clear()
    monkeypatch.setattr(imported_bodies.LoweredBody, "at", lambda *_: None)
    core = _check("beta", BETA)
    assert set(IMPORTED) < set(held.lowered)
    assert dumps(core) == _fresh("beta", BETA)


def test_the_kernel_rechecks_a_held_body_it_has_not_passed() -> None:
    core = _check("alpha", ALPHA)
    area = _computation(core, "lib.shapes:area")
    scale = _computation(core, "lib.base:scale")
    wrong = area.with_(body=scale.body)
    broken = core.with_(
        computations=tuple(
            wrong if item is area else item for item in core.computations
        )
    )
    with pytest.raises(KernelError):
        validate_module(broken)


def test_a_passed_body_is_rechecked_where_what_it_read_differs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = _check("alpha", ALPHA)
    rechecked: list[str] = []
    keep = RecordingRegistry.keep

    def record(self: RecordingRegistry, computation: NamedComputation) -> None:
        rechecked.append(computation.name)
        keep(self, computation)

    monkeypatch.setattr(RecordingRegistry, "keep", record)
    validate_module(core)
    assert rechecked == []
    without = core.with_(
        computations=tuple(
            item for item in core.computations if item.name != "lib.shapes:area"
        )
    )
    with pytest.raises(KernelError):
        validate_module(without)


def test_every_table_of_a_registry_is_compared() -> None:
    """A field added to the registry must be read here or named as unread."""
    reported_only = {"instance_names"}
    recorded_on_use = {"type_constructors"}
    compared = {"distribution_families", "bijectors", "layout", "elaborated"}
    tables = {
        "families",
        "constructors",
        "effects",
        "operations",
        "handlers",
        "computations",
        "computation_bodies",
    }
    assert set(KernelRegistry.__field_specs__) == (
        reported_only | recorded_on_use | compared | tables
    )
    view = RecordingRegistry(KernelRegistry())
    assert RecheckReads(view).same_in(KernelRegistry())


def test_the_kernel_rechecks_only_the_bodies_new_to_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _check("alpha", ALPHA)
    rechecked: list[str] = []
    keep = RecordingRegistry.keep

    def record(self: RecordingRegistry, computation: NamedComputation) -> None:
        rechecked.append(computation.name)
        keep(self, computation)

    monkeypatch.setattr(RecordingRegistry, "keep", record)
    _check("beta", BETA)
    assert "twice" in rechecked
    assert not set(IMPORTED) & set(rechecked)


def test_an_instance_written_at_the_roots_request_is_lowered_by_each_root(
    held: _Recorded,
) -> None:
    request = "\nderiving (Eq) for S.Shape\n"
    first = _check("alpha", ALPHA + request)
    assert "lib.shapes:Shape.eq" in {item.name for item in first.computations}
    assert "lib.shapes:Shape.eq" not in held.lowered
    taken = dumps(_check("beta", BETA + request))
    assert _fresh("beta", BETA + request) == taken


def test_a_family_a_held_body_uses_is_declared_with_it() -> None:
    def generated(core: QiecModule) -> list[str]:
        return [item.name for item in core.families if item.name.startswith("__")]

    first = generated(_check("alpha", ALPHA))
    assert first
    assert generated(_check("beta", BETA)) == first


def test_a_body_whose_lowering_leaves_more_behind_is_not_held(
    monkeypatch: pytest.MonkeyPatch, held: _Recorded
) -> None:
    lower = _Elaborator._lower_declared_computation

    def leave(
        self: _Elaborator,
        declaration: QiecComputationDecl,
        name: str,
        telescope: Telescope,
    ) -> NamedComputation:
        computation = lower(self, declaration, name, telescope)
        if name == "lib.shapes:area":
            self._generic_bodies.append(computation)
        return computation

    monkeypatch.setattr(_Elaborator, "_lower_declared_computation", leave)
    # The repeated body is refused as a duplicate, after every one is lowered.
    with pytest.raises(dx.ValidationError, match="duplicate computation"):
        _check("alpha", ALPHA)
    assert "lib.shapes:scaled" in held.lowered
    assert "lib.shapes:area" not in held.lowered


@pytest.fixture
def store(tmp_path: Path) -> ArtifactStore:
    return ArtifactStore(tmp_path / "cache")


def _stored(
    store: ArtifactStore, monkeypatch: pytest.MonkeyPatch, engine: str = "engine"
) -> tuple[StoredBodies, list[str]]:
    """The bodies of a store in a process of its own, with those it lowers."""
    holder = StoredBodies(store, engine)
    lowered: list[str] = []
    keep = holder.keep

    def record(closure: str, bodies: imported_bodies.ModuleBodies) -> None:
        lowered.extend(bodies)
        keep(closure, bodies)

    monkeypatch.setattr(holder, "keep", record)
    return holder, lowered


def test_a_later_process_reads_the_bodies_an_earlier_one_stored(
    store: ArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    for root, text, expected in (
        ("alpha", ALPHA, IMPORTED),
        ("beta", BETA, ["lib.aside:unrelated"]),
        ("beta", BETA, []),
    ):
        holder, lowered = _stored(store, monkeypatch)
        with imported_bodies.using_held_bodies(holder):
            core = _check(root, text)
        assert sorted(lowered) == expected
        assert dumps(core) == _fresh(root, text)


def test_stored_callers_survive_changes_to_the_callees_body(
    store: ArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, _ = _stored(store, monkeypatch)
    with imported_bodies.using_held_bodies(first):
        _check("alpha", ALPHA)
    edited = BASE.replace("return x * 2.0", "let y = x * 3.0\n    return y + 1.0")
    second, lowered = _stored(store, monkeypatch)
    with imported_bodies.using_held_bodies(second):
        after = _check("alpha", ALPHA, base=edited)
    assert lowered == ["lib.base:scale"]
    with imported_bodies.using_held_bodies(imported_bodies.ProcessBodies()):
        assert dumps(after) == dumps(_check("alpha", ALPHA, base=edited))


def test_another_engine_reads_no_stored_body(
    store: ArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    for engine in ("one", "two"):
        holder, lowered = _stored(store, monkeypatch, engine)
        with imported_bodies.using_held_bodies(holder):
            _check("alpha", ALPHA)
        assert sorted(lowered) == IMPORTED


@pytest.mark.parametrize("payload", [b"not json", b"{}", b'{"format": "other"}'])
def test_an_entry_that_does_not_decode_is_made_again(
    store: ArtifactStore, monkeypatch: pytest.MonkeyPatch, payload: bytes
) -> None:
    holder, _ = _stored(store, monkeypatch)
    with imported_bodies.using_held_bodies(holder):
        _check("alpha", ALPHA)
    for entry in store.entries(BODIES_NAMESPACE):
        store.put(BODIES_NAMESPACE, entry.key, payload)
    holder, lowered = _stored(store, monkeypatch)
    with imported_bodies.using_held_bodies(holder):
        core = _check("alpha", ALPHA)
    assert sorted(lowered) == IMPORTED
    assert dumps(core) == _fresh("alpha", ALPHA)


def test_bodies_stored_one_after_another_are_read_together(
    store: ArtifactStore, held: _Recorded
) -> None:
    _check("alpha", ALPHA)
    (bodies,) = (item for item in held.kept if "lib.shapes:area" in item)
    holder = StoredBodies(store, "engine")
    for name, body in bodies.items():
        holder.keep("closure", {name: body})
    assert set(StoredBodies(store, "engine").bodies("closure")) == set(bodies)


def test_bodies_another_version_stored_are_not_read(
    store: ArtifactStore, held: _Recorded, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store holds what one version of Quivers wrote for that version alone,
    though the sources, the kernel ABI and the closure are the same."""
    _check("alpha", ALPHA)
    bodies = held.kept[0]
    StoredBodies(store, engine_module.engine_identity()).keep("closure", bodies)
    again = StoredBodies(store, engine_module.engine_identity())
    assert set(again.bodies("closure")) == set(bodies) != set()
    monkeypatch.setattr(engine_module, "__version__", "0.0.0")
    assert not StoredBodies(store, engine_module.engine_identity()).bodies("closure")


def test_an_entry_that_does_not_decode_is_removed(
    store: ArtifactStore, held: _Recorded
) -> None:
    _check("alpha", ALPHA)
    StoredBodies(store, "engine").keep("closure", held.kept[0])
    (entry,) = store.entries(BODIES_NAMESPACE)
    store.put(BODIES_NAMESPACE, entry.key, b"not json")
    assert not StoredBodies(store, "engine").bodies("closure")
    assert store.entries(BODIES_NAMESPACE) == ()


def _tampered(
    store: ArtifactStore, monkeypatch: pytest.MonkeyPatch, *, addressed: bool
) -> None:
    """Store ``area`` with the body of ``scale``, which has another type."""
    holder, _ = _stored(store, monkeypatch)
    with imported_bodies.using_held_bodies(holder):
        _check("alpha", ALPHA)
    entries = {}
    for entry in store.entries(BODIES_NAMESPACE):
        payload = store.get(BODIES_NAMESPACE, entry.key)
        assert payload is not None
        entries[entry.key] = imported_bodies.decode_bodies(payload)
    bodies = {name: body for held in entries.values() for name, body in held.items()}
    area, scale = bodies["lib.shapes:area"], bodies["lib.base:scale"]
    wrong = imported_bodies.LoweredBody(
        area.computation.with_(body=scale.computation.body),
        area.families,
        {**area.addresses, **scale.addresses} if addressed else {},
        area.references,
    )
    monkeypatch.setattr(imported_bodies, "decode_bodies", lambda _: {**bodies, **new})
    for key, held in entries.items():
        if "lib.shapes:area" in held:
            new = {**held, "lib.shapes:area": wrong}
            store.put(BODIES_NAMESPACE, key, imported_bodies.encode_bodies(new))
    monkeypatch.undo()


def test_the_kernel_refuses_a_stored_body_of_another_type(
    store: ArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tampered(store, monkeypatch, addressed=True)
    with (
        imported_bodies.using_held_bodies(StoredBodies(store, "engine")),
        pytest.raises(KernelError),
    ):
        _check("alpha", ALPHA)
    assert REFUSED_REUSES == ["lib.shapes:area"]
    REFUSED_REUSES.clear()


def test_a_stored_body_without_its_positions_is_made_again(
    store: ArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tampered(store, monkeypatch, addressed=False)
    with imported_bodies.using_held_bodies(StoredBodies(store, "engine")):
        core = _check("alpha", ALPHA)
    assert dumps(core) == _fresh("alpha", ALPHA)


def test_two_packages_share_the_bodies_of_a_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("QVR_CACHE_DIR", str(tmp_path / "shared"))
    library = tmp_path / "library" / "lib"
    library.mkdir(parents=True)
    for name, text in (("base", BASE), ("shapes", SHAPES), ("aside", ASIDE)):
        (library / f"{name}.qvr").write_text(text, encoding="utf-8")
    kept: list[tuple[str, ...]] = []
    keep = StoredBodies.keep

    def record(
        self: StoredBodies, closure: str, bodies: imported_bodies.ModuleBodies
    ) -> None:
        kept.append(tuple(sorted(bodies)))
        keep(self, closure, bodies)

    monkeypatch.setattr(StoredBodies, "keep", record)
    for package, text in (("one", ALPHA), ("two", BETA)):
        root = tmp_path / package / "main.qvr"
        root.parent.mkdir()
        root.write_text(text, encoding="utf-8")
        kept.clear()
        roots = ["--root", str(root.parent), "--root", str(library.parent)]
        assert main(["check", str(root), *roots]) == 0, capsys.readouterr().err
        names = sorted({name for names in kept for name in names})
        assert names == (IMPORTED if package == "one" else ["lib.aside:unrelated"])
