"""An imported body is lowered once and is the same in every program that takes it.

A program that imports a module another program imported takes the module's
lowered bodies from it. These tests hold the two halves of that: the core is
byte for byte the one the program's own lowering gives, wherever the module's
lines fall, and a change to anything a body's lowering reads lowers it again.
"""

from __future__ import annotations

from collections.abc import Iterator

import didactic.api as dx
import pytest

from quivers.dsl import _imported_bodies as imported_bodies
from quivers.dsl.ast_nodes import Statement
from quivers.dsl.ast_nodes.qiec import QiecComputationDecl, QiecEffectInstanceDecl
from quivers.dsl.loading import check_flat_program
from quivers.dsl.modules import MappingLoader, interpret, load_source_graph
from quivers.dsl.parser import parse
from quivers.dsl.qiec_lowering import _Elaborator
from quivers.qiec import KernelError
from quivers.qiec._recheck_reads import RecheckReads, RecordingRegistry
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.module import NamedComputation, QiecModule, validate_module
from quivers.qiec.serialization import dumps
from quivers.qiec.kinds import Telescope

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


@pytest.fixture(autouse=True)
def _no_held_bodies() -> Iterator[None]:
    imported_bodies._BODIES.clear()
    yield
    imported_bodies._BODIES.clear()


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


def _lowered(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the imported bodies a check lowers and holds from here on."""
    names: list[str] = []
    keep = imported_bodies.keep_body

    def record(key: str, body: imported_bodies.LoweredBody) -> None:
        names.append(body.computation.name)
        keep(key, body)

    monkeypatch.setattr("quivers.dsl.qiec_lowering.keep_body", record)
    return names


IMPORTED = [
    "lib.base:scale",
    "lib.shapes:area",
    "lib.shapes:radius",
    "lib.shapes:scaled",
]


def test_a_second_importer_lowers_no_imported_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lowered = _lowered(monkeypatch)
    _check("alpha", ALPHA)
    assert sorted(lowered) == IMPORTED
    lowered.clear()
    _check("beta", BETA)
    assert lowered == ["lib.aside:unrelated"]


def _key(root: str, *extra: Statement, checking: str = "strict") -> str:
    """The key of ``lib.shapes:area`` in a program, with statements added to it."""
    loader = MappingLoader({"lib.base": BASE, "lib.shapes": SHAPES, "lib.aside": ASIDE})
    flat = interpret(load_source_graph(root, loader=loader))
    found = imported_bodies.ImportedBodies(
        flat.module.imported,
        (*flat.module.statements, *extra),
        frozenset({"String.eq"}),
        root="alpha",
        file="alpha.qvr",
        context={"checking": checking},
    ).key("lib.shapes:area")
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


def test_an_instance_the_library_generates_is_in_no_key() -> None:
    assert _key(ALPHA, _instance("String.eq", 1)) == _key(ALPHA)


def test_the_way_a_program_is_checked_is_in_its_keys() -> None:
    assert _key(ALPHA, checking="relaxed") != _key(ALPHA)


def test_a_held_body_is_the_one_the_program_lowers() -> None:
    _check("alpha", ALPHA)
    taken = dumps(_check("beta", BETA))
    imported_bodies._BODIES.clear()
    assert dumps(_check("beta", BETA)) == taken


def test_a_held_body_has_the_importers_source_positions() -> None:
    first = _computation(_check("alpha", ALPHA), "lib.shapes:area")
    second = _computation(_check("beta", BETA), "lib.shapes:area")
    assert second.origin.module == "beta"
    assert second.origin.file == "beta.qvr"
    assert second.origin.line != first.origin.line


def test_an_edit_lowers_what_reaches_it_again(monkeypatch: pytest.MonkeyPatch) -> None:
    _check("alpha", ALPHA)
    lowered = _lowered(monkeypatch)
    _check("alpha", ALPHA, shapes=SHAPES.replace("r * r", "r * r * 3.0"))
    assert sorted(lowered) == IMPORTED[1:]
    lowered.clear()
    _check("alpha", ALPHA, base=BASE.replace("2.0", "4.0"))
    assert sorted(lowered) == IMPORTED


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
    imported_bodies._BODIES.clear()
    assert dumps(_check("alpha", ALPHA, shapes=edited)) == after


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
    compared = {"distribution_families", "bijectors", "axis_erased", "elaborated"}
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


def test_an_instance_written_at_the_roots_request_is_lowered_by_each_root() -> None:
    request = "\nderiving (Eq) for S.Shape\n"
    first = _check("alpha", ALPHA + request)
    assert "lib.shapes:Shape.eq" in {item.name for item in first.computations}
    taken = dumps(_check("beta", BETA + request))
    imported_bodies._BODIES.clear()
    assert dumps(_check("beta", BETA + request)) == taken


def test_a_family_a_held_body_uses_is_declared_with_it() -> None:
    def generated(core: QiecModule) -> list[str]:
        return [item.name for item in core.families if item.name.startswith("__")]

    first = generated(_check("alpha", ALPHA))
    assert first
    assert generated(_check("beta", BETA)) == first


def test_a_body_whose_lowering_leaves_more_behind_is_not_held(
    monkeypatch: pytest.MonkeyPatch,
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
    lowered = _lowered(monkeypatch)
    # The repeated body is refused as a duplicate, after every one is lowered.
    with pytest.raises(dx.ValidationError, match="duplicate computation"):
        _check("alpha", ALPHA)
    assert "lib.shapes:scaled" in lowered
    assert "lib.shapes:area" not in lowered
