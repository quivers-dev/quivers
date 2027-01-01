"""Derivations as lenses for one dependent: composition and restriction.

A derivation relates source symbols to target symbols. Successive
derivations compose as relations, with each symbol of a release a step does
not consume left where it is; the restriction to a dependent's uses keeps
only followable pairs (``same``, ``renamed``, ``adapted`` at most minor),
must give each used symbol one image, and reports every other use with the
derivation's reason. Each test names the mutation it rejects.
"""

from __future__ import annotations

import itertools
import random

import pytest

from quivers.packages.derivation_lens import (
    ComposedDerivation,
    DerivationDrop,
    DerivationMigrationError,
    DerivationPair,
    DerivationRelease,
    DerivationStep,
    DerivationSymbol,
    Relation,
    compose,
    endpoint_label,
    followable,
    restrict,
    TargetDependency,
    plan_manifest_edit,
    restricted_lens,
)
from quivers.packages.interface import InterfaceSymbol, PackageInterface
from quivers.packages.manifest import IndexSource, PackageSource, parse_manifest
from quivers.packages.versions import ChangeLevel, Version


def _release(name: str, version: str = "0.1.0") -> DerivationRelease:
    return DerivationRelease(
        uri=f"at://did:plc:x/dev.quivers.package.version/{name}:{version}",
        cid=f"cid-{name}-{version}",
        name=name,
        version=Version.parse(version),
    )


A = _release("models")
CORE = _release("core")
FMRI = _release("fmri")
EEG = _release("eeg")
NEXT = _release("core2")


def _symbol(
    release: DerivationRelease, path: str, identity: str, body: str = ""
) -> DerivationSymbol:
    return DerivationSymbol(
        release=release,
        path=path,
        kind="computation",
        identity=identity,
        body=body or identity,
    )


def _built(symbol: DerivationSymbol, *, type_: str = "t") -> InterfaceSymbol:
    return InterfaceSymbol(
        path=symbol.path,
        kind=symbol.kind,
        module=symbol.path.rsplit(".", 1)[0],
        identity=symbol.identity,
        body=symbol.body,
        type=type_,
    )


def _label(
    source: InterfaceSymbol, target: InterfaceSymbol
) -> tuple[Relation | None, ChangeLevel]:
    if source.kind != target.kind:
        return None, "none"
    if (source.identity, source.body) == (target.identity, target.body):
        same = source.path.rsplit(".", 1)[-1] == target.path.rsplit(".", 1)[-1]
        return ("same" if same else "renamed"), "none"
    if source.type != target.type:
        return "adapted", "major"
    return "adapted", "patch"


F = _symbol(A, "models.a.f", "f")
G = _symbol(A, "models.a.g", "g")
H = _symbol(A, "models.b.h", "h")
K = _symbol(A, "models.b.k", "k")
DROPPED = _symbol(A, "models.b.mode", "mode")
CORE_F = _symbol(CORE, "core.x.f", "f")
CORE_G2 = _symbol(CORE, "core.x.g2", "g")
FMRI_H = _symbol(FMRI, "fmri.hrf.h", "h")
CORE_H = _symbol(CORE, "core.k.h", "h")
EEG_K = _symbol(EEG, "eeg.fwd.k", "k2")

SPLIT = DerivationStep(
    claim="at://did:plc:x/dev.quivers.package.derivation/split",
    sources=(A,),
    targets=(CORE, FMRI, EEG),
    pairs=(
        DerivationPair(source=F, target=CORE_F),
        DerivationPair(source=G, target=CORE_G2),
        DerivationPair(source=H, target=FMRI_H),
        DerivationPair(source=H, target=CORE_H),
        DerivationPair(source=K, target=EEG_K),
    ),
    dropped=(
        DerivationDrop(
            symbol=DROPPED,
            reason="each package fixes its modality",
            superseded_by=(EEG_K,),
        ),
    ),
)


def _restrict(
    composed: ComposedDerivation,
    used: list[str],
    *,
    prefer: tuple[str, ...] = (),
    types: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, str], dict[str, tuple[str, ...]]]:
    sources = {s.path: _built(s) for s in (F, G, H, K, DROPPED)}
    targets = {
        (pair.target.release.uri, pair.target.path): _built(
            pair.target, type_=(types or {}).get(pair.target.path, "t")
        )
        for pair in composed.pairs
    }
    restriction = restrict(composed, used, sources, targets, _label, prefer=prefer)
    return (
        {image.source: image.target for image in restriction.images},
        restriction.reasons(),
        {item.source: item.targets for item in restriction.ambiguous},
    )


def test_one_derivation_composes_to_itself_with_its_drops() -> None:
    composed = compose([SPLIT])
    assert composed.sources == (A,)
    assert {release.name for release in composed.targets} == {"core", "fmri", "eeg"}
    assert {(p.source.path, p.target.path) for p in composed.pairs} == {
        (p.source.path, p.target.path) for p in SPLIT.pairs
    }
    (lost,) = composed.lost
    assert lost.symbol == DROPPED
    assert lost.reason == (
        f"dropped in the derivation {SPLIT.claim}: each package fixes its modality "
        "(superseded by eeg.fwd.k)"
    )


def test_a_used_symbol_maps_to_its_one_followable_image() -> None:
    images, reasons, ambiguous = _restrict(
        compose([SPLIT]), ["models.a.f", "models.a.g"]
    )
    assert images == {"models.a.f": "core.x.f", "models.a.g": "core.x.g2"}
    assert reasons == {} and ambiguous == {}


def test_a_major_adapted_use_is_unmigratable_with_its_reason() -> None:
    # Mutation caught: migrating every pair regardless of its change level.
    images, reasons, _ = _restrict(
        compose([SPLIT]), ["models.b.k"], types={"eeg.fwd.k": "changed"}
    )
    assert images == {}
    assert reasons["models.b.k"].startswith(
        f"the derivation {SPLIT.claim} relates it only to eeg.fwd.k (adapted with a "
        "major change)"
    )


def test_a_minor_or_patch_adapted_use_is_followed() -> None:
    images, reasons, _ = _restrict(compose([SPLIT]), ["models.b.k"])
    assert images == {"models.b.k": "eeg.fwd.k"} and reasons == {}


def test_a_duplicated_use_is_ambiguous_until_a_target_is_chosen() -> None:
    # Mutation caught: choosing the first target of a duplication.
    images, _, ambiguous = _restrict(compose([SPLIT]), ["models.b.h"])
    assert images == {}
    assert ambiguous == {"models.b.h": ("core.k.h", "fmri.hrf.h")}
    images, _, ambiguous = _restrict(compose([SPLIT]), ["models.b.h"], prefer=("fmri",))
    assert images == {"models.b.h": "fmri.hrf.h"} and ambiguous == {}
    _, _, ambiguous = _restrict(
        compose([SPLIT]), ["models.b.h"], prefer=("fmri", "core")
    )
    assert ambiguous == {"models.b.h": ("core.k.h", "fmri.hrf.h")}


def test_dropped_and_unaccounted_uses_carry_the_derivation_reason() -> None:
    partial = SPLIT.with_(pairs=SPLIT.pairs[:1])
    _, reasons, _ = _restrict(compose([partial]), ["models.b.mode", "models.a.g"])
    assert reasons["models.b.mode"].startswith(
        f"dropped in the derivation {SPLIT.claim}"
    )
    assert reasons["models.a.g"] == (
        f"the derivation {SPLIT.claim} does not account for models.a.g"
    )


def test_a_record_that_disagrees_with_the_build_is_refused() -> None:
    # Mutation caught: trusting the recorded identity over the built one.
    composed = compose([SPLIT])
    sources = {F.path: _built(F).with_(identity="other")}
    targets = {(CORE.uri, CORE_F.path): _built(CORE_F)}
    with pytest.raises(DerivationMigrationError, match="migration-inconsistent"):
        restrict(composed, [F.path], sources, targets, _label)


def test_successive_derivations_compose_and_leave_other_releases_in_place() -> None:
    # A second derivation moves core onward; fmri and eeg stay where they are.
    onward = DerivationStep(
        claim="at://did:plc:x/dev.quivers.package.derivation/onward",
        sources=(CORE,),
        targets=(NEXT,),
        pairs=(
            DerivationPair(source=CORE_F, target=_symbol(NEXT, "core2.f", "f")),
            DerivationPair(
                source=CORE_G2, target=_symbol(NEXT, "core2.g", "g-adapted")
            ),
        ),
        dropped=(DerivationDrop(symbol=CORE_H, reason="moved to fmri only"),),
    )
    composed = compose([SPLIT, onward])
    assert composed.sources == (A,)
    assert {release.name for release in composed.targets} == {"core2", "fmri", "eeg"}
    assert {(p.source.path, p.target.path) for p in composed.pairs} == {
        ("models.a.f", "core2.f"),
        ("models.a.g", "core2.g"),
        ("models.b.h", "fmri.hrf.h"),
        ("models.b.k", "eeg.fwd.k"),
    }
    # The label is recomputed at the endpoints: g was renamed, then adapted.
    images, _, ambiguous = _restrict(composed, ["models.a.f", "models.b.h"])
    assert images == {"models.a.f": "core2.f", "models.b.h": "fmri.hrf.h"}
    assert ambiguous == {}


def test_a_symbol_lost_at_a_later_step_carries_that_step_reason() -> None:
    onward = DerivationStep(
        claim="at://did:plc:x/dev.quivers.package.derivation/onward",
        sources=(FMRI,),
        targets=(NEXT,),
        dropped=(DerivationDrop(symbol=FMRI_H, reason="retired"),),
    )
    composed = compose([SPLIT, onward])
    images, reasons, _ = _restrict(composed, ["models.b.h"])
    # h still reaches core through the first step's duplicate.
    assert images == {"models.b.h": "core.k.h"} and reasons == {}
    lone = SPLIT.with_(pairs=SPLIT.pairs[2:3])
    composed = compose([lone, onward])
    (lost,) = [item for item in composed.lost if item.symbol == H]
    assert lost.reason == f"dropped in the derivation {onward.claim}: retired"


def test_consuming_a_release_twice_or_composing_nothing_is_refused() -> None:
    with pytest.raises(DerivationMigrationError, match="source of two"):
        compose([SPLIT, SPLIT])
    with pytest.raises(DerivationMigrationError, match="at least one"):
        compose([])


def test_two_records_of_one_symbol_must_agree() -> None:
    onward = DerivationStep(
        claim="at://did:plc:x/dev.quivers.package.derivation/onward",
        sources=(CORE,),
        targets=(NEXT,),
        pairs=(
            DerivationPair(
                source=CORE_F.with_(identity="forged"),
                target=_symbol(NEXT, "core2.f", "f"),
            ),
        ),
    )
    with pytest.raises(DerivationMigrationError, match="do not describe one release"):
        compose([SPLIT, onward])


@pytest.mark.parametrize(
    ("relation", "change", "expected"),
    [
        ("same", "none", True),
        ("renamed", "none", True),
        ("adapted", "patch", True),
        ("adapted", "minor", True),
        ("adapted", "major", False),
    ],
)
def test_followable_pairs(
    relation: Relation, change: ChangeLevel, expected: bool
) -> None:
    assert followable(relation, change) is expected


def test_the_restricted_lens_relates_sources_to_chosen_targets() -> None:
    composed = compose([SPLIT])
    sources = {s.path: _built(s) for s in (F, G, H)}
    targets = {
        (p.target.release.uri, p.target.path): _built(p.target) for p in composed.pairs
    }
    restriction = restrict(
        composed, [F.path, G.path, H.path], sources, targets, _label, prefer=("fmri",)
    )
    old = PackageInterface(
        package="models", version=A.version, symbols=tuple(sources.values())
    )
    new = tuple(
        PackageInterface(
            package=release.name,
            version=release.version,
            symbols=tuple(
                built for (uri, _), built in targets.items() if uri == release.uri
            ),
        )
        for release in (CORE, FMRI)
    )
    lens = restricted_lens(restriction, (old,), new, "models@0.1.0..core, fmri")
    assert lens.image(F.path) == "core.x.f"
    assert lens.image(G.path) == "core.x.g2"
    assert lens.image(H.path) == "fmri.hrf.h"


# -- composition against brute force -------------------------------------------

_RELEASES = (A, CORE, NEXT)
_SYMBOLS = {
    release.uri: tuple(
        _symbol(release, f"{release.name}.s{i}", f"{release.name}{i}") for i in range(3)
    )
    for release in _RELEASES
}


_GRID = [(a, b) for a in range(3) for b in range(3)]
_DRAWS = random.Random(20261215)
_RELATIONS = [
    (
        frozenset(pair for pair in _GRID if _DRAWS.random() < 0.4),
        frozenset(pair for pair in _GRID if _DRAWS.random() < 0.4),
    )
    for _ in range(200)
]


@pytest.mark.parametrize(("first", "second"), _RELATIONS)
def test_composition_is_relational(
    first: frozenset[tuple[int, int]], second: frozenset[tuple[int, int]]
) -> None:
    # Mutation caught: a composite that is not R1;R2 on the consumed release.
    one = DerivationStep(
        claim="c1",
        sources=(A,),
        targets=(CORE,),
        pairs=tuple(
            DerivationPair(source=_SYMBOLS[A.uri][a], target=_SYMBOLS[CORE.uri][b])
            for a, b in sorted(first)
        ),
    )
    two = DerivationStep(
        claim="c2",
        sources=(CORE,),
        targets=(NEXT,),
        pairs=tuple(
            DerivationPair(source=_SYMBOLS[CORE.uri][b], target=_SYMBOLS[NEXT.uri][c])
            for b, c in sorted(second)
        ),
    )
    composed = compose([one, two])
    expected = {
        (a, c) for (a, b), (b2, c) in itertools.product(first, second) if b == b2
    }
    assert {
        (int(p.source.path[-1]), int(p.target.path[-1])) for p in composed.pairs
    } == expected
    covered = {a for a, _ in expected}
    assert {int(item.symbol.path[-1]) for item in composed.lost} == (
        {a for a, _ in first} - covered
    )


# -- manifest edits -------------------------------------------------------------

MANIFEST = """[package]
name = "app"
version = "0.1.0"
modules = ["app.run"]

[indexes]
main = "at://index.test"

[dependencies]
# the models we fit
models = { version = "0.1.0", package = "@did:plc:asw/models" }
core = { version = "0.0.5", index = "main" }
std_extra = { path = "../extra" }

[features]
full = ["models"]
"""


def test_manifest_edit_adds_used_targets_raises_minima_and_removes_sources() -> None:
    # Mutation caught: adding every target, or removing a source still needed.
    manifest = parse_manifest(MANIFEST)
    edit = plan_manifest_edit(
        manifest,
        [
            TargetDependency(
                name="fmri", version=Version.parse("0.1.0"), publisher="did:plc:qd"
            ),
            TargetDependency(
                name="core",
                version=Version.parse("0.1.0"),
                publisher="did:plc:qd",
                index="main",
            ),
        ],
        ["models", "absent"],
    )
    assert [item.name for item in edit.added] == ["fmri"]
    assert [item.name for item in edit.raised] == ["core"]
    assert [item.render() for item in edit.removed] == ["models"]
    assert edit.render() == (
        "remove models; add fmri 0.1.0 (@did:plc:qd); raise core 0.1.0 (index main)"
    )
    text = edit.apply(MANIFEST, where="qvr.toml")
    edited = parse_manifest(text)
    assert edited.dependency("models") is None
    fmri = edited.dependency("fmri")
    assert fmri is not None and isinstance(fmri.source, PackageSource)
    assert (fmri.source.publisher, fmri.source.minimum) == (
        "did:plc:qd",
        Version.parse("0.1.0"),
    )
    core = edited.dependency("core")
    assert core is not None and isinstance(core.source, IndexSource)
    assert core.source.minimum == Version.parse("0.1.0")
    assert "# the models we fit" in text
    assert "full = []" in text


def test_a_target_already_at_its_minimum_or_from_a_path_is_left_alone() -> None:
    manifest = parse_manifest(MANIFEST)
    edit = plan_manifest_edit(
        manifest,
        [
            TargetDependency(
                name="core", version=Version.parse("0.0.5"), publisher="did:plc:qd"
            ),
            TargetDependency(
                name="std_extra", version=Version.parse("1.0.0"), publisher="d"
            ),
        ],
        [],
    )
    assert edit.is_empty()
    assert edit.apply(MANIFEST, where="qvr.toml") == MANIFEST


# -- the label function ---------------------------------------------------------


def _endpoint(path: str, **facts: str | bool) -> InterfaceSymbol:
    base: dict[str, str | bool] = {
        "kind": "computation",
        "identity": "i",
        "body": "b",
        "type": "t",
    }
    base.update(facts)
    return InterfaceSymbol(
        path=path,
        module=path.rsplit(".", 1)[0],
        kind=str(base["kind"]),
        identity=str(base["identity"]),
        body=str(base["body"]),
        type=str(base["type"]),
        fitted=bool(base.get("fitted", False)),
    )


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (_endpoint("q.m.f"), ("same", "none")),
        (_endpoint("q.n.g"), ("renamed", "none")),
        (_endpoint("q.m.f", identity="j", body="c"), ("adapted", "patch")),
        (_endpoint("q.m.f", identity="j", type="u"), ("adapted", "major")),
        (_endpoint("q.m.f", kind="family"), (None, "none")),
    ],
)
def test_labels_are_functions_of_the_endpoints(
    target: InterfaceSymbol, expected: tuple[Relation | None, ChangeLevel]
) -> None:
    # Mutation caught: a label that ignores the local name, the body, or the type.
    assert endpoint_label(_endpoint("p.m.f"), target) == expected


def test_a_fitted_program_body_change_is_minor() -> None:
    source = _endpoint("p.m.fit", kind="program", fitted=True)
    target = _endpoint("q.m.fit", kind="program", fitted=True, identity="j", body="c")
    assert endpoint_label(source, target) == ("adapted", "minor")
