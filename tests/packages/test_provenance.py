"""The pure provenance core: labels, derivation checks, composition, lineages, trust.

Every test names the mutation it rejects: each builds a consistent object,
checks it is accepted, then applies one mutation and checks the exact code
the mutation must produce.
"""

from __future__ import annotations

from collections.abc import Callable

import didactic.api as dx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quivers.packages.atindex import PublishedVersion
from quivers.packages.atnames import PackageName, package_uri
from quivers.packages.index import IndexEntry, IndexRequirement
from quivers.packages.interface import InterfaceSymbol
from quivers.packages.lockfile import LockedData, LockedModule
from quivers.packages.provenance import (
    Attestation,
    ClaimRelease,
    Component,
    ComponentRelation,
    Derivation,
    Drop,
    Endorsement,
    Evidence,
    Export,
    FileSource,
    FromFile,
    LineageError,
    MemberEdge,
    MemberVia,
    ModuleRef,
    Pair,
    Problem,
    Relation,
    ReleasePair,
    Revocation,
    StrongRef,
    Succession,
    Symbol,
    Verdict,
    WithinVersionPair,
    Witness,
    WorkspaceDerivation,
    WorkspaceKind,
    Change,
    change_level,
    check_derivation,
    check_workspace_derivation,
    claim_relation,
    compose,
    content_differences,
    coverage,
    did_of,
    establish,
    export_digest,
    identical_modules,
    infer_pairs,
    label,
    labelled,
    lineage_of,
    lineage_order,
    lineage_releases,
    lineages,
    member_relation,
    module_of,
    module_projection,
    package_projection,
    prov_document,
    trace,
    version_relation,
)
from quivers.packages.versions import Version

ALICE = "did:plc:alice"
BOB = "did:plc:bob"
CAROL = "did:plc:carol"
INDEX = "did:plc:index"
OTHER_INDEX = "did:plc:otherindex"


def _symbol(
    path: str,
    kind: str,
    identity: str,
    body: str = "",
    *,
    type: str = "t",
    fitted: bool = False,
) -> InterfaceSymbol:
    return InterfaceSymbol(
        path=path,
        kind=kind,
        module=module_of(path, kind),
        identity=identity,
        body=body or identity,
        type=type,
        fitted=fitted,
    )


def _ref(did: str, rkey: str, cid: str = "") -> StrongRef:
    return StrongRef(
        uri=f"at://{did}/dev.quivers.package.version/{rkey}", cid=cid or f"cid-{rkey}"
    )


SOURCE_REF = _ref(BOB, "response_models@0.1.0")
READING_REF = _ref(ALICE, "reading@0.1.0")
NOISE_REF = _ref(ALICE, "noise@0.1.0")
CLAIM_REF = StrongRef(
    uri=f"at://{ALICE}/dev.quivers.package.derivation/3k1", cid="cid-claim"
)

SOURCE = (
    _symbol("response_models.likelihood.Problem", "family", "P"),
    _symbol("response_models.likelihood.ClockProblem", "constructor", "C"),
    _symbol("response_models.likelihood.reading", "computation", "R"),
    _symbol("response_models.likelihood.noise", "computation", "N"),
    _symbol("response_models.likelihood.predict", "computation", "X", type="t1"),
    _symbol("response_models.likelihood.fit.sigma", "site:sample", "S"),
)
READING = (
    _symbol("reading.models.Problem", "family", "P"),
    _symbol("reading.models.ClockProblem", "constructor", "C"),
    _symbol("reading.models.read", "computation", "R"),
)
NOISE = (
    _symbol("noise.models.noise", "computation", "N"),
    _symbol("noise.models.predict", "computation", "X2", type="t2"),
    _symbol("noise.models.fit.sigma", "site:sample", "S2", type="t"),
)
INTERFACES = {
    SOURCE_REF.uri: SOURCE,
    READING_REF.uri: READING,
    NOISE_REF.uri: NOISE,
}
RECORDS = {
    item.uri: item.cid for item in (SOURCE_REF, READING_REF, NOISE_REF, CLAIM_REF)
}


def _release(ref: StrongRef, symbols: tuple[InterfaceSymbol, ...]) -> ClaimRelease:
    name, _, version = ref.uri.rpartition("/")[2].partition("@")
    return ClaimRelease(
        ref=ref,
        name=name,
        version=version,
        exports=export_digest(Export.of(symbol) for symbol in symbols),
    )


def _pair(
    source: InterfaceSymbol,
    target: InterfaceSymbol,
    *,
    source_release: int = 0,
    target_release: int = 0,
) -> Pair:
    relation = label(Export.of(source), Export.of(target))
    assert relation is not None
    return Pair(
        source=Symbol.of(source_release, Export.of(source)),
        target=Symbol.of(target_release, Export.of(target)),
        relation=relation,
        change=change_level(source, target) if relation == "adapted" else None,
    )


def _split() -> Derivation:
    """Bob's ``response_models`` split into Alice's ``reading`` and ``noise``.

    ``predict`` is adapted with a major change; the sampled ``sigma`` of
    ``fit`` is dropped, superseded by the noise package's own site.
    """
    pairs = infer_pairs((SOURCE,), (READING, NOISE))
    pairs += (_pair(SOURCE[4], NOISE[1], target_release=1),)
    return Derivation(
        claim=CLAIM_REF,
        author=ALICE,
        sources=(_release(SOURCE_REF, SOURCE),),
        targets=(_release(READING_REF, READING), _release(NOISE_REF, NOISE)),
        pairs=pairs,
        dropped=(
            Drop(
                symbol=Symbol.of(0, Export.of(SOURCE[5])),
                reason="the noise model fixes its own scale prior",
                superseded_by=(Symbol.of(1, Export.of(NOISE[2])),),
            ),
        ),
        complete=(0,),
    )


def _codes(
    claim: Derivation,
    *,
    interfaces: dict[str, tuple[InterfaceSymbol, ...]] | None = None,
    blobs: dict[str, str] | None = None,
    others: tuple[Derivation, ...] = (),
) -> list[str]:
    found = check_derivation(
        claim, records=RECORDS, interfaces=interfaces, blobs=blobs, others=others
    )
    return [problem.code for problem in found]


def _source_level(
    claim: Derivation,
    *,
    blobs: dict[str, str] | None = None,
    others: tuple[Derivation, ...] = (),
) -> list[str]:
    return _codes(claim, interfaces=INTERFACES, blobs=blobs, others=others)


# -- labels --------------------------------------------------------------------------


def _export(
    path: str, kind: str = "computation", identity: str = "I", body: str = "B"
) -> Export:
    return Export(path=path, kind=kind, identity=identity, body=body)


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        (_export("a.m.f"), _export("b.n.f"), "same"),
        (_export("a.m.f"), _export("a.m.g"), "renamed"),
        (_export("a.m.f"), _export("a.m.f", body="B2"), "adapted"),
        (_export("a.m.f"), _export("a.m.f", identity="I2"), "adapted"),
        (_export("a.m.f"), _export("a.m.f", kind="family"), None),
    ],
)
def test_labels_follow_the_endpoints(
    source: Export, target: Export, expected: str | None
) -> None:
    assert label(source, target) == expected


def test_nested_symbols_take_their_label_as_local_name() -> None:
    site = _export("pkg.mod.program.sigma", kind="site:sample")
    assert site.module == "pkg.mod"
    assert site.local_name == "sigma"
    assert module_of("pkg.mod.f", "computation") == "pkg.mod"


def test_change_levels_follow_the_bump_rules() -> None:
    old = _symbol("p.m.f", "computation", "I", "B")
    assert change_level(old, _symbol("p.m.f", "computation", "I", "B2")) == "patch"
    assert (
        change_level(old, _symbol("p.m.f", "computation", "I", "B2", fitted=True))
        == "minor"
    )
    assert (
        change_level(old, _symbol("p.m.f", "computation", "I", "B2", type="u"))
        == "major"
    )
    with pytest.raises(ValueError, match="renamed, not adapted"):
        change_level(old, _symbol("p.m.g", "computation", "I", "B"))
    with pytest.raises(ValueError, match="a kind change"):
        change_level(old, _symbol("p.m.f", "family", "I", "B"))


def test_export_digest_depends_on_every_field() -> None:
    exports = [Export.of(symbol) for symbol in SOURCE]
    digest = export_digest(exports)
    assert digest.count == len(SOURCE)
    assert export_digest(reversed(exports)) == digest
    for field in ("path", "kind", "identity", "body"):
        changed = [exports[0].with_(**{field: "other"}), *exports[1:]]
        assert export_digest(changed).digest != digest.digest, field


# -- derivation consistency (D1 to D8) -----------------------------------------------


def test_a_consistent_split_passes_at_both_levels() -> None:
    claim = _split()
    assert _codes(claim) == []
    assert _source_level(claim) == []
    assert claim.parties() == (BOB,)


def test_stale_reference() -> None:
    claim = _split()
    edited = {**RECORDS, SOURCE_REF.uri: "cid-edited"}
    found = check_derivation(claim, records=edited)
    assert [problem.code for problem in found] == ["provenance-stale-ref"]
    assert SOURCE_REF.uri in found[0].message
    deleted = {uri: cid for uri, cid in RECORDS.items() if uri != NOISE_REF.uri}
    assert [p.code for p in check_derivation(claim, records=deleted)] == [
        "provenance-stale-ref"
    ]


def test_targets_belong_to_the_author() -> None:
    claim = _split().with_(author=CAROL)
    assert _codes(claim) == ["provenance-not-author", "provenance-not-author"]


def test_unknown_symbol() -> None:
    claim = _split()
    absent = claim.pairs[0].with_(
        source=claim.pairs[0].source.with_(path="response_models.likelihood.Gone"),
        target=claim.pairs[0].target.with_(path="reading.models.Gone"),
    )
    mutated = claim.with_(pairs=(absent, *claim.pairs[1:]))
    assert "provenance-unknown-symbol" in _source_level(mutated)
    forged = claim.pairs[0].with_(
        source=claim.pairs[0].source.with_(identity="forged"),
        target=claim.pairs[0].target.with_(identity="forged"),
    )
    mutated = claim.with_(pairs=(forged, *claim.pairs[1:]))
    assert "provenance-unknown-symbol" in _source_level(mutated)
    superseding = claim.dropped[0].with_(
        superseded_by=(Symbol.of(1, _export("noise.models.nothing")),)
    )
    mutated = claim.with_(dropped=(superseding,))
    assert _source_level(mutated) == ["provenance-unknown-symbol"]


@pytest.mark.parametrize("path", ["noise.models.absent", "noise.models.noise"])
def test_adapted_pair_requires_built_endpoints(path: str) -> None:
    claim = _split()
    index = _index_of(claim, "noise.models.predict")
    pair = claim.pairs[index]
    pairs = list(claim.pairs)
    pairs[index] = pair.with_(
        source=pair.source.with_(path="response_models.likelihood.noise"),
        target=pair.target.with_(path=path),
    )
    assert "provenance-unknown-symbol" in _source_level(claim.with_(pairs=tuple(pairs)))


def _relabel(
    claim: Derivation, index: int, relation: Relation, change: Change | None
) -> Derivation:
    pairs = list(claim.pairs)
    pairs[index] = pairs[index].with_(relation=relation, change=change)
    return claim.with_(pairs=tuple(pairs))


def _index_of(claim: Derivation, target_path: str) -> int:
    return next(
        i for i, pair in enumerate(claim.pairs) if pair.target.path == target_path
    )


@pytest.mark.parametrize(
    ("target", "relation", "change", "level", "code"),
    [
        ("reading.models.read", "same", None, "record", "provenance-label-false"),
        ("reading.models.Problem", "renamed", None, "record", "provenance-label-false"),
        ("noise.models.predict", "renamed", None, "record", "provenance-label-false"),
        ("noise.models.predict", "adapted", None, "record", "provenance-change-false"),
        (
            "noise.models.predict",
            "adapted",
            "minor",
            "source",
            "provenance-change-false",
        ),
        (
            "reading.models.Problem",
            "same",
            "patch",
            "record",
            "provenance-change-false",
        ),
    ],
)
def test_labels_are_functions_of_endpoints(
    target: str, relation: Relation, change: Change | None, level: str, code: str
) -> None:
    claim = _split()
    mutated = _relabel(claim, _index_of(claim, target), relation, change)
    found = _source_level(mutated) if level == "source" else _codes(mutated)
    assert code in found
    if level == "source":
        assert _codes(mutated) == []


def test_kind_change_is_not_a_pair() -> None:
    claim = _split()
    family = Symbol.of(0, Export.of(READING[0]))
    computation = Symbol.of(0, Export.of(SOURCE[2]))
    bad = Pair(source=computation, target=family, relation="adapted", change="major")
    assert "provenance-kind-change" in _codes(claim.with_(pairs=(*claim.pairs, bad)))


def test_hidden_identity() -> None:
    claim = _split()
    index = _index_of(claim, "reading.models.read")
    removed = claim.with_(pairs=claim.pairs[:index] + claim.pairs[index + 1 :])
    found = check_derivation(removed, records=RECORDS, interfaces=INTERFACES)
    assert [problem.code for problem in found] == [
        "provenance-hidden-identity",
        "provenance-incomplete",
    ]
    assert "response_models.likelihood.reading" in found[0].message
    partial = removed.with_(complete=())
    assert _source_level(partial) == ["provenance-hidden-identity"]
    relabelled = _relabel(claim, index, "adapted", "patch")
    assert "provenance-label-false" in _codes(relabelled)


def test_drop_and_pair_conflict() -> None:
    claim = _split()
    dropped = Drop(symbol=claim.pairs[0].source, reason="unused")
    within = claim.with_(dropped=(*claim.dropped, dropped))
    assert "provenance-drop-conflict" in _codes(within)
    other = Derivation(
        claim=StrongRef(
            uri=f"at://{ALICE}/dev.quivers.package.derivation/3k2", cid="c2"
        ),
        author=ALICE,
        sources=claim.sources,
        targets=(claim.targets[0],),
        dropped=(dropped,),
    )
    found = check_derivation(claim, records=RECORDS, others=(other,))
    assert [problem.code for problem in found] == ["provenance-drop-conflict"]
    assert other.claim.uri in found[0].message


def test_complete_coverage() -> None:
    claim = _split()
    index = _index_of(claim, "noise.models.predict")
    partial = claim.with_(pairs=claim.pairs[:index] + claim.pairs[index + 1 :])
    found = check_derivation(partial, records=RECORDS, interfaces=INTERFACES)
    assert [problem.code for problem in found] == ["provenance-incomplete"]
    assert "response_models.likelihood.predict" in found[0].message
    assert "provenance-incomplete" in _codes(partial)
    rest = Derivation(
        claim=StrongRef(
            uri=f"at://{ALICE}/dev.quivers.package.derivation/3k2", cid="c2"
        ),
        author=ALICE,
        sources=claim.sources,
        targets=claim.targets,
        pairs=(claim.pairs[index],),
    )
    assert (
        check_derivation(
            partial, records=RECORDS, interfaces=INTERFACES, others=(rest,)
        )
        == ()
    )
    assert check_derivation(partial, records=RECORDS, others=(rest,)) == ()
    unrecorded = partial.with_(sources=(partial.sources[0].with_(exports=None),))
    assert _codes(unrecorded, others=(rest,)) == ["provenance-incomplete"]


def test_coverage_reports_the_unaccounted_symbols() -> None:
    claim = _split()
    index = _index_of(claim, "noise.models.predict")
    partial = claim.with_(pairs=claim.pairs[:index] + claim.pairs[index + 1 :])
    found = coverage(SOURCE_REF, [partial], exports=[Export.of(s) for s in SOURCE])
    assert found.unaccounted == ("response_models.likelihood.predict",)
    assert found.fraction == pytest.approx(5 / 6, abs=0)
    assert not found.complete
    assert coverage(SOURCE_REF, [claim], count=6).complete
    with pytest.raises(ValueError, match="needs its exports or a count"):
        coverage(SOURCE_REF, [claim])


def test_export_digest() -> None:
    claim = _split()
    short = export_digest(Export.of(symbol) for symbol in SOURCE[:-1])
    for recorded in (short, short.with_(count=6)):
        mutated = claim.with_(sources=(claim.sources[0].with_(exports=recorded),))
        assert _source_level(mutated) == ["provenance-exports-mismatch"]


def test_malformed_indexes_are_refused() -> None:
    claim = _split()
    out_of_range = claim.pairs[0].with_(target=claim.pairs[0].target.with_(release=2))
    assert _codes(claim.with_(pairs=(out_of_range,))) == ["provenance-malformed"]
    assert _codes(claim.with_(complete=(3,))) == ["provenance-malformed"]
    assert _codes(claim.with_(sources=(), pairs=(), dropped=(), complete=())) == [
        "provenance-malformed"
    ]


def test_file_sources_are_pinned_by_blob() -> None:
    source = FileSource(
        git="https://example.org/models.git",
        commit="a" * 40,
        path="models/reading.py",
        blob="b" * 40,
        anchor="ReadingModel",
    )
    claim = Derivation(
        claim=CLAIM_REF,
        author=ALICE,
        targets=(_release(READING_REF, READING),),
        file_sources=(source,),
        from_files=(FromFile(file=0, target=Symbol.of(0, Export.of(READING[2]))),),
    )
    assert claim.parties() == ()
    assert _source_level(claim, blobs={source.key: source.blob}) == []
    assert _codes(claim, blobs={source.key: "c" * 40}) == ["provenance-stale-ref"]
    assert _codes(claim, blobs={}) == ["provenance-stale-ref"]
    wrong = claim.with_(from_files=(claim.from_files[0].with_(file=1),))
    assert _codes(wrong) == ["provenance-malformed"]


# -- composition ---------------------------------------------------------------------


def test_claim_relation_and_projections() -> None:
    claim = _split()
    relation = claim_relation(claim)
    assert package_projection(relation) == {
        ReleasePair(source=SOURCE_REF.uri, target=READING_REF.uri),
        ReleasePair(source=SOURCE_REF.uri, target=NOISE_REF.uri),
    }
    assert module_projection(relation) == {
        (
            ModuleRef(release=SOURCE_REF.uri, module="response_models.likelihood"),
            ModuleRef(release=READING_REF.uri, module="reading.models"),
        ),
        (
            ModuleRef(release=SOURCE_REF.uri, module="response_models.likelihood"),
            ModuleRef(release=NOISE_REF.uri, module="noise.models"),
        ),
    }
    pairs = module_projection(relation)
    source_module = ModuleRef(
        release=SOURCE_REF.uri, module="response_models.likelihood"
    )
    reading_module = ModuleRef(release=READING_REF.uri, module="reading.models")
    cores = {source_module: "core1", reading_module: "core1"}
    assert identical_modules(pairs, cores) == {(source_module, reading_module)}
    assert identical_modules(pairs, {**cores, reading_module: "core2"}) == frozenset()


def test_version_relation_follows_paths_and_renames() -> None:
    old = [_export("p.m.f"), _export("p.m.g"), _export("p.m.h", kind="family")]
    new = [_export("p.m.f", body="B2"), _export("p.m.g2"), _export("p.m.h")]
    relation = version_relation("r1", old, "r2", new, {"p.m.g": "p.m.g2"})
    found = {(a.export.path, b.export.path) for a, b in relation}
    assert found == {("p.m.f", "p.m.f"), ("p.m.g", "p.m.g2")}


_KINDS = ("family", "computation")
_IDENTITIES = ("i0", "i1")
_BODIES = ("b0", "b1")
_NAMES = ("f", "g")


def _components(release: str) -> list[Component]:
    return [
        Component(
            release=release,
            export=Export(
                path=f"{release}.m.{name}", kind=kind, identity=identity, body=body
            ),
        )
        for kind in _KINDS
        for identity in _IDENTITIES
        for body in _BODIES
        for name in _NAMES
    ]


_LAYERS = [_components(f"r{index}") for index in range(4)]


@st.composite
def _chains(draw: st.DrawFn) -> list[ComponentRelation]:
    """Random finite relations ``r0 -> r1 -> ... -> rk`` that keep kinds."""
    steps = draw(st.integers(min_value=1, max_value=3))
    chain: list[ComponentRelation] = []
    for index in range(steps):
        candidates = [
            (a, b)
            for a in _LAYERS[index]
            for b in _LAYERS[index + 1]
            if a.export.kind == b.export.kind
        ]
        chosen = draw(st.lists(st.sampled_from(candidates), max_size=24, unique=True))
        chain.append(frozenset(chosen))
    return chain


def _brute_force(chain: list[ComponentRelation]) -> set[tuple[Component, Component]]:
    paths: set[tuple[Component, ...]] = {(a, b) for a, b in chain[0]}
    for step in chain[1:]:
        paths = {(*path, c) for path in paths for b, c in step if path[-1] == b}
    return {(path[0], path[-1]) for path in paths}


@settings(max_examples=200, deadline=None)
@given(_chains())
def test_composition_is_relational(chain: list[ComponentRelation]) -> None:
    composite = compose(*chain)
    assert set(composite) == _brute_force(chain)
    for item in labelled(composite):
        assert item.relation == label(item.source.export, item.target.export)
        assert item.relation is not None


@settings(max_examples=200, deadline=None)
@given(_chains())
def test_identity_is_transitive(chain: list[ComponentRelation]) -> None:
    identical = [
        frozenset(
            (a, b) for a, b in step if label(a.export, b.export) in ("same", "renamed")
        )
        for step in chain
    ]
    for item in labelled(compose(*identical)):
        assert item.relation in ("same", "renamed")


@settings(max_examples=200, deadline=None)
@given(_chains())
def test_coverage_composes(chain: list[ComponentRelation]) -> None:
    covered = {start for start, _ in compose(*chain)}
    first, rest = chain[0], chain[1:]
    if rest:
        domain = {a for a, _ in compose(*rest)}
        assert covered == {a for a, b in first if b in domain}
    else:
        assert covered == {a for a, _ in first}
    for item in trace(_LAYERS[0], *chain):
        assert (item.lost_at is None) == (item.component in covered)
        assert set(item.images) == {
            b for a, b in compose(*chain) if a == item.component
        }


def test_composite_labels_are_recomputed() -> None:
    a, b, c = (
        Component(release="r0", export=_export("p.m.f")),
        Component(release="r1", export=_export("p.m.g", body="B2")),
        Component(release="r2", export=_export("p.n.f")),
    )
    (only,) = labelled(compose(frozenset({(a, b)}), frozenset({(b, c)})))
    assert only.relation == "same"
    assert compose() == frozenset()


# -- lineages ------------------------------------------------------------------------


def _publication(did: str, name: str = "timecourse") -> str:
    return package_uri(did, PackageName(member=name))


def _succession(
    predecessor: str,
    successor: str,
    rkey: str = "3k1",
    carried: tuple[StrongRef, ...] = (),
    pairs: tuple[WithinVersionPair, ...] = (),
) -> Succession:
    return Succession(
        claim=StrongRef(
            uri=f"at://{did_of(successor)}/dev.quivers.package.succession/{rkey}",
            cid=f"cid-{rkey}",
        ),
        predecessor=predecessor,
        successor=successor,
        carried=carried,
        pairs=pairs,
    )


def test_succession_requires_equal_names() -> None:
    with pytest.raises(LineageError, match="succession-name-mismatch") as caught:
        lineages([_succession(_publication(BOB), _publication(ALICE, "timecourse2"))])
    assert caught.value.code == "succession-name-mismatch"
    with pytest.raises(LineageError, match="succession-same-publication"):
        lineages([_succession(_publication(ALICE), _publication(ALICE))])


def test_a_package_keeps_its_name_and_changes_its_workspace() -> None:
    """A workspace is part of which package it is, and no part of its own name."""
    alone = _publication(ALICE)
    signals, recordings = (
        package_uri(ALICE, PackageName(member="timecourse", workspace=workspace))
        for workspace in ("signals", "recordings")
    )
    chain = [_succession(alone, signals, "a"), _succession(signals, recordings, "b")]
    (found,) = lineages(chain)
    assert found.publications == (alone, signals, recordings)
    workspace = f"at://{ALICE}/dev.quivers.workspace.workspace/timecourse"
    with pytest.raises(LineageError, match="succession-name-mismatch"):
        lineages([_succession(alone, workspace)])


def test_lineages_are_chains() -> None:
    first = _succession(_publication(BOB), _publication(CAROL), "a")
    second = _succession(_publication(CAROL), _publication(ALICE), "b")
    (found,) = lineages([second, first])
    assert found.publications == (
        _publication(BOB),
        _publication(CAROL),
        _publication(ALICE),
    )
    assert found.head == _publication(ALICE)
    assert lineage_of(_publication(CAROL), [found]) == found
    assert lineage_of(_publication(ALICE, "other"), [found]).publications == (
        _publication(ALICE, "other"),
    )


def test_two_successors_are_ambiguous() -> None:
    one = _succession(_publication(BOB), _publication(CAROL), "a")
    two = _succession(_publication(BOB), _publication(ALICE), "b")
    with pytest.raises(LineageError, match="package-succession-ambiguous") as caught:
        lineages([one, two])
    assert one.claim.uri in str(caught.value) and two.claim.uri in str(caught.value)
    into = _succession(_publication(CAROL), _publication(ALICE), "c")
    with pytest.raises(LineageError, match="two established predecessors"):
        lineages([two, into])


def test_succession_cycle() -> None:
    cycle = [
        _succession(_publication(BOB), _publication(CAROL), "a"),
        _succession(_publication(CAROL), _publication(ALICE), "b"),
        _succession(_publication(ALICE), _publication(BOB), "c"),
    ]
    with pytest.raises(LineageError, match="package-succession-cycle"):
        lineages(cycle)


def _entry(
    version: str,
    *,
    core: str = "c" * 8,
    interface: str = "i" * 8,
    blake3: str = "d" * 8,
    quivers: str = ">=0.89",
    minimum: str = "0.1.0",
    dependency: str = "",
    commit: str = "a" * 40,
) -> IndexEntry:
    return IndexEntry(
        name="timecourse",
        version=Version.parse(version),
        url="https://example.org/timecourse.git",
        commit=commit,
        modules=(LockedModule(path="timecourse.core", core=core, interface=interface),),
        data=(
            LockedData(
                name="clocks", source="file", location="data/clocks.csv", blake3=blake3
            ),
        ),
        quivers=quivers,
        dependencies=(
            IndexRequirement(
                name="worlds",
                minimum=Version.parse(minimum),
                package=dependency or package_uri(BOB, PackageName(member="worlds")),
            ),
        ),
    )


def _published(did: str, entry: IndexEntry) -> PublishedVersion:
    rkey = f"timecourse@{entry.version.render()}"
    return PublishedVersion(
        entry=entry,
        uri=f"at://{did}/dev.quivers.package.version/{rkey}",
        cid=f"cid-{did}-{rkey}-{entry.commit[:4]}",
    )


def _key(uri: str) -> str:
    return uri


def _strong(release: PublishedVersion) -> StrongRef:
    return StrongRef(uri=release.uri, cid=release.cid)


def test_lineage_versions_join_and_pair() -> None:
    old = [_published(BOB, _entry(v)) for v in ("0.1.0", "0.2.0")]
    republished = _published(ALICE, _entry("0.2.0", commit="b" * 40))
    later = _published(ALICE, _entry("0.3.0"))
    pair = WithinVersionPair(
        predecessor=_strong(old[1]), successor=_strong(republished)
    )
    succession = _succession(
        _publication(BOB),
        _publication(ALICE),
        carried=tuple(_strong(item) for item in old),
        pairs=(pair,),
    )
    (lineage,) = lineages([succession])
    releases = {
        _publication(BOB): tuple(old),
        _publication(ALICE): (republished, later),
    }
    found = lineage_releases(lineage, releases, _key)
    assert [item.version.render() for item in found.versions] == [
        "0.1.0",
        "0.2.0",
        "0.3.0",
    ]
    second = found.version(Version.parse("0.2.0"))
    assert second is not None
    assert second.release == republished and second.alternate == old[1]
    assert second.publication == _publication(ALICE)
    assert found.orphans == ()
    order = lineage_order(found)
    assert ReleasePair(source=old[0].uri, target=later.uri) in order
    assert ReleasePair(source=old[1].uri, target=republished.uri) in order
    assert ReleasePair(source=later.uri, target=old[0].uri) not in order


def _pair_with(entry: IndexEntry) -> Callable[[], None]:
    def run() -> None:
        old = _published(BOB, _entry("0.1.0"))
        new = _published(ALICE, entry)
        succession = _succession(
            _publication(BOB),
            _publication(ALICE),
            carried=(_strong(old),),
            pairs=(
                WithinVersionPair(predecessor=_strong(old), successor=_strong(new)),
            ),
        )
        (lineage,) = lineages([succession])
        lineage_releases(
            lineage, {_publication(BOB): (old,), _publication(ALICE): (new,)}, _key
        )

    return run


def test_a_content_identical_pair_may_differ_in_location() -> None:
    _pair_with(
        _entry("0.1.0", commit="f" * 40).with_(
            url="https://example.org/moved.git", subdir="pkg"
        )
    )()


@pytest.mark.parametrize(
    "entry",
    [
        _entry("0.1.0", core="c" * 7 + "x"),
        _entry("0.1.0", interface="i" * 7 + "x"),
        _entry("0.1.0", blake3="d" * 7 + "x"),
        _entry("0.1.0", quivers=">=0.90"),
        _entry("0.1.0", minimum="0.2.0"),
        _entry("0.1.1"),
    ],
    ids=["core", "interface", "data", "quivers", "dependency-minimum", "version"],
)
def test_within_version_pair_is_content_identical(entry: IndexEntry) -> None:
    with pytest.raises(LineageError, match="succession-not-identical"):
        _pair_with(entry)()


def test_dependencies_compare_by_lineage() -> None:
    worlds_lineage = {
        package_uri(BOB, PackageName(member="worlds")),
        package_uri(ALICE, PackageName(member="worlds")),
    }

    def key(uri: str) -> str:
        return (
            package_uri(ALICE, PackageName(member="worlds"))
            if uri in worlds_lineage
            else uri
        )

    old = _published(BOB, _entry("0.1.0"))
    accepted = _published(
        ALICE,
        _entry("0.1.0", dependency=package_uri(ALICE, PackageName(member="worlds"))),
    )
    refused = _published(
        ALICE,
        _entry("0.1.0", dependency=package_uri(CAROL, PackageName(member="worlds"))),
    )
    assert content_differences(old.entry, accepted.entry, key) == ()
    (difference,) = content_differences(old.entry, refused.entry, key)
    assert "not one package" in difference
    assert content_differences(old.entry, accepted.entry, _key) != ()


def test_carried_releases_have_no_gap() -> None:
    old = [_published(BOB, _entry(v)) for v in ("0.1.0", "0.2.0", "0.3.0")]
    succession = _succession(
        _publication(BOB),
        _publication(ALICE),
        carried=(_strong(old[0]), _strong(old[2])),
    )
    (lineage,) = lineages([succession])
    with pytest.raises(LineageError, match="succession-gap") as caught:
        lineage_releases(lineage, {_publication(BOB): tuple(old)}, _key)
    assert "0.2.0" in str(caught.value)


def test_orphan_release_is_not_a_version() -> None:
    old = [_published(BOB, _entry(v)) for v in ("0.1.0", "0.2.0")]
    succession = _succession(
        _publication(BOB), _publication(ALICE), carried=(_strong(old[0]),)
    )
    (lineage,) = lineages([succession])
    found = lineage_releases(lineage, {_publication(BOB): tuple(old)}, _key)
    assert [item.version.render() for item in found.versions] == ["0.1.0"]
    assert found.orphans == (old[1],)
    assert found.orphan(Version.parse("0.2.0")) == old[1]
    assert found.version(Version.parse("0.2.0")) is None


def test_carried_reference_must_be_live() -> None:
    old = _published(BOB, _entry("0.1.0"))
    stale = StrongRef(uri=old.uri, cid="cid-edited")
    succession = _succession(_publication(BOB), _publication(ALICE), carried=(stale,))
    (lineage,) = lineages([succession])
    with pytest.raises(LineageError, match="succession-stale-ref"):
        lineage_releases(lineage, {_publication(BOB): (old,)}, _key)


def test_version_collision_without_pair() -> None:
    old = _published(BOB, _entry("0.1.0"))
    clash = _published(ALICE, _entry("0.1.0"))
    succession = _succession(
        _publication(BOB), _publication(ALICE), carried=(_strong(old),)
    )
    (lineage,) = lineages([succession])
    with pytest.raises(LineageError, match="package-succession-collision"):
        lineage_releases(
            lineage, {_publication(BOB): (old,), _publication(ALICE): (clash,)}, _key
        )


# -- trust ---------------------------------------------------------------------------


SUCCESSION_CLAIM = StrongRef(
    uri=f"at://{ALICE}/dev.quivers.package.succession/3k1", cid="cid-succession"
)


def _endorsement(
    did: str, subject: StrongRef = SUCCESSION_CLAIM, rkey: str = "e1"
) -> Endorsement:
    return Endorsement(
        ref=StrongRef(
            uri=f"at://{did}/dev.quivers.provenance.endorsement/{rkey}",
            cid=f"cid-{rkey}",
        ),
        subject=subject,
    )


def _attestation(
    index: str,
    verdict: Verdict = "attests",
    stands_for: tuple[str, ...] = (BOB,),
    rkey: str = "a1",
) -> Attestation:
    return Attestation(
        ref=StrongRef(
            uri=f"at://{index}/dev.quivers.index.attestation/{rkey}", cid=f"cid-{rkey}"
        ),
        subject=SUCCESSION_CLAIM,
        verdict=verdict,
        stands_for=stands_for,
        reason="account-lost",
    )


def _revocation(did: str, subject: StrongRef, rkey: str = "v1") -> Revocation:
    return Revocation(
        ref=StrongRef(
            uri=f"at://{did}/dev.quivers.provenance.revocation/{rkey}",
            cid=f"cid-{rkey}",
        ),
        subject=subject,
        reason="mistaken",
    )


def _live(*items: Endorsement | Attestation | Revocation) -> dict[str, str]:
    return {
        SUCCESSION_CLAIM.uri: SUCCESSION_CLAIM.cid,
        **{item.ref.uri: item.ref.cid for item in items},
    }


def _state(
    *,
    claim: StrongRef = SUCCESSION_CLAIM,
    parties: tuple[str, ...] = (BOB,),
    endorsements: tuple[Endorsement, ...] = (),
    attestations: tuple[Attestation, ...] = (),
    revocations: tuple[Revocation, ...] = (),
    trust: tuple[str, ...] = (INDEX,),
    records: dict[str, str] | None = None,
    problems: tuple[Problem, ...] = (),
) -> str:
    from_records = (
        records
        if records is not None
        else _live(*endorsements, *attestations, *revocations)
    )
    found = establish(
        claim,
        author=ALICE,
        parties=parties,
        problems=problems,
        endorsements=endorsements,
        attestations=attestations,
        revocations=revocations,
        trust=trust,
        records=from_records,
    )
    return found.state


def test_unendorsed_succession_does_not_join() -> None:
    assert _state() == "claimed"
    assert _state(endorsements=(_endorsement(BOB),)) == "established"


def test_a_claim_without_other_parties_needs_no_evidence() -> None:
    assert _state(parties=(ALICE,)) == "established"
    assert _state(parties=()) == "established"


def test_endorsement_pins_the_claim_cid() -> None:
    rewritten = SUCCESSION_CLAIM.with_(cid="cid-rewritten")
    endorsement = _endorsement(BOB)
    records = {**_live(endorsement), SUCCESSION_CLAIM.uri: rewritten.cid}
    assert (
        _state(claim=rewritten, endorsements=(endorsement,), records=records)
        == "claimed"
    )


def test_revoked_endorsement() -> None:
    endorsement = _endorsement(BOB)
    revocation = _revocation(BOB, endorsement.ref)
    assert _state(endorsements=(endorsement,), revocations=(revocation,)) == "revoked"
    deleted = {SUCCESSION_CLAIM.uri: SUCCESSION_CLAIM.cid}
    assert _state(endorsements=(endorsement,), records=deleted) == "revoked"
    by_another = _revocation(CAROL, endorsement.ref)
    assert (
        _state(endorsements=(endorsement,), revocations=(by_another,)) == "established"
    )


def test_author_revokes_the_claim() -> None:
    endorsement = _endorsement(BOB)
    revocation = _revocation(ALICE, SUCCESSION_CLAIM)
    assert _state(endorsements=(endorsement,), revocations=(revocation,)) == "revoked"


def test_attestation_needs_a_trusted_index() -> None:
    assert _state(attestations=(_attestation(OTHER_INDEX),)) == "claimed"
    assert _state(attestations=(_attestation(INDEX),)) == "established"
    assert (
        _state(parties=(BOB, CAROL), attestations=(_attestation(INDEX),)) == "claimed"
    )
    assert _state(attestations=(_attestation(INDEX, stands_for=(CAROL,)),)) == "claimed"
    attestation = _attestation(INDEX)
    withdrawn = _revocation(INDEX, attestation.ref)
    assert _state(attestations=(attestation,), revocations=(withdrawn,)) == "claimed"


def test_dispute_overrides_endorsement() -> None:
    endorsed = (_endorsement(BOB),)
    dispute = _attestation(INDEX, verdict="disputes", stands_for=(), rkey="d1")
    assert _state(endorsements=endorsed, attestations=(dispute,)) == "disputed"
    untrusted = _attestation(OTHER_INDEX, verdict="disputes", stands_for=(), rkey="d1")
    assert _state(endorsements=endorsed, attestations=(untrusted,)) == "established"


def test_endorse_refuses_a_non_party() -> None:
    assert _state(endorsements=(_endorsement(CAROL),)) == "claimed"


INCONSISTENT = Problem(
    code="provenance-not-author", message="a target is not the author's"
)


def test_inconsistent_claims_are_never_established() -> None:
    assert (
        _state(endorsements=(_endorsement(BOB),), problems=(INCONSISTENT,))
        == "inconsistent"
    )


# -- workspaces ----------------------------------------------------------------------


def _workspace(did: str, rkey: str) -> StrongRef:
    return StrongRef(
        uri=f"at://{did}/dev.quivers.workspace.release/{rkey}", cid=f"cid-{rkey}"
    )


OLD_WORKSPACE = _workspace(BOB, "linking@0.1.0")
NEW_WORKSPACE = _workspace(ALICE, "linking@0.1.0")
WITNESS = StrongRef(uri=CLAIM_REF.uri, cid=CLAIM_REF.cid)
CCG = _ref(BOB, "ccg@0.1.0")
CCG_LATER = _ref(ALICE, "ccg@0.2.0")
MEMBERSHIP = {
    OLD_WORKSPACE.uri: (SOURCE_REF, CCG),
    NEW_WORKSPACE.uri: (READING_REF, NOISE_REF, CCG_LATER),
}
ORDER = frozenset({ReleasePair(source=CCG.uri, target=CCG_LATER.uri)})
PROJECTION = tuple(
    sorted(package_projection(claim_relation(_split())), key=lambda p: p.target)
)
WORKSPACE_RECORDS = {
    **RECORDS,
    **{item.uri: item.cid for item in (OLD_WORKSPACE, NEW_WORKSPACE, CCG, CCG_LATER)},
}


def _factored(
    *,
    kind: WorkspaceKind = "factored",
    author: str = ALICE,
    sources: tuple[StrongRef, ...] = (OLD_WORKSPACE,),
    witnesses: tuple[StrongRef, ...] = (WITNESS,),
    members: tuple[MemberEdge, ...] | None = None,
    new: tuple[StrongRef, ...] = (),
) -> WorkspaceDerivation:
    return WorkspaceDerivation(
        claim=StrongRef(
            uri=f"at://{ALICE}/dev.quivers.workspace.derivation/3w", cid="cid-w"
        ),
        author=author,
        kind=kind,
        sources=sources,
        target=NEW_WORKSPACE,
        witnesses=witnesses,
        members=members,
        new=new,
    )


def _workspace_codes(
    claim: WorkspaceDerivation,
    *,
    established: bool = True,
    projection: tuple[ReleasePair, ...] = PROJECTION,
    membership: dict[str, tuple[StrongRef, ...]] = MEMBERSHIP,
    via: MemberVia = "derivation",
) -> list[str]:
    witness = Witness(
        claim=WITNESS, established=established, projection=projection, via=via
    )
    return [
        problem.code
        for problem in check_workspace_derivation(
            claim,
            records=WORKSPACE_RECORDS,
            membership=membership,
            witnesses=[witness],
            order=ORDER,
        )
    ]


def test_a_consistent_factoring_passes() -> None:
    assert _workspace_codes(_factored()) == []
    witness = Witness(
        claim=WITNESS, established=True, projection=PROJECTION, via="derivation"
    )
    edges = member_relation(_factored(), MEMBERSHIP, [witness], ORDER)
    assert {(edge.source.uri, edge.target.uri, edge.via) for edge in edges} == {
        (SOURCE_REF.uri, READING_REF.uri, "derivation"),
        (SOURCE_REF.uri, NOISE_REF.uri, "derivation"),
        (CCG.uri, CCG_LATER.uri, "lineage"),
    }
    assert _workspace_codes(_factored(members=edges)) == []


def test_factored_needs_a_derivation_edge() -> None:
    lineage_only = {**MEMBERSHIP, NEW_WORKSPACE.uri: (CCG_LATER,)}
    codes = _workspace_codes(_factored(witnesses=()), membership=lineage_only)
    assert codes == ["workspace-kind"]


def test_a_succession_witness_contributes_lineage_edges_only() -> None:
    carried = (ReleasePair(source=CCG.uri, target=CCG_LATER.uri),)
    lineage_only = {**MEMBERSHIP, NEW_WORKSPACE.uri: (CCG_LATER,)}
    succession = Witness(
        claim=WITNESS, established=True, projection=carried, via="lineage"
    )
    edges = member_relation(_factored(), lineage_only, [succession], frozenset())
    assert [(edge.source.uri, edge.target.uri, edge.via) for edge in edges] == [
        (CCG.uri, CCG_LATER.uri, "lineage")
    ]
    codes = _workspace_codes(
        _factored(), projection=carried, membership=lineage_only, via="lineage"
    )
    assert codes == ["workspace-kind"]
    assert (
        _workspace_codes(
            _factored(), projection=carried, membership=lineage_only, via="derivation"
        )
        == []
    )


def test_witness_relevance() -> None:
    elsewhere = (
        ReleasePair(source=_ref(CAROL, "x@1").uri, target=_ref(ALICE, "y@1").uri),
    )
    assert "workspace-witness-irrelevant" in _workspace_codes(
        _factored(), projection=elsewhere
    )
    assert "workspace-witness-unestablished" in _workspace_codes(
        _factored(), established=False
    )


def test_image_under_membership() -> None:
    unrelated = _workspace(CAROL, "other@0.1.0")
    membership = {**MEMBERSHIP, unrelated.uri: (_ref(CAROL, "z@0.1.0"),)}
    claim = _factored(sources=(OLD_WORKSPACE, unrelated), kind="merged")
    records = {**WORKSPACE_RECORDS, unrelated.uri: unrelated.cid}
    witness = Witness(
        claim=WITNESS, established=True, projection=PROJECTION, via="derivation"
    )
    found = check_workspace_derivation(
        claim, records=records, membership=membership, witnesses=[witness], order=ORDER
    )
    assert [problem.code for problem in found] == ["workspace-not-an-image"]
    assert unrelated.uri in found[0].message


def test_recorded_member_map() -> None:
    witness = Witness(
        claim=WITNESS, established=True, projection=PROJECTION, via="derivation"
    )
    edges = member_relation(_factored(), MEMBERSHIP, [witness], ORDER)
    extra = MemberEdge(source=CCG, target=READING_REF, via="derivation")
    assert _workspace_codes(_factored(members=(*edges, extra))) == [
        "workspace-members-mismatch"
    ]
    assert _workspace_codes(_factored(members=edges[1:])) == [
        "workspace-members-mismatch"
    ]


def test_unaccounted_target_member() -> None:
    newcomer = _ref(ALICE, "extra@0.1.0")
    membership = {
        **MEMBERSHIP,
        NEW_WORKSPACE.uri: (*MEMBERSHIP[NEW_WORKSPACE.uri], newcomer),
    }
    records_with = {**WORKSPACE_RECORDS, newcomer.uri: newcomer.cid}
    witness = Witness(
        claim=WITNESS, established=True, projection=PROJECTION, via="derivation"
    )

    def codes(claim: WorkspaceDerivation) -> list[str]:
        return [
            p.code
            for p in check_workspace_derivation(
                claim,
                records=records_with,
                membership=membership,
                witnesses=[witness],
                order=ORDER,
            )
        ]

    assert codes(_factored()) == ["workspace-kind"]
    assert codes(_factored(new=(newcomer,))) == []


def test_gathered_member_history() -> None:
    target = _workspace(ALICE, "gathered@0.1.0")
    gathered = WorkspaceDerivation(
        claim=StrongRef(
            uri=f"at://{ALICE}/dev.quivers.workspace.derivation/3g", cid="cid-g"
        ),
        author=ALICE,
        kind="gathered",
        sources=(CCG,),
        target=target,
    )
    records = {**WORKSPACE_RECORDS, target.uri: target.cid}

    def codes(order: frozenset[ReleasePair]) -> list[str]:
        return [
            p.code
            for p in check_workspace_derivation(
                gathered,
                records=records,
                membership={target.uri: (CCG_LATER,)},
                witnesses=[],
                order=order,
            )
        ]

    assert codes(ORDER) == []
    lower = frozenset({ReleasePair(source=CCG_LATER.uri, target=CCG.uri)})
    assert codes(lower) == ["workspace-not-an-image", "workspace-kind"]
    assert codes(frozenset()) == ["workspace-not-an-image", "workspace-kind"]


def test_merged_needs_two_sources() -> None:
    assert _workspace_codes(_factored(kind="merged")) == ["workspace-kind"]


def test_workspace_target_belongs_to_the_author() -> None:
    assert "provenance-not-author" in _workspace_codes(_factored(author=CAROL))


# -- PROV-O ----------------------------------------------------------------------------


def test_prov_document_maps_the_relations() -> None:
    old = _published(BOB, _entry("0.1.0"))
    new = _published(ALICE, _entry("0.1.0", commit="b" * 40))
    succession = _succession(
        _publication(BOB),
        _publication(ALICE),
        carried=(_strong(old),),
        pairs=(WithinVersionPair(predecessor=_strong(old), successor=_strong(new)),),
    )
    document = prov_document([_split()], [succession], [_factored()], MEMBERSHIP)
    derived = document["wasDerivedFrom"]
    assert isinstance(derived, dict)
    types = sorted(
        str(item.get("prov:type"))
        for item in derived.values()
        if isinstance(item, dict) and "prov:type" in item
    )
    assert types.count("prov:Revision") == 1
    assert types.count("prov:Quotation") == 4
    assert set(document) >= {
        "entity",
        "agent",
        "wasDerivedFrom",
        "wasAttributedTo",
        "specializationOf",
        "alternateOf",
        "hadMember",
    }


def test_core_models_are_didactic() -> None:
    for model in (Derivation, Succession, WorkspaceDerivation, Export, Pair):
        assert issubclass(model, dx.Model)


def test_a_succession_round_trips_through_json() -> None:
    old = _published(BOB, _entry("0.1.0"))
    new = _published(ALICE, _entry("0.1.0", commit="b" * 40))
    succession = _succession(
        _publication(BOB),
        _publication(ALICE),
        carried=(_strong(old),),
        pairs=(WithinVersionPair(predecessor=_strong(old), successor=_strong(new)),),
    ).with_(evidence=(Evidence(kind="endorsement", uri="at://e", cid="c", party=BOB),))
    assert Succession.model_validate_json(succession.model_dump_json()) == succession
