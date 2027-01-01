"""Migrating dependents across a derivation that splits a package.

The fixture is the split of section 16.3 of the provenance design in small:
alice publishes ``response_models`` 0.1.0, whose modules bob takes apart into
``response_core``, ``reading``, ``fmri``, and ``eeg``. Most symbols move
``same`` (some under another name), ``double_gamma`` is duplicated into two
targets, ``predict`` is adapted with a major change, and ``mode`` is dropped.
A dependent locked to ``response_models`` migrates its modules, its manifest,
and its run records; the migrated modules keep their content hashes. Each
test names the mutation it rejects.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

from quivers.cli import main  # noqa: E402
from quivers.packages.atnames import COLLECTION  # noqa: E402
from quivers.packages.derivation_lens import (  # noqa: E402
    DerivationDrop,
    DerivationMigrationError,
    DerivationPair,
    DerivationRelease,
    DerivationStep,
    DerivationSymbol,
)
from quivers.packages.derivation_migration import (  # noqa: E402
    DerivationMigrator,
    derivation_step,
)
from quivers.packages.atlineage import ProvenanceView, endorse  # noqa: E402
from quivers.packages.atprovenance import publish_derivation  # noqa: E402
from quivers.packages.interface import InterfaceSymbol  # noqa: E402
from quivers.packages.provenance import (  # noqa: E402
    ClaimRelease,
    Derivation,
    Drop,
    Export,
    Pair,
    StrongRef,
    Symbol,
    change_level,
    export_digest,
    label,
)
from quivers.packages.interface import PackageInterface  # noqa: E402
from quivers.packages.lockfile import read_lockfile  # noqa: E402
from quivers.packages.manifest import (  # noqa: E402
    PackageSource,
    read_manifest,
)
from quivers.packages.release import (  # noqa: E402
    package_version_interface,
    publish_record,
)
from quivers.packages.versions import Version  # noqa: E402
from quivers.packages.workspace import Workspace  # noqa: E402
from quivers.qiec.content_hash import module_hashes  # noqa: E402

from tests.packages._network import (  # noqa: E402
    ALICE,
    BOB,
    CAROL,
    FakeNetwork,
    fake_network,
)
from tests.packages._support import (  # noqa: E402
    bare_clone,
    cache_at,
    commit_all,
    package_manifest,
    write_package,
)

SOURCE = {
    "response_models.likelihood": """export define lognormal(x : Real) : Real !{} =
    return x + 1.0

export define gaussian_iid(x : Real) : Real !{} =
    return x * 2.0
""",
    "response_models.hemodynamics": """export define linearize(x : Real) : Real !{} =
    return x - 1.0
""",
    "response_models.electromagnetic": """export define predict(x : Real) : Real !{} =
    return x * 3.0

export define mode() : Real !{} =
    return 0.0
""",
    "response_models.encoding": """export define double_gamma(x : Real) : Real !{} =
    return x * 0.5
""",
}

TARGETS = {
    "response_core": {
        "response_core.noise": """export define iid(x : Real) : Real !{} =
    return x * 2.0
""",
        "response_core.kernels": """export define double_gamma(x : Real) : Real !{} =
    return x * 0.5
""",
    },
    "reading": {
        "reading.durations": """export define lognormal(x : Real) : Real !{} =
    return x + 1.0
""",
    },
    "fmri": {
        "fmri.balloon": """export define linearize(x : Real) : Real !{} =
    return x - 1.0
""",
        "fmri.hrf": """export define double_gamma(x : Real) : Real !{} =
    return x * 0.5
""",
    },
    "eeg": {
        "eeg.forward": """export define predict(x : Int) : Real !{} =
    return 3.0
""",
    },
}

FIT = """import response_models.likelihood as L

export define score(x : Real) : Real !{} =
    let a <- L.lognormal(x)
    let b <- L.gaussian_iid(a)
    let c <- L.lognormal(b)
    return c
"""

BALLOON = """import response_models.hemodynamics (linearize)

export define rest() : Real !{} =
    let r <- linearize(2.0)
    return r
"""

FORWARD = """import response_models.electromagnetic as M

export define drive() : Real !{} =
    let p <- M.predict(1.0)
    let q <- M.mode()
    return p + q
"""

KERNEL = """import response_models.encoding as E

export define kernel() : Real !{} =
    let k <- E.double_gamma(4.0)
    return k
"""

CLAIM = f"at://{BOB}/dev.quivers.package.derivation/3lsplit"


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


def _publish(
    network: FakeNetwork,
    tmp_path: Path,
    publisher: str,
    name: str,
    sources: dict[str, str],
    version: str = "0.1.0",
) -> tuple[DerivationRelease, PackageInterface]:
    working = tmp_path / f"{name}-src"
    write_package(
        working,
        package_manifest(name, version, modules=tuple(sorted(sources))),
        sources,
    )
    commit_all(working, f"{name} {version}", tag=f"v{version}")
    bare = tmp_path / f"{name}.git"
    url = bare_clone(working, bare)
    publish_record(
        f"at://{publisher}",
        url,
        f"v{version}",
        cache_at(tmp_path, "publisher"),
        repository=network.repository(publisher),
    )
    key = f"{name}:{version}"
    release = DerivationRelease(
        uri=f"at://{publisher}/{COLLECTION}/{key}",
        cid=network.cid(publisher, COLLECTION, key),
        name=name,
        version=Version.parse(version),
    )
    interface = package_version_interface(
        working, cache_at(tmp_path, f"{name}-interface")
    ).interface
    return release, interface


def _symbol(
    release: DerivationRelease, interface: PackageInterface, path: str
) -> DerivationSymbol:
    symbol = interface.symbol(path)
    assert symbol is not None, path
    return DerivationSymbol(
        release=release,
        path=path,
        kind=symbol.kind,
        identity=symbol.identity,
        body=symbol.body,
    )


class Split:
    """The published source, the targets, and the derivation between them."""

    def __init__(self, network: FakeNetwork, tmp_path: Path) -> None:
        self.source, self.source_interface = _publish(
            network, tmp_path, ALICE, "response_models", SOURCE
        )
        self.targets = {
            name: _publish(network, tmp_path, BOB, name, sources)
            for name, sources in TARGETS.items()
        }
        source = self.source_interface
        pairs: list[DerivationPair] = []
        # Every content-identical pair (D5), then the adapted one.
        for target, interface in self.targets.values():
            for s in source.symbols:
                for t in interface.symbols:
                    if (s.kind, s.identity, s.body) == (t.kind, t.identity, t.body):
                        pairs.append(
                            DerivationPair(
                                source=_symbol(self.source, source, s.path),
                                target=_symbol(target, interface, t.path),
                            )
                        )
        eeg, eeg_interface = self.targets["eeg"]
        pairs.append(
            DerivationPair(
                source=_symbol(
                    self.source, source, "response_models.electromagnetic.predict"
                ),
                target=_symbol(eeg, eeg_interface, "eeg.forward.predict"),
            )
        )
        self.step = DerivationStep(
            claim=CLAIM,
            sources=(self.source,),
            targets=tuple(release for release, _ in self.targets.values()),
            pairs=tuple(pairs),
            dropped=(
                DerivationDrop(
                    symbol=_symbol(
                        self.source, source, "response_models.electromagnetic.mode"
                    ),
                    reason="Each package fixes its modality.",
                ),
            ),
        )


@pytest.fixture
def split(network: FakeNetwork, tmp_path: Path) -> Split:
    return Split(network, tmp_path)


def _dependent(tmp_path: Path, modules: dict[str, str], directory: str = "app") -> Path:
    root = write_package(
        tmp_path / directory,
        package_manifest(
            "app",
            "0.1.0",
            'response_models = { version = "0.1.0", package = '
            '"@alice.test/response_models" }\n',
            modules=tuple(sorted(modules)),
        ),
        modules,
    )
    Workspace(root).lock()
    return root


def _hashes(root: Path, module: str) -> dict[tuple[str, str], str]:
    workspace = Workspace(root)
    built = workspace.build_module(module, workspace.resolve())
    assert built.qiec is not None
    return {
        (declaration.kind, declaration.name): declaration.hash
        for declaration in module_hashes(built.qiec).declarations
        if ":" not in declaration.name
    }


def test_split_migration_rewrites_paths_and_splits_imports(
    split: Split, tmp_path: Path
) -> None:
    # Mutations caught: rewriting last segments only (the module path stays
    # response_models.likelihood), and a wrong alias for the second import
    # (the capture check refuses it).
    root = _dependent(tmp_path, {"app.fit": FIT, "app.balloon": BALLOON})
    before = {module: _hashes(root, module) for module in ("app.fit", "app.balloon")}
    migration = DerivationMigrator(Workspace(root), [split.step]).migrate()
    assert migration.unmigratable == ()
    written = migration.write()
    assert str(root / "qvr.toml") in written
    fit = (root / "app" / "fit.qvr").read_text(encoding="utf-8")
    assert fit.startswith(
        "import reading.durations as L\nimport response_core.noise as L_noise\n"
    )
    assert "L.lognormal(x)" in fit and "L_noise.iid(a)" in fit
    balloon = (root / "app" / "balloon.qvr").read_text(encoding="utf-8")
    assert balloon.startswith("import fmri.balloon (linearize)\n")
    manifest = read_manifest(root)
    assert manifest.dependency("response_models") is None
    assert sorted(d.name for d in manifest.dependencies) == [
        "fmri",
        "reading",
        "response_core",
    ]
    Workspace(root).lock()
    after = {module: _hashes(root, module) for module in ("app.fit", "app.balloon")}
    assert after == before


def test_manifest_edit(split: Split, tmp_path: Path) -> None:
    # Mutation caught: adding every target rather than the used ones.
    root = _dependent(tmp_path, {"app.balloon": BALLOON})
    migrator = DerivationMigrator(Workspace(root), [split.step])
    assert [item.member for item in migrator.edit.removed] == ["response_models"]
    assert [item.name for item in migrator.edit.added] == ["fmri"]
    (added,) = migrator.edit.added
    assert added.fields() == {"version": "0.1.0", "package": f"@{BOB}/fmri"}
    migration = migrator.migrate()
    edited = migration.manifest.text
    assert 'fmri = {version = "0.1.0", package = "@did:plc:bob/fmri"}' in edited
    assert "response_models" not in edited
    dependency = read_manifest(root).dependency("response_models")
    assert dependency is not None and isinstance(dependency.source, PackageSource)


def test_major_adapted_is_unmigratable(split: Split, tmp_path: Path) -> None:
    # Mutation caught: migrating every pair regardless of its change level.
    root = _dependent(tmp_path, {"app.forward": FORWARD})
    original = (root / "app" / "forward.qvr").read_bytes()
    manifest = (root / "qvr.toml").read_bytes()
    migration = DerivationMigrator(Workspace(root), [split.step]).migrate()
    reasons = {report.symbol: report.reason for report in migration.unmigratable}
    assert set(reasons) == {
        "response_models.electromagnetic.predict",
        "response_models.electromagnetic.mode",
    }
    assert reasons["response_models.electromagnetic.predict"].startswith(
        f"the derivation {CLAIM} relates it only to eeg.forward.predict (adapted "
        "with a major change)"
    )
    assert reasons["response_models.electromagnetic.mode"] == (
        f"dropped in the derivation {CLAIM}: Each package fixes its modality."
    )
    assert sorted((report.line, report.file) for report in migration.unmigratable) == [
        (4, str(root / "app" / "forward.qvr")),
        (5, str(root / "app" / "forward.qvr")),
    ]
    migration.write()
    assert (root / "app" / "forward.qvr").read_bytes() == original
    assert (root / "qvr.toml").read_bytes() == manifest


def test_duplicated_symbol_is_ambiguous(split: Split, tmp_path: Path) -> None:
    # Mutation caught: choosing the first target of a duplication.
    root = _dependent(tmp_path, {"app.kernel": KERNEL})
    with pytest.raises(DerivationMigrationError, match="migration-ambiguous") as error:
        DerivationMigrator(Workspace(root), [split.step])
    assert "fmri.hrf.double_gamma" in str(error.value)
    assert "response_core.kernels.double_gamma" in str(error.value)
    migration = DerivationMigrator(
        Workspace(root), [split.step], prefer=("fmri",)
    ).migrate()
    assert migration.unmigratable == ()
    migration.write()
    assert (
        (root / "app" / "kernel.qvr")
        .read_text(encoding="utf-8")
        .startswith("import fmri.hrf as E\n")
    )
    with pytest.raises(DerivationMigrationError, match="migration-target-unknown"):
        DerivationMigrator(Workspace(root), [split.step], prefer=("meg",))


def test_a_target_already_depended_on_resolves_a_duplication(
    split: Split, tmp_path: Path
) -> None:
    root = _dependent(tmp_path, {"app.kernel": KERNEL})
    manifest = root / "qvr.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + f'response_core = {{ version = "0.1.0", package = "@{BOB}/response_core" }}\n',
        encoding="utf-8",
    )
    Workspace(root).lock()
    migrator = DerivationMigrator(Workspace(root), [split.step])
    assert [image.target for image in migrator.restriction.images] == [
        "response_core.kernels.double_gamma"
    ]
    assert migrator.edit.added == ()


def test_a_dependent_locked_to_another_release_is_refused(
    split: Split, network: FakeNetwork, tmp_path: Path
) -> None:
    # Mutation caught: migrating from a release the derivation does not relate.
    root = _dependent(tmp_path, {"app.fit": FIT})
    moved = split.step.with_(
        sources=(split.source.with_(cid="bafyother"),),
        pairs=tuple(
            pair.with_(
                source=pair.source.with_(release=split.source.with_(cid="bafyother"))
            )
            for pair in split.step.pairs
        ),
        dropped=(),
    )
    with pytest.raises(DerivationMigrationError, match="migration-source-unlocked"):
        DerivationMigrator(Workspace(root), [moved])


def test_a_forged_identity_is_refused(split: Split, tmp_path: Path) -> None:
    # Mutation caught: trusting the recorded identity of a used symbol.
    root = _dependent(tmp_path, {"app.fit": FIT})
    forged = split.step.with_(
        pairs=tuple(
            pair.with_(target=pair.target.with_(body="0" * 64))
            if pair.target.path == "reading.durations.lognormal"
            else pair
            for pair in split.step.pairs
        )
    )
    with pytest.raises(DerivationMigrationError, match="migration-inconsistent"):
        DerivationMigrator(Workspace(root), [forged])


RECORDED = """import response_models.likelihood as L

object Obs : FinSet 4

export program fit(scale : Real) : Obs -> Real 1
    let mu <- sample Normal(loc=0.0, scale=scale)
    let shift <- L.lognormal(mu)
    observe y : Obs <- Normal(loc=shift, scale=1.0)
    return mu
"""


def _qvr(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["qvr", *arguments])
    return main()


def test_record_migrates_across_a_derivation(
    split: Split,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Mutation caught: rebuilding sites by path rather than by identity.
    root = _dependent(tmp_path, {"app.recorded": RECORDED})
    module = root / "app" / "recorded.qvr"
    data = "y=[0.2, 0.1, -0.3, 0.4]"
    assert (
        _qvr(
            monkeypatch,
            "run",
            "--json",
            "--data",
            data,
            "--seed",
            "3",
            "--site",
            "mu=0.25",
            str(module),
            "fit",
            "--",
            "1.0",
        )
        == 0
    )
    stored = json.loads(capsys.readouterr().out)
    record = root / "runs" / "fit.json"
    record.parent.mkdir()
    record.write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")
    migration = DerivationMigrator(Workspace(root), [split.step]).migrate([record])
    assert migration.unmigratable == ()
    migration.write()
    migrated = json.loads(record.read_text(encoding="utf-8"))
    assert migrated["site_values"] == stored["site_values"]
    assert [site["identity"] for site in migrated["sites"]["sites"]] == [
        site["identity"] for site in stored["sites"]["sites"]
    ]
    assert read_lockfile(root) is not None


NOISE = {
    "noise.models": """export define iid(x : Real) : Real !{} =
    return x * 2.0
""",
}


def _onward(split: Split, network: FakeNetwork, tmp_path: Path) -> DerivationStep:
    """A second derivation that moves ``response_core.noise`` to carol's ``noise``."""
    core, core_interface = split.targets["response_core"]
    noise, noise_interface = _publish(network, tmp_path, CAROL, "noise", NOISE)
    return DerivationStep(
        claim=f"at://{CAROL}/dev.quivers.package.derivation/3lonward",
        sources=(core,),
        targets=(noise,),
        pairs=(
            DerivationPair(
                source=_symbol(core, core_interface, "response_core.noise.iid"),
                target=_symbol(noise, noise_interface, "noise.models.iid"),
            ),
        ),
        dropped=(
            DerivationDrop(
                symbol=_symbol(
                    core, core_interface, "response_core.kernels.double_gamma"
                ),
                reason="kernels live in fmri",
            ),
        ),
    )


def test_successive_derivations(
    split: Split, network: FakeNetwork, tmp_path: Path
) -> None:
    # Mutation caught: composing without carrying untouched releases, or
    # without recomputing labels at the endpoints.
    onward = _onward(split, network, tmp_path)
    once = _dependent(tmp_path, {"app.fit": FIT}, directory="once")
    DerivationMigrator(Workspace(once), [split.step, onward]).migrate().write()
    twice = _dependent(tmp_path, {"app.fit": FIT}, directory="twice")
    DerivationMigrator(Workspace(twice), [split.step]).migrate().write()
    Workspace(twice).lock()
    DerivationMigrator(Workspace(twice), [onward]).migrate().write()
    fit = (once / "app" / "fit.qvr").read_text(encoding="utf-8")
    assert fit.startswith(
        "import reading.durations as L\nimport noise.models as L_models\n"
    )
    # Migrating twice keeps the alias the first migration gave the split-off
    # import; the two results differ only in that fresh alias.
    stepwise = (twice / "app" / "fit.qvr").read_text(encoding="utf-8")
    assert stepwise == fit.replace("L_models", "L_noise")
    assert read_manifest(once).dependencies == read_manifest(twice).dependencies
    assert sorted(d.name for d in read_manifest(once).dependencies) == [
        "noise",
        "reading",
    ]
    Workspace(once).lock()
    assert _hashes(once, "app.fit") == _hashes(twice, "app.fit")


def test_a_claim_reads_as_a_step_with_its_releases() -> None:
    # Mutation caught: resolving a symbol's release index against the wrong side.
    source = ClaimRelease(
        ref=StrongRef(uri=f"at://{ALICE}/{COLLECTION}/m:0.1.0", cid="c1"),
        name="m",
        version="0.1.0",
    )
    target = ClaimRelease(
        ref=StrongRef(uri=f"at://{BOB}/{COLLECTION}/n:0.2.0", cid="c2"),
        name="n",
        version="0.2.0",
    )
    f = Symbol(release=0, path="m.a.f", kind="computation", identity="i", body="b")
    g = Symbol(release=0, path="n.b.f", kind="computation", identity="i", body="b")
    gone = Symbol(
        release=0, path="m.a.gone", kind="computation", identity="j", body="c"
    )
    claim = Derivation(
        claim=StrongRef(uri=CLAIM, cid="c3"),
        author=BOB,
        sources=(source,),
        targets=(target,),
        pairs=(Pair(source=f, target=g, relation="same"),),
        dropped=(Drop(symbol=gone, reason="unused", superseded_by=(g,)),),
    )
    step = derivation_step(claim)
    assert step.claim == CLAIM
    (pair,) = step.pairs
    assert (pair.source.release.name, pair.target.release.name) == ("m", "n")
    assert pair.target.release.version == Version.parse("0.2.0")
    (drop,) = step.dropped
    assert drop.superseded_by[0].release.uri == target.ref.uri
    broken = claim.with_(
        pairs=(Pair(source=f, target=g.with_(release=1), relation="same"),)
    )
    with pytest.raises(DerivationMigrationError, match="does not list"):
        derivation_step(broken)


def _claimed(release: DerivationRelease, interface: PackageInterface) -> ClaimRelease:
    return ClaimRelease(
        ref=StrongRef(uri=release.uri, cid=release.cid),
        name=release.name,
        version=release.version.render(),
        exports=export_digest(Export.of(symbol) for symbol in interface.symbols),
    )


def _publish_claim(split: Split, network: FakeNetwork) -> str:
    """Publish the split as bob's derivation record; alice is its one party."""
    targets = list(split.targets.values())
    index = {release.uri: position for position, (release, _) in enumerate(targets)}
    interfaces = {split.source.uri: split.source_interface.symbols} | {
        release.uri: interface.symbols for release, interface in targets
    }

    def recorded(symbol: DerivationSymbol, position: int) -> Symbol:
        built = next(
            item for item in interfaces[symbol.release.uri] if item.path == symbol.path
        )
        return Symbol.of(position, Export.of(built))

    def built(symbol: DerivationSymbol) -> InterfaceSymbol:
        return next(
            item for item in interfaces[symbol.release.uri] if item.path == symbol.path
        )

    pairs = []
    for pair in split.step.pairs:
        source, target = built(pair.source), built(pair.target)
        relation = label(Export.of(source), Export.of(target))
        assert relation is not None
        pairs.append(
            Pair(
                source=recorded(pair.source, 0),
                target=recorded(pair.target, index[pair.target.release.uri]),
                relation=relation,
                change=change_level(source, target) if relation == "adapted" else None,
            )
        )
    claim = publish_derivation(
        network.repository(BOB),
        ProvenanceView(),
        sources=(_claimed(split.source, split.source_interface),),
        targets=tuple(_claimed(release, interface) for release, interface in targets),
        pairs=pairs,
        dropped=tuple(
            Drop(symbol=recorded(drop.symbol, 0), reason=drop.reason)
            for drop in split.step.dropped
        ),
        interfaces=interfaces,
    )
    return claim.claim.uri


def test_unestablished_derivation_is_refused(
    split: Split,
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Mutation caught: following a claim its source owner has not endorsed.
    uri = _publish_claim(split, network)
    root = _dependent(tmp_path, {"app.fit": FIT})
    before = (root / "app" / "fit.qvr").read_text(encoding="utf-8")
    manifest = (root / "qvr.toml").read_text(encoding="utf-8")
    code = _qvr(monkeypatch, "migrate", "--derivation", uri, "--package", str(root))
    err = capsys.readouterr().err
    assert code == 2
    assert "error[migration-not-established]" in err
    assert f"the derivation {uri} is claimed" in err and ALICE in err
    assert (root / "app" / "fit.qvr").read_text(encoding="utf-8") == before
    assert (root / "qvr.toml").read_text(encoding="utf-8") == manifest


def test_the_cli_migrates_across_an_established_derivation(
    split: Split,
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Mutations caught: a dry run that writes, and a run that ignores --to.
    uri = _publish_claim(split, network)
    endorse(network.repository(ALICE), ProvenanceView(), uri)
    root = _dependent(tmp_path, {"app.fit": FIT, "app.kernel": KERNEL})
    before = (root / "app" / "kernel.qvr").read_text(encoding="utf-8")
    arguments = ("migrate", "--derivation", uri, "--package", str(root))
    assert _qvr(monkeypatch, *arguments) == 2
    assert "error[migration-ambiguous]" in capsys.readouterr().err
    assert _qvr(monkeypatch, *arguments, "--to", "fmri", "--dry-run") == 0
    out = capsys.readouterr().out
    assert f"would edit {root / 'qvr.toml'}: remove response_models; add " in out
    assert f"would migrate {root / 'app' / 'kernel.qvr'}" in out
    assert (root / "app" / "kernel.qvr").read_text(encoding="utf-8") == before
    assert _qvr(monkeypatch, *arguments, "--to", "fmri") == 0
    out = capsys.readouterr().out
    assert f"migrated {root / 'app' / 'kernel.qvr'}" in out
    assert "run `qvr lock` to pin the target releases" in out
    assert (
        (root / "app" / "kernel.qvr")
        .read_text(encoding="utf-8")
        .startswith("import fmri.hrf as E\n")
    )
    assert read_manifest(root).dependency("fmri") is not None
