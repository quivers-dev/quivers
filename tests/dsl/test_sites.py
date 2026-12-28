"""Module-qualified site addresses, rename-stable identities, and path patterns.

A program's sample sites and learned parameters get an address (the module,
extended by its instantiation, the declaration, and the label), an identity
that no spelling enters, and a target spelling. A run record carries the
table, so a record stored before a module, a declaration, or a site was
renamed reads back onto the same sites, while a record of a program whose
content changed is refused naming the site.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.dsl import parse
from quivers.dsl.compiler import Compiler
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.modules.sites import (
    SiteAddress,
    SiteError,
    SitePattern,
    SiteTable,
    address_segments,
    site_table,
)
from quivers.qiec import QiecModule
from quivers.qiec.entries import invoke_entry
from quivers.qiec.names import source_name

LIBRARY = """object Obs : FinSet 4

object Values : Real 1

export program model(scale : Real) : Obs -> Values
    let prior <- sample Normal(loc=0.0, scale=1.0)
    let theta <- sample Normal(loc=prior, scale=scale)
    return theta
"""

ROOT = """import {path} as D

object Obs : FinSet 4

family Measurement : Type = Real

program fit : Obs -> Measurement
    let a <- program D.model(0.5)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a
export fit
"""

OBSERVED = [0.2, 0.1, -0.3, 0.4]


def _checked(path: str, library: str = LIBRARY) -> QiecModule:
    flat = interpret_source(
        ROOT.format(path=path),
        loader=MappingLoader({path: library}),
        module_path="experiments.a",
    )
    module = Compiler(flat.module, module_name="experiments.a").qiec_module
    assert module is not None
    return module


def test_addresses_qualify_sites_and_targets_spell_them_back() -> None:
    table = site_table(_checked("talk.discourse"), "fit", root="experiments.a")
    rendered = [site.address.render() for site in table.sites]
    assert rendered == [
        "experiments.a.fit.a$prior",
        "experiments.a.fit.a",
        "experiments.a.fit.y",
    ]
    assert [site.kind for site in table.sites] == ["sample", "sample", "observe"]
    for site in table.sites:
        assert source_name(site.target) == site.key
    assert table.reverse_map()["a____prior"] == "experiments.a.fit.a$prior"


def test_an_imported_program_is_addressed_by_its_module() -> None:
    library = interpret_source(
        "import talk.discourse (model)\n",
        loader=MappingLoader({"talk.discourse": LIBRARY}),
    )
    checked = Compiler(library.module, module_name="main").qiec_module
    assert checked is not None
    table = site_table(checked, "talk.discourse:model", root="main")
    assert [site.address.render() for site in table.sites] == [
        "talk.discourse.model.prior",
        "talk.discourse.model.theta",
    ]


def test_renaming_the_module_keeps_every_identity() -> None:
    before = site_table(_checked("talk.discourse"), "fit", root="experiments.a")
    after = site_table(_checked("talk.dialogue"), "fit", root="experiments.b")
    assert [site.identity for site in before.sites] == [
        site.identity for site in after.sites
    ]
    assert before.sites[0].address.module == "experiments.a"
    assert after.sites[0].address.module == "experiments.b"
    assert after.readdress(before) == {key: key for key in ("a$prior", "a", "y")}


def test_renaming_a_site_keeps_its_identity() -> None:
    renamed = LIBRARY.replace("prior", "mu")
    before = site_table(_checked("talk.discourse"), "fit")
    after = site_table(_checked("talk.discourse", renamed), "fit")
    assert after.readdress(before) == {
        "a$prior": "a$mu",
        "a": "a",
        "y": "y",
    }


def test_a_changed_declaration_refuses_its_stored_sites() -> None:
    changed = LIBRARY.replace("scale=1.0)", "scale=2.0)")
    before = site_table(_checked("talk.discourse"), "fit")
    after = site_table(_checked("talk.discourse", changed), "fit")
    with pytest.raises(
        SiteError, match=r"stored site .*fit\.a\$prior has no counterpart"
    ):
        after.readdress(before)


def test_the_table_round_trips_through_its_stored_form() -> None:
    table = site_table(_checked("talk.discourse"), "fit")
    assert SiteTable.from_data(json.loads(json.dumps(table.to_data()))) == table
    with pytest.raises(SiteError):
        SiteTable.from_data({"entry": "fit", "sites": [{"module": "m"}]})


def test_path_patterns_select_by_segment_and_instantiation() -> None:
    address = SiteAddress(
        module="experiments.a.Discourse(Lexicon.Core,Worlds.Boolean)",
        declaration="fit",
        label="prior",
    )
    assert address_segments(address.render()) == (
        "experiments",
        "a",
        "Discourse(Lexicon.Core,Worlds.Boolean)",
        "fit",
        "prior",
    )
    for pattern in (
        "Discourse(*).fit.prior",
        "fit.prior",
        "experiments.*.Discourse(*).fit.prior",
        "experiments.**.prior",
        "**",
        "Discourse(Lexicon.Core,*).*.prior",
    ):
        assert SitePattern.parse(pattern).matches(address), pattern
    for pattern in (
        "Discourse().fit.prior",
        "Lexicon.Core",
        "other(*).fit.prior",
        "experiments.Discourse(*).fit.prior",
        "fit",
    ):
        assert not SitePattern.parse(pattern).matches(address), pattern
    for malformed in ("", "a..b", "Discourse(.fit"):
        with pytest.raises(SiteError):
            SitePattern.parse(malformed)


def test_bindings_resolve_patterns_and_refuse_what_names_no_site() -> None:
    table = site_table(_checked("talk.discourse"), "fit", root="experiments.a")
    assert table.resolve({"fit.a$prior": 0.3, "a": 0.1}) == {
        "a$prior": 0.3,
        "a": 0.1,
    }
    assert table.resolve({"experiments.**.a$*": 0.0}) == {"a$prior": 0.0}
    with pytest.raises(SiteError, match="names no site"):
        table.resolve({"other.prior": 0.0})
    with pytest.raises(SiteError, match="bound by both"):
        table.resolve({"a$prior": 0.0, "fit.a$prior": 1.0})


def _qvr(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["qvr", *arguments])
    return main()


def _project(root: Path, module: str, library: str = LIBRARY) -> Path:
    path = root.joinpath(*module.split("."))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".qvr").write_text(library, encoding="utf-8")
    experiment = root / "experiment.qvr"
    experiment.write_text(ROOT.format(path=module), encoding="utf-8")
    return experiment


def test_a_stored_run_replays_after_the_module_is_renamed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = tmp_path / "first"
    experiment = _project(first, "talk.discourse")
    data = f"y={json.dumps(OBSERVED)}"
    assert (
        _qvr(
            monkeypatch,
            "run",
            "--json",
            "--data",
            data,
            "--site",
            "a$prior=0.3",
            "--site",
            "fit.a=0.1",
            str(experiment),
            "fit",
        )
        == 0
    )
    stored = json.loads(capsys.readouterr().out)
    assert stored["site_values"] == {"a$prior": 0.3, "a": 0.1}
    assert stored["sites"]["sites"][0]["address"] == "experiment.fit.a$prior"
    record = tmp_path / "record.json"
    record.write_text(json.dumps(stored), encoding="utf-8")

    second = tmp_path / "second"
    renamed = _project(second, "talk.dialogue", LIBRARY.replace("prior", "mu"))
    arguments = ("run", "--json", "--data", data, "--replay", str(record))
    assert _qvr(monkeypatch, *arguments, str(renamed), "fit") == 0
    replayed = json.loads(capsys.readouterr().out)
    assert replayed["site_values"] == {"a$mu": 0.3, "a": 0.1}
    assert replayed["log_joint"] == pytest.approx(stored["log_joint"], abs=1e-12)

    changed = tmp_path / "changed"
    altered = _project(
        changed, "talk.discourse", LIBRARY.replace("scale=1.0)", "scale=2.0)")
    )
    assert _qvr(monkeypatch, *arguments, str(altered), "fit") == 1
    assert "has no counterpart" in capsys.readouterr().out


def test_the_reference_machine_reads_the_values_the_table_resolves() -> None:
    module = _checked("talk.discourse")
    table = site_table(module, "fit")
    sites = table.resolve({"fit.a$prior": 0.3, "a": 0.1})
    run = invoke_entry(module, "fit", (), data={"y": tuple(OBSERVED)}, sites=sites)
    renamed = _checked("talk.dialogue", LIBRARY.replace("prior", "mu"))
    mapping = site_table(renamed, "fit").readdress(table)
    again = invoke_entry(
        renamed,
        "fit",
        (),
        data={"y": tuple(OBSERVED)},
        sites={mapping[key]: value for key, value in sites.items()},
    )
    assert run.log_joint is not None and again.log_joint is not None
    assert float(again.log_joint) == pytest.approx(float(run.log_joint), abs=1e-12)


LEARNED = """object Term : FinSet 4
object LogWeight : Real 1

deduction G : Term -> Term [start=NP, depth=4]
    atoms NP, A, span, a
    rule np_a : span(I, K, A), span(K, J, A) |- span(I, J, NP) #[learnable]
    rule np_r : span(I, K, NP), span(K, J, A) |- span(I, J, NP) #[learnable]
    lexicon
        "a" : A = a

program score_sentence : Term -> LogWeight
    let chart = parse(G, sentence)
    score log_Z = chart.goal_weight()
    return log_Z

export score_sentence
"""


def _learned(source: str) -> SiteTable:
    module = Compiler(parse(source), module_name="m").qiec_module
    assert module is not None
    return site_table(module, "score_sentence")


def test_learned_parameters_keep_their_identity_when_their_owner_is_renamed() -> None:
    before = _learned(LEARNED)
    after = _learned(
        LEARNED.replace("deduction G ", "deduction Grammar ").replace(
            "parse(G,", "parse(Grammar,"
        )
    )
    parameters = [site for site in before.sites if site.kind == "parameter"]
    assert [site.key for site in parameters] == ["G.rule.np_a:", "G.rule.np_r:"]
    assert after.readdress(before) == {
        "G.rule.np_a:": "Grammar.rule.np_a:",
        "G.rule.np_r:": "Grammar.rule.np_r:",
    }
    changed = _learned(
        LEARNED.replace(
            "span(K, J, A) |- span(I, J, NP) #[learnable]\n    rule np_r",
            "span(K, J, NP) |- span(I, J, NP) #[learnable]\n    rule np_r",
        )
    )
    with pytest.raises(SiteError, match="no counterpart"):
        changed.readdress(before)
