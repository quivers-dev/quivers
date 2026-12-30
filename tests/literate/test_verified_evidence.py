"""Verification reads the exact pinned attempt and the observable it retained."""

from __future__ import annotations

import json
import math

import arviz as az
import numpy as np
import pytest

from quivers._document_evidence import EvidenceError, requests, stage
from quivers.experiments import plan_experiment, run_experiment
from quivers.experiments.records import read_run
from quivers.incremental.store import ArtifactStore
from quivers.literate.publication import export_evidence, verify_document

MODULE = """\
export define triple(n : Int) : Int !{} =
    return n * 3

experiment selected
    program triple
    sweep n in [2, 4]
    infer exact
    seed 3
"""


def request(
    run, *, anchor="example", select="result.value", body="", module="model.qvr"
):
    selector = {
        "module": module,
        "experiment": run.record["experiment"],
        "point": list(run.point.index),
        "run": run.ref.record,
        "select": select,
    }
    return f"```{{qvr-result}} {anchor}\n{json.dumps(selector)}\n{body}```\n"


def test_exact_point_and_display_are_verified_without_execution(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "cache")
    source = tmp_path / "model.qvr"
    source.write_text(MODULE)
    document = tmp_path / "report.qmd"
    plan = plan_experiment(source, "selected", locked=True)
    _, run = run_experiment(plan, store=store)
    document.write_text("A sentence.\n\n" + request(run) + request(run, anchor="other"))
    monkeypatch.setattr(
        "quivers.experiments.runner._run_outputs", lambda *a: pytest.fail("execution")
    )
    values, errors = verify_document(document, store=store)
    assert not errors
    assert values["example"].id == values["other"].id
    assert values["example"].value == 12
    assert values["example"].evidence == "exact"

    document.write_text(request(run, body="99\n"))
    assert verify_document(document, store=store)[1][0].code == "evidence-display"
    document.write_text(request(run).replace('"point": [1]', '"point": [0]'))
    assert verify_document(document, store=store)[1][0].code == "evidence-stale"
    document.write_text(request(run))
    source.write_text(MODULE.replace(" * 3", " * 4"))
    assert verify_document(document, store=store)[1][0].code == "evidence-stale"


def test_portable_archive_refuses_modified_or_missing_evidence(tmp_path):
    source = tmp_path / "model.qvr"
    source.write_text(MODULE)
    store = ArtifactStore(tmp_path / "cache")
    run = run_experiment(plan_experiment(source, "selected", locked=True), store=store)[
        0
    ]
    document = tmp_path / "report.qmd"
    document.write_text(request(run))
    export_evidence(document, store=store)
    target = tmp_path / "result.json"
    manifest = stage(document, target)
    assert manifest["results"]["example"]["display"] == "6"
    stored = tmp_path / "evidence" / f"{run.ref.record}.json"
    payload = stored.read_bytes()
    stored.write_bytes(payload.replace(b'"value":6', b'"value":0'))
    with pytest.raises(EvidenceError, match="checksum"):
        stage(document, target)
    assert json.loads(target.read_text()) == manifest
    stored.unlink()
    with pytest.raises(EvidenceError) as error:
        stage(document, target)
    assert error.value.code == "evidence-missing"
    stored.write_bytes(payload)
    source.write_text(MODULE.replace("* 3", "* 4"))
    with pytest.raises(EvidenceError) as error:
        stage(document, target)
    assert error.value.code == "evidence-stale"


def test_scanner_has_utf8_ranges_and_ignores_quoted_fences():
    request_text = (
        "```{qvr-result} item\r\n"
        '{"experiment":"test","point":[],"run":"'
        + "0"
        * 64
        + '","select":"result.value"}\r\n'
        "```\r\n"
    )
    prefix = "📚\r\n````markdown\r\n" + request_text + "````\r\n"
    (result,) = requests(prefix + request_text)
    assert result.line == 7
    assert result.start == len(prefix.encode())
    assert (prefix + request_text).encode()[
        result.start : result.end
    ].decode() == request_text


def test_nuts_refresh_bypasses_fit_cache_but_retains_old_chains(tmp_path, monkeypatch):
    source = tmp_path / "model.qvr"
    upstream = tmp_path / "inputs.qvr"
    upstream.write_text(
        "export define shift(raw : Real) : Real[Fin 1] !{} =\n    return for i : Fin 1. raw + 0.0\n"
    )
    source.write_text("""\
import inputs as U
object Obs : FinSet 1
export program model : Obs -> Real 1
    let value <- sample Normal(loc=0.0, scale=1.0)
    observe y : Obs <- Normal(loc=value, scale=1.0)
    return value
experiment fits
    program model
    fix raw = 0.25
    let y <- U.shift(raw)
    infer nuts(warmup=5, draws=8, chains=2)
    seed 7
""")
    store = ArtifactStore(tmp_path / "cache")
    plan = plan_experiment(source, "fits", locked=True)
    (first,) = run_experiment(plan, store=store)
    (reused,) = run_experiment(plan, store=store, rerun=True)
    assert any(
        line.startswith("fit ") and line.endswith("reused")
        for line in reused.record["log"]
    )
    document = tmp_path / "report.qmd"
    document.write_text(request(first, select="quantile.value.50"))
    values, errors = verify_document(document, store=store)
    assert not errors
    assert values["example"].evidence == "estimate"
    assert first.record["outputs"]["draw_schema"]["value"]["shape"] == [2, 8]
    assert first.record["outputs"]["diagnostics"]["sample_stats"]
    original_fit = first.record["outputs"]["fit_artifact"]
    assert store.get("fit-result", original_fit)

    (fresh,) = run_experiment(plan, store=store, refresh_fit=True)
    assert fresh.ref.record != first.ref.record
    assert any(
        line.startswith("let ") and line.endswith("reused")
        for line in fresh.record["log"]
    )
    assert any(
        line.startswith("fit ") and line.endswith("computed")
        for line in fresh.record["log"]
    )
    assert read_run(store, first.ref.record)[0] == first.record
    assert (
        verify_document(document, store=store)[0]["example"].id == values["example"].id
    )
    assert store.get("fit-result", original_fit)

    upstream.write_text(upstream.read_text().replace("raw + 0.0", "raw * 1.0"))
    changed = plan_experiment(source, "fits", locked=True)
    assert changed.points[0].hash != first.point.hash
    (invalidated,) = run_experiment(changed, store=store)
    assert all(
        any(
            line.startswith(prefix) and line.endswith("computed")
            for line in invalidated.record["log"]
        )
        for prefix in ("let ", "fit ")
    )
    assert verify_document(document, store=store)[1][0].code == "evidence-stale"


def test_editor_and_terminal_inspect_a_publication(tmp_path):
    pytest.importorskip("pygls")
    from quivers.cli.repl_session import ReplSession
    from quivers.lsp.document import DocumentState

    store = ArtifactStore(tmp_path / "store")
    source = tmp_path / "model.qvr"
    source.write_text(MODULE)
    plan = plan_experiment(source, "selected", locked=True)
    run = run_experiment(plan, store=store)[0]
    document = tmp_path / "report.qmd"
    text = "Results.\n\n" + request(run)
    document.write_text(text)
    export_evidence(document, store=store)
    editor = DocumentState(uri=document.as_uri())
    editor.update(source=text, version=1)
    assert not editor.diagnostics
    assert "`6`" in editor.result_hovers[2]
    response = ReplSession().dispatch(f":evidence {document}")
    assert "example: 6 [exact]" in response.body
    source.write_text(MODULE.replace(" * 3", " * 4"))
    editor.update(source=text, version=2)
    assert editor.diagnostics[0].code == "evidence-stale"


def test_literate_document_can_archive_its_own_experiment(tmp_path):
    document = tmp_path / "model.qvr.md"
    text = "# Original prose\n\n```qvr\n" + MODULE + "```\n"
    document.write_text(text)
    store = ArtifactStore(tmp_path / "cache")
    plan = plan_experiment(document, "selected", locked=True)
    run = run_experiment(plan, store=store)[0]
    document.write_text(
        text.replace("Original prose", "📚 New prose") + request(run, module=None)
    )
    export_evidence(document, store=store)
    target = tmp_path / "manifest.json"
    assert stage(document, target)["results"]["example"]["display"] == "6"
    document.write_text(document.read_text().replace(" * 3", " * 4"))
    with pytest.raises(EvidenceError) as error:
        stage(document, target)
    assert error.value.code == "evidence-stale"


def test_native_record_selector_uses_the_checked_field_type(tmp_path):
    source = tmp_path / "model.qvr"
    source.write_text(
        MODULE.replace(": Int !{} =", ": {answer : Int} !{} =").replace(
            "return n * 3", "return {answer = n * 3}"
        )
    )
    store = ArtifactStore(tmp_path / "cache")
    plan = plan_experiment(source, "selected", locked=True)
    run = run_experiment(plan, store=store)[0]
    document = tmp_path / "report.qmd"
    document.write_text(request(run, select="result.value.answer"))
    values, errors = verify_document(document, store=store)
    assert not errors
    assert values["example"].value == 6
    assert values["example"].schema.family == "Int"
    document.write_text(request(run, select="result.value.renamed"))
    assert verify_document(document, store=store)[1][0].code == "evidence-selector"


def test_a_fit_reports_split_rhat_ess_and_mcse_as_arviz_computes_them(tmp_path):
    """A NUTS fit stores each convergence diagnostic and a document reads it.

    Parameters
    ----------
    tmp_path : Path
        The test's directory.
    """
    source = tmp_path / "model.qvr"
    source.write_text("""\
object Obs : FinSet 1
object Values : Real 1

export program model : Obs -> Values
    let value <- sample Normal(loc=0.0, scale=1.0)
    observe y : Obs <- Normal(loc=value, scale=1.0)
    return value
experiment fits
    program model
    fix y = [0.5]
    infer nuts(warmup=30, draws=60, chains=2)
    seed 11
""")
    store = ArtifactStore(tmp_path / "cache")
    (run,) = run_experiment(plan_experiment(source, "fits", locked=True), store=store)
    record = run.record
    assert isinstance(record, dict)
    outputs = record["outputs"]
    assert isinstance(outputs, dict)
    recorded, summaries = outputs["draws"], outputs["summary"]
    assert isinstance(recorded, dict) and isinstance(summaries, dict)
    stored = summaries["value"]
    assert isinstance(stored, dict)
    draws = np.asarray(recorded["value"], dtype=np.float64)
    assert draws.shape == (2, 60)
    squared = (draws - draws.mean()) ** 2
    expected = {
        "r_hat": float(az.rhat(draws, method="rank")),
        "ess_bulk": float(az.ess(draws, method="bulk")),
        "ess_tail": float(az.ess(draws, method="tail", prob=(0.05, 0.95))),
        "mcse_mean": float(az.mcse(draws, method="mean")),
        # the delta method on the variance, with the ESS of the squared
        # deviations
        "mcse_sd": math.sqrt(
            ((squared**2).mean() - squared.mean() ** 2)
            / (4 * squared.mean() * float(az.ess(squared, method="mean")))
        ),
    }
    for statistic, value in expected.items():
        assert stored[statistic] == pytest.approx(value, rel=1e-10), statistic
        document = tmp_path / f"{statistic}.qmd"
        document.write_text(request(run, select=f"summary.value.{statistic}"))
        values, errors = verify_document(document, store=store)
        assert not errors, statistic
        assert values["example"].value == stored[statistic]
        assert values["example"].evidence == "estimate"
