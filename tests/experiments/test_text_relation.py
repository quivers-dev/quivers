"""Source-declared text relations in checked runs and locked experiments."""

import json
from math import log
from pathlib import Path

import pytest
import torch

from quivers.cli import main
from quivers.dsl import Compiler, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_tooling import qiec_binding_map
from quivers.experiments import LayersSnapshot
from quivers.incremental.fits import FitCache
from quivers.incremental.store import ArtifactStore
from quivers.qiec import (
    DECLARED_RUNTIME,
    ExecutionFailure,
    RuntimeConfiguration,
    dumps,
    loads,
)
from quivers.qiec.entries import invoke_entry
from quivers.transpile.qiec_ir import outcome_capability_diagnostics


_FIXTURES = Path(__file__).parent / "fixtures"
_SPELLING = (_FIXTURES / "layers-spelling.qvr").read_text()


def _source() -> str:
    topology, _, projection_and_score = _SPELLING.partition("\ndefine word(")
    _, _, score = projection_and_score.partition("\nexport define score(")
    score, _, _ = score.partition("\nexperiment ")
    topology = topology[topology.index("object Canonical") :]
    return (
        topology
        + "\nexport define score("
        + score
        + """
export define score_text(canonical : String, observed : String, weights : Real[Fin 4]) : Real * LogWeight * Real !{} =
    score(spelling.tape0(canonical), spelling.tape1(observed), weights)
"""
    )


def _oracle(copy, delete, insert, unit):
    one_edit = 4 * copy**7 * delete
    three_edits = 12 * copy**6 * delete**2 * insert
    mass = one_edit + three_edits
    total = copy**6 * (copy + 2 * delete) ** 2 * (1 + 9 * insert)
    return unit**2 * mass, mass / total, (one_edit + 3 * three_edits) / mass


def _module():
    compiler = Compiler(parse(_source()), module_name="text_relation")
    assert compiler.qiec_module is not None
    return compiler.qiec_module


def test_source_query_round_trips_checks_weights_and_preserves_gradients():
    module = loads(dumps(_module()))
    logits = torch.tensor(
        [0.9, 0.1, -1.2, -2.0], dtype=torch.float64, requires_grad=True
    )
    weights = logits.sigmoid()
    unit, copy, delete, insert = weights.unbind()
    pair, conditional, edits = _oracle(copy, delete, insert, unit)
    result = invoke_entry(module, "score_text", ("followed", "folowed", weights))
    assert isinstance(result.value, tuple)
    for score, projected in zip(
        result.value, (pair, conditional.log(), edits), strict=True
    ):
        torch.testing.assert_close(score, projected)
        torch.testing.assert_close(
            torch.autograd.grad(score, logits, retain_graph=True)[0],
            torch.autograd.grad(projected, logits, retain_graph=True)[0],
        )

    with pytest.raises(ExecutionFailure, match="outside 'Observed'"):
        invoke_entry(module, "score_text", ("followed", "fallowed", weights))
    diagnostics = outcome_capability_diagnostics(module, "stan")
    assert any(
        item.feature == "text-relation-query"
        and item.computation == "score_text"
        and item.origin is not None
        for item in diagnostics
    )


def test_generated_tape_names_resolve_to_their_relation_and_check_nominal_types():
    source = _source()
    bindings = qiec_binding_map(parse(source))
    assert bindings["spelling.Tape0"].kind == "family"
    assert bindings["spelling.tape1"].kind == "constructor"
    assert bindings["spelling.weight"].kind == "computation"
    assert bindings["spelling.weight"].owner == bindings["spelling"].owner
    reversed_words = source.replace(
        "spelling.tape0(canonical), spelling.tape1(observed)",
        "spelling.tape1(canonical), spelling.tape0(observed)",
    )
    with pytest.raises(QiecDiagnosticError, match="Tape[01]"):
        Compiler(parse(reversed_words), module_name="reversed").qiec_module


def test_explicit_runtime_override_has_a_distinct_cache_identity(tmp_path):
    module = _module()
    cache = FitCache(ArtifactStore(tmp_path))
    arguments = ("followed", "folowed", (1.0, 0.5, 0.1, 0.15))
    default = cache.run(module, "score_text", arguments, seed=2)
    assert not default.hit
    assert cache.run(module, "score_text", arguments, seed=2).hit
    # an explicit configuration is the whole runtime: the core provider alone
    # does not serve the relation's foreign handler, so the override is
    # refused rather than answered from the default run's stored record
    with pytest.raises(ExecutionFailure, match="no runtime clauses"):
        cache.run(
            module, "score_text", arguments, seed=2, runtime=RuntimeConfiguration()
        )
    overridden = cache.run(
        module, "score_text", arguments, seed=2, runtime=DECLARED_RUNTIME
    )
    assert not overridden.hit and overridden.key != default.key
    assert isinstance(overridden.payload, dict) and isinstance(default.payload, dict)
    assert overridden.payload["value"] == default.payload["value"]
    assert cache.run(
        module, "score_text", arguments, seed=2, runtime=DECLARED_RUNTIME
    ).hit


def test_locked_layers_spelling_experiment_runs_without_a_provider(tmp_path, capsys):
    pytest.importorskip("lairs")
    (tmp_path / ".qvr").mkdir()
    data = tmp_path / "study.layers.json"
    records = json.loads((_FIXTURES / "reading-times.layers-records.json").read_bytes())
    snapshot = LayersSnapshot.from_records(records)
    data.write_bytes(snapshot.to_bytes())
    source = tmp_path / "study.qvr"
    source.write_text(_SPELLING)
    target = str(source)
    assert main(["experiment", "lock", target]) == 0
    assert (tmp_path / "qvr.experiments.lock").is_file()
    capsys.readouterr()
    assert main(["experiment", "run", target, "--locked", "--json"]) == 0
    run = json.loads(capsys.readouterr().out)
    for point, delete in zip(run["points"], (0.1, 0.2), strict=True):
        record = point["record"]
        assert record["inputs"]["data"][0]["digest"] == snapshot.digest
        pair, conditional, edits = _oracle(0.5, delete, 0.15, 1.0)
        assert record["outputs"]["result"]["value"] == pytest.approx(
            (pair, log(conditional), edits)
        )
        assert [stage["reused"] for stage in record["inputs"]["preparation"]] == [
            *([delete == 0.2] * 4),
            False,
        ]
