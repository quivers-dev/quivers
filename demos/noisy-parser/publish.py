"""Execute the demo's experiments explicitly and prepare a portable Quarto project."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from quivers import _document_evidence
from quivers.experiments import lock_experiment, plan_experiment, run_experiment
from quivers.incremental.store import ArtifactStore
from quivers.literate.publication import export_evidence


def prepare(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("the publication destination must be empty")
    source = Path(__file__).resolve().parent
    for name in (
        "noisy_parser.qvr",
        "candidate-a.json",
        "candidate-b.json",
        "_quarto.yml",
        "results.lua",
    ):
        shutil.copyfile(source / name, destination / name)
    shutil.copyfile(_document_evidence.__file__, destination / "verify.py")
    store = ArtifactStore(destination / ".cache")
    module = destination / "noisy_parser.qvr"

    def run(experiment):
        lock_experiment(module, experiment)
        plan = plan_experiment(module, experiment, locked=True)
        (result,) = run_experiment(plan, store=store)
        return result

    baseline = run("parser_baseline")
    initial = run("initial_queries")
    meanings = run("fit_meanings")
    (destination / "sft.snapshot.json").write_text(
        json.dumps(meanings.record["outputs"]["snapshot"]) + "\n", encoding="utf-8"
    )
    preferences = run("fit_preferences")
    (destination / "dpo.snapshot.json").write_text(
        json.dumps(preferences.record["outputs"]["snapshot"]) + "\n", encoding="utf-8"
    )
    rewards = run("fit_rewards")
    results = {
        "baseline": (baseline, "result.value", None),
        "initial-probability": (initial, "exact.probability_true", "exact"),
        "initial-reward": (initial, "exact.expected_reward", "exact"),
    }
    for stage, fit in (
        ("meanings", meanings),
        ("preferences", preferences),
        ("rewards", rewards),
    ):
        results[f"{stage}-probability"] = (fit, "metrics.probability_true", "evaluated")
        results[f"{stage}-reward"] = (fit, "metrics.expected_reward", "evaluated")

    requests = []
    for name, (result, selector, guarantee) in results.items():
        request = {
            "module": module.name,
            "experiment": result.record["experiment"],
            "point": list(result.point.index),
            "run": result.ref.record,
            "select": selector,
        }
        if guarantee:
            request["require"] = guarantee
        requests.append(f"```{{qvr-result}} {name}\n{json.dumps(request)}\n```")
    document = destination / "report.qmd"
    body = (source / "report.qmd.in").read_text(encoding="utf-8")
    document.write_text(body + "\n\n" + "\n\n".join(requests) + "\n", encoding="utf-8")
    export_evidence(document, store=store)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination)
