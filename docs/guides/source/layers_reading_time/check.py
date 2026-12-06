"""Compare QVR experiment preparation with the Python Layers API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from quivers.data import project_layers
from quivers.experiments import LayersSnapshot, plan_experiment, run_experiment
from quivers.incremental.store import ArtifactStore
from quivers.inference import MCMC, NUTSKernel
from quivers.modeling import Model
from quivers.modeling.methods import MCMCMethod

ROOT = Path(__file__).parent


def check_inputs() -> dict[str, torch.Tensor]:
    """Compare the ordered tensors and trace each row to the pinned stimulus."""
    plan = plan_experiment(
        ROOT / "layers_reading_time.qvr", "inspect_inputs", locked=True
    )
    (corpus,) = plan.data
    assert corpus.pin is not None
    snapshot = LayersSnapshot.from_bytes(
        Path(corpus.path).read_bytes(), digest=corpus.pin.digest
    )
    rows = project_layers(
        snapshot, plan.module, "project_rows", row_key=("reader", "item", "region")
    )
    data = rows.dataset_schema(
        objects={"reader": "Reader", "item": "Item"},
        plate_indices={"reader": "reader_idx", "item": "item_idx"},
        covariates={"tenure": "tenure"},
        observations={"y": "y"},
    ).observations_dict()

    with TemporaryDirectory() as work:
        (point,) = run_experiment(plan, store=ArtifactStore(Path(work)))
    inputs = point.record["outputs"]["result"]["value"]
    assert inputs["ready"]
    for name, expected in (("tenure", [1.0, 8.0]), ("y", [-0.06, 0.048])):
        torch.testing.assert_close(data[name], torch.tensor(inputs[name]))
        torch.testing.assert_close(data[name], torch.tensor(expected))

    assert [row.reading_time_ms for row in rows.rows] == [385, 412]
    assert data["reader_idx"].tolist() == [0, 0]
    assert len(set(data["item_idx"].tolist())) == 2
    assert [row.key[2] for row in rows.row_provenance] == [4, 6]
    for row in rows.row_provenance:
        parser = dict(row.coordinates)["parser"]
        view = snapshot.tokenization(parser.space.record, parser.space.tokenization)
        assert view.token(parser).text == "followed"
    print(
        "QVR and Python agree on the two aligned responses and Tenure [1, 8].",
        flush=True,
    )
    return data


def fit_models(data: dict[str, torch.Tensor], reference: Path | None) -> None:
    """Fit the two models and optionally compare with the locked experiment draws."""
    model = Model(
        (ROOT / "layers_reading_time" / "regression.qvr").read_text(),
        entry="fit_reading_time",
    )
    points = {}
    if reference is not None:
        for point in json.loads(reference.read_text())["points"]:
            record = point["record"]
            points[record["point"]["values"]["include_tenure"]] = record["outputs"][
                "draws"
            ]

    for include in (False, True):
        tenure = data["tenure"] if include else torch.zeros_like(data["tenure"])
        sampler = MCMC(
            NUTSKernel(), num_warmup=20, num_samples=20, num_chains=2, seed=7
        )
        fit = model.fit(
            {"tenure": tenure, "y": data["y"], "ready": True},
            method=MCMCMethod(sampler=sampler),
            seed=7,
        )
        draws = fit.draws(num_samples=20, seed=7)
        if reference is not None:
            for name, samples in draws.items():
                expected = torch.tensor(points[include][name], dtype=samples.dtype)
                torch.testing.assert_close(samples, expected, rtol=1e-5, atol=1e-6)
        print(
            f"include_tenure={include}: slope mean {draws['slope'].mean().item():.6f}"
        )


def main() -> None:
    """Run the pinned projection check and the optional fit comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--compare", type=Path, help="JSON from the locked QVR fit")
    args = parser.parse_args()
    if args.inspect_only and args.compare is not None:
        parser.error("--compare requires fitting")
    data = check_inputs()
    if not args.inspect_only:
        fit_models(data, args.compare)


if __name__ == "__main__":
    main()
