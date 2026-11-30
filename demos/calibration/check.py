"""Check a QVR calibration model against its exact Gaussian posterior."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.distributions import MultivariateNormal, Normal

from quivers.dsl import loads, parse
from quivers.transpile import transpile

SOURCE = Path(__file__).with_name("calibration.qvr")
DATA = {
    "x": [0.0, 0.5, 1.0, 1.5, 2.5],
    "y": [-0.75, 0.25, 0.6, 1.2, 2.15],
}
POINTS = [
    {"intercept": 0.25, "slope": 0.9},
    {"intercept": 0.6, "slope": 1.0},
    {"intercept": -0.2, "slope": 1.4},
]
TARGETS = ("pyro", "numpyro", "stan")


def check_calibration() -> list[float]:
    """Compare the complete QVR density and normalized analytic posterior."""
    model = loads(SOURCE.read_text(encoding="utf-8"))
    x = torch.tensor(DATA["x"], dtype=torch.float64)
    y = torch.tensor(DATA["y"], dtype=torch.float64)
    design = torch.stack((torch.ones_like(x), x), dim=1)
    prior_scale = torch.tensor([1.0, 2.0], dtype=torch.float64)
    noise = 0.5
    precision = torch.diag(prior_scale.reciprocal().square())
    covariance = torch.linalg.inv(precision + design.T @ design / noise**2)
    mean = covariance @ design.T @ y / noise**2
    posterior = MultivariateNormal(mean, covariance)
    evidence_cov = noise**2 * torch.eye(len(x), dtype=x.dtype)
    evidence_cov += (design * prior_scale.square()) @ design.T
    evidence = MultivariateNormal(torch.zeros_like(x), evidence_cov).log_prob(y)
    prior = Normal(0.0, prior_scale)

    joints: list[float] = []
    with torch.no_grad():
        for point in POINTS:
            beta = torch.tensor([point["intercept"], point["slope"]], dtype=x.dtype)
            direct = prior.log_prob(beta).sum()
            direct += Normal(design @ beta, noise).log_prob(y).sum()
            run = model.run("calibration", data=DATA, sites=point)
            joint = float(run.log_joint)
            assert math.isclose(joint, float(direct), abs_tol=1e-10)
            assert math.isclose(
                joint, float(posterior.log_prob(beta) + evidence), abs_tol=1e-10
            )
            joints.append(joint)

    new_reading = torch.tensor([1.0, 2.0], dtype=x.dtype)
    predictive_mean = new_reading @ mean
    predictive_sd = torch.sqrt(noise**2 + new_reading @ covariance @ new_reading)
    print(f"QVR and PyTorch log joints: {[round(value, 8) for value in joints]}")
    print(f"Posterior means (intercept, slope): {mean.tolist()}")
    print(f"Posterior covariance: {covariance.tolist()}")
    print(f"New reading at x=2: mean {predictive_mean:.6f}, SD {predictive_sd:.6f}")
    return joints


def _python_model(source: bytes):
    # The bytes come from the transpiler for the .qvr file beside this script.
    namespace: dict[str, object] = {}
    exec(source, namespace)  # noqa: S102
    return namespace["model"]


def _target_log_joints(target: str, source: bytes) -> list[float]:
    if target == "pyro":
        import pyro

        model = _python_model(source)
        data = {
            key: torch.tensor(value, dtype=torch.float64) for key, value in DATA.items()
        }
        return [
            float(
                pyro.poutine.trace(
                    pyro.condition(
                        model,
                        data={
                            key: torch.tensor(value, dtype=torch.float64)
                            for key, value in point.items()
                        },
                    )
                )
                .get_trace(**data)
                .log_prob_sum()
            )
            for point in POINTS
        ]

    if target == "numpyro":
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from numpyro.infer.util import log_density

        model = _python_model(source)
        data = {key: jnp.asarray(value) for key, value in DATA.items()}
        return [float(log_density(model, (), data, point)[0]) for point in POINTS]

    import cmdstanpy

    with TemporaryDirectory(prefix="quivers-calibration-") as directory:
        path = Path(directory) / "calibration.stan"
        path.write_bytes(source)
        model = cmdstanpy.CmdStanModel(stan_file=str(path))
        return [
            float(
                model.log_prob(params=point, data=DATA, jacobian=False, sig_figs=16)[
                    "lp__"
                ].iloc[0]
            )
            for point in POINTS
        ]


def check_target(target: str, expected: list[float]) -> None:
    """Execute generated source through the requested backend runtime."""
    source = transpile(parse(SOURCE.read_text(encoding="utf-8")), target=target)
    actual = _target_log_joints(target, source)
    for observed, reference in zip(actual, expected, strict=True):
        assert math.isclose(observed, reference, abs_tol=1e-8), (
            target,
            observed,
            reference,
        )
    print(f"{target} log joints: {[round(value, 8) for value in actual]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, action="append", default=[])
    args = parser.parse_args()
    expected = check_calibration()
    for target in args.target:
        check_target(target, expected)


if __name__ == "__main__":
    main()
