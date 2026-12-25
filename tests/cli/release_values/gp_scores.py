"""Independent scores for the squared-exponential GP controls.

Nearby or repeated locations can make the covariance nearly singular. Even a correctly
rounded covariance entry can affect the last several places of the joint.
For these controls, evaluate the joint and its sensitivity at 65 digits.
This leaves the comparison of the same backend across releases unchanged.
"""

from __future__ import annotations

import math

import mpmath as mp
import torch

from quivers.core._util import EPS
from tests.cli.release_values.records import RunRecord, decode


def verified_gp(run: RunRecord) -> bool:
    """Check both densities against the joint at the recorded locations.

    Each score has a budget of one binary64 ulp per covariance entry,
    propagated through the derivative of the joint with respect to that
    entry. This budget concerns the covariance alone. It cannot account
    for different inputs, returned values or draws across releases.
    """
    laws = tuple(draw.family for draw in run.draws)
    observed = set(run.inputs) == {"x", "y"} and laws == ("LogNormal",)
    learned = laws == ("GP",) and set(run.inputs) == {
        "x",
        "vals",
        "g_param_length_scale",
        "g_param_amplitude",
    }
    if observed:
        values = torch.as_tensor(decode(run.inputs["y"]), dtype=torch.float64)
    elif learned or (
        set(run.inputs) == {"x"} and laws in (("GP",), ("LogNormal", "GP"))
    ):
        values = decode(run.draws[-1].value)
    else:
        return False
    x = torch.as_tensor(decode(run.inputs["x"]), dtype=torch.float64)
    if not isinstance(values, torch.Tensor) or values.dtype != torch.float64:
        return False
    with mp.workdps(65):
        prior = mp.mpf(0)
        if learned and x.shape == (3, 2):

            def positive(name: str) -> mp.mpf:
                raw = mp.mpf(float(run.inputs[name]))
                return mp.log1p(mp.exp(raw)) + mp.mpf(EPS)

            length = positive("g_param_length_scale")
            amplitude = positive("g_param_amplitude")
        elif not learned and laws == ("GP",) and x.shape == (8,):
            x = x[:, None]
            amplitude = length = mp.mpf(1)
        elif (laws == ("LogNormal", "GP") and x.shape == (5, 2)) or (
            observed and x.shape == (4,)
        ):
            if observed:
                x = x[:, None]
            ell = decode(run.draws[0].value)
            if (
                not isinstance(ell, torch.Tensor)
                or ell.ndim
                or not 0 < float(ell) < math.inf
            ):
                return False
            length = mp.mpf(float(ell))
            amplitude = mp.mpf(1.3)
            prior = -2 * mp.log(length) ** 2 - mp.log(length * mp.sqrt(2 * mp.pi) / 2)
        else:
            return False
        n = len(x)
        if values.shape != (n,) or not torch.isfinite(x).all():
            return False
        points = [[mp.mpf(z) for z in row] for row in x.tolist()]
        y = mp.matrix(values.tolist())
        cov = mp.matrix(n)
        for i, p in enumerate(points):
            for j, q in enumerate(points):
                r2 = sum((u - v) ** 2 for u, v in zip(p, q, strict=True))
                cov[i, j] = amplitude**2 * mp.exp(-r2 / (2 * length**2))
                if i == j:
                    cov[i, j] += mp.mpf(1e-6)
        precision = mp.inverse(cov)
        z = precision * y
        joint = prior - (n * mp.log(2 * mp.pi) + mp.log(mp.det(cov)) + (y.T * z)[0]) / 2
        derivative = (z * z.T - precision) / 2
        budget = sum(
            abs(derivative[i, j]) * math.ulp(float(cov[i, j]))
            for i in range(n)
            for j in range(n)
        )
        for text in (run.log_joint, run.compiled):
            score = decode(text)
            if (
                not isinstance(score, torch.Tensor)
                or score.ndim
                or score.dtype != torch.float64
            ):
                return False
            if not abs(float(score) - joint) <= budget:
                return False
        return True
