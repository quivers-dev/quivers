"""Check the GP controls at repeated locations and reject changes of law."""

from __future__ import annotations

import math

import torch

from tests.cli.release_values.compare_releases import (
    compiled_difference,
    runtimes_disagree,
)
from tests.cli.release_values.gp_scores import verified_gp
from tests.cli.release_values.records import DrawRecord, RunRecord, encode


def _scalar(x: float) -> str:
    return encode(torch.tensor(x, dtype=torch.float64), {})


def test_near_singular_scores_require_an_independent_witness() -> None:
    points = [0.375, 0.625, 0.25, 0.8125, 0.5, 0.375, 0.625, 0.25]
    values = torch.tensor(
        [
            1.2881853972476784,
            1.6053291022458842,
            1.106092192937815,
            1.7595986128686734,
            1.456966408392855,
            1.2878064624752505,
            1.6033994414906563,
            1.1041152346774754,
        ],
        dtype=torch.float64,
    )
    run = RunRecord(
        style="interval",
        seed=1,
        inputs={"x": encode(points, {})},
        draws=(DrawRecord(family="GP", value=encode(values, {})),),
        log_joint=_scalar(23.552603801590482),
        compiled=_scalar(23.552603801700045),
        runtime="compiled",
    )
    assert verified_gp(run)
    assert not runtimes_disagree([run])
    assert compiled_difference(run, run.with_(compiled=run.log_joint))
    for bad in (
        run.with_(compiled=_scalar(23.552604)),
        run.with_(log_joint=_scalar(23.552604)),
        run.with_(inputs={"x": encode(list(reversed(points)), {})}),
        run.with_(draws=(run.draws[0].with_(family="Normal"),)),
        run.with_(compiled=_scalar(math.nan)),
    ):
        assert not verified_gp(bad)
        assert runtimes_disagree([bad])


def test_learned_length_scale_contributes_to_the_independent_joint() -> None:
    # Two distinct rows occur at five locations. The log-normal term
    # for the scale must still be included exactly once.
    x = [[1 / 3, 2 / 3], [2 / 3, 1 / 3]] * 2 + [[1 / 3, 2 / 3]]
    scale = DrawRecord(family="LogNormal", value=_scalar(3.2190406104239155))
    values = torch.tensor(
        [
            -0.8617103354306401,
            -0.7777469599044134,
            -0.8615005514267249,
            -0.7765679720161892,
            -0.863321373093052,
        ],
        dtype=torch.float64,
    )
    gp = DrawRecord(family="GP", value=encode(values, {}))
    run = RunRecord(
        style="simplex",
        seed=2,
        inputs={"x": encode(x, {})},
        draws=(scale, gp),
        runtime="compiled",
        log_joint=_scalar(10.865969080211606),
        compiled=_scalar(10.865969080283303),
    )
    assert verified_gp(run)
    assert not verified_gp(run.with_(draws=(scale.with_(value=_scalar(3.0)), gp)))
    assert not verified_gp(run.with_(draws=(gp,)))
