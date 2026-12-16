"""The checked, streamed cluster t statistic and its original-null fallback."""

from __future__ import annotations

import json

import pytest
import torch

from quivers.experiments import plan_experiment, resampling
from quivers.experiments._cluster_t import fused_cluster_null
from quivers.qiec.execution import run_named
from quivers.qiec.kernels import clusters


def _fixture(tmp_path, draws, *, threshold, degenerate=False, altered=False):
    if degenerate:
        data = torch.tensor([[1.0, -2.0], [-1.0, 2.0], [1.0, -2.0], [-1.0, 2.0]])
    else:
        data = torch.tensor([[0.2, 1.4], [0.9, -0.3], [1.2, 1.7], [-0.8, 0.4]])
    inputs = {
        "x": data.to(torch.float64),
        "source": torch.tensor([0, 1, 0, 1]),
        "target": torch.tensor([1, 0, 0, 1]),
    }
    for name, value in inputs.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(value.tolist()))
    denominator = "count - 1.0" if not altered else "count + 1.0"
    path = tmp_path / "cluster.qvr"
    path.write_text(f"""
import std.resampling
import std.clusters
open std.resampling
open std.clusters

export define watched(x : Real[Fin 4, Fin 2], source : Int[Fin 4], target : Int[Fin 4]) : Real !{{}} =
    return x[0, 0] * 0.0

define statistic[subjects : Nat, sites : Nat, edges : Nat](samples : Real[Fin subjects, Fin sites], signs : Real[Fin subjects], cut : Real, starts : Int[Fin edges], ends : Int[Fin edges]) : Real !{{}} =
    let count = real(length(signs))
    let average = matmul(signs, samples) / count
    let variance = (sum(square(samples), axis=0) - count * square(average)) / ({denominator})
    let student = average / sqrt(variance / count)
    let answer <- max_cluster_mass[sites, edges](student, cut, starts, ends)
    return answer

experiment clustered
    program watched
    data x <- "x.json"
    data source <- "source.json"
    data target <- "target.json"
    infer sample
    seed 1
    let flips <- sign_flips[4]()
    null mass(draws={draws}, chunk=4) over g in flips <- statistic[4, 2, 4](x, g, {threshold}, source, target)
""")
    plan = plan_experiment(path)
    (stage,) = plan.preparation
    inputs["flips"] = run_named(plan.module, stage.entry, (), record_trace=False).value
    return plan, inputs


@pytest.mark.parametrize("draws", [7, 16])
def test_cluster_t_null_matches_the_original_checked_path(tmp_path, monkeypatch, draws):
    plan, inputs = _fixture(tmp_path, draws, threshold="-0.5")
    (item,) = plan.nulls
    entry = item.exact if draws == 16 else item.random
    assert fused_cluster_null(plan.module, entry) is not None
    calls = []
    operator = clusters.native_operator

    def observe(namespace, name):
        native = operator(namespace, name)

        def evaluate(*args):
            calls.append(args[0].shape[0])
            return native(*args)

        return evaluate

    monkeypatch.setattr(clusters, "native_operator", observe)
    optimized = resampling.run_null(plan.module, item, inputs)
    monkeypatch.setattr(resampling, "fused_cluster_null", lambda *args: None)
    original = resampling.run_null(plan.module, item, inputs)
    assert sum(calls) == draws
    assert optimized == original


def test_cluster_t_null_declines_positional_thresholds_and_modified_arithmetic(
    tmp_path, monkeypatch
):
    plan, inputs = _fixture(tmp_path, 7, threshold="0.5 + g[0]")
    (item,) = plan.nulls
    assert fused_cluster_null(plan.module, item.random) is not None

    def forbidden(*args):
        pytest.fail("a positional threshold entered the shared-threshold native kernel")

    monkeypatch.setattr(clusters, "native_operator", forbidden)
    optimized = resampling.run_null(plan.module, item, inputs)
    monkeypatch.setattr(resampling, "fused_cluster_null", lambda *args: None)
    assert optimized == resampling.run_null(plan.module, item, inputs)

    altered, _ = _fixture(tmp_path, 7, threshold="0.5", altered=True)
    assert fused_cluster_null(altered.module, altered.nulls[0].random) is None


def test_cluster_t_null_retries_a_degenerate_tile_in_the_checked_path(
    tmp_path, monkeypatch
):
    plan, inputs = _fixture(tmp_path, 16, threshold="0.5", degenerate=True)
    (item,) = plan.nulls
    assert fused_cluster_null(plan.module, item.exact) is not None
    with pytest.raises(
        ZeroDivisionError, match="div_real divides by zero"
    ) as optimized:
        resampling.run_null(plan.module, item, inputs)
    monkeypatch.setattr(resampling, "fused_cluster_null", lambda *args: None)
    with pytest.raises(ZeroDivisionError, match="div_real divides by zero") as original:
        resampling.run_null(plan.module, item, inputs)
    assert str(optimized.value) == str(original.value)
