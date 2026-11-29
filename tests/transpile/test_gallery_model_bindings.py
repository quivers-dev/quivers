"""Check the gallery payload built from explicit QVR model bindings."""

from pathlib import Path

import pytest
import torch

from tests.transpile import _gallery_data as gallery


def _example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, snippet: str
) -> Path:
    monkeypatch.setattr(gallery, "_GALLERY_DOCS", tmp_path)
    path = tmp_path / "fixture.qvr"
    path.write_text(source, encoding="utf-8")
    path.with_suffix(".md").write_text(
        "### Generating synthetic data\n\n```python\n" + snippet + "```\n",
        encoding="utf-8",
    )
    return path


def test_gallery_source_fallback_reads_the_vae_sample_site() -> None:
    source = gallery._GALLERY_SOURCE / "vae.qvr"
    assert gallery._sample_site_names(source, None) == ["z"]


def test_gallery_source_reads_patterns_and_nested_sites_in_order(
    tmp_path: Path,
) -> None:
    source = tmp_path / "scopes.qvr"
    source.write_text(
        """\
object Row : FinSet 2
object State : FinSet 2
program child : Row -> Real 1
    let inner <- sample Normal(loc=0.0, scale=1.0)
    return inner
program p : Row -> Real 1
    let (left, right) <- sample pair
    let inlined <- program child
    let states <- apply recipe
    marginalize k : State <- Categorical(probs=[0.5, 0.5])
        let local : Row <- sample Normal(loc=0.0, scale=1.0)
        observe y : Row <- Normal(loc=local, scale=1.0)
    let final <- sample Normal(loc=0.0, scale=1.0)
    return final
export p
""",
        encoding="utf-8",
    )
    assert gallery._qvr_sample_names(source) == [
        "inner",
        "left",
        "right",
        "local",
        "final",
    ]
    assert gallery._qvr_observe_names(source) == ["y"]
    assert not gallery._program_is_plateless(source)


def test_event_axis_option_does_not_change_the_gallery_row_rule(tmp_path: Path) -> None:
    source = tmp_path / "simplex.qvr"
    source.write_text(
        """\
object Component : FinSet 2
program p : Component -> Real 2
    let weights <- sample Dirichlet(concentration=[1.0, 1.0]) [over=Component]
    return weights
export p
""",
        encoding="utf-8",
    )
    assert gallery._program_is_plateless(source)


def test_gallery_fallback_routes_indexed_draws_and_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _example(
        tmp_path,
        monkeypatch,
        """\
object Row : FinSet 3
program p : Row -> Real 1
    let z : Row <- sample Normal(loc=0.0, scale=1.0)
    observe y <- Normal(loc=z, scale=1.0)
    return y
export p
""",
        "true_z = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)\n"
        "observations = {'y': torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64)}\n",
    )
    data = gallery.load_gallery_data(model)
    assert data is not None and data.monadic is None
    assert not data.single_row
    point = gallery.point_from_dataset(data)
    assert point.params == {"z": [1.0, 2.0, 3.0]}
    assert point.data == {"y": [4.0, 5.0, 6.0]}


def test_gallery_payload_uses_morphism_names_for_compiled_parameter_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = """\
object Input : Real 2
object Output : Real 2
morphism kernel : Input -> Output [role=kernel] ~ Normal
morphism likelihood : Output -> Output [role=kernel] ~ Normal
program p : Input -> Output
    let z <- sample kernel
    observe y <- likelihood(z)
    return y
export p
"""
    model = _example(
        tmp_path,
        monkeypatch,
        source,
        f"from quivers.dsl import loads\nmodel = loads({source!r}).morphism\n"
        "true_z = torch.tensor([[0.5, -0.25]], dtype=torch.float64)\n"
        "observations = {'y': torch.tensor([[1.0, 0.0]], dtype=torch.float64)}\n",
    )
    with torch.random.fork_rng():
        dataset = gallery.load_gallery_data(model)
    assert dataset is not None and dataset.monadic is not None
    assert dataset.single_row
    params = dict(dataset.monadic.named_parameters())
    point = gallery.point_from_dataset(dataset)
    assert point.params == {"z": [0.5, -0.25]}
    assert point.data["y"] == [1.0, 0.0]
    for site, morphism in [("z", "kernel"), ("y", "likelihood")]:
        for kind in ("weight", "bias"):
            wire = f"{morphism}_param_{kind}"
            tensor = params[f"_step_{site}.param_source.linear.{kind}"]
            torch.testing.assert_close(
                dataset.param_wires[wire], tensor.detach().to(dtype=torch.float64)
            )
            assert point.data[wire] == tensor.detach().reshape(-1).tolist()
            assert f"{site}_param_{kind}" not in point.data
