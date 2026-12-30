"""A model and the source saved with a fit load the same module graph."""

from pathlib import Path

import pytest
import torch

from quivers.dsl.modules import ModuleError, SourceModule
from quivers.modeling import Model, ProgramSource
from quivers.packages.workspace import PackageError, Workspace
from tests.packages._support import package_manifest, write_package


_SIGNATURE = """export signature WorldModel
    define weight(n : Int) : Real !{}

hole Worlds : WorldModel
"""
_WEIGHT = """export define weight(n : Int) : Real !{} =
    return 0.25
"""
_PROGRAM = """object Out : Real 1
program regression : Unit -> Out
    let mu <- Worlds.weight(2)
    let b <- sample Normal(loc=mu, scale=1.0)
    return b
export regression
"""


def _score(model: Model) -> torch.Tensor:
    score = model.bind({}).trace({"b": torch.tensor([0.25])}).log_joint
    assert score is not None
    return score


def test_packaged_model_carries_the_resolved_default_link_into_offline_replay(
    tmp_path: Path,
) -> None:
    dependency = write_package(
        tmp_path / "worlds",
        package_manifest("worlds", "1.0.0", modules=("worlds.boolean",)),
        {"worlds.boolean": _WEIGHT, "worlds.secret": _WEIGHT},
    )
    app = write_package(
        tmp_path / "app",
        package_manifest(
            "app",
            "0.1.0",
            'worlds = { path = "../worlds" }\n',
            modules=("app.model", "app.sigs"),
            extra='[holes]\nWorlds = { default = "worlds.boolean" }\n',
        ),
        {
            "app.sigs": _SIGNATURE,
            "app.model": "import app.sigs\nimport Worlds\n" + _PROGRAM,
        },
    )
    Workspace(app).lock()
    file = app / "app/model.qvr"
    with pytest.raises(ModuleError):
        ProgramSource.of_file(file, roots=(file.parent,))
    with pytest.raises(PackageError, match="worlds.secret"):
        ProgramSource.of_file(file, links={"Worlds": "worlds.secret"})

    model = Model.from_file(file)
    saved = model.source.to_json()
    assert [(link.hole, link.module) for link in model.source.links] == [
        ("Worlds", "worlds.boolean")
    ]
    expected = _score(model)
    assert expected.item() == pytest.approx(-0.9189385332)
    dependency.rename(tmp_path / "other")
    app.rename(tmp_path / "gone")
    replay = Model(ProgramSource.from_json(saved))
    assert replay.source.to_json() == saved
    assert torch.equal(_score(replay), expected)


@pytest.mark.parametrize("name", ["one-pass.qvr", "one.pass.qvr.md"])
def test_a_file_root_survives_replay_even_if_it_cannot_name_an_import(
    tmp_path: Path, name: str
) -> None:
    helper = tmp_path / "support.qvr"
    helper.write_text(_WEIGHT)
    file = tmp_path / name
    text = "import support as Worlds\n" + _PROGRAM
    file.write_text(text if name.endswith(".qvr") else "```qvr\n" + text + "```\n")
    model = Model.from_file(file)
    saved = model.source.to_json()
    file.unlink()
    helper.unlink()
    replay = ProgramSource.from_json(saved)
    assert replay.graph().root == SourceModule(path=(name.split(".qvr")[0],))
    assert torch.equal(_score(Model(replay)), _score(model))
