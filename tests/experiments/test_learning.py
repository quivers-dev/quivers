"""The QVR and Python learning paths agree with the finite parser oracle."""

import json
import math
import shutil
from pathlib import Path

import didactic.api as dx
import pytest

from quivers._document_evidence import digest
from quivers.experiments import lock_experiment, plan_experiment, run_experiment
from quivers.incremental.store import ArtifactStore
from quivers.learning import TrainingSpec, check_plan, run_plan
from quivers.learning.plan import Edit, Proof, ProofRows, Support

DEMO = Path(__file__).resolve().parents[2] / "demos" / "noisy-parser"
SPEC = TrainingSpec(
    channel="channel",
    proofs="proof_rows",
    interpretation="truth",
    observed="a",
    free_edit="keep",
    objective="mean_nll",
    target=True,
    rejected=False,
    edit_cost=0.25,
    keep_mass=0.5,
    steps=5,
    rate=0.03,
    beta=0.1,
    group_size=8,
    epochs=2,
    clip=0.2,
)


def test_learning_models_keep_the_support_wire_format():
    support = Support(
        dependencies="source",
        edits=(Edit(occurrence=0, slot="keep", word="a"),),
        proofs=(ProofRows(word="a", proofs=(Proof(identity="proof", meaning=True),)),),
    )
    assert support.id == digest(
        "qvr-learning-support/v1",
        {
            "dependencies": "source",
            "edits": [{"occurrence": 0, "slot": "keep", "word": "a"}],
            "proofs": [["a", [{"identity": "proof", "meaning": True}]]],
        },
    )
    changed = SPEC.with_(rate=1)
    assert type(changed.rate) is float and changed.rate == 1.0
    with pytest.raises(dx.ValidationError, match="rate must be finite"):
        SPEC.with_(rate=float("nan"))
    with pytest.raises(dx.ValidationError, match="expected int, got bool"):
        SPEC.with_(steps=True)


def test_learning_parity_oracle_and_resume(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    upstream = tmp_path / "noisy_parser.qvr"
    shutil.copyfile(DEMO / upstream.name, upstream)
    identity = "test-engine"

    plan = plan_experiment(upstream, "fit_meanings", locked=True)
    checked = check_plan(plan.module, SPEC, seed=17, store=store, engine=identity)
    expected, hit = run_plan(checked, store, engine=identity)
    assert not hit
    assert expected["exact"] == {
        "probability_true": "13/20",
        "expected_reward": "21/40",
    }
    assert math.isclose(expected["losses"][0], -math.log(13 / 20))
    (sft,) = run_experiment(plan, store=store, engine=identity)
    assert sft.record["outputs"] == expected
    assert any(
        "learn " in line and line.endswith("reused") for line in sft.record["log"]
    )
    assert run_experiment(plan, store=store, engine=identity)[0].ref == sft.ref

    def next_plan(experiment, filename, snapshot):
        (tmp_path / filename).write_text(json.dumps(snapshot))
        lock_experiment(upstream, experiment)
        return plan_experiment(upstream, experiment, locked=True)

    plan = next_plan("fit_preferences", "sft.snapshot.json", expected["snapshot"])
    dpo = SPEC.with_(
        objective="dpo",
        rate=0.02,
        initial=expected["snapshot"],
        reference=expected["snapshot"],
    )
    checked = check_plan(plan.module, dpo, seed=18, store=store, engine=identity)
    python, _ = run_plan(checked, store, engine=identity)
    (preference,) = run_experiment(plan, store=store, engine=identity)
    actual = preference.record["outputs"]
    assert actual["plan_id"] == checked.id
    assert actual["snapshot"] == python["snapshot"]
    assert actual["losses"][0] == pytest.approx(math.log(2))

    plan = next_plan("fit_rewards", "dpo.snapshot.json", actual["snapshot"])
    grpo = SPEC.with_(objective="grpo", steps=10, rate=0.01, initial=actual["snapshot"])
    checked = check_plan(plan.module, grpo, seed=19, store=store, engine=identity)
    python, _ = run_plan(checked, store, engine=identity)
    (partial,) = run_experiment(plan, store=store, engine=identity, stop_after=3)
    checkpoint = partial.record["outputs"]["checkpoint"]
    assert partial.record["outputs"]["complete"] is False
    (resumed,) = run_experiment(plan, store=store, engine=identity, resume=checkpoint)
    result = resumed.record["outputs"]
    assert result["plan_id"] == checked.id
    assert result["snapshot"] == python["snapshot"]
    assert result["parent_checkpoint"] == checkpoint
    assert result["rollouts"] == python["rollouts"]
    assert result["losses"] == python["losses"]
    assert result["evidence"]["losses.0"] == "sampled"
    assert len(result["rollouts"]) == 10
    assert len({event["occurrence"] for event in result["rollouts"][0]["samples"]}) == 8
    assert all(
        event["behavior_log_prob"] < 0 for event in result["rollouts"][0]["samples"]
    )
    with pytest.raises(ValueError, match="does not match"):
        run_plan(
            check_plan(plan.module, grpo.with_(epochs=1), seed=19),
            store,
            engine=identity,
            resume=checkpoint,
        )
