"""CPU execution, immutable snapshots, and resumable finite updates."""

from __future__ import annotations

from fractions import Fraction
from io import BytesIO
from math import isfinite

import torch
from torch.nn.functional import softplus

from quivers._document_evidence import canonical, decode, digest
from quivers.incremental.engine import engine_identity
from quivers.incremental.store import ArtifactStore, StoreError
from quivers.learning.plan import CheckedPlan
from quivers.qiec.content_hash import content_digest

__all__ = []


def _load(store, namespace, key):
    payload = store.get(namespace, key, immutable=True)
    if payload is None:
        raise ValueError(f"{namespace} {key} is missing")
    if content_digest(payload) != key:
        raise StoreError(f"{namespace} {key} does not match its content identity")
    return payload


def _put(store, namespace, payload):
    key = content_digest(payload)
    if store.get(namespace, key, immutable=True) is None:
        store.put(namespace, key, payload, label=namespace, immutable=True)
    return key


class _Policy:
    def __init__(self, plan):
        self.spec = spec = plan.spec
        support = plan.support
        self.edits = support.edits
        groups = support.proofs
        word_indices = {group.word: i for i, group in enumerate(groups)}
        proof_rows = tuple(group.proofs for group in groups)
        self.edit_groups = tuple(word_indices[edit.word] for edit in self.edits)
        self.proof_counts = tuple(map(len, proof_rows))
        self.free = [edit.slot == spec.free_edit for edit in self.edits]
        self.actions = [
            (i, j, proof)
            for i, group in enumerate(self.edit_groups)
            for j, proof in enumerate(proof_rows[group])
        ]
        self.meanings = torch.tensor(
            [proof.meaning for _, _, proof in self.actions], device="cpu"
        )
        self.costs = torch.tensor(
            [not self.free[i] for i, _, _ in self.actions],
            dtype=torch.float64,
            device="cpu",
        )
        self.rewards = (self.meanings == spec.target).to(
            torch.float64
        ) - spec.edit_cost * self.costs
        masses = [
            spec.keep_mass if free else (1 - spec.keep_mass) / (len(self.free) - 1)
            for free in self.free
        ]
        self.parameters = [
            torch.tensor(masses, dtype=torch.float64, device="cpu")
            .log()
            .requires_grad_(),
            *(
                torch.zeros(count, dtype=torch.float64, requires_grad=True)
                for count in self.proof_counts
            ),
        ]

    def joint(self):
        edits = self.parameters[0].log_softmax(0)
        proofs = [parameter.log_softmax(0) for parameter in self.parameters[1:]]
        return torch.stack(
            [edits[i] + proofs[self.edit_groups[i]][j] for i, j, _ in self.actions]
        )

    def meaning(self, joint, meaning):
        return joint[self.meanings == meaning].logsumexp(0)

    def metrics(self):
        with torch.no_grad():
            weights = self.joint()
            return {
                "probability_true": float(self.meaning(weights, True).exp()),
                "expected_reward": float((weights.exp() * self.rewards).sum()),
            }

    def initial_exact(self):
        spec = self.spec
        keep = Fraction(str(spec.keep_mass))
        edit_cost = Fraction(str(spec.edit_cost))
        outcomes = []
        for i, _, proof in self.actions:
            mass = keep if self.free[i] else (1 - keep) / (len(self.free) - 1)
            probability = mass / self.proof_counts[self.edit_groups[i]]
            outcomes.append((probability, proof.meaning, int(not self.free[i])))
        return {
            "probability_true": str(sum(p for p, meaning, _ in outcomes if meaning)),
            "expected_reward": str(
                sum(
                    p * (int(meaning == spec.target) - edit_cost * cost)
                    for p, meaning, cost in outcomes
                )
            ),
        }

    def load(self, values):
        if not isinstance(values, list) or len(values) != len(self.parameters):
            raise ValueError("snapshot parameter layout differs")
        with torch.no_grad():
            for target, value in zip(self.parameters, values, strict=True):
                tensor = torch.as_tensor(value, dtype=torch.float64, device="cpu")
                if target.shape != tensor.shape or not torch.isfinite(tensor).all():
                    raise ValueError("snapshot parameter shape or value is invalid")
                target.copy_(tensor)

    def values(self):
        return [parameter.detach().tolist() for parameter in self.parameters]


def _snapshot_values(store, identity, plan):
    snapshot = decode(_load(store, "learning-snapshot", identity))
    if (
        snapshot["format"] != "qvr-learning-snapshot/v1"
        or snapshot["layout"] != plan.support.id
    ):
        raise ValueError("snapshot uses a different checked edit/proof layout")
    return snapshot["parameters"]


def _update(optimizer, loss):
    if not torch.isfinite(loss):
        raise ValueError("learning objective is non-finite")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def _reward_group(policy, optimizer, rng, step):
    spec = policy.spec
    behavior = policy.joint().detach()
    chosen = torch.multinomial(
        behavior.exp(), spec.group_size, replacement=True, generator=rng
    )
    scores = behavior[chosen]
    rewards = policy.rewards[chosen]
    advantage = (rewards - rewards.mean()) / rewards.std(correction=0).clamp_min(1e-6)
    losses = []
    for _ in range(spec.epochs):
        ratio = (policy.joint()[chosen] - scores).exp()
        clipped = ratio.clamp(1 - spec.clip, 1 + spec.clip)
        losses.append(
            _update(
                optimizer, -torch.minimum(ratio * advantage, clipped * advantage).mean()
            )
        )
    samples = []
    for occurrence, action in enumerate(chosen.tolist()):
        edit_index, _, proof = policy.actions[action]
        edit = policy.edits[edit_index]
        samples.append(
            {
                "occurrence": occurrence,
                "observed": spec.observed,
                "edit": edit.occurrence,
                "canonical": edit.word,
                "proof": proof.identity,
                "meaning": proof.meaning,
                "behavior_log_prob": float(scores[occurrence]),
                "reward": float(rewards[occurrence]),
                "advantage": float(advantage[occurrence]),
            }
        )
    return {
        "step": step,
        "behavior": digest("qvr-behavior/v1", behavior.tolist()),
        "samples": samples,
        "losses": losses,
    }


def run_plan(
    plan: CheckedPlan,
    store: ArtifactStore,
    *,
    engine: str | None = None,
    refresh: bool = False,
    resume: str | None = None,
    stop_after: int | None = None,
    lineage: tuple[str, ...] = (),
):
    """Run or resume a checked plan at a complete optimizer/group boundary.

    The cache addresses all retained outputs together. A restart at a partial
    checkpoint restores AdamW, RNG, the frozen reference and sampled evidence.
    """
    identity = engine_identity() if engine is None else engine
    spec = plan.spec
    limit = spec.steps if stop_after is None else stop_after
    if type(limit) is not int or not 0 <= limit <= spec.steps:
        raise ValueError("stop_after must fall within the plan's update budget")
    key = digest(
        "qvr-learning-execution/v1", [plan.id, identity, list(lineage), resume, limit]
    )
    prior = None if refresh else store.get("learning-result", key)
    if prior is not None:
        result = decode(prior)
        _load(store, "learning-checkpoint", result["checkpoint"])
        _load(store, "learning-snapshot", result["snapshot"])
        return result, True

    policy = _Policy(plan)
    if spec.initial:
        policy.load(_snapshot_values(store, spec.initial, plan))
    reference_margin = None
    if spec.objective == "dpo":
        reference = _Policy(plan)
        if spec.reference:
            reference.load(_snapshot_values(store, spec.reference, plan))
        with torch.no_grad():
            joint = reference.joint()
            reference_margin = float(
                reference.meaning(joint, spec.target)
                - reference.meaning(joint, spec.rejected)
            )
    initial_metrics = policy.metrics()
    optimizer = torch.optim.AdamW(policy.parameters, lr=spec.rate, weight_decay=0.0)
    rng = torch.Generator(device="cpu").manual_seed(plan.seed)
    losses, groups, start = [], [], 0
    if resume:
        checkpoint = torch.load(
            BytesIO(_load(store, "learning-checkpoint", resume)), weights_only=True
        )
        if (
            checkpoint["format"] != "qvr-learning-checkpoint/v1"
            or checkpoint["plan"] != plan.id
            or checkpoint["engine"] != identity
            or checkpoint["lineage"] != list(lineage)
        ):
            raise ValueError(
                "checkpoint does not match the checked plan, inputs and engine"
            )
        start = checkpoint["completed"]
        if start >= limit:
            raise ValueError("resume must advance the checkpoint")
        policy.load(checkpoint["parameters"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.set_state(checkpoint["rng"])
        reference_margin = checkpoint["reference_margin"]
        initial_metrics = checkpoint["initial_metrics"]
        losses, groups = checkpoint["losses"], checkpoint["groups"]

    for step in range(start, limit):
        if spec.objective == "grpo":
            groups.append(_reward_group(policy, optimizer, rng, step))
            losses.extend(groups[-1]["losses"])
        else:
            joint = policy.joint()
            chosen = policy.meaning(joint, spec.target)
            loss = -chosen
            if spec.objective == "dpo":
                assert reference_margin is not None
                margin = chosen - policy.meaning(joint, spec.rejected)
                loss = softplus(-spec.beta * (margin - reference_margin))
            losses.append(_update(optimizer, loss))

    parameters = policy.values()
    snapshot = _put(
        store,
        "learning-snapshot",
        canonical(
            {
                "format": "qvr-learning-snapshot/v1",
                "layout": plan.support.id,
                "parameters": parameters,
            }
        ),
    )
    stream = BytesIO()
    torch.save(
        {
            "format": "qvr-learning-checkpoint/v1",
            "plan": plan.id,
            "engine": identity,
            "lineage": list(lineage),
            "completed": limit,
            "parameters": parameters,
            "optimizer": optimizer.state_dict(),
            "rng": rng.get_state(),
            "parent": resume,
            "reference_margin": reference_margin,
            "initial_metrics": initial_metrics,
            "losses": losses,
            "groups": groups,
            "snapshot": snapshot,
        },
        stream,
    )
    checkpoint = _put(store, "learning-checkpoint", stream.getvalue())
    metrics = policy.metrics()
    if not all(isfinite(value) for value in metrics.values()):
        raise ValueError("training produced a non-finite result")
    exact = policy.initial_exact() if not spec.initial else {}
    evidence = {f"metrics.{name}": "evaluated" for name in metrics}
    evidence.update({f"initial.{name}": "evaluated" for name in initial_metrics})
    evidence.update({f"exact.{name}": "exact" for name in exact})
    for index in range(len(losses)):
        evidence[f"losses.{index}"] = (
            "sampled" if spec.objective == "grpo" else "evaluated"
        )
    result = {
        "kind": "learn",
        "plan": plan.to_data(),
        "plan_id": plan.id,
        "key": key,
        "snapshot": snapshot,
        "checkpoint": checkpoint,
        "parent_checkpoint": resume,
        "completed": limit,
        "complete": limit == spec.steps,
        "metrics": metrics,
        "initial": initial_metrics,
        "exact": exact,
        "evidence": evidence,
        "losses": losses,
        "rollouts": groups,
        "update": {
            "objective": spec.objective,
            "optimizer": "adamw",
            "semantics": "sampled" if spec.objective == "grpo" else "enumerated",
            "reference_margin": reference_margin,
        },
    }
    store.put(
        "learning-result", key, canonical(result), label=f"learn {spec.objective}"
    )
    return result, False
