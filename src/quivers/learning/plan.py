"""Checked plans for the finite edit/proof learning provider."""

from __future__ import annotations

import re
from math import isfinite
from typing import Literal

import didactic.api as dx

from quivers._document_evidence import digest

__all__ = ["CheckedPlan", "TrainingSpec"]

PROVIDER = "qvr-finite-edit-proof/cpu-f64/v1"
Objective = Literal["evaluate", "mean_nll", "dpo", "grpo"]
_ID = re.compile(r"[0-9a-f]{64}")


class TrainingSpec(dx.Model):
    """Serializable options shared by the Python and QVR constructors."""

    channel: str
    proofs: str
    interpretation: str
    observed: str
    free_edit: str
    objective: Objective
    target: bool
    rejected: bool
    edit_cost: float
    keep_mass: float
    steps: int
    rate: float
    beta: float
    group_size: int
    epochs: int
    clip: float
    initial: str = ""
    reference: str = ""

    @dx.model_validator()
    def _validate_spec(self) -> None:
        """Check numerical domains and requirements shared by both frontends."""
        for name in ("channel", "proofs", "interpretation", "observed", "free_edit"):
            if not getattr(self, name):
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("steps", "group_size", "epochs"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("rate", "beta", "clip", "keep_mass", "edit_cost"):
            if not isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not 0 < self.keep_mass < 1 or self.edit_cost < 0:
            raise ValueError(
                "keep_mass must be in (0, 1) and edit_cost must be nonnegative"
            )
        if self.rate <= 0 or self.beta <= 0 or not 0 < self.clip < 1:
            raise ValueError(
                "invalid learning rate, preference coefficient or clipping range"
            )
        if self.objective == "dpo" and self.target == self.rejected:
            raise ValueError("chosen and rejected meanings must differ")
        if self.objective == "grpo" and (self.group_size < 2 or self.epochs < 1):
            raise ValueError(
                "GRPO needs a group of at least two actions and at least one epoch"
            )
        if (self.steps == 0) != (self.objective == "evaluate"):
            raise ValueError("only evaluate has zero update steps")
        for name in ("initial", "reference"):
            value = getattr(self, name)
            if value and not _ID.fullmatch(value):
                raise ValueError(
                    f"{name} must be an exact snapshot digest or empty for the base state"
                )
        if self.reference and self.objective != "dpo":
            raise ValueError("only DPO accepts a reference snapshot")


class Edit(dx.Model):
    occurrence: int
    slot: str
    word: str


class Proof(dx.Model):
    identity: str
    meaning: bool


class ProofRows(dx.Model):
    word: str
    proofs: tuple[Proof, ...]

    def to_data(self) -> list:
        """Encode the word and its proofs in the existing preparation format."""
        return [self.word, [proof.model_dump() for proof in self.proofs]]


class Support(dx.Model):
    dependencies: str
    edits: tuple[Edit, ...]
    proofs: tuple[ProofRows, ...]

    @property
    def id(self):
        return digest(
            "qvr-learning-support/v1",
            {
                "dependencies": self.dependencies,
                "edits": [edit.model_dump() for edit in self.edits],
                "proofs": [rows.to_data() for rows in self.proofs],
            },
        )


class CheckedPlan(dx.Model):
    """A checked finite parameter layout, objective, and root seed."""

    spec: TrainingSpec
    support: Support
    seed: int

    @property
    def id(self):
        return digest("qvr-learning-plan/v1", self.to_data())

    def to_data(self):
        return {
            "provider": PROVIDER,
            "spec": self.spec.model_dump(),
            "support": self.support.id,
            "seed": self.seed,
        }
