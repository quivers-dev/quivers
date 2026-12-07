"""Checked plans for the finite edit/proof learning provider."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Literal

from quivers._document_evidence import digest

PROVIDER = "qvr-finite-edit-proof/cpu-f64/v1"
Objective = Literal["evaluate", "mean_nll", "dpo", "grpo"]
_ID = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class TrainingSpec:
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

    def __post_init__(self):
        if type(self.target) is not bool or type(self.rejected) is not bool:
            raise ValueError("meaning labels must be Boolean")
        for name in ("channel", "proofs", "interpretation", "observed", "free_edit"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a nonempty string")
        if self.objective not in ("evaluate", "mean_nll", "dpo", "grpo"):
            raise ValueError("expected evaluate, mean_nll, dpo or grpo")
        for name in ("steps", "group_size", "epochs"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("rate", "beta", "clip", "keep_mass", "edit_cost"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, float(value))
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
            if not isinstance(value, str) or (value and not _ID.fullmatch(value)):
                raise ValueError(
                    f"{name} must be an exact snapshot digest or empty for the base state"
                )
        if self.reference and self.objective != "dpo":
            raise ValueError("only DPO accepts a reference snapshot")


@dataclass(frozen=True, slots=True)
class Edit:
    occurrence: int
    slot: str
    word: str


@dataclass(frozen=True, slots=True)
class Proof:
    identity: str
    meaning: bool


@dataclass(frozen=True, slots=True)
class Support:
    dependencies: str
    edits: tuple[Edit, ...]
    proofs: tuple[tuple[str, tuple[Proof, ...]], ...]

    @property
    def id(self):
        return digest("qvr-learning-support/v1", asdict(self))


@dataclass(frozen=True, slots=True)
class CheckedPlan:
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
            "spec": asdict(self.spec),
            "support": self.support.id,
            "seed": self.seed,
        }
