"""Optional finite structured learning through checked QVR and Python plans."""

from quivers.learning.plan import CheckedPlan, TrainingSpec
from quivers.learning.structured import check_plan


def run_plan(*args, **kwargs):
    """Run a checked plan, loading the training runtime on demand."""
    from quivers.learning.executor import run_plan as execute

    return execute(*args, **kwargs)


__all__ = ["CheckedPlan", "TrainingSpec", "check_plan", "run_plan"]
