"""The relation engine: structural plans compiled by a backend, evaluated in PyTorch.

A structural backend compiles a plan from leaf machines, a recipe, an
observation, and limits, and returns flat arrays with provenance
([`StructuralPlan`][quivers.core.relations.engine.backend.StructuralPlan]).
The NumPy reference backend
([`NumpyBackend`][quivers.core.relations.engine.reference.NumpyBackend])
is the one every other backend is compared with. A
[`PlanEvaluator`][quivers.core.relations.engine.evaluate.PlanEvaluator]
evaluates a plan at live weights, by components in topological order.
"""

from quivers.core.relations.engine.backend import (
    CompileOptions,
    Leaf,
    Limits,
    Operation,
    StructuralBackend,
    StructuralPlan,
)
from quivers.core.relations.engine.evaluate import (
    LOG,
    REAL,
    ClosureOptions,
    PlanEvaluator,
    Semiring,
)
from quivers.core.relations.engine.interchange import (
    LeafTables,
    MachineArrays,
    leaf_arrays,
)
from quivers.core.relations.engine.reference import NumpyBackend

__all__ = [
    "LOG",
    "REAL",
    "ClosureOptions",
    "CompileOptions",
    "Leaf",
    "LeafTables",
    "Limits",
    "MachineArrays",
    "NumpyBackend",
    "Operation",
    "PlanEvaluator",
    "Semiring",
    "StructuralBackend",
    "StructuralPlan",
    "leaf_arrays",
]
