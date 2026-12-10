"""The relation engine: structural plans compiled by a backend, evaluated in PyTorch.

A structural backend compiles a plan from leaf machines, a recipe, an
observation, and limits, and returns flat arrays with provenance
([`StructuralPlan`][quivers.core.relations.engine.StructuralPlan]).
The NumPy reference backend
([`NumpyBackend`][quivers.core.relations.engine.NumpyBackend])
is the one every other backend is compared with, and
[`ArcWeightBackend`][quivers.core.relations.engine.ArcWeightBackend]
compiles the same plans through ArcWeight. A
[`PlanEvaluator`][quivers.core.relations.engine.PlanEvaluator]
evaluates a plan at live weights, by components in topological order.

Machines cross the backend interface in the interchange schema
([`MachineArrays`][quivers.core.relations.engine.MachineArrays]).
An [`ObservationQuery`][quivers.core.relations.engine.ObservationQuery]
or a [`RecipeQuery`][quivers.core.relations.engine.RecipeQuery] compiles
one observation of a machine or of a recipe over machines once and
evaluates it at any weights;
[`batch_totals`][quivers.core.relations.engine.batch_totals] evaluates
many compiled observations of one relation as one autograd node.
[`PathRanking`][quivers.core.relations.engine.PathRanking] and
[`PathSampler`][quivers.core.relations.engine.PathSampler] rank and draw
the accepting paths of a compiled plan. The engine's switches are set for a block of code with
[`engine_options`][quivers.core.relations.engine.engine_options].
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.core.relations.engine.arcweight_backend import ArcWeightBackend
    from quivers.core.relations.engine.backend import (
        CompiledPlan,
        CompiledPlanEvaluator,
        Leaf,
        Limits,
        Observation,
        Operation,
        PlanTotals,
        Recipe,
        StructuralBackend,
        StructuralPlan,
        Word,
    )
    from quivers.core.relations.switches import CompileOptions
    from quivers.core.relations.engine.batch import (
        BatchItem,
        ObservedKernel,
        batch_totals,
    )
    from quivers.core.relations.engine.constants import optimize_constant_leaf
    from quivers.core.relations.engine.evaluate import (
        LOG,
        REAL,
        PlanEvaluator,
        Semiring,
    )
    from quivers.core.relations.switches import ClosureOptions
    from quivers.core.relations.engine.interchange import (
        ABSENT_LABEL,
        EPSILON_LABEL,
        SCHEMA_VERSION,
        LeafTables,
        MachineArrays,
        decode_weights,
        encode_weights,
        from_array_label,
        leaf_arrays,
        to_array_label,
    )
    from quivers.core.relations.engine.options import arcweight_closure, recipe_backend
    from quivers.core.relations.switches import (
        EngineOptions,
        current_options,
        engine_options,
    )
    from quivers.core.relations.engine.paths import (
        PathRanking,
        PathSampler,
        PlanPath,
        Units,
        path_slots,
        path_words,
    )
    from quivers.core.relations.engine.queries import ObservationQuery, RecipeQuery
    from quivers.core.relations.engine.reference import NumpyBackend

__all__ = [
    "arcweight_closure",
    "ABSENT_LABEL",
    "EPSILON_LABEL",
    "LOG",
    "REAL",
    "SCHEMA_VERSION",
    "ArcWeightBackend",
    "BatchItem",
    "ClosureOptions",
    "CompileOptions",
    "CompiledPlan",
    "CompiledPlanEvaluator",
    "EngineOptions",
    "Leaf",
    "LeafTables",
    "Limits",
    "MachineArrays",
    "NumpyBackend",
    "Observation",
    "ObservationQuery",
    "ObservedKernel",
    "Operation",
    "PathRanking",
    "PathSampler",
    "PlanEvaluator",
    "PlanPath",
    "PlanTotals",
    "Recipe",
    "RecipeQuery",
    "Semiring",
    "StructuralBackend",
    "StructuralPlan",
    "Units",
    "Word",
    "batch_totals",
    "current_options",
    "decode_weights",
    "encode_weights",
    "engine_options",
    "from_array_label",
    "leaf_arrays",
    "optimize_constant_leaf",
    "path_slots",
    "path_words",
    "recipe_backend",
    "to_array_label",
]

__getattr__, __dir__ = lazy_package(__name__)
